"""Stage ``cohort``: the patients, their timepoints and the notes through each timepoint, in patient batches.

- Patients: every patient with a non-empty clinical note dated in the window (``definitions``), regardless of the
  extract's train/validation/test split; or a seeded random sample of them (``sample``) to develop on.
- Timepoints: each distinct day with a clinical note in the window, numbered 1..K per patient.
- Notes: every clinical note, imaging report and pathology report of the patient dated on or before the patient's
  last timepoint, each with ``segment`` = the first timepoint on or after its date (history before the first
  timepoint is segment 1). A timepoint's summary and patient-level record read segments 1..k.
- Batches: patients in a seeded random order, ``batch_patients`` per batch (``notes/<batch>.parquet``); later LLM
  stages run batch by batch, so a large run resumes and spreads its memory. ``batch_order="longest_first"`` sorts
  the patients by their number of timepoints first (ties in the seeded random order): a patient's summaries are a
  serial chain, so a batch lasts as long as its longest chain, and with the longest chains together in the first
  batches (which start first) no long chain is left to start at the end of a large run.
"""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

from matchminer_ai.evaluation.retro_cohorts.notes import REPORT_FILES
from matchminer_ai.labeling.files import file_stamp

from . import definitions as d
from .common import (
    COHORT,
    log,
    source_paths,
    stage,
    stage_dir,
    write_json,
    write_parquet,
)

NOTE_COLUMNS = ["patient_id", "note_id", "note_date", "note_type", "source", "segment", "in_window", "note_text"]
_SOURCE_RANK = {"path": 0, "imaging": 1, "clinical": 2, "radonc": 3}
BATCH_ORDERS = ("random", "longest_first")


def _connect(threads: int, temp_dir):
    import duckdb

    con = duckdb.connect()
    con.execute(f"SET threads={int(threads)}")
    con.execute(f"SET temp_directory='{temp_dir}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def window_patients(con, clinical_path) -> np.ndarray:
    """Every patient with a clinical note dated in the window (IDs and dates only: no note text is read)."""
    return con.execute(f"""
        SELECT DISTINCT dfci_mrn FROM read_parquet('{clinical_path}')
        WHERE date >= TIMESTAMP '{d.WINDOW_START}' AND date < TIMESTAMP '{d.WINDOW_END}' + INTERVAL 1 DAY
          AND dfci_mrn IS NOT NULL""").df().dfci_mrn.to_numpy(dtype=np.int64)


def window_days(con, clinical_path) -> pd.Series:
    """Each patient's number of distinct days with a clinical note in the window (IDs and dates only)."""
    frame = con.execute(f"""
        SELECT dfci_mrn, COUNT(DISTINCT CAST(date AS DATE)) AS days FROM read_parquet('{clinical_path}')
        WHERE date >= TIMESTAMP '{d.WINDOW_START}' AND date < TIMESTAMP '{d.WINDOW_END}' + INTERVAL 1 DAY
          AND dfci_mrn IS NOT NULL
        GROUP BY dfci_mrn""").df()
    return pd.Series(frame.days.to_numpy(), index=frame.dfci_mrn.to_numpy(dtype=np.int64))


def timepoints_from_notes(clinical: pd.DataFrame) -> pd.DataFrame:
    """(dfci_mrn, timepoint_date, n_clinical_notes): each day with a non-empty clinical note in the window."""
    day = pd.to_datetime(clinical.note_date)
    inside = (day >= pd.Timestamp(d.WINDOW_START)) & (day <= pd.Timestamp(d.WINDOW_END))
    return (clinical[inside].assign(timepoint_date=day[inside].dt.strftime("%Y-%m-%d"))
            .groupby(["dfci_mrn", "timepoint_date"]).size().rename("n_clinical_notes").reset_index())


def sample_patients(patients, sample: int | None, seed: int, part: int | None = None) -> np.ndarray:
    """A seeded random sample of ``sample`` patients (all of them without ``sample``).

    With ``part`` (0, 1, ...), the patients are put in one seeded random order and part k is its k-th block of
    ``sample``, so different parts never share a patient and a later part adds new patients to an earlier one's."""
    patients = np.sort(np.asarray(patients, dtype=np.int64))
    if part is not None:
        if sample is None or sample < 1 or part < 0:
            raise ValueError("a sample part needs a positive sample size and a part number from 0")
        chosen = np.random.default_rng(seed).permutation(patients)[part * sample:(part + 1) * sample]
        if not len(chosen):
            raise ValueError(f"part {part} of {sample} is past the {len(patients)} patients")
        return np.sort(chosen)
    if sample is None or sample >= len(patients):
        return patients
    return np.sort(np.random.default_rng(seed).choice(patients, size=int(sample), replace=False))


def assign_batches(patients, batch_patients: int, seed: int, sizes: pd.Series | None = None) -> pd.DataFrame:
    """Patients in a seeded random order, or (``sizes``) by decreasing size with ties in that order, cut into
    batches of ``batch_patients``."""
    order = np.random.default_rng(seed + 1).permutation(np.sort(np.asarray(patients, dtype=np.int64)))
    if sizes is not None:
        size = sizes.reindex(order).fillna(0).to_numpy()
        order = order[np.argsort(-size, kind="stable")]
    return pd.DataFrame({"dfci_mrn": order,
                         "batch": [f"b{i // batch_patients:04d}" for i in range(len(order))]})


def assign_segments(notes: pd.DataFrame, timepoints: pd.DataFrame) -> pd.DataFrame:
    """Each note's segment: the first timepoint of its patient on or after its date (notes after the last are
    dropped)."""
    left = notes.assign(_date=pd.to_datetime(notes.note_date)).sort_values("_date", kind="stable")
    right = (timepoints[["patient_id", "timepoint_date", "timepoint_index"]]
             .assign(_date=pd.to_datetime(timepoints.timepoint_date)).sort_values("_date", kind="stable"))
    merged = pd.merge_asof(left, right[["patient_id", "_date", "timepoint_index"]], on="_date", by="patient_id",
                           direction="forward")
    merged = merged[merged.timepoint_index.notna()].copy()
    merged["segment"] = merged.timepoint_index.astype("int64")
    return merged.drop(columns=["_date", "timepoint_index"])


def finish_batch_notes(frame: pd.DataFrame, timepoints: pd.DataFrame) -> pd.DataFrame:
    """One batch's notes: ids, segments, the window flag, sorted by patient, date and source."""
    frame = frame.drop_duplicates(["source", "RPT_ID", "note_text"]).copy()
    frame["patient_id"] = frame.dfci_mrn.astype("int64").astype(str)
    frame["note_date"] = pd.to_datetime(frame.note_date).dt.strftime("%Y-%m-%d")
    base = frame.source + ":" + frame.RPT_ID.astype(str)
    dup = base.groupby(base).cumcount()
    frame["note_id"] = base.where(dup == 0, base + "#" + dup.astype(str))
    raw_type = frame.note_type.fillna("").astype(str).str.strip()
    frame["note_type"] = frame.source + np.where(raw_type.ne(""), ": " + raw_type, "")
    frame = assign_segments(frame, timepoints)
    frame["in_window"] = frame.note_date >= d.WINDOW_START
    frame["_rank"] = frame.source.map(_SOURCE_RANK)
    frame = frame.sort_values(["patient_id", "note_date", "_rank", "note_id"], kind="stable")
    return frame[NOTE_COLUMNS].reset_index(drop=True)


def build_cohort(root, *, sample: int | None = None, seed: int = 23, batch_patients: int = 500,
                 threads: int = 12, batch_order: str = "random", sample_part: int | None = None) -> dict:
    """Run the stage into ``root/cohort``; returns its receipt."""
    if batch_order not in BATCH_ORDERS:
        raise ValueError(f"batch_order must be one of {BATCH_ORDERS}")
    paths = source_paths()
    files = {s: paths["derived"] / REPORT_FILES[s] for s in d.NOTE_SOURCES}
    identity = {"definitions": d.as_identity(), "sample": sample, "seed": seed, "batch_patients": batch_patients,
                "inputs": {s: file_stamp(p) for s, p in files.items()}}
    if batch_order != "random":           # absent for random, so earlier runs' identities are unchanged
        identity["batch_order"] = batch_order
    if sample_part is not None:           # likewise absent without a part
        identity["sample_part"] = sample_part
    out = stage_dir(root, COHORT)

    def work():
        temp = out / "_tmp"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir(mode=0o700, parents=True)
        con = _connect(threads, temp / "duckdb")
        log("Listing patients with clinical notes in the window")
        all_patients = window_patients(con, files[d.TIMEPOINT_SOURCE])
        chosen = sample_patients(all_patients, sample, seed, sample_part)
        sizes = window_days(con, files[d.TIMEPOINT_SOURCE]) if batch_order == "longest_first" else None
        batch_of = assign_batches(chosen, batch_patients, seed, sizes)
        log(f"{len(all_patients)} patients have clinical notes in the window; {len(chosen)} selected, "
            f"{batch_of.batch.nunique()} batches")
        # One pass over each report file: the selected patients' non-empty reports through the window's end.
        con.register("pts", batch_of)
        for source, path in files.items():
            log(f"Reading {source} reports of the selected patients")
            con.execute(f"""
                COPY (
                  SELECT p.batch, n.dfci_mrn, CAST(n.date AS DATE) AS note_date, n.note_type, n.RPT_ID,
                         n.text AS note_text, '{source}' AS source
                  FROM read_parquet('{path}') n JOIN pts p ON n.dfci_mrn = p.dfci_mrn
                  WHERE n.date IS NOT NULL AND n.date < TIMESTAMP '{d.WINDOW_END}' + INTERVAL 1 DAY
                    AND n.text IS NOT NULL AND length(trim(n.text)) > 0
                ) TO '{temp / source}' (FORMAT PARQUET, PARTITION_BY (batch), OVERWRITE_OR_IGNORE)""")
        con.close()

        names = sorted(batch_of.batch.unique())
        counts = {"notes": 0, "notes_by_source": dict.fromkeys(files, 0), "notes_in_window": 0}
        timepoint_parts = []
        for name in names:
            parts = []
            for source in files:
                folder = temp / source / f"batch={name}"
                if folder.exists():
                    parts.append(pd.read_parquet(folder))
            raw = pd.concat(parts, ignore_index=True)
            tp = timepoints_from_notes(raw[raw.source == d.TIMEPOINT_SOURCE])
            tp["patient_id"] = tp.dfci_mrn.astype("int64").astype(str)
            tp = tp.sort_values(["patient_id", "timepoint_date"]).reset_index(drop=True)
            tp["timepoint_index"] = tp.groupby("patient_id").cumcount() + 1
            tp["timepoint_id"] = tp.patient_id + "_" + tp.timepoint_index.map("{:04d}".format)
            tp["batch"] = name
            notes = finish_batch_notes(raw, tp)
            write_parquet(notes, out / "notes" / f"{name}.parquet")
            timepoint_parts.append(tp)
            counts["notes"] += len(notes)
            counts["notes_in_window"] += int(notes.in_window.sum())
            for source, n in notes.source.value_counts().items():
                counts["notes_by_source"][source] += int(n)
            log(f"Batch {name}: {tp.patient_id.nunique()} patients, {len(tp)} timepoints, {len(notes)} notes")
        shutil.rmtree(temp, ignore_errors=True)

        tp = pd.concat(timepoint_parts, ignore_index=True)
        patients = (tp.groupby(["patient_id", "batch"])
                    .agg(n_timepoints=("timepoint_index", "max"), first_timepoint=("timepoint_date", "min"),
                         last_timepoint=("timepoint_date", "max")).reset_index())
        write_parquet(patients, out / "patients.parquet")
        write_parquet(tp.drop(columns="dfci_mrn"), out / "timepoints.parquet")
        write_json({"batches": names}, out / "batches.json")
        outputs = ["patients.parquet", "timepoints.parquet", "batches.json"] + [f"notes/{n}.parquet" for n in names]
        return outputs, {"patients_in_window": len(all_patients), "patients_selected": len(chosen),
                         "patients": len(patients), "timepoints": len(tp), "batches": len(names),
                         **counts}

    return stage(root, COHORT, identity, work)


def load_timepoints(root) -> pd.DataFrame:
    return pd.read_parquet(stage_dir(root, COHORT) / "timepoints.parquet")


def load_patients(root) -> pd.DataFrame:
    return pd.read_parquet(stage_dir(root, COHORT) / "patients.parquet")


def load_notes(root, batch: str, columns=None) -> pd.DataFrame:
    return pd.read_parquet(stage_dir(root, COHORT) / "notes" / f"{batch}.parquet", columns=columns)
