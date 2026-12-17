"""Stage ``extraction``: the structured records current at every timepoint.

- **Patient level:** ``extract_patient_records`` with ``segments="segment"`` reads each patient's notes (all
  history through the last timepoint) in date order, in chunks that never span two timepoints, and keeps the
  record built through each timepoint's notes (``segment_records``). A timepoint's record is its segment's snapshot,
  else the latest earlier one (``carried_forward``, as when a chunk failed). Written per timepoint.
- **Note level:** ``extract_document_records`` for every study-window note (dated from the window's start through
  the patient's last timepoint; earlier history is in the patient-level records). Each note is linked to the
  diagnoses of the patient record current at its own timepoint, never a later one: the notes are passed under a
  per-timepoint key (``<patient>~<segment>``) with that snapshot as its patient record. A timepoint's note-level
  data are the records of the notes with ``segment`` at or before it.

Records are stored as JSON text (``record_json``). Batches resume from their checkpoints.
"""

from __future__ import annotations

import json
import time

import pandas as pd

from .cohort import load_notes, load_timepoints
from .common import (
    DEFAULT_FLOOR,
    EXTRACTION,
    batch_done,
    batches,
    extraction_config,
    llm_identity,
    log,
    mark_batch,
    receipt_id,
    run_batches,
    stage,
    stage_dir,
    write_parquet,
)

LEVELS = ("patient", "document")
KEY_SEP = "~"


class _Progress:
    """A progress callback that logs at most once a minute."""

    def __init__(self, label: str, every: float = 60.0):
        self.label, self.every, self.last = label, every, 0.0

    def __call__(self, done, total):
        now = time.monotonic()
        if now - self.last >= self.every or done == total:
            self.last = now
            log(f"{self.label}: {done}/{total}")


def _json(record) -> str | None:
    return None if not isinstance(record, dict) else json.dumps(record, default=str, sort_keys=True)


def timepoint_records(records: pd.DataFrame, timepoints: pd.DataFrame) -> pd.DataFrame:
    """Each timepoint's patient record: its segment's snapshot, else the latest earlier snapshot."""
    rows = [{"patient_id": str(r.patient_id), "snapshot_segment": int(s["segment"]),
             "chunk_index": int(s["chunk_index"]), "record_json": _json(s["record"])}
            for r in records.itertuples(index=False) for s in (r.segment_records or [])]
    snaps = pd.DataFrame(rows, columns=["patient_id", "snapshot_segment", "chunk_index", "record_json"])
    status = records[["patient_id", "extraction_status", "failed_chunks"]].assign(
        patient_id=lambda x: x.patient_id.astype(str),
        failed_chunks=lambda x: x.failed_chunks.map(lambda v: json.dumps(list(v)) if v is not None else "[]"))
    tp = timepoints[["patient_id", "timepoint_index", "timepoint_id", "timepoint_date"]]
    merged = pd.merge_asof(
        tp.sort_values("timepoint_index"),
        snaps.assign(timepoint_index=snaps.snapshot_segment).sort_values("timepoint_index"),
        on="timepoint_index", by="patient_id", direction="backward")
    merged = merged[merged.record_json.notna()].copy()
    merged["carried_forward"] = merged.snapshot_segment != merged.timepoint_index
    merged = merged.merge(status.rename(columns={"extraction_status": "patient_extraction_status"}),
                          on="patient_id", how="left")
    cols = ["patient_id", "timepoint_index", "timepoint_id", "timepoint_date", "snapshot_segment", "chunk_index",
            "carried_forward", "patient_extraction_status", "failed_chunks", "record_json"]
    return merged.sort_values(["patient_id", "timepoint_index"])[cols].reset_index(drop=True)


def linking_records(notes: pd.DataFrame, per_timepoint: pd.DataFrame | None) -> pd.DataFrame | None:
    """Patient records keyed ``<patient>~<segment>``: the record current at each note's timepoint."""
    if per_timepoint is None:
        return None
    keys = notes[["patient_id", "segment"]].drop_duplicates()
    found = keys.merge(per_timepoint[["patient_id", "timepoint_index", "record_json"]].rename(
        columns={"timepoint_index": "segment"}), on=["patient_id", "segment"], how="left")
    return pd.DataFrame({
        "patient_id": [f"{p}{KEY_SEP}{int(s):04d}" for p, s in zip(found.patient_id, found.segment)],
        "record": [json.loads(r) if isinstance(r, str) else None for r in found.record_json]})


def extract_batch(root, batch: str, config, checkpoint_root, levels, token: str) -> dict:
    from matchminer_ai.patients.extraction.documents import extract_document_records
    from matchminer_ai.patients.extraction.patient_records import (
        extract_patient_records,
    )

    out = stage_dir(root, EXTRACTION)
    patient_out = out / "patient_records" / f"{batch}.parquet"
    document_out = out / "document_records" / f"{batch}.parquet"
    expected = [p for p, level in ((patient_out, "patient"), (document_out, "document")) if level in levels]
    if all(batch_done(p, token) for p in expected):
        return {"batch": batch, "skipped": True}
    checkpoint = checkpoint_root / batch
    checkpoint.mkdir(mode=0o700, parents=True, exist_ok=True)
    notes = load_notes(root, batch)
    timepoints = load_timepoints(root)
    timepoints = timepoints[timepoints.batch == batch]
    columns = ["patient_id", "note_id", "note_date", "note_type", "note_text"]
    summary = {"batch": batch, "patients": int(notes.patient_id.nunique()), "timepoints": len(timepoints)}

    per_timepoint = None
    if "patient" in levels:
        log(f"Batch {batch}: patient records for {summary['patients']} patients ({len(notes)} notes)")
        records = extract_patient_records(
            notes[columns + ["segment"]], config=config, checkpoint_dir=checkpoint / "patient", segments="segment",
            progress_callback=_Progress(f"Batch {batch} patient-record chunks"))
        per_timepoint = timepoint_records(records, timepoints)
        write_parquet(per_timepoint, patient_out)
        mark_batch(patient_out, token)
        summary.update(patient_statuses=records.extraction_status.value_counts().to_dict(),
                       timepoint_records=len(per_timepoint),
                       carried_forward=int(per_timepoint.carried_forward.sum()))
    if "document" in levels:
        window = notes[notes.in_window].copy()
        keyed = window.assign(patient_id=[f"{p}{KEY_SEP}{int(s):04d}" for p, s in zip(window.patient_id,
                                                                                         window.segment)])
        log(f"Batch {batch}: note records for {len(window)} study-window notes")
        documents = extract_document_records(
            keyed[columns], config=config, patient_records=linking_records(window, per_timepoint),
            checkpoint_dir=checkpoint / "document", progress_callback=_Progress(f"Batch {batch} note records"))
        documents = documents.drop(columns="patient_id").merge(
            window[["note_id", "patient_id", "segment", "source"]], on="note_id", how="left")
        documents["record_json"] = documents.record.map(_json)
        cols = ["patient_id", "note_id", "note_date", "note_type", "source", "segment", "document_type",
                "extraction_status", "error", "item_count", "record_json"]
        documents = documents[cols].sort_values(["patient_id", "note_date", "note_id"]).reset_index(drop=True)
        write_parquet(documents, document_out)
        mark_batch(document_out, token)
        summary.update(notes=len(window), document_statuses=documents.extraction_status.value_counts().to_dict())
    log(f"Batch {batch}: {summary}")
    return summary


def _extract_job(job) -> dict:
    root, batch, connection, concurrency, timeout, checkpoint_root, levels, token, floor, servers = job
    config = extraction_config(connection, concurrency=concurrency, timeout=timeout,
                               cache_dir=stage_dir(root, EXTRACTION) / "model_metadata", floor=floor, servers=servers)
    return extract_batch(root, batch, config, checkpoint_root, levels, token)


def build_extraction(root, connection, *, levels=LEVELS, concurrency: int = 64, timeout: float = 3600.0,
                     parallel: int = 1, floor: float | None = None, servers=None) -> dict:
    """``parallel`` batches at a time, in worker processes, sharing ``concurrency`` requests in flight (``servers``:
    a live server registry, ``common._use_servers``)."""
    from matchminer_ai._storage import digest
    from matchminer_ai.population.prepare import extraction_identity

    levels = tuple(level for level in LEVELS if level in set(levels))
    if not levels:
        raise ValueError(f"extraction levels must be some of {LEVELS}")
    directory = stage_dir(root, EXTRACTION)
    config = extraction_config(connection, concurrency=concurrency, timeout=timeout,
                               cache_dir=directory / "model_metadata")
    identity = {"cohort": receipt_id(root, "cohort"), "llm": llm_identity(connection), "levels": list(levels),
                "extraction": extraction_identity(config, "document_and_patient" if "patient" in levels
                                                  else "document"),
                "timepoints": "segment-snapshots-v1"}

    def work():
        token = digest(identity)[:16]
        checkpoint_root = directory / "checkpoints" / token
        names_ = batches(root)
        share = max(1, concurrency // max(1, min(parallel, len(names_))))
        results = run_batches(_extract_job, [(root, b, connection, share, timeout, checkpoint_root, levels, token,
                                              DEFAULT_FLOOR if floor is None else floor, servers) for b in names_],
                              parallel)
        names = [f"{level}_records/{b}.parquet" for b in names_ for level in levels]
        return names, {"batches": results}

    return stage(root, EXTRACTION, identity, work, upstream={"cohort": identity["cohort"]})


def load_patient_records(root) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(stage_dir(root, EXTRACTION) / "patient_records" / f"{b}.parquet")
                      for b in batches(root)], ignore_index=True)


def load_document_records(root) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(stage_dir(root, EXTRACTION) / "document_records" / f"{b}.parquet")
                      for b in batches(root)], ignore_index=True)
