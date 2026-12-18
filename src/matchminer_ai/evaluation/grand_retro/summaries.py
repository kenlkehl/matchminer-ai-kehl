"""Stage ``summaries``: a serial patient summary current at every timepoint.

The package's serial summarizer reads a patient's notes in date order, in chunks, each prompt carrying the summary
of the chunks before. Here the chunks follow the timepoints: the notes of each segment (cohort.py) are chunked on
their own, with the package's own helpers (Epic plan labels, sentence de-duplication across the whole record,
``=== Clinical Note dated ... ===`` blocks, 50,000-token chunks), so every timepoint ends a chunk. The package then
runs the chain unchanged (``summarize_patient_notes`` reads prepared chunks from its checkpoint folder), and the
summary written after each timepoint's last chunk (``serial_trace``) is that timepoint's summary: it has read every
note dated on or before the timepoint and nothing later.

A segment whose notes were all removed as repeated sentences adds no chunk; its timepoint keeps the previous
timepoint's summary (``carried_forward``).

With ``parallel > 1`` the batches run as continuous batching across batches (``run_elastic``): each batch has at
most ``batch_concurrency`` requests in flight (with ``--llm-servers``, the registry's limit, followed live), its
load is the smaller of that and its patients with chunks left (read from its checkpoint journal, ``ChainDemand``),
and the next batch starts once the running batches' load leaves at least the floor's share of a batch free under
the target (``--concurrency``, or ``<root>/llm_concurrency.txt`` while running). It starts with the requests that
are free, and grows toward its limit as the server allows, so starting it does not overshoot the target. A batch's
tail, its last few long chains, then leaves no share of the server idle. Results do not depend on the scheduling.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from matchminer_ai.patients.prepare import (
    _SENTENCE_SPLIT_RE,
    concatenate_and_chunk_notes,
    validate_note_inputs,
)

from .cohort import load_notes, load_timepoints
from .common import (
    DEFAULT_FLOOR,
    SUMMARIES,
    batch_done,
    batches,
    live_capacity,
    llm_identity,
    llm_target,
    log,
    mark_batch,
    receipt_id,
    registry_capacity,
    registry_servers,
    run_batches,
    run_elastic,
    stage,
    stage_dir,
    summary_config,
    write_parquet,
)

SUMMARY_COLUMNS = ["patient_id", "timepoint_index", "timepoint_id", "timepoint_date", "chunk_index",
                   "carried_forward", "finish_reason", "patient_summary", "cancer_history_summary",
                   "general_exclusion_criteria_evidence", "new_treatment_reasonable_text", "new_treatment_reasonable"]


def deduplicate_with_segments(notes: list[tuple[str, str, int]]) -> list[tuple[str, str, int]]:
    """``patients.prepare.deduplicate_patient_notes`` keeping each note's segment: sentences already seen earlier
    in the patient's record are removed, and notes left empty are dropped (the same rule, one pass)."""
    seen: set[str] = set()
    out = []
    for date_str, text, segment in notes:
        kept = []
        for sentence in _SENTENCE_SPLIT_RE.split(text):
            normalized = sentence.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            kept.append(normalized)
        if kept:
            out.append((date_str, " ".join(kept), segment))
    return out


def timepoint_chunks(notes: pd.DataFrame, tokenizer, *, chunk_size: int, chunk_overlap: int) -> pd.DataFrame:
    """Prepared chunks in the package's layout (``patient_id``, ``chunk_index``, ``first_date``, ``last_date``,
    ``chunk_text``) plus ``segment`` and ``segment_end`` (the chunk ends its segment)."""
    normalized = validate_note_inputs(notes[["patient_id", "note_text", "note_date", "segment"]])
    normalized = normalized.sort_values(
        ["patient_id", "note_date"], key=lambda c: pd.to_datetime(c) if c.name == "note_date" else c,
        kind="mergesort", na_position="last").reset_index(drop=True)
    rows = []
    for patient_id, group in normalized.groupby("patient_id", sort=False):
        items = deduplicate_with_segments(
            [(str(r.note_date), str(r.note_text), int(r.segment)) for r in group.itertuples(index=False)])
        index = 0
        for segment in sorted({s for _, _, s in items}):
            chunks = concatenate_and_chunk_notes([(dt, tx) for dt, tx, s in items if s == segment], tokenizer,
                                                 chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            for i, (text, first, last) in enumerate(chunks):
                rows.append({"patient_id": str(patient_id), "chunk_index": index, "first_date": first,
                             "last_date": last, "chunk_text": text, "segment": segment,
                             "segment_end": i == len(chunks) - 1})
                index += 1
    return pd.DataFrame(rows, columns=["patient_id", "chunk_index", "first_date", "last_date", "chunk_text",
                                       "segment", "segment_end"])


def timepoint_summaries(trace: pd.DataFrame, chunks: pd.DataFrame, timepoints: pd.DataFrame) -> pd.DataFrame:
    """Each timepoint's summary: the summary after its segment's last chunk, else the latest earlier one."""
    from matchminer_ai.patients.postprocess import (
        add_summary_sections,
        normalize_patient_summary,
    )

    ends = chunks.loc[chunks.segment_end, ["patient_id", "chunk_index", "segment"]]
    done = ends.merge(trace[["patient_id", "chunk_index", "summary", "finish_reason"]],
                      on=["patient_id", "chunk_index"], how="inner")
    text = done.summary.fillna("").astype(str).str.strip()
    done = done[text.ne("") & ~text.str.startswith("ERROR:") & done.finish_reason.ne("error")]
    tp = timepoints[["patient_id", "timepoint_index", "timepoint_id", "timepoint_date"]].sort_values(
        ["patient_id", "timepoint_index"])
    done = done.sort_values(["patient_id", "segment"])
    merged = pd.merge_asof(tp.sort_values("timepoint_index"), done.rename(columns={"segment": "timepoint_index"})
                           .assign(_segment=lambda x: x.timepoint_index).sort_values("timepoint_index"),
                           on="timepoint_index", by="patient_id", direction="backward")
    merged = merged[merged.summary.notna()].copy()
    merged["carried_forward"] = merged._segment != merged.timepoint_index
    merged["patient_summary"] = merged.summary.map(normalize_patient_summary)
    merged = add_summary_sections(merged, "patient_summary")
    return merged.sort_values(["patient_id", "timepoint_index"])[SUMMARY_COLUMNS].reset_index(drop=True)


def summarize_batch(root, batch: str, config, checkpoint_root, token: str) -> dict:
    """Summaries of one batch's timepoints into ``summaries/<batch>.parquet``; resumes from its checkpoint."""
    from transformers import AutoTokenizer

    from matchminer_ai.patients.checkpoints import (
        load_prepared_chunks,
        save_prepared_chunks,
    )
    from matchminer_ai.patients.summarize import serial_trace, summarize_patient_notes

    out = stage_dir(root, SUMMARIES) / f"{batch}.parquet"
    if batch_done(out, token):
        return {"batch": batch, "skipped": True}
    checkpoint = checkpoint_root / batch
    notes = load_notes(root, batch)
    timepoints = load_timepoints(root)
    timepoints = timepoints[timepoints.batch == batch]
    prepared = load_prepared_chunks(checkpoint)
    if prepared is None:
        patient = config.patient
        tokenizer = AutoTokenizer.from_pretrained(patient["remote"].get("tokenizer_name") or
                                                  patient["remote"]["model_name"], trust_remote_code=True)
        prepared = timepoint_chunks(notes, tokenizer, chunk_size=int(patient["chunk_size"]),
                                    chunk_overlap=int(patient["chunk_overlap"]))
        save_prepared_chunks(checkpoint, prepared)
    log(f"Batch {batch}: {prepared.patient_id.nunique()} patients, {len(timepoints)} timepoints, "
        f"{len(prepared)} chunks")
    _, _, qc = summarize_patient_notes(notes[["patient_id", "note_text", "note_date"]], config=config,
                                       checkpoint_dir=checkpoint, return_qc=True)
    trace = serial_trace(checkpoint)
    result = timepoint_summaries(trace, prepared, timepoints)
    write_parquet(qc.astype(str), stage_dir(root, SUMMARIES) / "qc" / f"{batch}.parquet")
    write_parquet(result, out)
    mark_batch(out, token)
    missing = len(timepoints) - len(result)
    log(f"Batch {batch}: {len(result)} timepoint summaries ({int(result.carried_forward.sum())} carried forward, "
        f"{missing} missing)")
    return {"batch": batch, "timepoints": len(timepoints), "summaries": len(result),
            "carried_forward": int(result.carried_forward.sum()), "missing": int(missing),
            "chunks": len(prepared)}


ELASTIC_PROMPT_WORKERS = 2
#: A batch's demand before it has prepared its chunks: more than any limit (``run_elastic`` counts it as ``cap``).
UNSTARTED_DEMAND = 1 << 30


def _summarize_job(job, initial: int | None = None) -> dict:
    """One batch; ``initial``: the requests it starts with (``run_elastic(sized=True)``), growing toward its limit."""
    root, batch, connection, concurrency, timeout, checkpoint_root, token, prompt_workers, floor, servers = job
    if servers:
        concurrency = live_capacity(servers, concurrency)()   # the registry's limit when the batch starts
    config = summary_config(connection, concurrency=concurrency, timeout=timeout,
                            cache_dir=stage_dir(root, SUMMARIES) / "model_metadata", prompt_workers=prompt_workers,
                            floor=floor, servers=servers, initial=initial)
    return summarize_batch(root, batch, config, checkpoint_root, token)


class ChainDemand:
    """A running batch's patients with chunks left, from its checkpoint (``prepared_chunks.parquet`` and the
    journal of finished chunks, read incrementally); ``unknown`` until the batch has prepared its chunks."""

    def __init__(self, checkpoint_root, unknown: int):
        self.root, self.unknown = Path(checkpoint_root), int(unknown)
        self.totals: dict[str, dict] = {}
        self.done: dict[str, Counter] = {}
        self.offsets: dict[str, int] = {}

    def __call__(self, job) -> int:
        return self.remaining(job[1])

    def remaining(self, batch: str) -> int:
        folder = self.root / batch
        if batch not in self.totals:
            try:
                prepared = pd.read_parquet(folder / "prepared_chunks.parquet", columns=["patient_id"])
            except Exception:  # noqa: BLE001 - not written yet (or being written)
                return self.unknown
            self.totals[batch] = prepared.patient_id.astype(str).value_counts().to_dict()
            self.done[batch], self.offsets[batch] = Counter(), 0
        journal = folder / "chunk_journal.jsonl"
        try:
            with open(journal, "rb") as handle:
                handle.seek(self.offsets[batch])
                data = handle.read()
        except FileNotFoundError:
            data = b""
        end = data.rfind(b"\n") + 1                     # complete lines only
        for line in data[:end].splitlines():
            if line.strip():
                self.done[batch][str(json.loads(line)["patient_id"])] += 1
        self.offsets[batch] += end
        done = self.done[batch]
        return sum(1 for patient, total in self.totals[batch].items() if done[patient] < total)


def build_summaries(root, connection, *, concurrency: int = 64, timeout: float = 3600.0, parallel: int = 1,
                    batch_concurrency: int | None = None, floor: float = DEFAULT_FLOOR, servers=None) -> dict:
    """One batch at a time (``parallel`` 1, with ``concurrency`` requests in flight), or continuous batching across
    up to ``parallel`` batches at once (each with at most ``batch_concurrency`` requests in flight, default
    ``max(concurrency / parallel, concurrency / 4)``) aiming for ``concurrency`` requests in flight in total. Under
    server pressure a client's limit falls to no less than ``floor`` of its own. ``servers``: a live server registry
    (``common._use_servers``); a batch's requests then default to its servers' ``upstream_concurrency``, summed."""
    from matchminer_ai.population.prepare import summary_identity

    directory = stage_dir(root, SUMMARIES)
    config = summary_config(connection, concurrency=concurrency, timeout=timeout,
                            cache_dir=directory / "model_metadata")
    identity = {"cohort": receipt_id(root, "cohort"), "llm": llm_identity(connection),
                "summary": summary_identity(config), "chunking": "timepoint-segments-v1"}

    def work():
        from matchminer_ai._storage import digest

        token = digest(identity)[:16]
        checkpoint_root = directory / "checkpoints" / token
        names = batches(root)
        if parallel <= 1 or len(names) <= 1:
            results = run_batches(_summarize_job, [(root, b, connection, concurrency, timeout, checkpoint_root,
                                                    token, None, floor, servers) for b in names], 1)
        else:
            fixed = int(batch_concurrency or (0 if servers else max(-(-concurrency // parallel), concurrency // 4)))
            cap = fixed or live_capacity(servers, registry_capacity(servers))
            per_batch = cap() if callable(cap) else cap
            if servers and not fixed:
                log(f"LLM server registry: {len(registry_servers(servers))} server(s), {per_batch} requests per batch "
                    f"at most (followed live)")
            todo = [b for b in names if not batch_done(directory / f"{b}.parquet", token)]
            log(f"Continuous batching: {len(todo)} of {len(names)} batches to run, up to {parallel} at once with "
                f"up to {per_batch} requests each, aiming for {concurrency} in flight (or the number in "
                f"<root>/llm_concurrency.txt); a batch starts once {floor:.0%} of a batch's requests are free, "
                f"with the requests that are free")
            results = run_elastic(_summarize_job, [(root, b, connection, per_batch, timeout, checkpoint_root, token,
                                                    ELASTIC_PROMPT_WORKERS, floor, servers) for b in todo],
                                  cap=cap, target=llm_target(root, concurrency),
                                  demand=ChainDemand(checkpoint_root, unknown=UNSTARTED_DEMAND), max_workers=parallel,
                                  min_share=floor, sized=True)
        names = [f"{b}.parquet" for b in batches(root)]
        return names, {"batches": results}

    return stage(root, SUMMARIES, identity, work, upstream={"cohort": identity["cohort"]})


def load_summaries(root) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(stage_dir(root, SUMMARIES) / f"{b}.parquet") for b in batches(root)],
                     ignore_index=True)
