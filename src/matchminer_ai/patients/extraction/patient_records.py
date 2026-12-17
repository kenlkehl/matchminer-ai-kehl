"""Patient-level structured extraction: one record per patient from all of their notes.

Like serial summarization, a patient's notes are read in date order, in chunks
that fit the context, and each chunk's request sees the record built from the
earlier chunks. Unlike it (and unlike the lung abstraction this generalizes,
which asked for the whole running JSON again on every chunk, at a cost that
grew with the square of the record's length), the model returns only the new
and changed items of each chunk, under ids it keeps, and code merges them. So
each item's evidence is quoted from, and located in, the chunk that documents
it, and an item is never lost because a later answer leaves it out.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from matchminer_ai._metadata import package_metadata
from matchminer_ai._storage import atomic_text, digest, read_json
from matchminer_ai.config import MMAIConfig, config_snapshot, load_default_preset
from matchminer_ai.llm.backends import get_llm_backend
from matchminer_ai.llm.prompts import load_prompt_text
from matchminer_ai.llm.request_queue import RequestQueue

from .common import (
    attempt_entry,
    attempt_group,
    fill,
    ncit_agent_codes,
    parse_answer,
    prompt_messages,
    qc_rows,
    retry_messages,
    section_settings,
)
from .evidence import evidence_entry, locate_quote
from .extensions import extension_guidance, extension_item_types, resolve_extensions
from .notes import HEADER_TOKENS, normalize_notes, note_fragments, pack_fragments, patient_note_list, render_chunk
from .schema import (
    SCHEMA_VERSION,
    Problem,
    ResponseCheck,
    check_items,
    item_types_for,
    patient_response_schema,
    render_field_guide,
    to_record_item,
)

logger = logging.getLogger(__name__)

SECTION = "patient_extraction"
#: Below this many patients to prepare, note fragments are computed in this process (no worker pool).
PARALLEL_PREPARE_MIN = 64
PROMPT_FILE = "patient.extraction.patient.txt"
CHECKPOINT_SUBDIR = "patient_records"
#: Threads reading saved patient checkpoints when a run resumes, and writing them as it goes.
CHECKPOINT_THREADS = 32
PATIENT_COLUMNS = [
    "patient_id",
    "extraction_status",
    "error",
    "note_count",
    "chunk_count",
    "failed_chunks",
    "item_count",
    "record",
]


@lru_cache(maxsize=4)
def load_tokenizer(name: str):
    """The fast tokenizer that sizes chunks (its character offsets keep exact text)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    if not tokenizer.is_fast:
        raise ValueError("Patient extraction needs a fast tokenizer for exact note offsets.")
    return tokenizer


@lru_cache(maxsize=8)
def tokenizer_fingerprint(name: str) -> str:
    """SHA-256 of the tokenizer itself (its serialized vocabulary, merges, normalizer and pre-tokenizer), which keys
    the checkpoints: builds of one model published under different names (an NVFP4 and an FP8 checkpoint) share it."""
    return hashlib.sha256(load_tokenizer(name).backend_tokenizer.to_str().encode("utf-8")).hexdigest()


class PatientState:
    """The record built so far: items by list key and id, in the order added."""

    def __init__(self, item_types):
        self.item_types = tuple(item_types)
        self.items: dict[str, dict[str, dict]] = {t.key: {} for t in self.item_types}

    def ids(self, key: str) -> set[str]:
        return set(self.items[key])

    def render(self) -> str:
        """The prompt's view: every item's fields with its supporting note numbers."""
        lines = []
        for item_type in self.item_types:
            entries = self.items[item_type.key]
            if not entries:
                continue
            lines.append(f"{item_type.key}:")
            for item_id, entry in entries.items():
                notes = sorted({e["note_number"] for e in entry["evidence"]})
                shown = {"item_id": item_id, **entry["fields"], "notes": notes}
                lines.append("  " + json.dumps(shown, ensure_ascii=False))
        return "\n".join(lines) if lines else "(empty: this is the first part)"

    def apply(self, check: ResponseCheck) -> None:
        for key, entries in check.items.items():
            for entry, evidence in entries:
                fields = {k: v for k, v in entry.items() if k not in {"item_id", "evidence"}}
                current = self.items[key].get(entry["item_id"])
                if current is None:
                    self.items[key][entry["item_id"]] = {"fields": fields, "evidence": list(evidence)}
                    continue
                current["fields"] = fields
                known = {(e["note_id"], e["start"], e["end"]) for e in current["evidence"]}
                current["evidence"] += [
                    e for e in evidence if (e["note_id"], e["start"], e["end"]) not in known
                ]

    def to_json(self) -> dict:
        return {
            key: [{"item_id": i, **entry} for i, entry in entries.items()]
            for key, entries in self.items.items()
        }

    @classmethod
    def from_json(cls, item_types, data: dict) -> PatientState:
        state = cls(item_types)
        for key, entries in data.items():
            if key not in state.items:
                raise ValueError(f"Checkpoint has unknown item list {key!r}")
            for entry in entries:
                state.items[key][entry["item_id"]] = {
                    "fields": entry["fields"], "evidence": entry["evidence"],
                }
        return state


def check_patient_answer(value: dict, chunk: list[dict], state: PatientState) -> ResponseCheck:
    """Validate one chunk's answer: fields, ids, cancer links and evidence quotes."""
    item_types = state.item_types
    expected = {t.key for t in item_types}
    if set(value) != expected:
        reason = f"the answer must have exactly the fields {sorted(expected)}"
        return ResponseCheck(problems=[Problem("", reason, reason)])
    by_number: dict[int, list[dict]] = {}
    for fragment in chunk:
        by_number.setdefault(fragment["note_number"], []).append(fragment)

    def locate(quote, path):
        fragments = by_number.get(quote["note"])
        if not fragments:
            return None, f"note {quote['note']} is not in this part"
        for fragment in fragments:
            span = locate_quote(fragment["text"], quote["quote"])
            if span is not None:
                found = evidence_entry(fragment, fragment["text"], fragment["offset"], span)
                # The number is the prompt's handle on the note; records keep the id.
                return {**found, "note_number": fragment["note_number"]}, None
        return None, f"quote not found in note {quote['note']}"

    result = check_items(value, item_types, "patient", locate)
    new_diagnoses = {
        e.get("item_id") for e in value.get("diagnoses", []) if isinstance(e, dict)
    }
    known_cancers = state.ids("diagnoses") | new_diagnoses
    for item_type in item_types:
        seen = set()
        pattern = re.compile(rf"{item_type.id_prefix}[1-9]\d*")
        for index, entry in enumerate(value[item_type.key]):
            if not isinstance(entry, dict):
                continue
            path = f"{item_type.key}[{index}]"
            item_id = entry.get("item_id")
            if not isinstance(item_id, str) or not pattern.fullmatch(item_id):
                reason = f"item_id must be {item_type.id_prefix} followed by a number"
                result.problems.append(Problem(path, f"{path}: {reason}", f"{path}: {reason}"))
                continue
            if item_id in seen:
                reason = f"item_id {item_id} is returned twice"
                result.problems.append(Problem(path, f"{path}: {reason}", f"{path}: repeated id"))
            seen.add(item_id)
            unknown = sorted(set(entry.get("cancer_ids") or []) - known_cancers)
            if isinstance(entry.get("cancer_ids"), list) and unknown:
                reason = f"cancer_ids {unknown} are not diagnosis ids of this record"
                result.problems.append(Problem(path, f"{path}: {reason}", f"{path}: unknown cancer ids"))
    return result


def build_patient_record(
    patient_id: str, state: PatientState, notes: list[dict], *, chunk_count: int,
    failed_chunks: list[int], extensions,
) -> dict:
    """The returned record of one patient's state."""
    items = {}
    for item_type in state.item_types:
        built = []
        for item_id, entry in state.items[item_type.key].items():
            evidence = [{k: e[k] for k in ("note_id", "note_date", "quote", "start", "end")}
                        for e in entry["evidence"]]
            fallback = None
            if item_type.occurrence and entry["fields"]["status"] == "performed":
                dates = sorted(e["note_date"] for e in evidence if e["note_date"])
                fallback = dates[0] if dates else None
            built.append(to_record_item(
                item_type, "patient", {"item_id": item_id, **entry["fields"]}, evidence,
                date_fallback=fallback, date_fallback_source="evidence_note_date",
            ))
        items[item_type.key] = built
    dates = [n["note_date"] for n in notes if n["note_date"]]
    return {
        "schema_version": SCHEMA_VERSION,
        "level": "patient",
        "patient_id": patient_id,
        "extensions": [e.name for e in extensions],
        "note_count": len(notes),
        "first_note_date": min(dates) if dates else None,
        "last_note_date": max(dates) if dates else None,
        "chunk_count": chunk_count,
        "failed_chunks": list(failed_chunks),
        "items": items,
    }


_WORKER_TOKENIZER = None


def _init_fragment_worker(tokenizer) -> None:
    global _WORKER_TOKENIZER
    os.environ["TOKENIZERS_PARALLELISM"] = "false"  # one tokenizer thread per worker process
    _WORKER_TOKENIZER = tokenizer  # the run's own tokenizer, pickled: the same object as the serial path's


def _worker_fragments(task):
    pid, notes, size, overlap = task
    return pid, note_fragments(notes, _WORKER_TOKENIZER, size, overlap)


def _fragment_stream(patients, pids, tokenizer, size, overlap, workers):
    """(patient id, note fragments) for each of ``pids``, in order: in a pool of ``workers`` processes for a large
    run (the fast tokenizer encodes one note at a time, so one process took hours for tens of thousands of
    patients), else here. The fragments are the same either way."""
    if workers <= 1 or len(pids) < PARALLEL_PREPARE_MIN:
        for pid in pids:
            yield pid, note_fragments(patients[pid], tokenizer, size, overlap)
        return
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    tasks = ((pid, patients[pid], size, overlap) for pid in pids)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_fragment_worker, initargs=(tokenizer,)) as pool:
        yield from pool.map(_worker_fragments, tasks, chunksize=8)


def _saved_checkpoints(paths: dict[str, Path]):
    """(patient id, saved checkpoint or None) for each of ``paths``, in order. The folder is listed once and the
    files are read in a thread pool: read one at a time on a network filesystem, tens of thousands of checkpoints
    held a resumed run's first request back by about half an hour."""
    if not paths:
        return
    from concurrent.futures import ThreadPoolExecutor

    folder = next(iter(paths.values())).parent
    present = {entry.name for entry in os.scandir(folder)} if folder.is_dir() else set()

    def load(path):
        return read_json(path) if path.name in present else None

    pool = ThreadPoolExecutor(CHECKPOINT_THREADS)
    try:
        yield from zip(paths, pool.map(load, paths.values()))
    finally:
        pool.shutdown(cancel_futures=True)


class _CheckpointWriter:
    """Saves patient checkpoints in a thread pool, so the loop that records answers and starts the next requests
    never waits on the filesystem: saved one at a time there, on a network mount, the saves fell far behind the
    answers and the servers emptied. A patient's latest snapshot wins, and one patient's saves never run at once,
    so an older snapshot cannot replace a newer one. A failed save is raised by the next :meth:`put` or by
    :meth:`close`, which waits for every save."""

    def __init__(self, threads: int):
        from concurrent.futures import ThreadPoolExecutor

        self._pool = ThreadPoolExecutor(threads, thread_name_prefix="mmai-patient-checkpoints")
        self._lock = threading.Lock()
        self._latest: dict[Path, str] = {}
        self._busy: set[Path] = set()
        self._error: BaseException | None = None

    def put(self, path: Path, text: str) -> None:
        if self._error is not None:
            raise self._error
        with self._lock:
            self._latest[path] = text
            if path in self._busy:
                return
            self._busy.add(path)
        self._pool.submit(self._drain, path)

    def _drain(self, path: Path) -> None:
        while True:
            with self._lock:
                text = self._latest.pop(path, None)
                if text is None or self._error is not None:
                    self._busy.discard(path)
                    return
            try:
                atomic_text(path, text)
            except BaseException as exc:
                self._error = self._error or exc

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        if self._error is not None:
            raise self._error


def _resolve_settings(resolved: MMAIConfig) -> tuple:
    """The section's settings, checked, with the prompt parts and contract: everything that needs no notes."""
    extensions = resolve_extensions((getattr(resolved, SECTION, None) or {}).get("extensions") or [])
    extra_types = extension_item_types(extensions)
    item_types = item_types_for("patient", extra_types)
    schema = patient_response_schema(extra_types)
    settings = section_settings(resolved, SECTION, "clinical_patient_record_update", schema)
    values = settings.values
    chunk_tokens = values.get("chunk_tokens", 40000)
    overlap = values.get("chunk_overlap_tokens", 500)
    if type(chunk_tokens) is not int or chunk_tokens < 256:
        raise ValueError(f"{SECTION}.chunk_tokens must be an integer of at least 256")
    if type(overlap) is not int or not 0 <= overlap < chunk_tokens // 2:
        raise ValueError(f"{SECTION}.chunk_overlap_tokens must be from 0 to half of chunk_tokens")
    # A prompt budget (prompt_tokens, in the model's tokens; prompt_token_ratio of them per chunk-tokenizer token):
    # each request then takes only the next note fragments that fit beside the record so far, so a growing record
    # does not push prompts past it (Claude Haiku 5.5 costs five times as much above 100,000 prompt tokens).
    prompt_tokens = values.get("prompt_tokens")
    ratio = values.get("prompt_token_ratio", 1.0)
    fragment_tokens = values.get("fragment_tokens", 8000)
    if prompt_tokens is not None and (type(prompt_tokens) is not int or prompt_tokens < 1024):
        raise ValueError(f"{SECTION}.prompt_tokens must be null or an integer of at least 1024")
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0.1 <= ratio <= 10:
        raise ValueError(f"{SECTION}.prompt_token_ratio must be a number from 0.1 to 10")
    if type(fragment_tokens) is not int or fragment_tokens <= 2 * overlap:
        raise ValueError(f"{SECTION}.fragment_tokens must be an integer above twice chunk_overlap_tokens")
    workers = values.get("tokenizer_workers", 1)
    if type(workers) is not int or workers < 1:
        raise ValueError(f"{SECTION}.tokenizer_workers must be a positive integer")
    budget = None if prompt_tokens is None else int(prompt_tokens / ratio)
    fragment_size = chunk_tokens - 64 if budget is None else min(chunk_tokens - 64, fragment_tokens)
    context = values.get("context_tokens")
    if context is None:
        context = values.get("local", {}).get("engine", {}).get("max_model_len")
    max_tokens = int(settings.runtime["sampling_params"].get("max_tokens", 0))
    tokenizer_name = settings.runtime.get("tokenizer_name", settings.runtime["model_name"])
    template = load_prompt_text(PROMPT_FILE)
    guide = render_field_guide("patient", extra_types)
    guidance = extension_guidance(extensions)
    # The prompt's fixed start, the same for every request (cached on Claude; prompt_messages).
    head = fill(template.split("{record}")[0], {
        "field_guide": guide, "extension_guidance": f"\n{guidance}\n" if guidance else ""})
    ncit_resource = values.get(
        "ncit_resource", resolved.good_option_catalog.get("ncit_resource", "Thesaurus_26.07d.FLAT.zip")
    )
    contract = digest({
        "schema_version": SCHEMA_VERSION, "template": template, "guide": guide,
        "guidance": guidance, "schema": schema,
    })
    return (
        extensions, item_types, schema, settings, values, chunk_tokens, overlap, prompt_tokens, budget,
        fragment_size, context, max_tokens, tokenizer_name, template, guide, guidance, head, ncit_resource, contract
    )


def _segment_map(frame: pd.DataFrame, column: str) -> dict[str, dict[int, int]]:
    """Each patient's segment by note number (the numbering of :func:`patient_note_list`), checked: integers that
    never decrease in the patient's date order."""
    if column not in frame:
        raise ValueError(f"notes has no segment column {column!r}")
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any() or (values % 1 != 0).any():
        raise ValueError(f"segment column {column!r} must hold an integer for every note")
    out: dict[str, dict[int, int]] = {}
    for pid, group in values.astype("int64").groupby(frame.patient_id, sort=False):
        segments = group.tolist()
        if any(b < a for a, b in zip(segments, segments[1:])):
            raise ValueError(f"segments must not decrease in date order (patient {pid!r} has one that does)")
        out[str(pid)] = {number: segment for number, segment in enumerate(segments, 1)}
    return out


def _read_snapshots(path: Path | None, next_chunk: int) -> list[dict]:
    """A patient's saved segment snapshots whose chunk was already recorded in its checkpoint (a line written after
    the checkpoint's last save is dropped; that chunk runs again)."""
    if path is None or not path.is_file():
        return []
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            if entry["chunk_index"] < next_chunk:
                kept.append(entry)
    return kept


def extract_patient_records(
    notes: pd.DataFrame,
    *,
    config: MMAIConfig | None = None,
    checkpoint_dir: str | Path | None = None,
    return_metadata: bool = False,
    return_qc: bool = False,
    progress_callback: Callable[[int, int], None] | None = None,
    segments: str | None = None,
) -> pd.DataFrame | tuple:
    """Extract one structured record per patient from all of their notes.

    A research abstraction aid: records need human review and are not clinical
    documentation. Each patient's notes are read in date order in chunks of
    ``patient_extraction.chunk_tokens`` tokens (a longer note is split, with
    ``chunk_overlap_tokens`` overlap); each chunk is one LLM request that sees
    the record so far and returns the chunk's new and changed items (decoded
    under the JSON schema with remote ``structured_outputs``). Answers are
    validated and their evidence quotes located in the chunk's notes; a failed
    answer is retried with its problems named (``max_attempts``, then once with
    thinking off when ``reasoning_off_fallback`` is on). On the last attempt,
    items whose quotes are all missing from the notes are dropped; a chunk with
    no valid answer is skipped and listed in ``failed_chunks``. A request that
    fails in transport stops that patient (``failed``); a rerun with the same
    ``checkpoint_dir`` resumes it at that chunk.

    Parameters
    ----------
    notes : pd.DataFrame
        One row per note: ``patient_id``, ``note_text``, ``note_date``, and
        optionally ``note_id`` and ``note_type``, as for
        :func:`extract_document_records`.
    checkpoint_dir : path, optional
        Each patient's progress is saved after every chunk (one JSON file per
        patient under ``patient_records/``, named by a hash of the patient id);
        a rerun with unchanged notes and settings resumes where it stopped. The
        files hold patient-derived text.
    return_metadata, return_qc : bool
        Also return a metadata dict and a QC report.
    progress_callback : callable, optional
        Called as ``progress_callback(finished_chunks, total_chunks)`` before the
        first request and then every few seconds while requests run.
    segments : str, optional
        The name of an integer column of ``notes`` that splits each patient's
        notes, in date order, into consecutive segments (such as the notes up to
        each of a series of timepoints). Chunks then never span two segments, and
        after each segment's last chunk the record built so far is kept as that
        segment's snapshot: the record as of the segment's last note, built from
        the same requests as the final record (no extra requests beyond the
        chunk boundaries). Needs ``patient_extraction.prompt_tokens`` null. With
        ``checkpoint_dir`` the snapshots are saved as they are made (one JSON
        line each, beside the patient's checkpoint) and a rerun keeps them.

    Returns
    -------
    pd.DataFrame
        One row per patient: ``patient_id``, ``extraction_status``
        (``complete``, ``partial`` when a chunk failed or ungrounded items were
        dropped, or ``failed``), ``error``, ``note_count``, ``chunk_count``,
        ``failed_chunks``, ``item_count`` and ``record`` (None when failed).
        With ``segments``, also ``segment_records``: one dict per finished
        segment in order, ``segment``, ``chunk_index`` (its last chunk) and
        ``record`` (the record through that segment's notes; a failed patient
        keeps the snapshots of the segments finished before the failure).
    """
    resolved = config or load_default_preset()
    if not isinstance(resolved, MMAIConfig):
        raise TypeError("config must be an MMAIConfig instance or None.")
    (
        extensions, item_types, schema, settings, values, chunk_tokens, overlap, prompt_tokens, budget,
        fragment_size, context, max_tokens, tokenizer_name, template, guide, guidance, head, ncit_resource, contract
    ) = _resolve_settings(resolved)
    frame, counts = normalize_notes(notes)
    debug = resolved.debug_mode
    folder = Path(checkpoint_dir) / CHECKPOINT_SUBDIR if checkpoint_dir is not None else None
    if segments is not None and budget is not None:
        raise ValueError(f"segments needs {SECTION}.prompt_tokens null (chunks are packed within each segment)")
    note_segments = _segment_map(frame, segments) if segments is not None else {}

    patients = {
        str(pid): patient_note_list(group)
        for pid, group in frame.groupby("patient_id", sort=False)
    }
    # A patient's input digest names the tokenizer by its content, so a build reused under another model ID (the
    # registry's first server decides the default name) keeps its checkpoints. Checkpoints written before
    # 2026-12-16 named it by ID: they are reused under that ID or a tokenizer_aliases entry with the same content.
    fingerprint = tokenizer_fingerprint(tokenizer_name)
    legacy_names = [tokenizer_name, *(name for name in dict.fromkeys(values.get("tokenizer_aliases") or [])
                                      if name != tokenizer_name and tokenizer_fingerprint(name) == fingerprint)]

    def input_digest(pid, ns, tokenizer):
        return digest({
            "notes": [[n["note_id"], n["note_date"], n["note_type"], digest(n["text"])] for n in ns],
            "chunk_tokens": chunk_tokens, "overlap": overlap, **tokenizer,
            **({"prompt_budget": budget, "fragment_tokens": fragment_size} if budget is not None else {}),
            **({"segments": [note_segments[pid][n["note_number"]] for n in ns]} if segments is not None else {}),
        })

    inputs = {pid: input_digest(pid, ns, {"tokenizer_sha256": fingerprint}) for pid, ns in patients.items()}

    def legacy_match(pid, saved_digest):
        return any(saved_digest == input_digest(pid, patients[pid], {"tokenizer": name}) for name in legacy_names)
    # With segments: each patient's snapshots so far, and the chunk index that ends each segment.
    snapshots: dict[str, list[dict]] = {pid: [] for pid in patients} if segments is not None else {}
    segment_ends: dict[str, dict[int, int]] = {}

    def snapshot_path(pid):
        path = paths.get(pid)
        return None if path is None else path.with_name(path.stem + ".segments.jsonl")
    states: dict[str, dict[str, Any]] = {}
    reused = reused_legacy = 0
    paths = {pid: folder / f"{digest(pid)[:32]}.json" for pid in patients} if folder is not None else {}
    checkpoints = _saved_checkpoints(paths) if paths else ((pid, None) for pid in patients)
    for pid, candidate in checkpoints:
        saved = None
        path = paths.get(pid)
        if (
            candidate is not None
            and candidate.get("patient_id") == pid
            and candidate.get("contract_sha256") == contract
            and (candidate.get("input_sha256") == inputs[pid] or legacy_match(pid, candidate.get("input_sha256")))
        ):
            saved = candidate
        if saved is not None:
            reused += saved["status"] in {"complete", "partial"}
            reused_legacy += saved.get("input_sha256") != inputs[pid]
            states[pid] = {
                "state": PatientState.from_json(item_types, saved["state"]),
                "next_chunk": saved["next_chunk"], "chunk_count": saved["chunk_count"],
                "failed_chunks": saved["failed_chunks"], "dropped": saved["dropped"],
                "attempts": saved["attempts"], "next_fragment": saved.get("next_fragment", 0),
                "over_budget": saved.get("over_budget", 0),
                "status": "running" if saved["status"] == "failed" else saved["status"],
                "error": None, "path": path,
            }
        else:
            states[pid] = {
                "state": PatientState(item_types), "next_chunk": 0, "chunk_count": None,
                "failed_chunks": [], "dropped": 0, "attempts": {}, "status": "running",
                "error": None, "path": path, "next_fragment": 0, "over_budget": 0,
            }
        if segments is not None:
            spath = snapshot_path(pid)
            snapshots[pid] = _read_snapshots(spath, states[pid]["next_chunk"]) if saved is not None else []
            if spath is not None and (spath.exists() or snapshots[pid]):
                # Rewritten with the kept lines only, so later appends follow the checkpoint's chunk.
                atomic_text(spath, "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in snapshots[pid]))
    pending = [pid for pid, s in states.items() if s["status"] == "running"]
    chunks: dict[str, list[list[dict]]] = {}
    # With a prompt budget: each patient's fragments, and the chunk of the request in flight.
    fragments: dict[str, list[dict]] = {}
    current: dict[str, list[dict]] = {}
    # Note fragments are prepared as the run goes (in a worker pool for a large run), and each patient starts as
    # soon as its fragments are ready, so requests begin at once instead of after every patient is tokenized.
    workers = int(values.get("tokenizer_workers", 1) or 1)
    if pending:
        tokenizer = load_tokenizer(tokenizer_name)

    def prepared(pid, pieces):
        if segments is not None:
            # Chunks are packed within each segment, so a segment's notes end with a chunk.
            by_note = note_segments[pid]
            chunks[pid], segment_ends[pid] = [], {}
            run: list[dict] = []
            for i, piece in enumerate(pieces):
                run.append(piece)
                if i + 1 == len(pieces) or by_note[pieces[i + 1]["note_number"]] != by_note[piece["note_number"]]:
                    chunks[pid] += pack_fragments(run, chunk_tokens)
                    segment_ends[pid][len(chunks[pid]) - 1] = by_note[piece["note_number"]]
                    run = []
            states[pid]["chunk_count"] = len(chunks[pid])
        elif budget is None:
            chunks[pid] = pack_fragments(pieces, chunk_tokens)
            states[pid]["chunk_count"] = len(chunks[pid])
        else:
            fragments[pid] = pieces
            left = sum(f["tokens"] + HEADER_TOKENS for f in pieces[states[pid]["next_fragment"]:])
            states[pid]["chunk_count"] = states[pid]["next_chunk"] + math.ceil(
                left / max(1, min(chunk_tokens, budget // 2)))

    def count(text):
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    def chunk_of(pid, index):
        return chunks[pid][index] if budget is None else current[pid]

    fixed: list[int] = []

    def prompt_size(record, notes_tokens):
        """A prompt's tokens, counted from its parts: the instructions (tokenized once), the record so far, and the
        notes (whose fragments were counted when they were made). Tokenizing every whole prompt on the loop that
        records answers and sends requests held that loop for minutes at a time."""
        if not fixed:
            fixed.append(count(fill(template, {
                "field_guide": guide, "extension_guidance": f"\n{guidance}\n" if guidance else "",
                "record": "", "part": "1", "parts": "1", "notes": "",
            })))
        return fixed[0] + count(record) + notes_tokens

    writer = _CheckpointWriter(CHECKPOINT_THREADS) if folder is not None else None

    def save(pid):
        s = states[pid]
        if s["path"] is None:
            return
        # Serialized here, so the snapshot is the state as it is now; only the write waits in the pool.
        writer.put(s["path"], json.dumps({
            "patient_id": pid, "schema_version": SCHEMA_VERSION, "contract_sha256": contract,
            "input_sha256": inputs[pid], "tokenizer": tokenizer_name, "tokenizer_sha256": fingerprint,
            "chunk_count": s["chunk_count"],
            "next_chunk": s["next_chunk"], "failed_chunks": s["failed_chunks"],
            "dropped": s["dropped"], "status": s["status"], "error": s["error"],
            "attempts": s["attempts"], "state": s["state"].to_json(),
            "next_fragment": s["next_fragment"], "over_budget": s["over_budget"],
        }, ensure_ascii=False, indent=2) + "\n")

    def messages(pid):
        s = states[pid]
        index = s["next_chunk"]
        record = s["state"].render()
        values = {
            "field_guide": guide,
            "extension_guidance": f"\n{guidance}\n" if guidance else "",
            "record": record,
            "part": str(index + 1),
        }
        if budget is None:
            chunk = chunks[pid][index]
            base = None
        else:
            # The next fragments that fit the budget beside the record so far (at least one).
            base = prompt_size(record, 0)
            room = min(chunk_tokens, budget - base)
            chunk, used = [], 0
            for fragment in fragments[pid][s["next_fragment"]:]:
                need = fragment["tokens"] + HEADER_TOKENS
                if chunk and used + need > room:
                    break
                chunk.append(fragment)
                used += need
            if base + used > budget:
                s["over_budget"] += 1
            current[pid] = chunk
            left = sum(f["tokens"] + HEADER_TOKENS for f in fragments[pid][s["next_fragment"] + len(chunk):])
            s["chunk_count"] = index + 1 + (math.ceil(left / max(1, room)) if left else 0)
        content = fill(template, {**values, "parts": str(s["chunk_count"]), "notes": render_chunk(chunk)})
        if context and max_tokens:
            notes_tokens = sum(f["tokens"] + HEADER_TOKENS for f in chunk)
            prompt_tokens = (prompt_size(record, notes_tokens) if base is None else base + notes_tokens)
            if prompt_tokens + max_tokens + 1024 > context:
                return None
        return prompt_messages(content, head, settings)

    def finish(pid):
        s = states[pid]
        s["status"] = "partial" if s["failed_chunks"] or s["dropped"] else "complete"
        save(pid)

    def take_snapshot(pid, index):
        """After chunk ``index``, the record so far, kept when the chunk ends a segment."""
        segment = segment_ends.get(pid, {}).get(index)
        if segment is None:
            return
        s = states[pid]
        through = [n for n in patients[pid] if note_segments[pid][n["note_number"]] <= segment]
        built = build_patient_record(
            pid, s["state"], through, chunk_count=index + 1,
            failed_chunks=[c for c in s["failed_chunks"] if c <= index], extensions=extensions,
        )
        if settings.ncit_agent_codes:
            for item in built["items"].get("treatments", []):
                item["agents_ncit"] = ncit_agent_codes(item["agents"], ncit_resource)
        entry = {"segment": int(segment), "chunk_index": int(index), "record": built}
        snapshots[pid].append(entry)
        spath = snapshot_path(pid)
        if spath is not None:
            # Appended before the checkpoint that records this chunk is saved; a line ahead of the checkpoint is
            # dropped on resume (_read_snapshots), and that chunk runs again.
            spath.parent.mkdir(parents=True, exist_ok=True)
            with spath.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")

    model_metadata: dict[str, Any] = {}
    if pending:
        chunk_size, chunks_in_flight = settings.queue_shape
        queue = RequestQueue(
            get_llm_backend(resolved), settings.runtimes, chunk_size=chunk_size,
            chunks_in_flight=chunks_in_flight,
            model_metadata_cache_dir=resolved.model_metadata_cache_dir,
        )

        def start(pid):
            """Queue the patient's next chunk, or finish the patient."""
            s = states[pid]
            if budget is not None and s["next_fragment"] >= len(fragments[pid]):
                s["chunk_count"] = s["next_chunk"]
            if s["next_chunk"] >= s["chunk_count"]:
                finish(pid)
                return
            original = messages(pid)
            if original is None:
                s["status"] = "failed"
                s["error"] = (
                    f"part {s['next_chunk'] + 1}: the record so far and the notes exceed "
                    f"{SECTION}.context_tokens with the output reserve"
                )
                save(pid)
                return
            queue.add((pid, s["next_chunk"], 1, original), original, "main")

        def record(item, answer, reasoning, finish_reason, provenance):
            pid, index, attempt, original = item
            s = states[pid]
            group = attempt_group(attempt, settings)
            entry = attempt_entry(attempt, group, finish_reason, provenance, debug=debug,
                                  answer=answer, reasoning=reasoning)
            s["attempts"].setdefault(str(index), []).append(entry)
            if finish_reason == "error":
                s["status"] = "failed"
                s["error"] = f"part {index + 1}: the LLM request failed after its transport retries"
                save(pid)
                return
            final = attempt >= settings.total_attempts
            try:
                value = parse_answer(answer, finish_reason)
            except ValueError as exc:
                check, error = None, str(exc)
            else:
                check, error = check_patient_answer(value, chunk_of(pid, index), s["state"]), None
            problems = [] if check is None else check.problems
            accept = error is None and (not problems or (final and not check.structural))
            if not accept:
                entry["problems"] = [error] if error else [p.code for p in problems]
                if not final:
                    queue.add((pid, index, attempt + 1, original),
                              retry_messages(original, answer, check is not None, problems, error),
                              attempt_group(attempt + 1, settings))
                    return
                s["failed_chunks"].append(index)
            else:
                if problems:
                    entry["problems"] = [p.code for p in check.grounding]
                    s["dropped"] += len(check.dropped)
                s["state"].apply(check)
            s["next_chunk"] = index + 1
            if budget is not None:
                s["next_fragment"] += len(current[pid])
            if segments is not None:
                take_snapshot(pid, index)
            save(pid)
            start(pid)

        def report():
            if progress_callback is not None:
                total = sum(s["chunk_count"] or 0 for s in states.values())
                finished = sum(
                    (s["chunk_count"] or 0) if s["status"] != "running" else s["next_chunk"]
                    for s in states.values()
                )
                progress_callback(finished, total)

        ready: deque = deque()
        produced, failure = threading.Event(), []

        def produce():
            try:
                for item in _fragment_stream(patients, pending, tokenizer, fragment_size, overlap, workers):
                    ready.append(item)
            except BaseException as exc:  # re-raised in this thread below
                failure.append(exc)
            finally:
                produced.set()

        # Patients start as their fragments arrive, keeping about a window of requests waiting: building a
        # patient's first prompt costs a tokenizer pass, so starting every patient up front delayed the first
        # request by as long as tokenizing them all.
        window = chunk_size * chunks_in_flight

        def feed():
            while ready and len(queue) < window:
                pid, pieces = ready.popleft()
                prepared(pid, pieces)
                start(pid)

        def record_and_feed(*args):
            record(*args)
            feed()

        producer = threading.Thread(target=produce, name="mmai-patient-fragments", daemon=True)
        producer.start()
        logger.info("Extracting patient records for %d patients.", len(pending))
        while True:
            while not ready and not produced.is_set():
                time.sleep(0.05)
            feed()
            if failure:
                raise failure[0]
            if len(queue):
                report()
                model_metadata = queue.run(record_and_feed, progress=report) or model_metadata
            elif produced.is_set() and not ready:
                break
        producer.join()
        if failure:
            raise failure[0]
    if writer is not None:
        writer.close()

    rows = []
    for pid, s in states.items():
        built = None
        if s["status"] != "failed":
            built = build_patient_record(
                pid, s["state"], patients[pid], chunk_count=s["chunk_count"],
                failed_chunks=s["failed_chunks"], extensions=extensions,
            )
            if settings.ncit_agent_codes:
                for item in built["items"].get("treatments", []):
                    item["agents_ncit"] = ncit_agent_codes(item["agents"], ncit_resource)
        rows.append({
            "patient_id": pid, "extraction_status": s["status"], "error": s["error"],
            "note_count": len(patients[pid]), "chunk_count": s["chunk_count"],
            "failed_chunks": list(s["failed_chunks"]),
            "item_count": sum(map(len, built["items"].values())) if built else 0,
            "record": built,
            **({"segment_records": list(snapshots[pid])} if segments is not None else {}),
        })
    result = pd.DataFrame(rows, columns=PATIENT_COLUMNS + (["segment_records"] if segments is not None else []))
    statuses = {pid: s["status"] for pid, s in states.items()}
    metadata = {
        "package": package_metadata(),
        "config_snapshot": config_snapshot(resolved),
        "schema_version": SCHEMA_VERSION,
        "contract_sha256": contract,
        "prompt_sha256": digest(template),
        "response_schema_sha256": digest(schema),
        "extensions": [e.name for e in extensions],
        "structured_outputs": settings.structured,
        "model_metadata": model_metadata,
        "counts": {
            "patients": len(states), "notes": int(len(frame)), "reused": reused, "reused_legacy_digest": reused_legacy,
            "chunks": sum(s["chunk_count"] or 0 for s in states.values()),
            "prompt_budget": prompt_tokens,
            "over_budget_requests": sum(s["over_budget"] for s in states.values()),
            **{k: sum(v == k for v in statuses.values()) for k in ("complete", "partial", "failed")},
            **counts,
        },
        "patients": {
            pid: {"extraction_status": s["status"], "attempts": s["attempts"],
                  "failed_chunks": s["failed_chunks"], "dropped_items": s["dropped"]}
            for pid, s in states.items()
        },
    }
    outputs: list[Any] = [result]
    if return_metadata:
        outputs.append(metadata)
    if return_qc:
        truncated = [
            pid for pid, s in states.items()
            if any(e["finish_reason"] == "length" for a in s["attempts"].values() for e in a)
        ]
        outputs.append(pd.DataFrame(qc_rows([
            ("patients_failed_extraction", [p for p, v in statuses.items() if v == "failed"]),
            ("patients_partial_extraction", [p for p, v in statuses.items() if v == "partial"]),
            ("patients_truncated_llm_response", truncated),
        ], len(states))))
    return outputs[0] if len(outputs) == 1 else tuple(outputs)


__all__ = [
    "CHECKPOINT_SUBDIR",
    "PATIENT_COLUMNS",
    "PatientState",
    "build_patient_record",
    "check_patient_answer",
    "extract_patient_records",
    "load_tokenizer",
]
