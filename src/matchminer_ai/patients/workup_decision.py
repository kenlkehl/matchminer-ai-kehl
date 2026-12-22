"""Guideline workup review with a decision model: yes/no questions over the notes, answered without an LLM.

A System One decision model (the base ``LiquidAI/d1-2B``, LFM Open License v1.0; configuration section
``workup_decision_model``) reads states and named questions and answers each from one forward pass. It is not the
fine-tuned match model (``decision_model``, MatchEval): workup review is a different task from the seven match
families that model learned. For each patient:

1. **Notes.** The notes, oldest first, are cut into excerpts of at most ``chunk_tokens`` tokens (a long note is split
   with ``chunk_overlap`` tokens of overlap). Each excerpt is one state: a short header, then each note's bracketed
   header (number, date, type) and its verbatim text.
2. **Questions over every excerpt, every item at once.** For each workup item: was it done (performed, resulted or
   given; P(yes)), was it ordered or planned (P(yes)), and which words document it being done (a span read from the
   excerpt). All of an excerpt's questions are read in one pass, ``set_size`` at a time after the state.
3. **Applicability**, from the patient summary and the guideline population: one question per item (P(yes)).
   Without a summary it is not assessed and every item is taken to apply.
4. **Advice against**, from the item's own text: one question per distinct item (P(yes)).
5. **Combined.** An item's P(done) and P(planned) are their highest over the excerpts; its evidence is the span read
   from the excerpt with the highest P(done), mapped back to its note and character offsets.

Results use the extraction workup checks' vocabulary (``workup_queries.evaluate``), so population reports and
concordance treat them alike:

- applicability ``not_applicable`` below ``cutoffs.not_applicable``, ``applies`` at ``cutoffs.applies`` or above,
  else ``uncertain``; a not-applicable item's status is ``not_applicable``;
- status ``met`` at P(done) >= ``cutoffs.met`` (``done_not_recommended`` for a step the guideline advises against),
  ``not_met`` below ``cutoffs.not_met`` (reason ``planned_only`` when P(planned) >= ``cutoffs.planned``, else
  ``not_documented``), else ``unknown`` (reason ``uncertain_probability``).

The cutoffs are zero-shot defaults; the model card asks for thresholds calibrated on data from one's own use. Patient
text reaches only the decision model, which runs in this process; nothing is written to disk.
"""

from __future__ import annotations

import copy
import hashlib
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pandas as pd

from matchminer_ai.cancellation import check_cancelled
from matchminer_ai.llm.prompts import load_prompt_text

METHOD = "decision_model"
PROMPTS = {
    "state": "decision.workup.state.txt",
    "done": "decision.workup.done.txt",
    "planned": "decision.workup.planned.txt",
    "quote": "decision.workup.quote.txt",
    "applies_state": "decision.workup.applies_state.txt",
    "applies": "decision.workup.applies.txt",
    "against_state": "decision.workup.against_state.txt",
    "against": "decision.workup.against.txt",
}
CUTOFFS = {"met": 0.5, "not_met": 0.2, "applies": 0.5, "not_applicable": 0.2, "planned": 0.5,
           "recommends_against": 0.5}
DEFAULTS = {"model_name": "LiquidAI/d1-2B", "revision": "652f920e544ea37f81e4b0ce89b81d4ed0da90b1",
            "backend": "transformers", "device": "auto", "dtype": "auto", "token_budget": 65536, "batch_size": 32,
            "set_size": None, "compile": False, "self_check": "error", "chunk_tokens": 16384, "chunk_overlap": 256,
            "cutoffs": CUTOFFS}
NOTICE = (
    "Decision-model workup check for human review, not a determination. A small local decision model (no LLM) "
    "answered yes/no questions about each workup item over excerpts of the notes, and read the words it cites; its "
    "probabilities are zero-shot and uncalibrated. Check every cited passage against its note. Not documented does "
    "not mean not done. This does not establish overall guideline concordance."
)
_LOCK = threading.Lock()  # one batch on the model at a time (jobs and spaces run in threads)


def _prompt(key: str) -> str:
    return load_prompt_text(PROMPTS[key]).strip()


def _fill(template: str, **values: str) -> str:
    # One pass, so braces in clinical or guideline text are never read as further fields.
    out, rest = [], template
    while "{" in rest:
        head, _, tail = rest.partition("{")
        name, closed, after = tail.partition("}")
        out.append(head)
        if closed and name in values:
            out.append(values[name])
        else:
            out.append("{" + name + closed)
        rest = after
    return "".join(out) + rest


def prompts_digest() -> str:
    """SHA-256 of the method's states and questions (part of a result's provenance)."""
    return hashlib.sha256("\x00".join(_prompt(k) for k in sorted(PROMPTS)).encode()).hexdigest()


def workup_decision_settings(config: Any = None) -> dict[str, Any]:
    """The ``workup_decision_model`` configuration section over :data:`DEFAULTS`."""
    if config is None:
        from matchminer_ai.config import load_default_preset
        config = load_default_preset()
    section = dict(config.raw.get("workup_decision_model") or {})
    settings = {**DEFAULTS, **section, "cutoffs": {**CUTOFFS, **dict(section.get("cutoffs") or {})}}
    if settings["backend"] != "transformers":
        raise ValueError(f"Unknown workup_decision_model.backend {settings['backend']!r}; use 'transformers'")
    if not Path(str(settings["model_name"])).expanduser().is_dir() and not settings.get("revision"):
        raise ValueError("workup_decision_model.revision must pin a Hub model's commit (its own code runs); or give "
                         "a local checkpoint directory")
    size, overlap = settings["chunk_tokens"], settings["chunk_overlap"]
    if type(size) is not int or size < 512 or type(overlap) is not int or not 0 <= overlap < size // 4:
        raise ValueError("workup_decision_model.chunk_tokens must be an integer of at least 512, and chunk_overlap "
                         "an integer under a quarter of it")
    cut = settings["cutoffs"]
    if not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in cut.values()) \
            or cut["not_met"] > cut["met"] or cut["not_applicable"] > cut["applies"]:
        raise ValueError("workup_decision_model.cutoffs must be probabilities with not_met <= met and "
                         "not_applicable <= applies")
    return settings


def model_identity(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Path-free provenance of the model, questions and cutoffs."""
    name = str(settings["model_name"])
    local = Path(name).expanduser().is_dir()
    return {"model_name": Path(name).name if local else name, "revision": None if local else settings["revision"],
            "prompts_sha256": prompts_digest(), "chunk_tokens": settings["chunk_tokens"],
            "chunk_overlap": settings["chunk_overlap"], "set_size": settings["set_size"],
            "cutoffs": dict(settings["cutoffs"])}


def _load(settings):
    from matchminer_ai.matching.decision_model import load_decision_model

    return load_decision_model({k: settings[k] for k in ("model_name", "revision", "device", "dtype",
                                                          "token_budget", "compile", "self_check")})


# --------------------------------------------------------------------------- #
# notes and excerpts
# --------------------------------------------------------------------------- #


def _note_rows(notes) -> list[dict]:
    """Validated notes, numbered in the order supplied (as the dashboard and extraction reviews cite them)."""
    if isinstance(notes, str):
        frame = pd.DataFrame([{"note_text": notes, "note_date": None}])
    elif isinstance(notes, pd.DataFrame):
        frame = notes.reset_index(drop=True)
    else:
        raise TypeError("notes must be raw text or a single-patient DataFrame.")
    if "note_text" not in frame or frame.empty:
        raise ValueError("Supply nonempty raw notes with a note_text column.")
    if "patient_id" in frame and (frame.patient_id.isna().any() or frame.patient_id.nunique() != 1):
        raise ValueError("Workup review requires exactly one patient.")
    if any(not isinstance(t, str) or not t.strip() for t in frame.note_text):
        raise ValueError("Every note must contain nonempty text.")
    raw_dates = frame["note_date"] if "note_date" in frame else pd.Series([None] * len(frame))
    dates = pd.to_datetime(raw_dates, errors="coerce", format="mixed", utc=True)
    supplied = raw_dates.notna() & raw_dates.astype(str).str.strip().ne("")
    if (dates.isna() & supplied).any():
        raise ValueError("Invalid note date; leave unavailable dates empty.")
    types = frame["note_type"] if "note_type" in frame else pd.Series([None] * len(frame))
    ids = frame["note_id"] if "note_id" in frame else pd.Series([None] * len(frame))
    rows = []
    for number, (text, date, kind, nid) in enumerate(zip(frame.note_text, dates, types, ids), 1):
        rows.append({"note_number": number, "note_id": None if pd.isna(nid) else str(nid),
                     "note_date": None if pd.isna(date) else date.isoformat(),
                     "note_type": kind.strip() if isinstance(kind, str) and kind.strip() else None,
                     "text": text, "_sort": date})
    # Read oldest first; undated notes last, in their supplied order.
    rows.sort(key=lambda r: (pd.isna(r["_sort"]), r["_sort"] if not pd.isna(r["_sort"]) else 0))
    for row in rows:
        row.pop("_sort")
    return rows


def _note_header(note, part=None):
    date = (note["note_date"] or "")[:10] or "undated"
    kind = f" · {note['note_type']}" if note["note_type"] else ""
    return f"[Note {note['note_number']} · {date}{kind}{f' · part {part}' if part else ''}]"


@dataclass
class Excerpt:
    state: str
    # (start, end) in the state, the note, and the note offset at ``start``.
    pieces: list[tuple[int, int, dict, int]]
    tokens: int

    def locate(self, span):
        """A span of the state as ``(note, start, end)`` in that note (clipped to the one note it starts in)."""
        if not span:
            return None
        a, b = int(span[0]), int(span[1])
        for start, end, note, offset in self.pieces:
            if start <= a < end:
                return note, offset + a - start, offset + min(b, end) - start
        return None


def excerpts(notes: Sequence[dict], tokenizer, size: int, overlap: int) -> list[Excerpt]:
    """The notes (``_note_rows``, oldest first) as states of at most about ``size`` tokens each."""
    pieces = []
    for note in notes:
        text = note["text"]
        offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        head = len(tokenizer.encode(_note_header(note, 99), add_special_tokens=False)) + 2
        budget = max(64, size - head - 64)
        if len(offsets) <= budget:
            pieces.append((note, 0, len(text), len(offsets) + head, None))
            continue
        part = 0
        for start in range(0, len(offsets), budget - overlap):
            end = min(start + budget, len(offsets))
            part += 1
            left = 0 if start == 0 else offsets[start][0]
            right = len(text) if end == len(offsets) else offsets[end][0]
            pieces.append((note, left, right, end - start + head, part))
            if end == len(offsets):
                break
    groups, current, count = [], [], 0
    for piece in pieces:
        if current and count + piece[3] > size:
            groups.append((current, count))
            current, count = [], 0
        current.append(piece)
        count += piece[3]
    if current:
        groups.append((current, count))
    template = _prompt("state")
    out = []
    for k, (group, count) in enumerate(groups, 1):
        text = _fill(template, part=str(k), parts=str(len(groups))) + "\n\n"
        located = []
        for note, left, right, _, part in group:
            text += _note_header(note, part) + "\n"
            start = len(text)
            text += note["text"][left:right]
            located.append((start, len(text), note, left))
            text += "\n\n"
        out.append(Excerpt(text[:-2], located, count))
    return out


# --------------------------------------------------------------------------- #
# questions
# --------------------------------------------------------------------------- #


def _details(item):
    return str(item.get("conditions") or "").strip() or "No further details."


def _item_questions(items):
    questions = {}
    for i, item in enumerate(items):
        values = {"name": item["name"].strip(), "details": _details(item)}
        questions[f"done_{i}"] = {"type": "noul", "instructions": _fill(_prompt("done"), **values)}
        questions[f"planned_{i}"] = {"type": "noul", "instructions": _fill(_prompt("planned"), **values)}
        questions[f"quote_{i}"] = {"type": "text", "instructions": _fill(_prompt("quote"), **values)}
    return questions


def _applies_request(summary, population, items):
    state = _fill(_prompt("applies_state"), patient_summary=summary.strip(),
                  population=(population or "").strip() or "Not stated.")
    return state, {f"applies_{i}": {"type": "noul", "instructions": _fill(
        _prompt("applies"), name=item["name"].strip(), details=_details(item))} for i, item in enumerate(items)}


def _against_request(item):
    state = _fill(_prompt("against_state"), name=item["name"].strip(), details=_details(item))
    return state, {"against": {"type": "noul", "instructions": _prompt("against")}}


def _check_items(items):
    if not isinstance(items, list) or not items:
        raise ValueError("Supply at least one diagnostic/workup recommendation.")
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip() \
                or not isinstance(item.get("conditions", ""), (str, type(None))):
            raise ValueError("Each recommendation requires a name and text conditions.")


# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #


def _status(p_done, p_planned, p_applies, against, cut):
    """``(status, applicability, reason)`` from the probabilities and cutoffs (see the module)."""
    if p_applies is None or p_applies >= cut["applies"]:
        applicability = "applies"
    elif p_applies < cut["not_applicable"]:
        return "not_applicable", "not_applicable", "documented_not_applicable"
    else:
        applicability = "uncertain"
    if p_done >= cut["met"]:
        return ("done_not_recommended", applicability, "documented_not_recommended") if against \
            else ("met", applicability, "documented")
    if p_done < cut["not_met"]:
        return "not_met", applicability, "planned_only" if p_planned >= cut["planned"] else "not_documented"
    return "unknown", applicability, "uncertain_probability"


_BOTTOM = {
    "met": "Documented as done",
    "done_not_recommended": "Documented as done, though the guideline advises against it",
    "not_met": "Not documented as done",
    "unknown": "The decision model is unsure whether it was done",
    "not_applicable": "Does not apply to this patient",
}


def _bottom_line(status, reason, probs, evidence):
    text = _BOTTOM[status]
    if reason == "planned_only":
        text += "; only ordered or planned"
    parts = [f"P(done) {probs['done']:.2f}"]
    if probs.get("applies") is not None:
        parts.append(f"P(applies) {probs['applies']:.2f}")
    if evidence:
        e = evidence[0]
        parts.append(f"cited note {e['note_number']}" + (f" · {e['note_date'][:10]}" if e.get("note_date") else ""))
    return f"{text} ({', '.join(parts)})."


def _assessment(number, item, chunk_answers, chunks, p_applies, p_against, cut):
    done = [a["answers"][f"done_{number}"]["noul"] for a in chunk_answers]
    planned = [a["answers"][f"planned_{number}"]["noul"] for a in chunk_answers]
    best = max(range(len(done)), key=done.__getitem__)
    against = p_against >= cut["recommends_against"]
    status, applicability, reason = _status(done[best], max(planned), p_applies, against, cut)
    evidence = []
    if status in ("met", "done_not_recommended", "unknown"):
        read = chunk_answers[best]["answers"][f"quote_{number}"]
        located = chunks[best].locate(read.get("span")) if read.get("found", 0) >= 0.5 else None
        if located is not None and located[2] > located[1]:
            note, start, end = located
            evidence.append({"note_number": note["note_number"], "note_id": note["note_id"],
                             "note_date": note["note_date"], "note_type": note["note_type"],
                             "quote": note["text"][start:end], "start": start, "end": end,
                             "found": round(float(read["found"]), 4)})
    probs = {"done": round(float(done[best]), 4), "planned": round(float(max(planned)), 4),
             "applies": None if p_applies is None else round(float(p_applies), 4),
             "recommends_against": round(float(p_against), 4)}
    limitations = []
    if status in ("met", "done_not_recommended") and not evidence:
        limitations.append("The decision model found no passage to cite; read the notes.")
    if p_applies is None:
        limitations.append("Applicability was not assessed (no patient summary); the item is taken to apply.")
    return {
        "recommendation_index": number, "recommendation": copy.deepcopy(item), "name": item["name"],
        "status": status, "applicability": applicability, "reason": reason,
        "bottom_line": _bottom_line(status, reason, probs, evidence), "evidence": evidence,
        "limitations": limitations, "recommends_against": against, "probabilities": probs,
        "metadata": {"excerpt": best + 1, "excerpts": len(done),
                     "p_done_by_excerpt": [round(float(p), 4) for p in done]},
    }


def review_workups_with_decision_model(
    patients: Sequence[Mapping[str, Any]],
    recommendations: list[dict],
    *,
    config: Any = None,
    population_context: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> tuple[list[dict], dict]:
    """Review the workup items of many patients at once (batched on the model).

    ``patients``: mappings with ``patient_id``, ``notes`` (raw text or a single-patient DataFrame with
    ``note_text`` and optional ``note_date``, ``note_type``, ``note_id``) and optional ``summary`` (the patient
    summary, for applicability). Returns ``(patients, metadata)``: ``patients`` is a list of ``{"patient_id",
    "review": {"assessments", "notice", "metadata"}}`` with one assessment per item, in order; see the module for
    the statuses.
    """
    _check_items(recommendations)
    if population_context is not None and not isinstance(population_context, str):
        raise TypeError("population_context must be guideline population text or None.")
    settings = workup_decision_settings(config)
    cut = settings["cutoffs"]
    progress = progress_callback or (lambda _: None)
    prepared = []
    for patient in patients:
        summary = patient.get("summary")
        prepared.append((str(patient["patient_id"]), _note_rows(patient["notes"]),
                         summary if isinstance(summary, str) and summary.strip() else None))
    if len({pid for pid, *_ in prepared}) != len(prepared):
        raise ValueError("patient_ids repeat")
    progress(f"Loading the decision model ({settings['model_name']})")
    model = _load(settings)
    tokenizer = model.engine.tokenizer
    item_questions = _item_questions(recommendations)
    requests, owners, chunked = [], [], []
    for index, (_, notes, _) in enumerate(prepared):
        chunks = excerpts(notes, tokenizer, settings["chunk_tokens"], settings["chunk_overlap"])
        chunked.append(chunks)
        for chunk in chunks:
            requests.append((chunk.state, item_questions))
            owners.append(index)
    summary_index = {}
    for index, (_, _, summary) in enumerate(prepared):
        if summary is not None:
            summary_index[index] = len(requests)
            requests.append(_applies_request(summary, population_context, recommendations))
    against_index = len(requests)
    requests.extend(_against_request(item) for item in recommendations)
    answers, tokens = [], 0
    batch = max(1, int(settings["batch_size"]))
    excerpt_count = sum(len(c) for c in chunked)
    with _LOCK:
        for start in range(0, len(requests), batch):
            check_cancelled()
            for out in model.system_one_batch(requests[start:start + batch], set_size=settings["set_size"]):
                answers.append(out)
                tokens += int(out["usage"]["input_tokens"])
            done = min(start + batch, len(requests))
            progress(f"Decision model: {min(done, excerpt_count)}/{excerpt_count} note excerpts read"
                     + (f", {done - excerpt_count}/{len(requests) - excerpt_count} applicability and item requests"
                        if done > excerpt_count else ""))
    check_cancelled()
    against = [answers[against_index + i]["answers"]["against"]["noul"] for i in range(len(recommendations))]
    identity = model_identity(settings)
    results, cursor = [], 0
    for index, (pid, notes, summary) in enumerate(prepared):
        chunks = chunked[index]
        own = answers[cursor:cursor + len(chunks)]
        cursor += len(chunks)
        applies = answers[summary_index[index]]["answers"] if index in summary_index else None
        assessments = [
            _assessment(i, item, own, chunks, None if applies is None else applies[f"applies_{i}"]["noul"],
                        against[i], cut)
            for i, item in enumerate(recommendations)]
        dates = [n["note_date"] for n in notes if n["note_date"]]
        results.append({"patient_id": pid, "review": {
            "assessments": assessments, "notice": NOTICE,
            "metadata": {"method": METHOD, **identity, "note_count": len(notes), "excerpt_count": len(chunks),
                         "excerpt_tokens": [c.tokens for c in chunks],
                         "applicability_source": "patient_summary" if summary else "not_assessed",
                         "patient_summary_used": summary is not None,
                         "undated_notes": sum(n["note_date"] is None for n in notes),
                         "note_date_range": [min(dates, default=None), max(dates, default=None)],
                         "scope": "all_supplied_raw_notes"}}})
    metadata = {**identity, "patients": len(prepared), "requests": len(requests), "excerpts": excerpt_count,
                "input_tokens": tokens, "self_check": getattr(model, "mmai_self_check", None)}
    progress("Decision-model workup review complete")
    return results, metadata


def review_patient_workup_with_decision_model(
    notes: str | pd.DataFrame,
    recommendations: list[dict],
    *,
    config: Any = None,
    patient_summary: str | None = None,
    population_context: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> dict:
    """One patient's workup review with the decision model: ``{"assessments", "notice", "metadata"}``.

    See the module and :func:`review_workups_with_decision_model`. ``patient_summary`` (recommended) settles each
    item's applicability; ``population_context`` is the guideline space's population text.
    """
    results, metadata = review_workups_with_decision_model(
        [{"patient_id": "patient", "notes": notes, "summary": patient_summary}], recommendations, config=config,
        population_context=population_context, progress_callback=progress_callback)
    review = results[0]["review"]
    review["metadata"].update(requests=metadata["requests"], input_tokens=metadata["input_tokens"],
                              self_check=metadata["self_check"])
    return review


__all__ = ["CUTOFFS", "DEFAULTS", "METHOD", "NOTICE", "Excerpt", "excerpts", "model_identity", "prompts_digest",
           "review_patient_workup_with_decision_model", "review_workups_with_decision_model",
           "workup_decision_settings"]
