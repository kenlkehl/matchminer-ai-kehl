"""The MCP prompt tools: the requests the app would send to an LLM, filled with the patient's and cohort's text, for
the client's own model to answer. The server never sends them and accepts no answers back.

Every prompt comes from the inference package's own builders, the ones the app's LLM features send:

- **LLM decision checks** (``llm_decisions``, the "Scores from: LLM" scorer): the five match labels
  (``matching.llm_checks.llm_match_quality_messages``, answered under ``MATCH_LABELS_JSON_SCHEMA`` and combined into the
  0-6 match score) and the common-exclusion question (``llm_exclusion_messages``, an answer ending in Yes! or No!);
- **per-criterion LLM checks** (``llm_checks``): one request per tagged criteria line
  (``matching.decision_model.criterion_teacher_messages``, ``CRITERION_LABEL_JSON_SCHEMA``);
- **structured extraction** of a patient's notes (the Structured data view's on-demand extraction): one request per
  note (``patients.extraction.documents.document_extraction_requests``, the record's JSON schema);
- **criteria classification** of edited lines (``criteria_labels``): one request per line
  (``trials.cohort_boilerplate.build_deboilerplate_messages``, ``DEBOILERPLATE_JSON_SCHEMA``).

Requests that repeat a long common part (a pair's criteria lines, a cohort's lines, notes) give it once:
``shared_prefix`` + a line's ``middle`` + ``shared_suffix`` is that line's user message, exactly.
"""
from __future__ import annotations

import json
import time

from ..core.errors import InputError

#: Lines (criteria) and notes one prompt call returns.
MAX_LINES = 10
MAX_NOTES = 3
NOTES_WAIT_SECONDS = 20


def split_shared(texts: list[str]) -> tuple[str, list[str], str]:
    """``(prefix, middles, suffix)`` with ``prefix + middles[i] + suffix == texts[i]``: the longest common prefix and
    suffix, cut at line boundaries. One text is all prefix."""
    if not texts:
        return "", [], ""
    if len(texts) == 1:
        return texts[0], [""], ""
    shortest = min(len(t) for t in texts)
    start = 0
    while start < shortest and all(t[start] == texts[0][start] for t in texts):
        start += 1
    start = texts[0].rfind("\n", 0, start) + 1  # after the last whole shared line
    end = 0
    while end < shortest - start and all(t[len(t) - 1 - end] == texts[0][len(texts[0]) - 1 - end] for t in texts):
        end += 1
    if end:
        tail = texts[0][len(texts[0]) - end:]
        cut = tail.find("\n")
        end = end - cut if cut >= 0 else 0  # from the first whole shared line
    prefix, suffix = texts[0][:start], (texts[0][len(texts[0]) - end:] if end else "")
    return prefix, [t[start:len(t) - end] for t in texts], suffix


def _visible(messages: list[dict]) -> list[dict]:
    """The messages without an empty system message (the package sends one where a model family adds its reasoning
    header)."""
    return [m for m in messages if m.get("role") != "system" or (m.get("content") or "").strip()]


def _base_config(state):
    return state.llm_decisions.base_config()


# --------------------------------------------------------------------------------------- LLM decision checks


def decision_prompts(state, patient_id: str, cohort_id: str, families) -> dict:
    """The match-label and common-exclusion requests of one pair (the app's LLM decision checks)."""
    from matchminer_ai.matching.llm_checks import llm_exclusion_messages, llm_match_quality_messages
    from matchminer_ai.matching.match_labels import LABELS, MATCH_LABELS_JSON_SCHEMA, POINTS

    families = list(dict.fromkeys(families or ("match", "boilerplate")))
    if not families or any(f not in ("match", "boilerplate") for f in families):
        raise InputError("families: choose match and/or boilerplate")
    pair = state.pair(patient_id, cohort_id)
    config = _base_config(state)
    requests = []
    if "match" in families:
        messages = llm_match_quality_messages([pair.patient_key], [pair.cohort_key], config=config)[0]
        requests.append({
            "family": "match", "messages": _visible(messages), "response_schema": MATCH_LABELS_JSON_SCHEMA,
            "answer": "One JSON object with the five labels, each {answer: yes|no, evidence_status, reason}. "
                      "reasonableness yes: the patient is potentially eligible on the cohort's key criteria (no: "
                      "clearly ineligible); cancer_type, burden, treatment_history, biomarker yes: the cohort "
                      "specifically requires that dimension and the patient documentedly satisfies it.",
            "score": {"labels": list(LABELS), "points": POINTS, "rule": "0 unless reasonableness is yes; else the "
                      "points of every yes answer (0-6)"}})
    if "boilerplate" in families:
        if not pair.cohort_boilerplate.strip():
            requests.append({"family": "boilerplate", "skipped": "the cohort has no common (boilerplate) criteria, "
                                                                 "so there is nothing to ask"})
        else:
            messages = llm_exclusion_messages([pair.patient_boilerplate], [pair.cohort_boilerplate], config=config)[0]
            requests.append({
                "family": "boilerplate", "messages": _visible(messages), "response_schema": None,
                "answer": "Free text that ends with Yes! (a common criterion clearly excludes the patient) or No! "
                          "(none clearly does: potentially eligible on the common criteria)."})
    return {"patient_id": pair.patient_id, "cohort_id": pair.cohort_id, "requests": requests,
            "how_to_use": "Answer each request yourself as the messages ask (system message as instructions, user "
                          "message as input). These are the app's LLM decision checks, the training teacher's "
                          "prompts; the answers are screening signals for review, not eligibility determinations. "
                          "Nothing is sent back to the server."}


# --------------------------------------------------------------------------------------- per-criterion checks


def criteria_prompts(state, patient_id: str, cohort_id: str, line_numbers) -> dict:
    """One request per tagged criteria line of a pair (the app's per-criterion LLM checks)."""
    import pandas as pd

    from matchminer_ai._texts import patient_full_texts
    from matchminer_ai.matching.decision_model import (
        CRITERION_LABEL_JSON_SCHEMA,
        checkable_items,
        criterion_teacher_messages,
    )
    from matchminer_ai.trials.cohort_boilerplate import load_criteria_items

    pair = state.pair(patient_id, cohort_id)
    items = load_criteria_items(json.dumps(pair.items or []))
    if not items:
        raise InputError("this cohort has no tagged criteria lines (per-criterion checks need them)")
    summary = patient_full_texts(pd.DataFrame([{"cancer_history_summary": pair.patient_key,
                                                "general_exclusion_criteria_evidence": pair.patient_boilerplate}]))[0]
    checkable = {int(i["number"]): i for i in checkable_items(items)}
    wanted = [int(n) for n in dict.fromkeys(line_numbers or [])] or list(checkable)
    unknown = [n for n in wanted if n not in checkable]
    if unknown:
        raise InputError(f"lines {unknown} are not checkable lines of {pair.cohort_id} (checkable: "
                         f"{list(checkable) or 'none'}; a line without an inclusion or exclusion type is skipped)")
    chosen, rest = wanted[:MAX_LINES], wanted[MAX_LINES:]
    contents = [criterion_teacher_messages(summary, items, n)[0]["content"] for n in chosen]
    prefix, middles, suffix = split_shared(contents)
    return {
        "patient_id": pair.patient_id, "cohort_id": pair.cohort_id,
        "shared_prefix": prefix, "shared_suffix": suffix,
        "lines": [{"number": n, "type": checkable[n]["criterion_type"], "common": bool(checkable[n].get("boilerplate")),
                   "text": checkable[n]["text"], "middle": m} for n, m in zip(chosen, middles)],
        "not_included": rest, "unchecked_lines": len(items) - len(checkable),
        "response_schema": CRITERION_LABEL_JSON_SCHEMA,
        "how_to_use": "Each line is one request: its user message is shared_prefix + the line's middle + "
                      "shared_suffix. Answer each line separately with one JSON object under response_schema. "
                      "answer yes: the patient does not clearly fail the line (met, unknown, or it does not bind "
                      "them); no: clearly fails it (an inclusion line clearly not met, or an exclusion line clearly "
                      "met). Lines in not_included: call again with their numbers. Screening signals for review, "
                      "not eligibility determinations; nothing is sent back to the server.",
    }


# --------------------------------------------------------------------------------------- structured extraction


def _patient_notes(state, patient_id: str):
    from ..guidelines import records as rec

    if patient_id.startswith("entered-"):
        raise InputError("only the mode's corpus patients have notes here")
    state.patient_entity(patient_id)  # unknown IDs: NotFound
    deadline = time.monotonic() + NOTES_WAIT_SECONDS
    while state.notes.ensure() not in ("ready", "none", "absent", "error") and time.monotonic() < deadline:
        time.sleep(0.2)
    current = state.notes.ensure()
    if current in ("absent", "none"):
        raise InputError("this app has no clinical notes for its patients")
    if current != "ready":
        raise InputError("the notes index is still being built; try again in a minute"
                         if current == "building" else "the patients' notes could not be read")
    return rec.corpus_frame(patient_id, state.notes.notes(patient_id))


def extraction_prompts(state, patient_id: str, note_numbers) -> dict:
    """The structured-extraction request of chosen notes of one patient (default: the most recent note)."""
    from matchminer_ai.patients.extraction.documents import document_extraction_requests

    from ..guidelines import records as rec

    frame = _patient_notes(state, patient_id)
    if frame.empty:
        raise InputError("this patient has no notes with text")
    total = len(frame)
    wanted = [int(n) for n in dict.fromkeys(note_numbers or [])] or [total]
    bad = [n for n in wanted if not 1 <= n <= total]
    if bad:
        raise InputError(f"notes are numbered 1-{total} (oldest first); {bad} are not")
    chosen, rest = wanted[:MAX_NOTES], wanted[MAX_NOTES:]
    built = document_extraction_requests(frame.iloc[[n - 1 for n in chosen]].reset_index(drop=True),
                                         config=_base_config(state))
    numbers = rec.note_numbers(frame)
    listing = [{"number": n, "date": r.note_date, "type": r.note_type, "characters": len(r.note_text or "")}
               for n, r in enumerate(frame.itertuples(index=False), 1)]
    return {
        "patient_id": patient_id, "notes_total": total, "notes": listing[-50:], "notes_listed_from": max(1, total - 49),
        "instructions": built["instructions"],
        "requests": [{"note_number": numbers.get(r["note_id"]), "note_date": r["note_date"], "note_type": r["note_type"],
                      "too_long": r["too_long"], "content": r["content"]} for r in built["requests"]],
        "not_included": rest, "response_schema": built["response_schema"], "schema_version": built["schema_version"],
        "how_to_use": "Each request is instructions + content (instructions as the system message and content as the "
                      "user message, or both as one user message). Answer each note separately with one JSON object "
                      "under response_schema; every item needs evidence quotes copied exactly from that note. No "
                      "patient-level record is given, so cancer_ids are []. This is the app's on-demand extraction "
                      "prompt; the app validates its own model's answers, not yours, and nothing is sent back. "
                      "Records are a research abstraction aid that needs review.",
    }


# --------------------------------------------------------------------------------------- criteria classification


def label_prompts(state, unit_id: str, line_numbers) -> dict:
    """The classification request of a cohort's lines (default: its unclassified ones), as the app classifies edited
    lines (``criteria_labels``)."""
    from matchminer_ai.llm.prompts import load_prompt_text
    from matchminer_ai.trials.cohort_boilerplate import (
        DEBOILERPLATE_JSON_SCHEMA,
        DEBOILERPLATE_PROMPT,
        build_deboilerplate_messages,
        split_criteria,
    )
    from matchminer_ai.trials.cohort_run import criteria_from_items

    cohort = state.cohort(unit_id)
    found = state.management.lines(unit_id)
    if found is None:
        raise InputError("this cohort's lines are not available")
    lines = found[0]
    items = split_criteria(criteria_from_items([{"heading": i["heading"], "text": i["text"], "boilerplate": False}
                                                for i in lines]))
    if [(h, t) for h, t in items] != [(i["heading"], i["text"]) for i in lines]:
        items = [(i["heading"], i["text"]) for i in lines]
    total = len(items)
    wanted = ([int(n) for n in dict.fromkeys(line_numbers or [])]
              or [n for n, i in enumerate(lines, 1) if not i.get("criterion_type")])
    if not wanted:
        return {"unit_id": unit_id, "lines": [], "note": "every line of this cohort is classified"}
    bad = [n for n in wanted if not 1 <= n <= total]
    if bad:
        raise InputError(f"lines are numbered 1-{total}; {bad} are not")
    chosen, rest = wanted[:MAX_LINES], wanted[MAX_LINES:]
    prompt = load_prompt_text(DEBOILERPLATE_PROMPT)
    contents = [build_deboilerplate_messages(cohort["name"] or "Cohort", items, n, prompt)[0]["content"] for n in chosen]
    prefix, middles, suffix = split_shared(contents)
    return {
        "unit_id": unit_id, "shared_prefix": prefix, "shared_suffix": suffix,
        "lines": [{"number": n, "text": items[n - 1][1], "middle": m} for n, m in zip(chosen, middles)],
        "not_included": rest, "response_schema": DEBOILERPLATE_JSON_SCHEMA,
        "how_to_use": "Each line is one request: its user message is shared_prefix + the line's middle + "
                      "shared_suffix; answer each with one JSON object under response_schema (criterion_type, and "
                      "boilerplate: true for a common criterion). To save labels, call edit_criteria with the "
                      "cohort's lines, giving each of these lines its criterion_type and common (= boilerplate); "
                      "they are recorded as labels the user gave. Nothing is sent back by this tool.",
    }
