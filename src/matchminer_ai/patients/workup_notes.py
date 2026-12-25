"""Note-by-note guideline workup review: was each workup step done, asked of every note on its own.

Each note is read alone, one workup item at a time, and the patient-level answer is combined from the notes in code.
Two engines answer the same question:

- **LLM** (method ``note_llm``; configuration section ``workup_note_llm``): one request per item and note
  (``patient.workup_note.system.txt`` / ``.user.txt``). The answer is one JSON object, an ``explanation`` and
  ``done`` (``yes`` or ``no``), decoded under :data:`ANSWER_SCHEMA` on remote backends (structured outputs), always
  validated, and asked again with the validation error up to ``max_attempts``.
- **Decision model** (method ``note_decision_model``; section ``workup_note_decision_model``): a System One decision
  model reads each note as one state (``decision.workup_note.state.txt``) with one ``noul`` question per item
  (``decision.workup_note.done.txt``), all read in one pass, and gives P(yes) for each item. The default is
  MatchEval-1226 with the published LoRA adapter ``ksg-dfci/MatchEval-Guideline-LoRA-1226`` (trained by
  ``training.workup_notes``); ``adapter`` is loaded over ``model_name`` and merged into a private copy, so a shared
  copy of the same checkpoint (match scoring) is never changed. ``adapter: null`` reads with ``model_name`` alone.

**Notes.** Notes are numbered in the order supplied and read oldest first (as the other workup reviews do). A note
longer than ``max_note_chars`` is split into parts that overlap by ``note_overlap_chars``; a note's answer is its
parts' (yes when any part says yes; its P(done) is the parts' highest).

**Combined in code, per item:**

- LLM: the notes that say ``yes``, the notes answered and their proportion; the answer is ``yes`` when at least
  ``min_yes_notes`` notes say yes, ``no`` when every note was answered and fewer did, else ``unknown`` (some notes
  could not be read and none said yes). The ``yes`` notes keep their explanations.
- Decision model: the highest P(done) over the notes and which note gave it, and the distribution (mean, median,
  90th percentile, notes at or above the cutoff, a 10-bin histogram, and each note's P(done) unless
  ``keep_per_note`` is false, when only the five highest are kept). The answer is ``yes`` at
  ``cutoffs.done`` or above, ``no`` below ``cutoffs.not_done``, and ``unknown`` between them (none by default: both
  are 0.5).

Results use the extraction workup checks' statuses (``met``, ``not_met``, ``unknown``) so population reports and
concordance treat them alike. Applicability is not assessed here: every item is taken to apply. With the LLM, the
notes go to the configured endpoint; the decision model runs in this process. Nothing is written to disk.
"""

from __future__ import annotations

import copy
import hashlib
import statistics
import threading
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from matchminer_ai.cancellation import check_cancelled
from matchminer_ai.llm.prompts import load_prompt_text

from .workup_decision import _check_items, _details, _fill, _note_rows

METHOD_LLM = "note_llm"
METHOD_DECISION = "note_decision_model"
METHODS = (METHOD_LLM, METHOD_DECISION)
LLM_SECTION = "workup_note_llm"
DECISION_SECTION = "workup_note_decision_model"
PROMPTS = {
    "system": "patient.workup_note.system.txt",
    "user": "patient.workup_note.user.txt",
    "state": "decision.workup_note.state.txt",
    "done": "decision.workup_note.done.txt",
}
ANSWERS = ("yes", "no")
ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["explanation", "done"],
    "properties": {"explanation": {"type": "string"}, "done": {"type": "string", "enum": list(ANSWERS)}},
}
NOTE_DEFAULTS = {"max_note_chars": 24000, "note_overlap_chars": 500}
LLM_DEFAULTS = {**NOTE_DEFAULTS, "structured_outputs": True, "max_attempts": 3, "min_yes_notes": 1,
                "max_concurrent_requests": 16}
CUTOFFS = {"done": 0.5, "not_done": 0.5}
DECISION_DEFAULTS = {**NOTE_DEFAULTS, "model_name": "ksg-dfci/MatchEval-1226",
                     "revision": "6de6f5ece6c2ef387f1076a80066d23335fd46f0",
                     "adapter": "ksg-dfci/MatchEval-Guideline-LoRA-1226",
                     "adapter_revision": "9aaf3d724a03af086181e9372c484649dfdb14f0",
                     "backend": "transformers", "device": "auto", "dtype": "auto",
                     "token_budget": 65536, "batch_size": 32, "set_size": None, "compile": False,
                     "self_check": "error", "keep_per_note": True, "cutoffs": CUTOFFS}
_LLM_KEYS = {"local", "remote", "reasoning_parser", "sampling_profile", "reasoning_effort"}
HISTOGRAM_BINS = 10
TOP_NOTES = 5
NOTICE_LLM = (
    "Note-by-note workup check for human review, not a determination. An LLM read each note on its own and answered, "
    "for each workup item, whether that note documents it as done, with an explanation; the patient-level answer "
    "counts the notes in code. Check the cited notes. Not documented does not mean not done. This does not establish "
    "overall guideline concordance."
)
NOTICE_DECISION = (
    "Note-by-note workup check for human review, not a determination. A small local decision model (no LLM) read each "
    "note on its own and gave, for each workup item, the probability that the note documents it as done; the "
    "patient-level answer is the highest probability over the notes, against a cutoff. Check the cited notes. Not "
    "documented does not mean not done. This does not establish overall guideline concordance."
)
_LOCK = threading.Lock()  # one batch on the decision model at a time (jobs run in threads)
_MODELS: dict[tuple, Any] = {}


def _prompt(key: str) -> str:
    return load_prompt_text(PROMPTS[key]).strip()


def prompts_digest(engine: str) -> str:
    """SHA-256 of an engine's prompts (``llm`` or ``decision_model``): part of a result's provenance and of training
    data's identity."""
    keys = ("system", "user") if engine == "llm" else ("state", "done")
    return hashlib.sha256("\x00".join(_prompt(k) for k in keys).encode()).hexdigest()


# --------------------------------------------------------------------------- #
# notes
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class NoteUnit:
    """One note, or one part of a long note, as the engines read it."""

    note: Mapping[str, Any]  # a ``_note_rows`` row: note_number, note_id, note_date, note_type, text
    part: int | None  # 1-based when the note is split, else None
    parts: int
    start: int  # character offsets of this part in the note
    end: int

    @property
    def text(self) -> str:
        return self.note["text"][self.start:self.end]

    @property
    def header(self) -> str:
        date = (self.note["note_date"] or "")[:10] or "undated"
        kind = f" · {self.note['note_type']}" if self.note["note_type"] else ""
        part = f" · part {self.part} of {self.parts}" if self.part else ""
        return f"[Note {self.note['note_number']} · {date}{kind}{part}]"


def _cut(text: str, start: int, limit: int) -> int:
    """The end of a part starting at ``start``: at most ``limit`` characters, at the last line break or space in the
    window's final tenth when there is one."""
    end = start + limit
    if end >= len(text):
        return len(text)
    floor = end - max(1, limit // 10)
    for mark in ("\n", " "):
        at = text.rfind(mark, floor, end)
        if at > start:
            return at + 1
    return end


def note_units(notes: Sequence[Mapping[str, Any]], max_chars: int, overlap: int) -> list[NoteUnit]:
    """``notes`` (``_note_rows``, oldest first) as units of at most ``max_chars`` characters each."""
    if type(max_chars) is not int or max_chars < 1000 or type(overlap) is not int or not 0 <= overlap < max_chars // 4:
        raise ValueError("max_note_chars must be an integer of at least 1,000, and note_overlap_chars an integer "
                         "under a quarter of it")
    units = []
    for note in notes:
        text = note["text"]
        if len(text) <= max_chars:
            units.append(NoteUnit(note, None, 1, 0, len(text)))
            continue
        spans, start = [], 0
        while True:
            end = _cut(text, start, max_chars)
            spans.append((start, end))
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
        units.extend(NoteUnit(note, k, len(spans), a, b) for k, (a, b) in enumerate(spans, 1))
    return units


def _notes_settings(section: Mapping[str, Any]) -> tuple[int, int]:
    return int(section["max_note_chars"]), int(section["note_overlap_chars"])


# --------------------------------------------------------------------------- #
# LLM
# --------------------------------------------------------------------------- #


def workup_note_messages(item: Mapping[str, Any], unit: NoteUnit) -> list[dict[str, str]]:
    """The chat messages asking whether ``unit`` documents ``item`` as done."""
    user = _fill(_prompt("user"), name=item["name"].strip(), details=_details(item), header=unit.header,
                 note=unit.text)
    return [{"role": "system", "content": _prompt("system")}, {"role": "user", "content": user}]


def parse_workup_note_answer(text: str, finish_reason: str = "stop") -> dict[str, str]:
    """The validated answer ``{"done": "yes"|"no", "explanation"}``; raises ValueError naming what is wrong."""
    from matchminer_ai.llm.structured import parse_model_json

    if finish_reason == "length":
        raise ValueError("the answer was cut off at the output limit")
    try:
        answer, _ = parse_model_json(text)
    except Exception as exc:  # json.JSONDecodeError and the parser's own errors
        raise ValueError(f"the answer is not one JSON object ({exc})") from None
    if not isinstance(answer, dict):
        raise ValueError("the answer is not one JSON object")
    done = answer.get("done")
    if not isinstance(done, str) or done.strip().lower() not in ANSWERS:
        raise ValueError('done must be "yes" or "no"')
    explanation = answer.get("explanation")
    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError("give an explanation")
    return {"done": done.strip().lower(), "explanation": " ".join(explanation.split())}


def workup_note_llm_settings(config: Any) -> dict[str, Any]:
    """The ``workup_note_llm`` section over :data:`LLM_DEFAULTS`."""
    section = dict(config.raw.get(LLM_SECTION) or {})
    if not section:
        raise ValueError(f"Config is missing '{LLM_SECTION}' settings.")
    settings = {**LLM_DEFAULTS, **section}
    note_units([], *_notes_settings(settings))  # validates the note settings
    if type(settings["min_yes_notes"]) is not int or settings["min_yes_notes"] < 1:
        raise ValueError(f"{LLM_SECTION}.min_yes_notes must be a positive integer")
    return settings


def _llm_runtime(config) -> tuple[dict[str, Any], dict[str, Any]]:
    from matchminer_ai.llm.backends import build_llm_runtime_config

    settings = workup_note_llm_settings(config)
    runtime = build_llm_runtime_config(LLM_SECTION, {k: v for k, v in deepcopy(settings).items() if k in _LLM_KEYS},
                                       config=config)
    structured = bool(settings["structured_outputs"]) and runtime["backend_mode"] == "remote"
    # The section's requests in flight are also each endpoint's ceiling (an adaptive limiter still ramps up to it).
    runtime["max_concurrent_requests"] = int(settings["max_concurrent_requests"])
    if structured:
        runtime["remote"]["request_params"]["response_format"] = {
            "type": "json_schema", "json_schema": {"name": "workup_note", "strict": True, "schema": ANSWER_SCHEMA}}
    return runtime, {**settings, "structured": structured}


def answer_note_questions_with_llm(
    questions: Sequence[tuple[Mapping[str, Any], NoteUnit]],
    *,
    config: Any = None,
    progress_callback: Callable[[int, int], None] | None = None,
    on_answer: Callable[[int, dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Ask the LLM each ``(item, unit)`` question; return one answer per question, in order, and the model metadata.

    Each answer: ``done`` (``yes``/``no``, or None when no attempt validated), ``explanation``, ``attempts``,
    ``finish_reason``, ``parse_status`` (``parsed`` or ``parse_failed: <the last validation error>``) and
    ``reasoning_text`` (the model's reasoning, when the endpoint returns it). ``on_answer(index, answer)`` runs as each
    question settles (one at a time), for callers that write as they go. Requests stay ``max_concurrent_requests`` in
    flight, or the server registry's ceilings added up (``remote.server_urls_file``) when that is more.
    """
    from matchminer_ai.config import load_default_preset
    from matchminer_ai.llm.backends import get_llm_backend
    from matchminer_ai.llm.reasoning import reasoning_system_prompt
    from matchminer_ai.llm.request_queue import RequestQueue

    resolved = config or load_default_preset()
    runtime, settings = _llm_runtime(resolved)
    header = reasoning_system_prompt(runtime.get("model_name"))
    queue = RequestQueue(get_llm_backend(resolved), {None: runtime}, chunk_size=int(settings["max_concurrent_requests"]),
                         chunks_in_flight=1, model_metadata_cache_dir=resolved.model_metadata_cache_dir)
    messages, answers = [], [None] * len(questions)
    for index, (item, unit) in enumerate(questions):
        m = workup_note_messages(item, unit)
        if header:
            m[0] = {"role": "system", "content": f"{header}\n\n{m[0]['content']}"}
        messages.append(m)
        queue.add((index, 1), m)
    settled = [0]

    def record(key, answer, reasoning, finish_reason, _provenance):
        index, attempt = key
        finish = str(finish_reason or "stop")
        try:
            parsed, error = parse_workup_note_answer(str(answer or ""), finish), None
        except ValueError as exc:
            parsed, error = None, str(exc)
            if attempt < settings["max_attempts"]:
                queue.add((index, attempt + 1), messages[index] + [
                    {"role": "user", "content": f"The preceding attempt failed validation: {exc}. Return one "
                                                "complete JSON object following the original instructions."}])
                return
        out = {"done": parsed["done"] if parsed else None, "explanation": parsed["explanation"] if parsed else "",
               "attempts": attempt, "finish_reason": finish,
               "parse_status": "parsed" if parsed else f"parse_failed: {error}",
               "reasoning_text": str(reasoning or "")}
        answers[index] = out
        settled[0] += 1
        if on_answer is not None:
            on_answer(index, out)

    def progress():
        check_cancelled()
        if progress_callback is not None:
            progress_callback(settled[0], len(questions))

    metadata = dict(queue.run(record, progress)) if questions else {}
    return answers, {**metadata, "structured_outputs": settings["structured"], "requests": len(questions)}


# --------------------------------------------------------------------------- #
# decision model
# --------------------------------------------------------------------------- #


def note_state(unit: NoteUnit) -> str:
    """The decision model's state for one note unit."""
    return f"{_prompt('state')}\n\n{unit.header}\n{unit.text}"


def note_question(item: Mapping[str, Any]) -> str:
    """The decision model's question for one workup item (yes = the note documents it as done)."""
    return _fill(_prompt("done"), name=item["name"].strip(), details=_details(item))


def workup_note_decision_settings(config: Any = None) -> dict[str, Any]:
    """The ``workup_note_decision_model`` section over :data:`DECISION_DEFAULTS`."""
    if config is None:
        from matchminer_ai.config import load_default_preset
        config = load_default_preset()
    section = dict(config.raw.get(DECISION_SECTION) or {})
    settings = {**DECISION_DEFAULTS, **section, "cutoffs": {**CUTOFFS, **dict(section.get("cutoffs") or {})}}
    if settings["backend"] != "transformers":
        raise ValueError(f"Unknown {DECISION_SECTION}.backend {settings['backend']!r}; use 'transformers'")
    if not Path(str(settings["model_name"])).expanduser().is_dir() and not settings.get("revision"):
        raise ValueError(f"{DECISION_SECTION}.revision must pin a Hub model's commit (its own code runs); or give a "
                         "local checkpoint directory")
    adapter = settings.get("adapter")
    if adapter and not Path(str(adapter)).expanduser().is_dir() and not settings.get("adapter_revision"):
        raise ValueError(f"{DECISION_SECTION}.adapter_revision must pin a Hub adapter's commit; or give a local "
                         "adapter directory")
    note_units([], *_notes_settings(settings))
    cut = settings["cutoffs"]
    if not all(isinstance(cut[k], (int, float)) and 0 <= cut[k] <= 1 for k in CUTOFFS) \
            or cut["not_done"] > cut["done"]:
        raise ValueError(f"{DECISION_SECTION}.cutoffs must be probabilities with not_done <= done")
    return settings


def _adapter_fingerprint(settings: Mapping[str, Any]) -> str | None:
    adapter = settings.get("adapter")
    if not adapter:
        return None
    path = Path(str(adapter)).expanduser()
    if path.is_dir():
        import json
        contract = path / "adapter_contract.json"
        return json.loads(contract.read_text()).get("fingerprint") if contract.exists() else None
    return str(settings.get("adapter_revision"))


def decision_identity(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Path-free provenance of the model, adapter, questions and cutoffs."""
    def name(value):
        return Path(str(value)).expanduser().name if Path(str(value)).expanduser().is_dir() else str(value)

    local = Path(str(settings["model_name"])).expanduser().is_dir()
    adapter = settings.get("adapter")
    return {"model_name": name(settings["model_name"]), "revision": None if local else settings["revision"],
            "adapter": name(adapter) if adapter else None, "adapter_fingerprint": _adapter_fingerprint(settings),
            "prompts_sha256": prompts_digest("decision_model"), "max_note_chars": settings["max_note_chars"],
            "note_overlap_chars": settings["note_overlap_chars"], "set_size": settings["set_size"],
            "cutoffs": dict(settings["cutoffs"])}


def check_adapter_loaded(peft_model, adapter: str, revision: str | None = None) -> int:
    """Raise unless every tensor in the adapter's file sits in ``peft_model`` with the file's values (to within the
    rounding of a lower-precision copy); returns the number of tensors checked.

    A load that leaves the LoRA matrices at their initial values is otherwise silent: the merged model scores exactly
    as the base, and peft logs nothing. Seen with peft 0.20 when the adapter was read onto the default GPU while the
    model sat on another one (``cuda:1``) and the base's self-check had already run there: none of the file's tensors
    reached the model (every lora_B stayed zero)."""
    from peft.utils import get_peft_model_state_dict, load_peft_weights

    expected = load_peft_weights(adapter, device="cpu", **({"revision": revision} if revision else {}))
    loaded = get_peft_model_state_dict(peft_model)
    wrong = []
    for key, want in expected.items():
        got = loaded.get(key)
        if got is None or tuple(got.shape) != tuple(want.shape):
            wrong.append(key)
            continue
        want, got = want.float(), got.detach().float().cpu()
        if float((got - want).norm()) > 1e-2 * float(want.norm()) + 1e-8:
            wrong.append(key)
    if wrong:
        raise RuntimeError(
            f"The adapter {Path(adapter).name} did not load: {len(wrong)} of its {len(expected)} tensors are missing "
            f"from the model or differ from the file (first: {wrong[0]}). Its scores would be the base model's. "
            "Check that the adapter matches the base model, and the device it was loaded on.")
    return len(expected)


def load_note_decision_model(settings: Mapping[str, Any]):
    """The note-by-note decision model (cached). Without an adapter, the package's shared copy of the checkpoint;
    with one, a private copy with the adapter merged in (after the base's self-check)."""
    from matchminer_ai.matching.decision_model import load_decision_model

    keys = ("model_name", "revision", "device", "dtype", "token_budget", "compile", "self_check")
    if not settings.get("adapter"):
        return load_decision_model({k: settings[k] for k in keys})
    from matchminer_ai.devices import resolve_device
    from matchminer_ai.matching.decision_model import check_decision_model, checkpoint_lfm3, model_identity, resolve_dtype

    name, revision = str(settings["model_name"]), settings.get("revision")
    local = Path(name).expanduser().is_dir()
    device = resolve_device(settings["device"])
    dtype = resolve_dtype(device, str(settings["dtype"]))
    adapter = str(settings["adapter"])
    adapter_local = Path(adapter).expanduser().is_dir()
    key = (name, None if local else revision, adapter, None if adapter_local else settings.get("adapter_revision"),
           device, dtype, settings["token_budget"], bool(settings["compile"]))
    if key not in _MODELS:
        import torch
        from peft import PeftModel
        from transformers import AutoModel

        with checkpoint_lfm3():
            model = AutoModel.from_pretrained(str(Path(name).expanduser()) if local else name,
                                              revision=None if local else revision, trust_remote_code=True,
                                              dtype=getattr(torch, dtype))
        model = model.to(device).eval()
        model.engine.token_budget = int(settings["token_budget"])
        base_check = check_decision_model(model, model_identity({"model_name": name, "revision": revision}),
                                          mode=settings["self_check"])
        engine = model.engine
        # torch_device: peft otherwise probes every visible GPU while loading (a context on each, other jobs' GPUs too)
        # and, with the model on another GPU than the default, can leave the adapter unloaded (check_adapter_loaded).
        source = str(Path(adapter).expanduser()) if adapter_local else adapter
        adapter_revision = None if adapter_local else settings.get("adapter_revision")
        merged = PeftModel.from_pretrained(model, source, revision=adapter_revision, torch_device=str(device))
        check_adapter_loaded(merged, source, adapter_revision)
        model = merged.merge_and_unload().eval()
        if getattr(model, "engine", None) is not engine:  # the System One API stays on the merged model
            model.engine = engine
        model.mmai_self_check = base_check
        if settings["compile"]:
            model.compile()
        _MODELS[key] = model
    return _MODELS[key]


def answer_note_questions_with_decision_model(
    requests: Sequence[tuple[NoteUnit, Sequence[Mapping[str, Any]]]],
    *,
    config: Any = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[list[float]], dict[str, Any]]:
    """P(done) of each item of each ``(unit, items)`` request, in order (one list per request), and the metadata."""
    settings = workup_note_decision_settings(config)
    model = load_note_decision_model(settings)
    calls = [(note_state(unit), {f"done_{i}": {"type": "noul", "instructions": note_question(item)}
                                 for i, item in enumerate(items)}) for unit, items in requests]
    out, tokens = [], 0
    batch = max(1, int(settings["batch_size"]))
    with _LOCK:
        for start in range(0, len(calls), batch):
            check_cancelled()
            for (_, items), answer in zip(requests[start:start + batch],
                                          model.system_one_batch(calls[start:start + batch],
                                                                 set_size=settings["set_size"])):
                out.append([float(answer["answers"][f"done_{i}"]["noul"]) for i in range(len(items))])
                tokens += int(answer["usage"]["input_tokens"])
            if progress_callback is not None:
                progress_callback(min(start + batch, len(calls)), len(calls))
    return out, {**decision_identity(settings), "requests": len(calls), "input_tokens": tokens,
                 "self_check": getattr(model, "mmai_self_check", None)}


# --------------------------------------------------------------------------- #
# combining the notes (code)
# --------------------------------------------------------------------------- #


def _note_ref(note: Mapping[str, Any]) -> dict[str, Any]:
    return {"note_number": note["note_number"], "note_id": note["note_id"], "note_date": note["note_date"],
            "note_type": note["note_type"]}


def combine_llm_answers(units: Sequence[NoteUnit], answers: Sequence[Mapping[str, Any] | None], *,
                        min_yes_notes: int = 1, keep_per_note: bool = True) -> dict[str, Any]:
    """One item's patient-level answer from its per-unit LLM answers (see the module)."""
    notes: dict[int, dict[str, Any]] = {}
    for unit, answer in zip(units, answers):
        entry = notes.setdefault(unit.note["note_number"], {"note": unit.note, "yes": [], "failed": 0})
        if answer is None or answer.get("done") is None:
            entry["failed"] += 1
        elif answer["done"] == "yes":
            entry["yes"].append(answer.get("explanation", ""))
    yes = [e for e in notes.values() if e["yes"]]
    failed = [e for e in notes.values() if not e["yes"] and e["failed"]]
    answered = len(notes) - len(failed)
    if len(yes) >= min_yes_notes:
        answer = "yes"
    elif not failed:
        answer = "no"
    else:
        answer = "unknown"
    return {
        "engine": "llm", "answer": answer, "notes": len(notes), "notes_answered": answered, "notes_yes": len(yes),
        "notes_failed": len(failed), "proportion_yes": round(len(yes) / answered, 4) if answered else None,
        "min_yes_notes": min_yes_notes,
        "yes_notes": [{**_note_ref(e["note"]), "explanation": " ".join(x for x in e["yes"] if x)} for e in yes],
        **({"per_note": [{"note_number": n, "done": "yes" if e["yes"] else "unknown" if e["failed"] else "no"}
                         for n, e in notes.items()]} if keep_per_note else {}),
    }


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def combine_decision_scores(units: Sequence[NoteUnit], scores: Sequence[float], *, cutoffs: Mapping[str, float],
                            keep_per_note: bool = True) -> dict[str, Any]:
    """One item's patient-level answer from its per-unit P(done) (see the module)."""
    notes: dict[int, tuple[Mapping[str, Any], float]] = {}
    for unit, p in zip(units, scores):
        number = unit.note["note_number"]
        if number not in notes or p > notes[number][1]:
            notes[number] = (unit.note, float(p))
    values = [p for _, p in notes.values()]
    best_note, best = max(notes.values(), key=lambda v: v[1])
    answer = "yes" if best >= cutoffs["done"] else "no" if best < cutoffs["not_done"] else "unknown"
    histogram = [0] * HISTOGRAM_BINS
    for p in values:
        histogram[min(int(p * HISTOGRAM_BINS), HISTOGRAM_BINS - 1)] += 1
    per_note = [{"note_number": n, "p_done": round(p, 4)} for n, (_, p) in notes.items()]
    ranked = sorted(notes.values(), key=lambda v: -v[1])
    return {
        "engine": "decision_model", "answer": answer, "notes": len(notes), "max_p_done": round(best, 4),
        "max_note": {**_note_ref(best_note), "p_done": round(best, 4)},
        "mean_p_done": round(statistics.fmean(values), 4), "median_p_done": round(statistics.median(values), 4),
        "p90_p_done": round(_quantile(values, 0.9), 4),
        "notes_at_or_above_cutoff": sum(p >= cutoffs["done"] for p in values),
        "cutoffs": dict(cutoffs), "histogram": {"bins": HISTOGRAM_BINS, "counts": histogram},
        "top_notes": [{**_note_ref(note), "p_done": round(p, 4)} for note, p in ranked[:TOP_NOTES]],
        **({"per_note": per_note} if keep_per_note else {}),
    }


_STATUS = {"yes": ("met", "documented"), "no": ("not_met", "not_documented")}


def _bottom_line(combined: Mapping[str, Any]) -> str:
    n = combined["notes"]
    noun = "note" if n == 1 else "notes"
    if combined["engine"] == "llm":
        if combined["answer"] == "yes":
            return (f"Documented as done in {combined['notes_yes']} of {combined['notes_answered']} {noun} read "
                    f"({combined['proportion_yes']:.0%}).")
        if combined["answer"] == "no":
            return f"Not documented as done in any of the {n} {noun}."
        return (f"Unknown: {combined['notes_failed']} of {n} {noun} could not be read, and none of the others "
                "documented it as done.")
    top = combined["max_note"]
    where = f"note {top['note_number']}" + (f" · {top['note_date'][:10]}" if top.get("note_date") else "")
    above = f"{combined['notes_at_or_above_cutoff']} of {n} {noun} at or above {combined['cutoffs']['done']:.2f}"
    if combined["answer"] == "yes":
        return f"Documented as done (highest P(done) {combined['max_p_done']:.2f}, {where}; {above})."
    if combined["answer"] == "no":
        return f"Not documented as done (highest P(done) {combined['max_p_done']:.2f} over {n} {noun})."
    return f"The decision model is unsure whether it was done (highest P(done) {combined['max_p_done']:.2f}, {where})."


def _assessment(number: int, item: Mapping[str, Any], combined: dict[str, Any]) -> dict[str, Any]:
    status, reason = _STATUS.get(combined["answer"], ("unknown", "failed_requests" if combined["engine"] == "llm"
                                                      else "uncertain_probability"))
    if combined["engine"] == "llm":
        evidence = [{**e, "quote": ""} for e in combined["yes_notes"]]
        probabilities = None
    else:
        evidence = [{**e, "quote": ""} for e in combined["top_notes"]
                    if e["p_done"] >= combined["cutoffs"]["done"]][:1] if status == "met" else []
        probabilities = {"done": combined["max_p_done"]}
    limitations = ["Applicability was not assessed; the item is taken to apply."]
    if combined["engine"] == "llm" and combined["notes_failed"]:
        limitations.append(f"{combined['notes_failed']} note(s) could not be read by the LLM.")
    return {
        "recommendation_index": number, "recommendation": copy.deepcopy(dict(item)), "name": item["name"],
        "status": status, "applicability": "applies", "reason": reason, "bottom_line": _bottom_line(combined),
        "evidence": evidence, "limitations": limitations, "recommends_against": False,
        "probabilities": probabilities, "note_by_note": combined,
    }


# --------------------------------------------------------------------------- #
# reviews
# --------------------------------------------------------------------------- #


def _prepare(patients):
    prepared = [(str(p["patient_id"]), _note_rows(p["notes"])) for p in patients]
    if len({pid for pid, _ in prepared}) != len(prepared):
        raise ValueError("patient_ids repeat")
    return prepared


def _patient_metadata(method, notes, units, identity):
    dates = [n["note_date"] for n in notes if n["note_date"]]
    return {"method": method, **identity, "note_count": len(notes), "unit_count": len(units),
            "split_notes": len({u.note["note_number"] for u in units if u.part}),
            "applicability_source": "not_assessed", "undated_notes": sum(n["note_date"] is None for n in notes),
            "note_date_range": [min(dates, default=None), max(dates, default=None)],
            "scope": "all_supplied_raw_notes"}


def review_workups_note_by_note(
    patients: Sequence[Mapping[str, Any]],
    recommendations: list[dict],
    *,
    engine: str,
    config: Any = None,
    keep_per_note: bool | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> tuple[list[dict], dict]:
    """Review the workup items of many patients note by note, with ``engine`` ``llm`` or ``decision_model``.

    ``patients``: mappings with ``patient_id`` and ``notes`` (raw text or a single-patient DataFrame with
    ``note_text`` and optional ``note_date``, ``note_type``, ``note_id``). ``keep_per_note``: each note's answer
    (LLM) or P(done) (decision model) in the results (default: the decision-model section's ``keep_per_note``, and
    true for the LLM). Returns ``(patients,
    metadata)``: ``patients`` is a list of ``{"patient_id", "review": {"assessments", "notice", "metadata"}}``, one
    assessment per item in order, each with the combined ``note_by_note`` block; see the module.
    """
    if engine not in ("llm", "decision_model"):
        raise ValueError("engine must be 'llm' or 'decision_model'")
    _check_items(recommendations)
    progress = progress_callback or (lambda _: None)
    from matchminer_ai.config import load_default_preset

    resolved = config or load_default_preset()
    prepared = _prepare(patients)
    if engine == "llm":
        settings = workup_note_llm_settings(resolved)
        identity = {"prompts_sha256": prompts_digest("llm"), "max_note_chars": settings["max_note_chars"],
                    "note_overlap_chars": settings["note_overlap_chars"], "min_yes_notes": settings["min_yes_notes"]}
    else:
        settings = workup_note_decision_settings(resolved)
        identity = decision_identity(settings)
    limits = _notes_settings(settings)
    units = [note_units(notes, *limits) for _, notes in prepared]
    results, metadata = [], {}
    if engine == "llm":
        questions = [(item, unit) for patient_units in units for unit in patient_units for item in recommendations]
        progress(f"Asking the LLM {len(questions)} note questions ({len(recommendations)} items × "
                 f"{sum(map(len, units))} notes or note parts)")
        answers, model_metadata = answer_note_questions_with_llm(
            questions, config=resolved,
            progress_callback=lambda done, total: progress(f"LLM: {done}/{total} note questions answered"))
        cursor = 0
        for (pid, notes), patient_units in zip(prepared, units):
            own = answers[cursor:cursor + len(patient_units) * len(recommendations)]
            cursor += len(own)
            assessments = []
            for i, item in enumerate(recommendations):
                item_answers = own[i::len(recommendations)]
                assessments.append(_assessment(i, item, combine_llm_answers(
                    patient_units, item_answers, min_yes_notes=settings["min_yes_notes"],
                    keep_per_note=True if keep_per_note is None else keep_per_note)))
            results.append({"patient_id": pid, "review": {
                "assessments": assessments, "notice": NOTICE_LLM,
                "metadata": {**_patient_metadata(METHOD_LLM, notes, patient_units, identity),
                             "requests": len(own), "failed_requests": sum(
                                 a is None or a.get("done") is None for a in own)}}})
        metadata = {**identity, "model_metadata": model_metadata}
    else:
        keep = settings["keep_per_note"] if keep_per_note is None else keep_per_note
        requests = [(unit, recommendations) for patient_units in units for unit in patient_units]
        progress(f"Loading the decision model ({settings['model_name']}"
                 + (f" with adapter {identity['adapter']}" if identity["adapter"] else "") + ")")
        scores, model_metadata = answer_note_questions_with_decision_model(
            requests, config=resolved,
            progress_callback=lambda done, total: progress(f"Decision model: {done}/{total} notes or note parts read"))
        cursor = 0
        for (pid, notes), patient_units in zip(prepared, units):
            own = scores[cursor:cursor + len(patient_units)]
            cursor += len(own)
            assessments = [_assessment(i, item, combine_decision_scores(
                patient_units, [row[i] for row in own], cutoffs=settings["cutoffs"], keep_per_note=keep))
                for i, item in enumerate(recommendations)]
            results.append({"patient_id": pid, "review": {
                "assessments": assessments, "notice": NOTICE_DECISION,
                "metadata": _patient_metadata(METHOD_DECISION, notes, patient_units, identity)}})
        metadata = {**model_metadata}
    check_cancelled()
    progress("Note-by-note workup review complete")
    return results, {**metadata, "engine": engine, "patients": len(prepared),
                     "units": sum(map(len, units))}


def review_patient_workup_note_by_note(
    notes,
    recommendations: list[dict],
    *,
    engine: str,
    config: Any = None,
    progress_callback: Callable[[str], None] | None = None,
) -> dict:
    """One patient's note-by-note workup review: ``{"assessments", "notice", "metadata"}`` (see
    :func:`review_workups_note_by_note`)."""
    results, metadata = review_workups_note_by_note(
        [{"patient_id": "patient", "notes": notes}], recommendations, engine=engine, config=config,
        progress_callback=progress_callback)
    review = results[0]["review"]
    review["metadata"].update({k: metadata[k] for k in ("input_tokens", "self_check", "model_metadata")
                               if k in metadata})
    return review


__all__ = [
    "ANSWER_SCHEMA", "CUTOFFS", "DECISION_DEFAULTS", "DECISION_SECTION", "LLM_DEFAULTS", "LLM_SECTION",
    "METHOD_DECISION", "METHOD_LLM", "METHODS", "NoteUnit", "answer_note_questions_with_decision_model",
    "answer_note_questions_with_llm", "combine_decision_scores", "combine_llm_answers", "decision_identity",
    "load_note_decision_model", "note_question", "note_state", "note_units", "parse_workup_note_answer",
    "prompts_digest", "review_patient_workup_note_by_note", "review_workups_note_by_note",
    "workup_note_decision_settings", "workup_note_llm_settings", "workup_note_messages",
]
