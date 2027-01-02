"""Is a proposed treatment one of a guideline space's treatment options? An LLM check.

For one guideline space (an NCCN, PDQ or DFCI Pathways catalog record: its name, population and
``treatment_options``), a treatment proposed in free text and, optionally, the patient summary, one request
(prompts ``guideline.treatment_check.system.txt`` and ``.user.txt``; preset section ``guideline_treatment_check``)
asks the LLM which listed options the proposal corresponds to, each ``same`` (the option or one of the choices it
allows) or ``partial`` (a shared main component, with what differs), and whether each matched option's own
conditions hold for the patient (``met``, ``not_met``, ``unclear`` or ``none``). The answer is validated in code and
asked again with the validation error, up to ``max_attempts``. The verdict comes from the answer, in code:

- ``listed`` when ``on_clinical_trial`` is true: a named treatment explicitly given on a clinical trial always
  counts as listed, even without a matching option;
- ``too_vague``: the proposal names no drug, regimen, drug class or type of local treatment;
- ``listed``: a ``same`` match whose conditions are met or that has none;
- ``listed_conditions_unclear``: a ``same`` match whose conditions the summary does not settle (and none met);
- ``listed_conditions_not_met``: ``same`` matches only under conditions the summary shows do not hold;
- ``off_pathway_only``: every ``same`` match is a regimen chosen off pathway (DFCI Pathways' ``Chosen off pathway``
  category), not a pathway regimen;
- ``partly_listed``: only ``partial`` matches;
- ``not_listed``: no listed option corresponds to the proposal.

``same`` matches in other categories decide first, so an on-pathway match outranks an off-pathway one. An option
naming systemic therapy as a category accepts any systemic anticancer treatment as a ``same`` match, subject to its
conditions. Except for the explicit trial-administration rule, the check compares with the listed options only: it
does not judge whether the treatment is good care, and the space's own population (it was chosen for the patient) is
not re-checked. The space, the summary and the proposal go to the configured endpoint.
"""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from matchminer_ai._metadata import package_metadata
from matchminer_ai.config import config_snapshot, load_default_preset
from matchminer_ai.llm.backends import build_llm_runtime_config, get_llm_backend
from matchminer_ai.llm.prompts import load_prompt_text
from matchminer_ai.llm.reasoning import reasoning_system_prompt
from matchminer_ai.llm.request_queue import RequestQueue
from matchminer_ai.llm.structured import parse_model_json

if TYPE_CHECKING:
    from matchminer_ai.config import MMAIConfig

SECTION = "guideline_treatment_check"
SYSTEM_PROMPT = "guideline.treatment_check.system.txt"
USER_PROMPT = "guideline.treatment_check.user.txt"
MAX_PROPOSAL_CHARS = 2000
OFF_PATHWAY = "Chosen off pathway"
FITS = ("same", "partial")
CONDITIONS = ("met", "not_met", "unclear", "none")
VERDICTS = ("listed", "listed_conditions_unclear", "listed_conditions_not_met", "off_pathway_only", "partly_listed",
            "not_listed", "too_vague")
HEADLINES = {
    "listed": "One of this space's treatment options",
    "listed_conditions_unclear": "One of this space's treatment options, if its conditions hold (the summary does "
                                 "not settle them)",
    "listed_conditions_not_met": "Listed in this space, but under conditions the summary shows this patient does not "
                                 "meet",
    "off_pathway_only": "Not a pathway regimen here: listed only among regimens chosen off pathway",
    "partly_listed": "Partly matches this space's treatment options",
    "not_listed": "Not one of this space's treatment options",
    "too_vague": "Too vague to compare with this space's treatment options",
}
_LLM_KEYS = {"local", "remote", "reasoning_parser", "sampling_profile", "reasoning_effort"}
_STRING = {"type": "string"}
ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["proposal_components", "proposal_too_vague", "on_clinical_trial", "matches", "reason"],
    "properties": {
        "proposal_components": {"type": "array", "items": _STRING},
        "proposal_too_vague": {"type": "boolean"},
        "on_clinical_trial": {"type": "boolean"},
        "matches": {"type": "array", "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["index", "fit", "differences", "conditions", "conditions_note"],
            "properties": {
                "index": {"type": "integer"},
                "fit": {"type": "string", "enum": list(FITS)},
                "differences": _STRING,
                "conditions": {"type": "string", "enum": list(CONDITIONS)},
                "conditions_note": _STRING,
            },
        }},
        "reason": _STRING,
    },
}


def _text(value) -> str:
    return " ".join(str(value or "").split())


def _options(space: Mapping[str, Any]) -> list[dict]:
    options = space.get("treatment_options") or []
    if not options:
        raise ValueError("This guideline space lists no treatment options.")
    return [{"name": _text(o.get("name")), "category": _text(o.get("category")),
             "conditions": _text(o.get("conditions"))} for o in options]


def _source(space: Mapping[str, Any]) -> str:
    source = space.get("source") or {}
    name = _text(source.get("label") or source.get("title")) or "Not stated"
    version = _text(source.get("version"))
    return f"{name} ({version})" if version else name


def format_options(options: Sequence[Mapping[str, Any]]) -> str:
    """The numbered options as the check shows them: ``[n] name`` with its category and conditions."""
    lines = []
    for number, option in enumerate(options, 1):
        lines.append(f"[{number}] {option['name'] or 'Unnamed option'}")
        lines.append(f"    Category: {option['category'] or 'Not stated'}")
        lines.append(f"    Conditions: {option['conditions'] or 'None stated'}")
    return "\n".join(lines)


def treatment_check_messages(space: Mapping[str, Any], proposal: str,
                             patient_summary: str | None = None) -> list[dict[str, str]]:
    """The check's chat messages: the system prompt, then the space, its numbered options, the summary and the
    proposal (``guideline.treatment_check.user.txt``)."""
    proposal = (proposal or "").strip()
    if not proposal:
        raise ValueError("Enter a proposed treatment.")
    if len(proposal) > MAX_PROPOSAL_CHARS:
        raise ValueError(f"Keep the proposed treatment under {MAX_PROPOSAL_CHARS} characters.")
    options = _options(space)
    values = {
        "source": _source(space),
        "space_name": _text(space.get("name")) or "Unnamed space",
        "population": (str(space.get("clinical_space_summary") or "").strip() or "Not stated."),
        "option_count": str(len(options)),
        "options": format_options(options),
        "patient_summary": (patient_summary or "").strip() or "Not supplied.",
        "proposal": proposal,
    }
    # One pass over the template, so braces in the space, summary or proposal are never read as fields.
    template, out = load_prompt_text(USER_PROMPT), []
    rest = template
    while "{" in rest:
        head, _, tail = rest.partition("{")
        name, closed, after = tail.partition("}")
        out.append(head)
        out.append(values[name] if closed and name in values else "{" + name + closed)
        rest = after
    return [{"role": "system", "content": load_prompt_text(SYSTEM_PROMPT)},
            {"role": "user", "content": "".join(out) + rest}]


def parse_treatment_check(text: str, option_count: int, finish_reason: str = "stop") -> dict[str, Any]:
    """The validated answer (``ANSWER_SCHEMA``); raises ValueError naming what is wrong."""
    if finish_reason == "length":
        raise ValueError("the answer was cut off at the output limit")
    try:
        answer, _ = parse_model_json(text)
    except Exception as exc:  # json.JSONDecodeError and the parser's own errors
        raise ValueError(f"the answer is not one JSON object ({exc})") from None
    if not isinstance(answer, dict):
        raise ValueError("the answer is not one JSON object")
    missing = [k for k in ANSWER_SCHEMA["required"] if k not in answer]
    if missing:
        raise ValueError(f"the answer lacks {', '.join(missing)}")
    components = answer["proposal_components"]
    if not isinstance(components, list) or not all(isinstance(c, str) for c in components):
        raise ValueError("proposal_components must be a list of strings")
    if not isinstance(answer["proposal_too_vague"], bool):
        raise ValueError("proposal_too_vague must be true or false")
    if not isinstance(answer["on_clinical_trial"], bool):
        raise ValueError("on_clinical_trial must be true or false")
    if answer["on_clinical_trial"] and not any(c.strip() for c in components):
        raise ValueError("on_clinical_trial requires a named drug or regimen in proposal_components")
    if answer["on_clinical_trial"] and answer["proposal_too_vague"]:
        raise ValueError("a named treatment given on a clinical trial is not too vague")
    if not isinstance(answer["reason"], str) or not answer["reason"].strip():
        raise ValueError("give a reason")
    if not isinstance(answer["matches"], list):
        raise ValueError("matches must be a list")
    matches, seen = [], set()
    for match in answer["matches"]:
        if not isinstance(match, dict):
            raise ValueError("each match must be an object")
        index = match.get("index")
        if type(index) is not int or not 1 <= index <= option_count:
            raise ValueError(f"match index {index!r} is not an option number (1 to {option_count})")
        if index in seen:
            raise ValueError(f"option {index} is matched twice; give each option once")
        seen.add(index)
        fit, conditions = match.get("fit"), match.get("conditions")
        if fit not in FITS:
            raise ValueError(f"option {index}: fit must be one of {', '.join(FITS)}")
        if conditions not in CONDITIONS:
            raise ValueError(f"option {index}: conditions must be one of {', '.join(CONDITIONS)}")
        differences = str(match.get("differences") or "").strip()
        note = str(match.get("conditions_note") or "").strip()
        if fit == "partial" and not differences:
            raise ValueError(f"option {index} is a partial match: say what differs")
        if conditions in ("not_met", "unclear") and not note:
            raise ValueError(f"option {index}: say which condition is {conditions.replace('_', ' ')}")
        matches.append({"index": index, "fit": fit, "differences": differences if fit == "partial" else "",
                        "conditions": conditions, "conditions_note": note})
    if answer["proposal_too_vague"] and matches:
        raise ValueError("a proposal that matches an option is not too vague: set proposal_too_vague to false, or "
                         "leave matches empty")
    return {"proposal_components": [c.strip() for c in components if c.strip()],
            "proposal_too_vague": answer["proposal_too_vague"],
            "on_clinical_trial": answer["on_clinical_trial"], "matches": matches,
            "reason": answer["reason"].strip()}


def treatment_verdict(answer: Mapping[str, Any], options: list[Mapping[str, Any]]) -> str:
    """The verdict (see the module) from a validated answer and the space's options."""
    # Current LLM and decision-model answers always carry the flag; older direct callers may omit it.
    if answer.get("on_clinical_trial", False):
        return "listed"
    if answer["proposal_too_vague"]:
        return "too_vague"
    same = [m for m in answer["matches"] if m["fit"] == "same"]
    listed = [m for m in same if _text(options[m["index"] - 1].get("category")) != OFF_PATHWAY]
    if listed:
        held = {m["conditions"] for m in listed}
        if held & {"met", "none"}:
            return "listed"
        return "listed_conditions_unclear" if "unclear" in held else "listed_conditions_not_met"
    if same:
        return "off_pathway_only"
    return "partly_listed" if answer["matches"] else "not_listed"


def _runtime(config: "MMAIConfig") -> tuple[dict[str, Any], dict[str, Any]]:
    settings = deepcopy(dict(config.raw.get(SECTION) or {}))
    if not settings:
        raise ValueError(f"Config is missing '{SECTION}' settings.")
    runtime = build_llm_runtime_config(SECTION, {k: v for k, v in settings.items() if k in _LLM_KEYS},
                                       config=config)
    structured = bool(settings.get("structured_outputs", True)) and runtime["backend_mode"] == "remote"
    if structured:
        runtime["remote"]["request_params"]["response_format"] = {
            "type": "json_schema", "json_schema": {"name": "treatment_check", "strict": True, "schema": ANSWER_SCHEMA}}
    return runtime, {"max_attempts": max(1, int(settings.get("max_attempts", 3))), "structured": structured}


def check_proposed_treatment_with_llm(
    space: Mapping[str, Any],
    proposal: str,
    *,
    patient_summary: str | None = None,
    config: "MMAIConfig | None" = None,
    return_metadata: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
    """Check whether ``proposal`` is one of ``space``'s treatment options (see the module).

    Parameters
    ----------
    space : mapping
        A guideline catalog record as ``load_guideline_catalog`` or the dashboard returns it: ``name``,
        ``clinical_space_summary``, ``treatment_options`` (each ``name``, ``category``, ``conditions``) and
        ``source`` (``title`` or ``label``, ``version``).
    proposal : str
        The proposed treatment in free text (a regimen, drugs, a local treatment; at most 2,000 characters).
    patient_summary : str, optional
        The patient summary, for the matched options' own conditions; without it they are ``unclear``.
    config : MMAIConfig, optional
        ``guideline_treatment_check`` (model, sampling profile, structured outputs, attempts) and ``remote``. The
        default preset when omitted. With ``debug_mode`` the last attempt's answer text and reasoning are returned.
    return_metadata : bool, default False
        Also return the package metadata, config snapshot and the endpoint's model metadata.

    Returns
    -------
    dict
        ``verdict`` (one of ``VERDICTS``; None when no attempt validated), ``headline``, ``proposal``,
        ``proposal_components``, ``proposal_too_vague``, ``on_clinical_trial``, ``matches`` (each ``index``,
        ``option`` with the option's ``name``, ``category`` and ``conditions``, ``fit``, ``differences``,
        ``conditions``, ``conditions_note``; closest first), ``reason``, ``finish_reason``, ``attempts`` and
        ``parse_status`` (``parsed`` or
        ``parse_failed: <the last validation error>``); with ``debug_mode`` also ``answer_text`` and
        ``reasoning_text``.
    """
    resolved = config or load_default_preset()
    messages = treatment_check_messages(space, proposal, patient_summary)
    options = _options(space)
    runtime, settings = _runtime(resolved)
    header = reasoning_system_prompt(runtime.get("model_name"))
    if header:
        messages = [{"role": "system", "content": f"{header}\n\n{messages[0]['content']}"}, messages[1]]
    queue = RequestQueue(get_llm_backend(resolved), {None: runtime}, chunk_size=1, chunks_in_flight=1,
                         model_metadata_cache_dir=resolved.model_metadata_cache_dir)
    state: dict[str, Any] = {}

    def record(attempt, answer, reasoning, finish_reason, provenance):
        finish = str(finish_reason or "stop")
        state.update(attempts=attempt, answer_text=str(answer or ""), reasoning_text=str(reasoning or ""),
                     finish_reason=finish, response_metadata=dict(provenance or {}))
        try:
            state.update(parsed=parse_treatment_check(str(answer or ""), len(options), finish), error=None)
        except ValueError as exc:
            state.update(parsed=None, error=str(exc))
            if attempt < settings["max_attempts"]:
                queue.add(attempt + 1, messages + [{"role": "user", "content": (
                    f"The preceding attempt failed validation: {exc}. Return a complete replacement JSON object "
                    "following the original instructions.")}])

    queue.add(1, messages)
    model_metadata = dict(queue.run(record))
    result = _result(proposal, options, state, debug=resolved.debug_mode)
    if return_metadata:
        return result, {"package": package_metadata(), "config_snapshot": config_snapshot(resolved),
                        "model_metadata": {"check_proposed_treatment_with_llm": {
                            **model_metadata, "structured_outputs": settings["structured"]}}}
    return result


def _result(proposal: str, options: list[dict], state: Mapping[str, Any], *, debug: bool) -> dict[str, Any]:
    """One check's result from its last attempt's ``state`` (parsed answer or error, attempts, finish reason)."""
    parsed = state.get("parsed")
    verdict = treatment_verdict(parsed, options) if parsed else None
    result: dict[str, Any] = {
        "verdict": verdict,
        "headline": HEADLINES[verdict] if verdict else "The LLM's answer could not be read",
        "proposal": proposal.strip(),
        "proposal_components": parsed["proposal_components"] if parsed else [],
        "proposal_too_vague": parsed["proposal_too_vague"] if parsed else None,
        "on_clinical_trial": parsed["on_clinical_trial"] if parsed else None,
        "matches": [{**m, "option": options[m["index"] - 1]} for m in parsed["matches"]] if parsed else [],
        "reason": parsed["reason"] if parsed else "",
        "finish_reason": state.get("finish_reason", ""),
        "attempts": int(state.get("attempts", 0)),
        "parse_status": "parsed" if parsed else f"parse_failed: {state.get('error')}",
    }
    if debug:
        result.update(answer_text=state.get("answer_text", ""), reasoning_text=state.get("reasoning_text", ""),
                      response_metadata=dict(state.get("response_metadata") or {}))
    return result


def check_proposed_treatments_with_llm(
    requests: Sequence[Mapping[str, Any]],
    *,
    config: "MMAIConfig | None" = None,
    max_concurrent_requests: int = 64,
    on_result: Callable[[int, dict[str, Any]], None] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    dispatch_before: float | None = None,
) -> tuple[list[dict[str, Any] | None], dict[str, Any]]:
    """:func:`check_proposed_treatment_with_llm` for many checks at once (the same messages, validation, retries
    and verdicts), with up to ``max_concurrent_requests`` in flight, or the server registry's ceilings added up
    (``remote.server_urls_file``) when that is more.

    ``requests``: mappings with ``space``, ``proposal`` and optional ``patient_summary``. Returns one result per
    request, in order, and the model metadata. ``on_result(index, result)`` runs as each check settles (one at a time),
    for callers that write as they go; with ``debug_mode`` the results keep the answer text and reasoning. With
    ``dispatch_before`` (a Unix timestamp), requests left at the deadline drain only if already accepted; their
    results stay ``None`` and the metadata reports ``completed`` and ``undispatched`` counts.
    """
    resolved = config or load_default_preset()
    runtime, settings = _runtime(resolved)
    header = reasoning_system_prompt(runtime.get("model_name"))
    queue = RequestQueue(get_llm_backend(resolved), {None: runtime}, chunk_size=max(1, int(max_concurrent_requests)),
                         chunks_in_flight=1, model_metadata_cache_dir=resolved.model_metadata_cache_dir,
                         dispatch_before=dispatch_before)
    messages, options = [], []
    for index, request in enumerate(requests):
        m = treatment_check_messages(request["space"], request["proposal"], request.get("patient_summary"))
        if header:
            m = [{"role": "system", "content": f"{header}\n\n{m[0]['content']}"}, m[1]]
        messages.append(m)
        options.append(_options(request["space"]))
        queue.add((index, 1), m)
    results: list[dict[str, Any] | None] = [None] * len(requests)
    settled = [0]

    def record(key, answer, reasoning, finish_reason, provenance):
        index, attempt = key
        finish = str(finish_reason or "stop")
        state = dict(attempts=attempt, answer_text=str(answer or ""), reasoning_text=str(reasoning or ""),
                     finish_reason=finish, response_metadata=dict(provenance or {}))
        try:
            state.update(parsed=parse_treatment_check(str(answer or ""), len(options[index]), finish), error=None)
        except ValueError as exc:
            state.update(parsed=None, error=str(exc))
            if attempt < settings["max_attempts"]:
                queue.add((index, attempt + 1), messages[index] + [{"role": "user", "content": (
                    f"The preceding attempt failed validation: {exc}. Return a complete replacement JSON object "
                    "following the original instructions.")}])
                return
        results[index] = _result(requests[index]["proposal"], options[index], state, debug=resolved.debug_mode)
        settled[0] += 1
        if on_result is not None:
            on_result(index, results[index])

    def progress():
        if progress_callback is not None:
            progress_callback(settled[0], len(requests))

    metadata = dict(queue.run(record, progress)) if requests else {}
    return results, {**metadata, "structured_outputs": settings["structured"], "requests": len(requests),
                     "completed": settled[0], "undispatched": sum(result is None for result in results)}


__all__ = [
    "ANSWER_SCHEMA",
    "HEADLINES",
    "SECTION",
    "VERDICTS",
    "check_proposed_treatment_with_llm",
    "check_proposed_treatments_with_llm",
    "format_options",
    "parse_treatment_check",
    "treatment_check_messages",
    "treatment_verdict",
]
