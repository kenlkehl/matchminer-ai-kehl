"""Is a proposed treatment one of a guideline space's treatment options? The decision model's check (no LLM).

The decision model (MatchEval-1226 with a treatment-check LoRA adapter, ``training.treatment_check``) answers the
LLM check's questions (:mod:`matchminer_ai.matching.treatment_check`) as probabilities read in one forward pass. One
state per check: the space (source, name, population, numbered options with their categories and conditions), the
patient summary and the proposal, after a condensed form of the LLM check's rules
(``decision.treatment_check.state.txt``). Its questions:

- ``vague``: is the proposal too vague to compare (no drug, regimen, drug class or type of local treatment)?
- ``on_clinical_trial``: does the proposal name a treatment and explicitly say it was given on a clinical trial?
- ``same_<n>``: is the proposal option n, or one of the choices it allows?
- ``partial_<n>``: with no option the same, does the proposal partly match option n (as one of the closest)?
- ``met_<n>``: for a matched option, does the summary show its own conditions hold (or does it state none)?
- ``not_met_<n>``: for a matched option, does the summary show one of its conditions does not hold?

Every use asks the trial question. The default adapter revision ``313a513755b369ee6b6d62f2ddeee050b7a76613`` was
trained on this revised question set. Older revisions ``31bbf56a8d6d943086741b00307a46b97b412d99`` and
``ec86d0f623a7d7abad569634ec0d069d631bdb52`` predate the trial target and are not compatible with this version.

The answers become the LLM check's answer shape (matches with ``fit`` and ``conditions``), and the verdict comes from
the same code rules (:func:`~matchminer_ai.matching.treatment_check.treatment_verdict`). The state and question texts
live here; training renders its examples with these functions. Research use: the verdict compares a proposal with
the listed options only and is a screening signal for review, not a judgment of care.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from matchminer_ai.cancellation import check_cancelled
from matchminer_ai.llm.prompts import load_prompt_text

from .treatment_check import HEADLINES, MAX_PROPOSAL_CHARS, _options, _source, _text, format_options, treatment_verdict

SECTION = "treatment_check_decision_model"
PROMPTS = {
    "state": "decision.treatment_check.state.txt",
    "vague": "decision.treatment_check.vague.txt",
    "on_clinical_trial": "decision.treatment_check.on_clinical_trial.txt",
    "same": "decision.treatment_check.same.txt",
    "partial": "decision.treatment_check.partial.txt",
    "met": "decision.treatment_check.conditions_met.txt",
    "not_met": "decision.treatment_check.conditions_not_met.txt",
}
FAMILIES = ("vague", "on_clinical_trial", "same", "partial", "met", "not_met")
CUTOFFS = {family: 0.5 for family in FAMILIES}
DEFAULTS = {"model_name": "ksg-dfci/MatchEval-1226", "revision": "6de6f5ece6c2ef387f1076a80066d23335fd46f0",
            "adapter": "ksg-dfci/MatchEval-TreatmentCheck-LoRA-1226",
            "adapter_revision": "313a513755b369ee6b6d62f2ddeee050b7a76613", "backend": "transformers", "device": "auto", "dtype": "auto",
            "token_budget": 65536, "batch_size": 16, "set_size": None, "compile": False, "self_check": "error",
            "cutoffs": CUTOFFS}
_LOCK = threading.Lock()  # one batch on the decision model at a time (jobs run in threads)


def _prompt(key: str) -> str:
    return load_prompt_text(PROMPTS[key]).strip()


def prompts_digest() -> str:
    """SHA-256 of the state and question texts: part of a result's provenance and of training data's identity."""
    return hashlib.sha256("\x00".join(_prompt(k) for k in PROMPTS).encode()).hexdigest()


def _fill(template: str, **values: str) -> str:
    """Replace ``{name}`` fields one by one, so braces in the space, summary or proposal stay literal."""
    for name, value in values.items():
        template = template.replace("{" + name + "}", value)
    return template


def check_state(space: Mapping[str, Any], proposal: str, patient_summary: str | None = None) -> str:
    """One check's state: the rules, the space and its numbered options, the summary and the proposal."""
    proposal = (proposal or "").strip()
    if not proposal:
        raise ValueError("Enter a proposed treatment.")
    if len(proposal) > MAX_PROPOSAL_CHARS:
        raise ValueError(f"Keep the proposed treatment under {MAX_PROPOSAL_CHARS} characters.")
    options = _options(space)
    # The proposal last: the other fields may contain braces, and the proposal is filled once.
    return _fill(_prompt("state"), source=_source(space), space_name=_text(space.get("name")) or "Unnamed space",
                 population=str(space.get("clinical_space_summary") or "").strip() or "Not stated.",
                 option_count=str(len(options)), options=format_options(options),
                 patient_summary=(patient_summary or "").strip() or "Not supplied.", proposal=proposal)


def check_questions(space: Mapping[str, Any]) -> dict[str, str]:
    """Every question of a check: the global targets, then each option's four questions (from 1)."""
    questions = {"vague": _prompt("vague"), "on_clinical_trial": _prompt("on_clinical_trial")}
    for family in FAMILIES[2:]:
        template = _prompt(family)
        for number, option in enumerate(_options(space), 1):
            questions[f"{family}_{number}"] = _fill(template, number=str(number),
                                                    name=option["name"] or "Unnamed option")
    return questions


def answer_labels(answer: Mapping[str, Any], option_count: int) -> dict[str, str]:
    """The yes/no label of each question an LLM answer settles (training's targets).

    ``vague`` and ``on_clinical_trial`` always; ``same_<n>`` for every option; ``partial_<n>`` only when no option is
    the same (the LLM then reports the closest partial matches, so an unreported option is no); ``met_<n>`` and
    ``not_met_<n>`` only for matched options (the LLM checks conditions for those only). The trial field is required:
    stale answers are not silently given a negative label.
    """
    yes = {True: "yes", False: "no"}
    matches = {m["index"]: m for m in answer["matches"]}
    same = {i for i, m in matches.items() if m["fit"] == "same"}
    labels = {"vague": yes[bool(answer["proposal_too_vague"])],
              "on_clinical_trial": yes[bool(answer["on_clinical_trial"])]}
    for n in range(1, option_count + 1):
        labels[f"same_{n}"] = yes[n in same]
        if not same:
            labels[f"partial_{n}"] = yes[n in matches and matches[n]["fit"] == "partial"]
        if n in matches:
            labels[f"met_{n}"] = yes[matches[n]["conditions"] in ("met", "none")]
            labels[f"not_met_{n}"] = yes[matches[n]["conditions"] == "not_met"]
    return labels


def decision_answer(scores: Mapping[str, float], option_count: int,
                    cutoffs: Mapping[str, float] | None = None) -> dict[str, Any]:
    """The LLM check's answer shape from the questions' P(yes): ``proposal_too_vague``,
    ``on_clinical_trial`` and ``matches`` (the options read as the same, or with none the same, those read as partly
    matching; each with ``conditions`` ``met``, ``not_met`` or ``unclear``), closest first."""
    cut = {**CUTOFFS, **dict(cutoffs or {})}
    on_trial = scores["on_clinical_trial"] >= cut["on_clinical_trial"]
    if scores["vague"] >= cut["vague"]:
        # The LLM answer contract makes these mutually exclusive: a trial-positive proposal names a treatment.
        return {"proposal_too_vague": True, "on_clinical_trial": False, "matches": []}
    same = [n for n in range(1, option_count + 1) if scores[f"same_{n}"] >= cut["same"]]
    if same:
        chosen, fit, key = same, "same", "same"
    else:
        chosen = [n for n in range(1, option_count + 1) if scores[f"partial_{n}"] >= cut["partial"]]
        fit, key = "partial", "partial"
    matches = []
    for n in sorted(chosen, key=lambda n: -scores[f"{key}_{n}"]):
        conditions = ("met" if scores[f"met_{n}"] >= cut["met"] else
                      "not_met" if scores[f"not_met_{n}"] >= cut["not_met"] else "unclear")
        matches.append({"index": n, "fit": fit, "conditions": conditions})
    return {"proposal_too_vague": False, "on_clinical_trial": on_trial, "matches": matches}


def treatment_check_settings(config: Any = None) -> dict[str, Any]:
    """The ``treatment_check_decision_model`` section over :data:`DEFAULTS`."""
    if config is None:
        from matchminer_ai.config import load_default_preset
        config = load_default_preset()
    section = dict(config.raw.get(SECTION) or {})
    settings = {**DEFAULTS, **section, "cutoffs": {**CUTOFFS, **dict(section.get("cutoffs") or {})}}
    if settings["backend"] != "transformers":
        raise ValueError(f"Unknown {SECTION}.backend {settings['backend']!r}; use 'transformers'")
    if not Path(str(settings["model_name"])).expanduser().is_dir() and not settings.get("revision"):
        raise ValueError(f"{SECTION}.revision must pin a Hub model's commit (its own code runs); or give a local "
                         "checkpoint directory")
    adapter = settings.get("adapter")
    if adapter and not Path(str(adapter)).expanduser().is_dir() and not settings.get("adapter_revision"):
        raise ValueError(f"{SECTION}.adapter_revision must pin a Hub adapter's commit; or give a local adapter "
                         "directory")
    if not all(isinstance(settings["cutoffs"][k], (int, float)) and 0 <= settings["cutoffs"][k] <= 1 for k in CUTOFFS):
        raise ValueError(f"{SECTION}.cutoffs must be probabilities")
    return settings


def identity(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Path-free provenance of the model, adapter, questions and cutoffs."""
    from matchminer_ai.patients.workup_notes import _adapter_fingerprint

    def name(value):
        return Path(str(value)).expanduser().name if Path(str(value)).expanduser().is_dir() else str(value)

    local = Path(str(settings["model_name"])).expanduser().is_dir()
    adapter = settings.get("adapter")
    return {"model_name": name(settings["model_name"]), "revision": None if local else settings["revision"],
            "adapter": name(adapter) if adapter else None, "adapter_fingerprint": _adapter_fingerprint(settings),
            "prompts_sha256": prompts_digest(), "set_size": settings["set_size"],
            "cutoffs": dict(settings["cutoffs"])}


def answer_states(
    calls: Sequence[tuple[str, Mapping[str, str]]],
    *,
    config: Any = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    """P(yes) of each named question of each ``(state, {name: question})`` call, in order, and the metadata."""
    from matchminer_ai.patients.workup_notes import load_note_decision_model

    settings = treatment_check_settings(config)
    model = load_note_decision_model(settings)
    requests = [(state, {k: {"type": "noul", "instructions": q} for k, q in questions.items()})
                for state, questions in calls]
    out, tokens = [], 0
    batch = max(1, int(settings["batch_size"]))
    with _LOCK:
        for start in range(0, len(requests), batch):
            check_cancelled()
            for answer in model.system_one_batch(requests[start:start + batch], set_size=settings["set_size"]):
                out.append({k: float(v["noul"]) for k, v in answer["answers"].items()})
                tokens += int(answer["usage"]["input_tokens"])
            if progress_callback is not None:
                progress_callback(min(start + batch, len(requests)), len(requests))
    return out, {**identity(settings), "requests": len(requests), "input_tokens": tokens,
                 "self_check": getattr(model, "mmai_self_check", None)}


def check_proposed_treatments_with_decision_model(
    requests: Sequence[Mapping[str, Any]],
    *,
    config: Any = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The treatment check with the decision model, for many checks at once.

    ``requests``: mappings with ``space`` (a guideline catalog record: ``name``, ``clinical_space_summary``,
    ``treatment_options``, ``source``), ``proposal`` and optional ``patient_summary``, as for
    :func:`~matchminer_ai.matching.treatment_check.check_proposed_treatments_with_llm`. Returns one result per request,
    in order: ``verdict`` (one of ``VERDICTS``), ``headline``, ``proposal``, ``proposal_too_vague``,
    ``on_clinical_trial``, ``matches`` (each ``index``, ``option``, ``fit``, ``conditions`` and the P(yes) behind
    them; closest first), ``p_too_vague``, ``p_on_clinical_trial`` and ``scores`` (every question's P(yes)); and the
    metadata. Every check asks the trial question and therefore requires an adapter trained on the revised labels."""
    settings = treatment_check_settings(config)
    calls, options = [], []
    for request in requests:
        options.append(_options(request["space"]))
        calls.append((check_state(request["space"], request["proposal"], request.get("patient_summary")),
                      check_questions(request["space"])))
    scores, metadata = answer_states(calls, config=config, progress_callback=progress_callback)
    results = []
    for request, opts, s in zip(requests, options, scores):
        answer = decision_answer(s, len(opts), settings["cutoffs"])
        verdict = treatment_verdict(answer, opts)
        results.append({
            "verdict": verdict, "headline": HEADLINES[verdict], "proposal": str(request["proposal"]).strip(),
            "proposal_too_vague": answer["proposal_too_vague"], "p_too_vague": s["vague"],
            "on_clinical_trial": answer["on_clinical_trial"], "p_on_clinical_trial": s["on_clinical_trial"],
            "matches": [{**m, "option": opts[m["index"] - 1], "p_same": s[f"same_{m['index']}"],
                         "p_partial": s[f"partial_{m['index']}"], "p_conditions_met": s[f"met_{m['index']}"],
                         "p_conditions_not_met": s[f"not_met_{m['index']}"]} for m in answer["matches"]],
            "scores": s,
        })
    return results, metadata


__all__ = [
    "FAMILIES",
    "SECTION",
    "answer_labels",
    "check_proposed_treatments_with_decision_model",
    "check_questions",
    "check_state",
    "decision_answer",
    "prompts_digest",
    "treatment_check_settings",
]
