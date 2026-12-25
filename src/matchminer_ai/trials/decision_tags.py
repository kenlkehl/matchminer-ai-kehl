"""Trial screening and criteria-line tags with the decision model (no LLM).

The decision model (MatchEval-1226 with the ``ksg-dfci`` trial-tags LoRA adapter, ``training.trial_tags``) answers
the questions two LLM steps of cohort extraction ask, as probabilities read in one forward pass:

- **Screen** (``cohort_screen.screen_trials``): does a trial evaluate a cancer treatment? One state per trial document
  (a ClinicalTrials.gov listing as :func:`~matchminer_ai.trials.cohort_workflow.ctgov_trial_text` builds it, or a
  protocol's text) with one question.
- **Criteria tags** (``cohort_boilerplate.remove_boilerplate_criteria``): is each line of a cohort's eligibility
  criteria an exclusion (else inclusion) criterion, and is it boilerplate (else key)? One state per cohort (its name
  and numbered criteria, as :func:`~matchminer_ai.trials.cohort_boilerplate.number_criteria` shows them, with the two
  definitions) and two questions per line.

The adapter learned the LLM steps' answers on the synthetic training run's trials (Nemotron 3.5 Super labels). The
state and question texts live here, in ``decision.trial_screen.*`` and ``decision.criteria_tags.*``; training renders
its examples with these functions. Research use: the answers are screening signals for human review.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from matchminer_ai.cancellation import check_cancelled
from matchminer_ai.llm.prompts import load_prompt_text

from .cohort_boilerplate import number_criteria, split_criteria

SECTION = "trial_tags_decision_model"
PROMPTS = {
    "screen_state": "decision.trial_screen.state.txt",
    "screen": "decision.trial_screen.question.txt",
    "criteria_state": "decision.criteria_tags.state.txt",
    "exclusion": "decision.criteria_tags.exclusion.txt",
    "boilerplate": "decision.criteria_tags.boilerplate.txt",
}
CUTOFFS = {"cancer_treatment_trial": 0.5, "exclusion": 0.5, "boilerplate": 0.5}
DEFAULTS = {"model_name": "ksg-dfci/MatchEval-1226", "revision": "6de6f5ece6c2ef387f1076a80066d23335fd46f0",
            "adapter": None, "adapter_revision": None, "backend": "transformers", "device": "auto", "dtype": "auto",
            "token_budget": 65536, "batch_size": 32, "set_size": None, "compile": False, "self_check": "error",
            "cutoffs": CUTOFFS}
_LOCK = threading.Lock()  # one batch on the decision model at a time (jobs run in threads)


def _prompt(key: str) -> str:
    return load_prompt_text(PROMPTS[key]).strip()


def prompts_digest() -> str:
    """SHA-256 of the state and question texts: part of a result's provenance and of training data's identity."""
    return hashlib.sha256("\x00".join(_prompt(k) for k in PROMPTS).encode()).hexdigest()


def _fill(template: str, **values: str) -> str:
    """Replace ``{name}`` fields one by one, so braces in the trial's own text stay literal."""
    for name, value in values.items():
        template = template.replace("{" + name + "}", value)
    return template


# --------------------------------------------------------------------------- #
# states and questions (the training examples use these too)
# --------------------------------------------------------------------------- #

def screen_state(trial_text: str) -> str:
    """The screen's state: one trial document."""
    return _fill(_prompt("screen_state"), trial_text=str(trial_text or "").strip())


def screen_question() -> str:
    """Does the trial evaluate a cancer treatment? (yes = a cancer treatment trial)."""
    return _prompt("screen")


def criteria_state(cohort_name: str, items: Sequence[tuple[str, str]]) -> str:
    """A cohort's state: its name and its items (``split_criteria``'s (heading, line) pairs) numbered from 1."""
    return _fill(_prompt("criteria_state"), cohort_name=str(cohort_name or "").strip(),
                 eligibility_criteria=number_criteria(list(items)))


def exclusion_question(number: int, item: str) -> str:
    """Is item ``number`` (from 1) an exclusion criterion? (yes = exclusion, no = inclusion)."""
    return _fill(_prompt("exclusion"), number=str(int(number)), item=str(item).strip())


def boilerplate_question(number: int, item: str) -> str:
    """Is item ``number`` (from 1) boilerplate? (yes = boilerplate, no = a key criterion)."""
    return _fill(_prompt("boilerplate"), number=str(int(number)), item=str(item).strip())


def criteria_questions(items: Sequence[tuple[str, str]]) -> dict[str, str]:
    """Both questions of every item, named ``exclusion_<n>`` and ``boilerplate_<n>`` (n from 1)."""
    out = {}
    for n, (_, line) in enumerate(items, 1):
        out[f"exclusion_{n}"] = exclusion_question(n, line)
        out[f"boilerplate_{n}"] = boilerplate_question(n, line)
    return out


# --------------------------------------------------------------------------- #
# the model
# --------------------------------------------------------------------------- #

def trial_tags_settings(config: Any = None) -> dict[str, Any]:
    """The ``trial_tags_decision_model`` section over :data:`DEFAULTS`."""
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
            "prompts_sha256": prompts_digest(), "set_size": settings["set_size"], "cutoffs": dict(settings["cutoffs"])}


def answer_states(
    calls: Sequence[tuple[str, Mapping[str, str]]],
    *,
    config: Any = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    """P(yes) of each named question of each ``(state, {name: question})`` call, in order, and the metadata."""
    from matchminer_ai.patients.workup_notes import load_note_decision_model

    settings = trial_tags_settings(config)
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


def screen_trials_with_decision_model(
    trial_texts: Sequence[str], *, config: Any = None, progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """For each trial document: ``p_cancer_treatment_trial`` and ``cancer_treatment_trial`` ("yes" at or above the
    cutoff, else "no"), in order, and the metadata."""
    settings = trial_tags_settings(config)
    cutoff = settings["cutoffs"]["cancer_treatment_trial"]
    scores, metadata = answer_states([(screen_state(t), {"screen": screen_question()}) for t in trial_texts],
                                     config=config, progress_callback=progress_callback)
    return [{"p_cancer_treatment_trial": s["screen"], "cancer_treatment_trial": "yes" if s["screen"] >= cutoff else "no"}
            for s in scores], metadata


def tag_criteria_with_decision_model(
    cohorts: Sequence[tuple[str, str]], *, config: Any = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """For each ``(cohort_name, eligibility_criteria)``: its items (``split_criteria``), each with number, heading,
    text, ``p_exclusion``, ``p_boilerplate`` and the tags at the cutoffs (``criterion_type`` "exclusion" or
    "inclusion", ``boilerplate`` True or False), in order, and the metadata."""
    settings = trial_tags_settings(config)
    cut = settings["cutoffs"]
    items = [split_criteria(str(criteria or "")) for _, criteria in cohorts]
    calls = [(criteria_state(name, its), criteria_questions(its)) for (name, _), its in zip(cohorts, items) if its]
    scores, metadata = answer_states(calls, config=config, progress_callback=progress_callback)
    out, it = [], iter(scores)
    for its in items:
        s = next(it) if its else {}
        out.append([{"number": n, "heading": heading, "text": line, "p_exclusion": s[f"exclusion_{n}"],
                     "p_boilerplate": s[f"boilerplate_{n}"],
                     "criterion_type": "exclusion" if s[f"exclusion_{n}"] >= cut["exclusion"] else "inclusion",
                     "boilerplate": s[f"boilerplate_{n}"] >= cut["boilerplate"]}
                    for n, (heading, line) in enumerate(its, 1)])
    return out, metadata
