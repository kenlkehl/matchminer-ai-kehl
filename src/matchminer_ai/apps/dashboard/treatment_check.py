"""Is a proposed treatment one of a guideline space's treatment options? (Patient-centric Guidelines, Treatment tab.)

After a guideline search, the user types a proposed treatment for one retrieved space (an NCCN, PDQ or DFCI Pathways
space). The browser session's "Checks with: MatchEval + adapter | LLM" choice picks the engine (``method``):

- ``llm``: the package's ``matching.treatment_check.check_proposed_treatment_with_llm`` asks the session's connection
  for the ``treatment_check`` task (Data and models; Claude Haiku 5.5 through the gateway by default) which of the
  space's options the proposal is (or partly is) and whether those options' own conditions hold for the patient,
  from the search's patient summary. The space, the summary and the proposal go to that connection. Each check is a
  job of the session in the LLM job manager.
- ``decision_model``: the package's ``matching.treatment_check_decision.check_proposed_treatments_with_decision_model``
  answers the same questions as probabilities with MatchEval and its treatment-check adapter (preset section
  ``treatment_check_decision_model``, with the site config's ``dashboard.<mode>.treatment_check_decision_model``) on
  the app's decision-model device. Nothing leaves the app. Each check is a job of the session in the guideline
  checks' job manager (one at a time).

Either way the verdict is derived in code, and neither job replaces the session's guideline workspace job. Both
engines ask the trial-administration question and its positive answer forces ``listed``. The decision-model version's
default adapter revision ``313a513755b369ee6b6d62f2ddeee050b7a76613`` includes that target; older revisions
``31bbf56a8d6d943086741b00307a46b97b412d99`` and ``ec86d0f623a7d7abad569634ec0d069d631bdb52`` predate it and are
incompatible. The answer goes back to the browser and is kept nowhere else; nothing patient-derived is logged.
"""
from __future__ import annotations

from .llm import NOTICE, Connection

TASK = "treatment_check"
DECISION_LABEL = "MatchEval + adapter"
DECISION_OFF = "The decision-model treatment check is turned off on this dashboard."


def unavailable(connection: Connection, what: str = "the guideline treatment check") -> str | None:
    """Why ``connection`` cannot serve ``what`` now (no endpoint, missing credentials), else None."""
    if not connection.configured:
        return (f"No LLM connection is ready for {what}: start the local model server or choose a connection on Data "
                "and models.")
    return connection.credentials_error()


def run_check(connection: Connection, space: dict, proposal: str, summary: str | None, metadata_dir) -> dict:
    """The package's check on ``connection``, with the connection's label, the notice and what reasoning it carries."""
    from matchminer_ai import load_default_preset
    from matchminer_ai.matching.treatment_check import SECTION, check_proposed_treatment_with_llm

    from .llm_decisions import reasoning_note

    config = connection.configure(load_default_preset(), (SECTION,), thinking_summaries=True)
    if metadata_dir is not None:
        config.model_metadata_cache_dir = str(metadata_dir)
    result = check_proposed_treatment_with_llm(space, proposal, patient_summary=summary, config=config)
    return {**result, "engine": "llm", "connection": {"label": connection.label, "backend": connection.backend},
            "notice": NOTICE, "reasoning_note": reasoning_note(connection),
            "summary_used": bool((summary or "").strip())}


def decision_device(config) -> str:
    """Where the treatment check's decision model runs: its section's device (the app's decision model's unless the
    site config names another)."""
    from matchminer_ai.matching.treatment_check_decision import SECTION

    return str((config.raw.get(SECTION) or {}).get("device") or "cpu")


def run_decision_check(config, space: dict, proposal: str, summary: str | None) -> dict:
    """The package's decision-model check in this process: the verdict, the matched options with the probabilities
    behind them, and the model and adapter that answered (no connection, no reasoning)."""
    from matchminer_ai.matching.treatment_check_decision import check_proposed_treatments_with_decision_model

    results, metadata = check_proposed_treatments_with_decision_model(
        [{"space": space, "proposal": proposal, "patient_summary": summary}], config=config)
    model = {key: metadata.get(key) for key in ("model_name", "revision", "adapter", "adapter_fingerprint", "cutoffs")}
    return {**results[0], "engine": "decision_model", "label": DECISION_LABEL, "model": model,
            "summary_used": bool((summary or "").strip())}
