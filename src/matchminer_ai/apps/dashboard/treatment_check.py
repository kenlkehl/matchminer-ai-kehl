"""Is a proposed treatment one of a guideline space's treatment options? (Patient-centric Guidelines, Treatment tab.)

After a guideline search, the user types a proposed treatment for one retrieved space (an NCCN, PDQ or DFCI Pathways
space). The package's ``matching.treatment_check.check_proposed_treatment_with_llm`` asks the browser session's
connection for the ``treatment_check`` task (Data and models; Claude Haiku 5.5 through the gateway by default)
which of the space's options the proposal is (or partly is) and whether those options' own conditions hold for the
patient, from the search's patient summary. The verdict is derived in code from the answer (see the package module).

Each check is a background job of the session in the LLM job manager, so it never replaces the session's guideline
workspace job. The answer, with the model's raw output and reasoning, goes back to the browser and is kept nowhere
else; nothing patient-derived is logged. The space, the summary and the proposal go to the task's connection.
"""
from __future__ import annotations

from .llm import NOTICE, Connection

TASK = "treatment_check"


def unavailable(connection: Connection) -> str | None:
    if not connection.configured:
        return ("No LLM connection is ready for the guideline treatment check: start the local model server or choose "
                "a connection on Data and models.")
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
    return {**result, "connection": {"label": connection.label, "backend": connection.backend},
            "notice": NOTICE, "reasoning_note": reasoning_note(connection),
            "summary_used": bool((summary or "").strip())}
