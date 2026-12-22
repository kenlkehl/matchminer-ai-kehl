"""Matching helpers."""

from __future__ import annotations

from .adaptive_cutoff import (
    DEFAULT_CUTOFF_PATIENTS_PER_SIDE,
    DEFAULT_INITIAL_CUTOFF_PROPORTION,
    DEFAULT_LLM_CUTOFF_THRESHOLD,
    DEFAULT_STABILITY_INITIAL_CUTOFF_PROPORTIONS,
    TrialCentricCutoffResult,
    TrialCentricCutoffStabilityResult,
    assess_trial_centric_cutoff_stability,
    find_trial_centric_cutoff,
)
from .criteria_check import check_eligibility_criteria
from .exclusion_check import exclusion_criteria_check, exclusion_criteria_check_pairs, interpret_exclusion_criteria
from .llm_checks import check_eligibility_criteria_with_llm
from .llm_checks import exclusion_criteria_check_with_llm
from .llm_checks import score_match_quality_with_llm
from .match import generate_candidate_matches, rank_similarity
from .rerank import interpret_match_quality, score_match_quality, score_match_quality_pairs
from .guidelines import retrieve_guideline_considerations
from .guideline_patients import (
    MIN_REPRODUCED_COSINE,
    PatientEmbeddings,
    differs_only_in_libraries,
    embed_guideline_patients,
    guideline_encoder_identity,
    retrieve_guideline_patients,
    reverify_patient_embeddings,
)
from .guideline_report import write_guideline_considerations_report
from .treatment_check import check_proposed_treatment_with_llm

__all__ = [
    "DEFAULT_CUTOFF_PATIENTS_PER_SIDE",
    "DEFAULT_INITIAL_CUTOFF_PROPORTION",
    "DEFAULT_LLM_CUTOFF_THRESHOLD",
    "DEFAULT_STABILITY_INITIAL_CUTOFF_PROPORTIONS",
    "TrialCentricCutoffResult",
    "TrialCentricCutoffStabilityResult",
    "assess_trial_centric_cutoff_stability",
    "check_eligibility_criteria",
    "check_eligibility_criteria_with_llm",
    "check_proposed_treatment_with_llm",
    "exclusion_criteria_check",
    "exclusion_criteria_check_pairs",
    "exclusion_criteria_check_with_llm",
    "generate_candidate_matches",
    "rank_similarity",
    "find_trial_centric_cutoff",
    "interpret_exclusion_criteria",
    "interpret_match_quality",
    "score_match_quality",
    "score_match_quality_pairs",
    "score_match_quality_with_llm",
    "retrieve_guideline_considerations",
    "retrieve_guideline_patients",
    "MIN_REPRODUCED_COSINE",
    "PatientEmbeddings",
    "differs_only_in_libraries",
    "embed_guideline_patients",
    "guideline_encoder_identity",
    "reverify_patient_embeddings",
    "write_guideline_considerations_report",
]


# Resolve optional drug research/scoring APIs without eager cross-stage imports.
_GOOD_OPTION_EXPORTS = {
    "build_good_option_checker_text": "matching.good_options",
    "build_good_option_messages": "matching.good_options",
    "check_good_options": "matching.good_options",
    "evaluate_good_options": "matching.good_options",
    "good_option_evidence_budget": "matching.good_options",
    "pack_good_option_evidence": "matching.good_options",
    "parse_good_option_response": "matching.good_options",
    "score_good_options": "matching.good_options",
    "score_good_options_with_llm": "matching.good_options",
    "RUBRIC_CRITERIA": "trials.drug_evidence",
    "ParsedGoodOptionResult": "trials.drug_evidence",
}
__all__ += list(_GOOD_OPTION_EXPORTS)


def __getattr__(name: str):
    if name in _GOOD_OPTION_EXPORTS:
        from importlib import import_module

        value = getattr(
            import_module(f"matchminer_ai.{_GOOD_OPTION_EXPORTS[name]}"), name
        )
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
