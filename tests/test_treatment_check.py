"""check_proposed_treatment_with_llm with a fake backend: the space's numbered options, the summary and the proposal
in one request under the answer schema, the verdict derived in code (DFCI Pathways' off-pathway regimens included),
and invalid answers asked again with the validation error."""
from copy import deepcopy
import json

import pytest

from conftest import prompt_text
from matchminer_ai import load_default_preset
from matchminer_ai.matching import check_proposed_treatment_with_llm
from matchminer_ai.matching.treatment_check import ANSWER_SCHEMA, treatment_verdict

SPACE = {
    "name": "Fabricated metastatic colorectal cancer, first line",
    "clinical_space_summary": "Cancer type allowed: colorectal {adenocarcinoma}.",
    "source": {"title": "Fabricated pathway", "version": "2026-12"},
    "treatment_options": [
        {"name": "FOLFOX", "category": "On-pathway regimen", "conditions": "Chosen on pathway for this navigation"},
        {"name": "Bevacizumab + FOLFOXIRI", "category": "Chosen off pathway",
         "conditions": "Chosen off pathway for this navigation; not a pathway recommendation"},
        {"name": "Pembrolizumab", "category": "On-pathway regimen", "conditions": "MSI-high or dMMR only"},
    ],
}
OPTIONS = SPACE["treatment_options"]


def match(index, fit="same", conditions="none", note="", differences=""):
    return {"index": index, "fit": fit, "differences": differences, "conditions": conditions, "conditions_note": note}


def answer(matches, vague=False):
    return json.dumps({"proposal_components": ["fluorouracil", "leucovorin", "oxaliplatin"],
                       "proposal_too_vague": vague, "matches": matches, "reason": "Fabricated reason."})


class Backend:
    """Returns ``answers`` in order (the last repeats) and records each prompt and runtime."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def generate_llm_outputs(self, *, prompt_list, llm_config, **kwargs):
        from matchminer_ai.llm.backends import LLMGenerationResult

        outputs = []
        for prompt in prompt_list:
            self.calls.append((prompt_text(prompt), deepcopy(llm_config)))
            outputs.append(self.answers.pop(0) if len(self.answers) > 1 else self.answers[0])
        return LLMGenerationResult(final_outputs=outputs, finish_reasons=["stop"] * len(outputs),
                                   reasoning_outputs=["fabricated reasoning"] * len(outputs), raw_outputs=[],
                                   model_metadata={"model_sha": "test"})


@pytest.fixture
def config():
    config = load_default_preset()
    config.remote["enabled"] = True
    config.remote["server_urls"] = ["http://fake/v1"]
    return config


def use(monkeypatch, backend):
    monkeypatch.setattr("matchminer_ai.matching.treatment_check.get_llm_backend", lambda _config: backend)


def test_one_request_with_the_numbered_options_and_a_verdict_from_code(monkeypatch, config):
    backend = Backend(answer([match(1)]))
    use(monkeypatch, backend)
    result = check_proposed_treatment_with_llm(SPACE, " mFOLFOX6 ", patient_summary="Fabricated summary: MSS.",
                                               config=config)
    assert result["verdict"] == "listed" and result["headline"] == "One of this space's treatment options"
    assert result["matches"][0]["option"]["name"] == "FOLFOX" and result["proposal"] == "mFOLFOX6"
    assert result["attempts"] == 1 and result["parse_status"] == "parsed"
    [(text, runtime)] = backend.calls
    assert "[1] FOLFOX\n    Category: On-pathway regimen" in text and "[3] Pembrolizumab" in text
    assert "colorectal {adenocarcinoma}" in text  # braces in the space are data, not template fields
    assert "PATIENT SUMMARY\nFabricated summary: MSS." in text and text.rstrip().endswith("mFOLFOX6")
    assert runtime["remote"]["request_params"]["response_format"]["json_schema"]["schema"] == ANSWER_SCHEMA
    with pytest.raises(ValueError, match="Enter a proposed treatment"):
        check_proposed_treatment_with_llm(SPACE, "  ", config=config)


def test_the_verdict_comes_from_the_matches():
    def verdict(matches, vague=False):
        return treatment_verdict({"proposal_too_vague": vague, "matches": matches}, OPTIONS)

    assert verdict([], vague=True) == "too_vague"
    assert verdict([]) == "not_listed"
    assert verdict([match(1, "partial", differences="adds bevacizumab")]) == "partly_listed"
    assert verdict([match(2)]) == "off_pathway_only"  # Pathways: chosen off pathway is not a pathway regimen
    assert verdict([match(2), match(1)]) == "listed"  # an on-pathway match decides first
    assert verdict([match(3, conditions="unclear", note="MSI status unknown")]) == "listed_conditions_unclear"
    assert verdict([match(3, conditions="not_met", note="MSS")]) == "listed_conditions_not_met"
    assert verdict([match(3, conditions="not_met", note="MSS"), match(1, conditions="met")]) == "listed"


def test_invalid_answers_are_asked_again_with_the_error(monkeypatch, config):
    backend = Backend(answer([match(1)], vague=True), answer([match(9)]), answer([match(1, "partial")]),
                      answer([match(3, conditions="unclear", note="MSI status not documented")]))
    use(monkeypatch, backend)
    result = check_proposed_treatment_with_llm(SPACE, "pembrolizumab", config=config)
    # Too vague yet matched, then an option that does not exist, then a partial match without its differences.
    assert result["verdict"] is None and result["attempts"] == 3
    assert result["parse_status"].startswith("parse_failed: option 1 is a partial match")
    assert "failed validation: a proposal that matches an option is not too vague" in backend.calls[1][0]
    assert "match index 9 is not an option number (1 to 3)" in backend.calls[2][0]
    use(monkeypatch, Backend(answer([match(3, conditions="unclear", note="MSI status not documented")])))
    result = check_proposed_treatment_with_llm(SPACE, "pembrolizumab", config=config)  # no summary
    assert result["verdict"] == "listed_conditions_unclear" and result["matches"][0]["conditions_note"]
