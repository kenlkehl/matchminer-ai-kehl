"""Trial screening and criteria-line tags with the decision model, with a stand-in model: the states and questions
the package renders, and the tags read at the cutoffs."""
import pytest

from matchminer_ai import load_default_preset
from matchminer_ai.trials import decision_tags

CRITERIA = "Inclusion Criteria:\n  Histologically confirmed {NSCLC}\n  ECOG 0-1\nExclusion Criteria:\n  Pregnancy"


class Model:
    """Answers yes when the question's item text names an exclusion line or a boilerplate one (its own rule)."""

    def __init__(self):
        self.calls = []

    def system_one_batch(self, requests, set_size=None):
        out = []
        for state, questions in requests:
            self.calls.append((state, questions))
            answers = {}
            for name, q in questions.items():
                text = q["instructions"].rsplit("]: ", 1)[-1]
                yes = {"screen": "cancer" in state, "exclusion": text == "Pregnancy",
                       "boilerplate": text in ("ECOG 0-1", "Pregnancy")}[name.split("_")[0]]
                answers[name] = {"noul": 0.9 if yes else 0.1}
            out.append({"answers": answers, "usage": {"input_tokens": 10}})
        return out


@pytest.fixture
def model(monkeypatch):
    stand_in = Model()
    monkeypatch.setattr("matchminer_ai.patients.workup_notes.load_note_decision_model", lambda settings: stand_in)
    return stand_in


def test_criteria_tags_read_each_item_of_each_cohort(model):
    cohorts = [("Arm A", CRITERIA), ("Arm B", "")]
    tagged, metadata = decision_tags.tag_criteria_with_decision_model(cohorts)
    assert [(i["number"], i["heading"], i["criterion_type"], i["boilerplate"]) for i in tagged[0]] == [
        (1, "Inclusion criteria:", "inclusion", False), (2, "Inclusion criteria:", "inclusion", True),
        (3, "Exclusion criteria:", "exclusion", True)]
    assert tagged[1] == [] and len(model.calls) == 1 and metadata["requests"] == 1
    state, questions = model.calls[0]
    # One state per cohort, the items numbered as the LLM step shows them; braces in the text stay literal.
    assert "Arm A" in state and "[1]   Histologically confirmed {NSCLC}" in state and "Boilerplate:" in state
    assert sorted(questions) == ["boilerplate_1", "boilerplate_2", "boilerplate_3",
                                 "exclusion_1", "exclusion_2", "exclusion_3"]
    assert metadata["prompts_sha256"] == decision_tags.prompts_digest()


def test_screen_reads_one_question_per_trial(model):
    rows, _ = decision_tags.screen_trials_with_decision_model(["Title: A cancer drug trial", "Title: Diet study"])
    assert [r["cancer_treatment_trial"] for r in rows] == ["yes", "no"]
    assert all(list(q) == ["screen"] for _, q in model.calls)


def test_a_hub_adapter_must_be_pinned():
    config = load_default_preset()
    config.raw["trial_tags_decision_model"].update(adapter="some-org/some-adapter", adapter_revision=None)
    with pytest.raises(ValueError, match="adapter_revision"):
        decision_tags.trial_tags_settings(config)
