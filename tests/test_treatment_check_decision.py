"""The guideline treatment check with the decision model, with a stand-in model: the questions an LLM answer settles
(training's labels), and the verdict read from the questions' answers by the LLM check's own rules."""
import pytest

from matchminer_ai.matching import treatment_check_decision as tc
from matchminer_ai.matching.treatment_check import treatment_check_messages

SPACE = {
    "name": "Metastatic {EGFR}-mutant NSCLC", "clinical_space_summary": "Stage IV NSCLC with an EGFR mutation.",
    "source": {"label": "NCI PDQ", "version": "2026"},
    "treatment_options": [
        {"name": "Osimertinib", "category": "Level 1", "conditions": ""},
        {"name": "Carboplatin and pemetrexed", "category": "Level 2", "conditions": "After progression on a TKI"},
        {"name": "Chosen regimen", "category": "Chosen off pathway", "conditions": ""},
    ],
}


def test_answer_labels_follow_the_checks_reporting_rules():
    same = {"proposal_too_vague": False, "on_clinical_trial": False,
            "matches": [{"index": 2, "fit": "same", "conditions": "unclear"}]}
    labels = tc.answer_labels(same, 3)
    assert labels["vague"] == "no" and labels["on_clinical_trial"] == "no"
    assert [labels[f"same_{n}"] for n in (1, 2, 3)] == ["no", "yes", "no"]
    # With an option the same, the LLM leaves partial matches out: no partial labels; conditions for matches only.
    assert not any(k.startswith("partial_") for k in labels)
    assert (labels["met_2"], labels["not_met_2"]) == ("no", "no") and "met_1" not in labels
    partial = {"proposal_too_vague": False, "on_clinical_trial": True,
               "matches": [{"index": 1, "fit": "partial", "conditions": "none"}]}
    labels = tc.answer_labels(partial, 3)
    assert labels["on_clinical_trial"] == "yes"
    assert [labels[f"partial_{n}"] for n in (1, 2, 3)] == ["yes", "no", "no"] and labels["met_1"] == "yes"
    vague = tc.answer_labels({"proposal_too_vague": True, "on_clinical_trial": False, "matches": []}, 3)
    assert vague["vague"] == "yes" and vague["same_1"] == "no" and vague["partial_1"] == "no"
    with pytest.raises(KeyError, match="on_clinical_trial"):
        tc.answer_labels({"proposal_too_vague": False, "matches": []}, 3)


def test_decision_answer_gives_the_checks_verdicts():
    from matchminer_ai.matching.treatment_check import treatment_verdict

    def scores(**yes):
        s = {"vague": 0.0, "on_clinical_trial": 0.0}
        for family in ("same", "partial", "met", "not_met"):
            for n in (1, 2, 3):
                s[f"{family}_{n}"] = 0.0
        return {**s, **yes}

    options = SPACE["treatment_options"]

    def verdict(s):
        return treatment_verdict(tc.decision_answer(s, 3), options)

    assert verdict(scores(same_1=0.9, met_1=0.8)) == "listed"
    assert verdict(scores(same_2=0.9)) == "listed_conditions_unclear"
    assert verdict(scores(same_2=0.9, not_met_2=0.7)) == "listed_conditions_not_met"
    assert verdict(scores(same_3=0.9, met_3=0.9)) == "off_pathway_only"
    assert verdict(scores(partial_2=0.6, same_1=0.2)) == "partly_listed"  # partial read only with none the same
    assert verdict(scores(same_1=0.9, partial_2=0.9, met_1=0.9)) == "listed"
    assert verdict(scores()) == "not_listed"
    assert verdict(scores(vague=0.95, same_1=0.9)) == "too_vague"
    assert verdict(scores(on_clinical_trial=0.9)) == "listed"
    assert verdict(scores(on_clinical_trial=0.9, same_2=0.9, not_met_2=0.8)) == "listed"
    # A vague proposal cannot also satisfy the trial target's requirement to name a treatment.
    assert verdict(scores(vague=0.95, on_clinical_trial=0.9)) == "too_vague"
    assert tc.decision_answer(scores(vague=0.95, on_clinical_trial=0.9), 3)["on_clinical_trial"] is False


def test_state_and_questions_keep_the_checks_layout_and_literal_braces():
    state = tc.check_state(SPACE, "osimertinib {80 mg}", "EGFR L858R, no prior TKI.")
    messages = treatment_check_messages(SPACE, "osimertinib {80 mg}", "EGFR L858R, no prior TKI.")
    options = messages[1]["content"].split("TREATMENT OPTIONS (3)\n", 1)[1].split("\n\nPATIENT SUMMARY", 1)[0]
    assert options in state and "Metastatic {EGFR}-mutant NSCLC" in state  # the LLM check's own option lines
    assert state.endswith("Proposed treatment: osimertinib {80 mg}")
    questions = tc.check_questions(SPACE)
    assert list(questions)[:5] == ["vague", "on_clinical_trial", "same_1", "same_2", "same_3"]
    assert len(questions) == 2 + 4 * 3
    assert "clinical trial" in questions["on_clinical_trial"]
    assert questions["not_met_2"].startswith("Option [2] (Carboplatin and pemetrexed) matches")
    with pytest.raises(ValueError, match="proposed treatment"):
        tc.check_state(SPACE, "  ")


class Model:
    """Yes to 'same' for the option the proposal names, and to its conditions being met."""

    def system_one_batch(self, requests, set_size=None):
        out = []
        for state, questions in requests:
            proposal = state.rsplit("Proposed treatment: ", 1)[1].lower()
            answers = {}
            for name, q in questions.items():
                named = q["instructions"].split("(", 1)[-1].split(")", 1)[0].lower()
                yes = ((name == "on_clinical_trial" and "clinical trial" in proposal) or
                       (name.startswith(("same_", "met_")) and named in proposal))
                answers[name] = {"noul": 0.9 if yes else 0.1}
            out.append({"answers": answers, "usage": {"input_tokens": 10}})
        return out


def test_check_with_the_decision_model(monkeypatch):
    monkeypatch.setattr("matchminer_ai.patients.workup_notes.load_note_decision_model", lambda settings: Model())
    results, metadata = tc.check_proposed_treatments_with_decision_model(
        [{"space": SPACE, "proposal": "Osimertinib 80 mg daily", "patient_summary": "EGFR L858R."},
         {"space": SPACE, "proposal": "Docetaxel"},
         {"space": SPACE, "proposal": "Docetaxel on a clinical trial"}])
    assert results[0]["verdict"] == "listed" and results[0]["matches"][0]["option"]["name"] == "Osimertinib"
    assert results[0]["matches"][0]["p_same"] == pytest.approx(0.9)
    assert results[0]["on_clinical_trial"] is False and results[0]["p_on_clinical_trial"] == pytest.approx(0.1)
    assert results[1]["verdict"] == "not_listed" and results[1]["matches"] == []
    assert results[2]["verdict"] == "listed" and results[2]["matches"] == []
    assert results[2]["on_clinical_trial"] is True and results[2]["p_on_clinical_trial"] == pytest.approx(0.9)
    assert "on_clinical_trial" in results[2]["scores"]
    assert metadata["requests"] == 3 and metadata["prompts_sha256"] == tc.prompts_digest()


def test_lora_collator_asks_every_question_with_loss_on_labeled_ones():
    """Training asks the check's whole question set (which questions are asked must not hint at the answer) and
    scores only the questions the teacher's answer settles; a sequence with none of them is left out."""
    import json

    from matchminer_ai.training.decision_lora import Collator

    class Packer:
        class tokenizer:
            pad_token_id = 0

        def __init__(self, set_size):
            self.set_size = set_size

        def _sequences(self, items, set_size):
            _, qs, _ = items[0]
            return [(None, first, [1] * 3 + [2] * len(qs[first:first + set_size]), None, None,
                     [[3 + k] for k in range(len(qs[first:first + set_size]))], None)
                    for first in range(0, len(qs), set_size)]

    class Prompt:
        readout_ids = staticmethod(lambda tokenizer, noul: ([1], [2]))
        Noul = staticmethod(lambda text: text)
        as_question = staticmethod(lambda q: q)

    example = dict(state="s", questions={n: n for n in "abcd"}, answers={"a": "yes", "b": "no"})
    row = dict(example=json.dumps(example), epoch=0, index=0)
    batch = Collator(Packer(4), Prompt(), max_length=100, seed=0)([row])
    assert batch["input_ids"].shape == (1, 7) and sorted(batch["targets"].tolist()) == [0, 1]  # all four asked
    batch = Collator(Packer(1), Prompt(), max_length=100, seed=0)([row])
    assert batch["input_ids"].shape[0] == 2 and len(batch["targets"]) == 2  # c and d alone: no loss, not packed
