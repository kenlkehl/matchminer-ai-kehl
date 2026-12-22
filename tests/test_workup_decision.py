"""The decision-model workup review with a stand-in model: excerpts, cited offsets, statuses, population report."""

import re
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd

from matchminer_ai.patients import workup_decision
from matchminer_ai.population import concordance_category, create_patient_cohort
from matchminer_ai.population import review_population_workup_with_decision_model

KEYWORDS = {0: "CT chest", 1: "bone scan", 2: "PET"}


class Tokenizer:
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}

    def encode(self, text, add_special_tokens=False):
        return re.findall(r"\S+", text)


class Model:
    """Done when the item's keyword is in the excerpt (and its span is the cited passage); bone scan does not apply;
    an item whose text says "not recommended" advises against its step."""

    engine = SimpleNamespace(tokenizer=Tokenizer())
    mmai_self_check = None

    def system_one_batch(self, requests, set_size=None):
        out = []
        for state, questions in requests:
            answers = {}
            for name in questions:
                kind, _, number = name.partition("_")
                hit = re.search(re.escape(KEYWORDS[int(number)]), state) if number else None
                if kind == "done":
                    answers[name] = {"noul": 0.9 if hit else 0.05}
                elif kind == "planned":
                    answers[name] = {"noul": 0.1}
                elif kind == "quote":
                    answers[name] = {"text": hit.group(0) if hit else None, "span": list(hit.span()) if hit else None,
                                     "found": 0.9 if hit else 0.1}
                elif kind == "applies":
                    answers[name] = {"noul": 0.05 if number == "1" else 0.9}
                else:
                    answers[name] = {"noul": 0.9 if "not recommended" in state.lower() else 0.05}
            out.append({"answers": answers, "usage": {"input_tokens": len(state.split())}})
        return out


ITEMS = [{"name": "Chest imaging", "conditions": "CT of the chest for staging."},
         {"name": "Bone imaging", "conditions": "Only with bone pain."},
         {"name": "FDG-PET/CT", "conditions": "Not recommended for routine staging."}]


def test_review_cites_offsets_across_excerpts(monkeypatch):
    monkeypatch.setattr(workup_decision, "_load", lambda settings: Model())
    filler = " ".join(f"word{i}" for i in range(1500))
    notes = pd.DataFrame([
        {"note_text": "Second visit. " + filler + " CT chest showed no metastases.", "note_date": "2024-02-01",
         "note_id": "n2"},
        {"note_text": "First visit, staging planned.", "note_date": "2024-01-01", "note_id": "n1"},
    ])
    from matchminer_ai import load_default_preset

    config = load_default_preset()
    config.raw["workup_decision_model"].update(chunk_tokens=600, chunk_overlap=20)
    review = workup_decision.review_patient_workup_with_decision_model(
        notes, ITEMS, config=config, patient_summary="Stage II lung cancer.")
    chest, bone, pet = review["assessments"]
    assert review["metadata"]["excerpt_count"] > 2  # the long note was split
    assert (chest["status"], chest["applicability"], chest["reason"]) == ("met", "applies", "documented")
    cited = chest["evidence"][0]
    # Numbered in the supplied order; the offsets index the original note text.
    assert (cited["note_number"], cited["note_id"]) == (1, "n2")
    assert notes.note_text[0][cited["start"]:cited["end"]] == cited["quote"] == "CT chest"
    assert (bone["status"], bone["applicability"]) == ("not_applicable", "not_applicable")
    assert pet["status"] == "not_met" and pet["recommends_against"]
    assert concordance_category(pet["status"], pet["applicability"], recommends_against=True)[0] == "met"


def test_population_report(monkeypatch):
    monkeypatch.setattr(workup_decision, "_load", lambda settings: Model())
    summaries = pd.DataFrame({"patient_id": ["a", "b"], "cancer_history_summary": ["Lung cancer.", "Lung cancer."]})
    notes = pd.DataFrame({"patient_id": ["a", "b"], "note_text": ["CT chest done.", "Clinic visit."],
                          "note_date": ["2024-01-01", "2024-01-02"]})
    cohort = create_patient_cohort(summaries, notes)
    cohort = replace(cohort, space={"space_trial_id": "s", "diagnostic_workup": ITEMS})
    report = review_population_workup_with_decision_model(cohort, config=None).report
    assert report["method"] == "decision_model"
    chest = report["aggregate"][0]
    assert chest["statuses"]["met"] == 1 and chest["statuses"]["not_met"] == 1
    assert chest["documented_completion_fraction"] == 0.5
