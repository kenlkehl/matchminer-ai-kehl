"""Note-by-note workup review with stand-ins: note parts, one LLM question per item and note (schema, retries) or one
decision-model state per note, and the patient-level answers combined in code."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from conftest import prompt_text
from matchminer_ai import load_default_preset
from matchminer_ai.patients import workup_notes
from matchminer_ai.patients.workup_decision import _note_rows

ITEMS = [{"name": "Chest CT", "conditions": "Staging."}, {"name": "Bone scan", "conditions": "With bone pain."}]
NOTES = pd.DataFrame([
    {"note_text": "Clinic visit. Chest CT planned.", "note_date": "2024-01-01", "note_type": "Progress note"},
    {"note_text": "Chest CT: no metastases.", "note_date": "2024-01-05", "note_type": "Imaging"},
    {"note_text": "Follow-up. Chest CT reviewed.", "note_date": "2024-02-01", "note_type": "Progress note"},
])


def done_in(text, name):
    """The stand-ins' rule: the item's name appears in the note, but not as a plan."""
    note = text.split("NOTE\n", 1)[-1].split("\n\nWORKUP STEP", 1)[0] if "NOTE\n" in text else text
    return name.lower() in note.lower() and "planned" not in note.lower()


class Backend:
    """Answers each question from ``done_in``; the first answer about note 3 is invalid JSON (then retried)."""

    def __init__(self):
        self.calls, self.failed_once = [], False

    def generate_llm_outputs(self, *, prompt_list, llm_config, **kwargs):
        from matchminer_ai.llm.backends import LLMGenerationResult

        outputs = []
        for prompt in prompt_list:
            text = prompt_text(prompt)
            self.calls.append((text, deepcopy(llm_config)))
            name = next(item["name"] for item in ITEMS if f"WORKUP STEP\n{item['name']}" in text)
            if "[Note 3" in text and name == "Chest CT" and not self.failed_once:
                self.failed_once = True
                outputs.append("not json")
                continue
            yes = done_in(text, name)
            outputs.append(json.dumps({"explanation": f"Quoted '{name}'." if yes else "Not documented.",
                                       "done": "yes" if yes else "no"}))
        return LLMGenerationResult(final_outputs=outputs, finish_reasons=["stop"] * len(outputs),
                                   reasoning_outputs=[""] * len(outputs), raw_outputs=[],
                                   model_metadata={"model_sha": "test"})


@pytest.fixture
def config():
    config = load_default_preset()
    config.remote.update(enabled=True, server_urls=["http://fake/v1"])
    return config


def test_long_notes_are_split_into_overlapping_parts():
    rows = _note_rows(pd.DataFrame([{"note_text": "word " * 600, "note_date": "2024-02-01"},
                                    {"note_text": "Short note.", "note_date": "2024-01-01"}]))
    units = workup_notes.note_units(rows, 1000, 100)
    assert [u.note["note_number"] for u in units][:1] == [2]  # oldest first, numbered as supplied
    parts = [u for u in units if u.note["note_number"] == 1]
    assert len(parts) == 4 and parts[0].header.endswith("part 1 of 4]")
    assert all(len(u.text) <= 1000 for u in parts) and parts[1].start < parts[0].end  # overlapping
    assert parts[-1].end == len(parts[-1].note["text"])
    with pytest.raises(ValueError):
        workup_notes.note_units(rows, 500, 10)


def test_llm_asks_each_item_of_each_note_and_counts_the_notes(monkeypatch, config):
    backend = Backend()
    monkeypatch.setattr("matchminer_ai.llm.backends.get_llm_backend", lambda _config: backend)
    review = workup_notes.review_patient_workup_note_by_note(NOTES, ITEMS, engine="llm", config=config)
    # 3 notes x 2 items, plus one retry of the invalid answer (which names the validation error).
    assert len(backend.calls) == 7
    assert any("failed validation" in text for text, _ in backend.calls)
    schema = backend.calls[0][1]["remote"]["request_params"]["response_format"]["json_schema"]["schema"]
    assert schema == workup_notes.ANSWER_SCHEMA
    chest, bone = review["assessments"]
    block = chest["note_by_note"]
    assert (chest["status"], block["answer"], block["notes_yes"], block["notes_answered"]) == ("met", "yes", 2, 3)
    assert block["proportion_yes"] == round(2 / 3, 4)
    assert [e["note_number"] for e in chest["evidence"]] == [2, 3] and "Chest CT" in chest["evidence"][0]["explanation"]
    assert (bone["status"], bone["note_by_note"]["notes_yes"]) == ("not_met", 0)
    assert review["metadata"]["method"] == "note_llm" and review["metadata"]["failed_requests"] == 0


def test_failed_notes_make_an_unanswered_item_unknown():
    rows = _note_rows(NOTES)
    units = workup_notes.note_units(rows, 24000, 500)
    no = {"done": "no", "explanation": "Not documented."}
    combined = workup_notes.combine_llm_answers(units, [no, None, no])
    assert (combined["answer"], combined["notes_failed"], combined["notes_answered"]) == ("unknown", 1, 2)
    yes = {"done": "yes", "explanation": "Quoted."}
    assert workup_notes.combine_llm_answers(units, [yes, None, no], min_yes_notes=2)["answer"] == "unknown"
    assert workup_notes.combine_llm_answers(units, [yes, yes, no], min_yes_notes=2)["answer"] == "yes"


class Model:
    """P(done) 0.9 when ``done_in``, else 0.1 (0.3 for a plan)."""

    engine = SimpleNamespace()
    mmai_self_check = None

    def system_one_batch(self, requests, set_size=None):
        out = []
        for state, questions in requests:
            answers = {}
            for name in questions:
                item = ITEMS[int(name.split("_")[1])]
                p = 0.9 if done_in(state, item["name"]) else 0.3 if "planned" in state else 0.1
                answers[name] = {"noul": p}
            out.append({"answers": answers, "usage": {"input_tokens": len(state.split())}})
        return out


def test_decision_model_takes_the_highest_note_and_keeps_the_distribution(monkeypatch, config):
    monkeypatch.setattr(workup_notes, "load_note_decision_model", lambda settings: Model())
    review = workup_notes.review_patient_workup_note_by_note(NOTES, ITEMS, engine="decision_model", config=config)
    chest, bone = review["assessments"]
    block = chest["note_by_note"]
    assert (chest["status"], block["max_p_done"], block["max_note"]["note_number"]) == ("met", 0.9, 2)
    assert block["notes_at_or_above_cutoff"] == 2 and block["histogram"]["counts"][9] == 2
    assert [n["p_done"] for n in block["per_note"]] == [0.3, 0.9, 0.9]
    assert chest["probabilities"] == {"done": 0.9} and chest["evidence"][0]["note_number"] == 2
    assert (bone["status"], bone["note_by_note"]["max_p_done"], bone["evidence"]) == ("not_met", 0.3, [])
    # An unknown band, and the population view's top notes without each note's score.
    config.raw["workup_note_decision_model"].update(cutoffs={"done": 0.5, "not_done": 0.2}, keep_per_note=False)
    results, _ = workup_notes.review_workups_note_by_note([{"patient_id": "a", "notes": NOTES}], ITEMS,
                                                          engine="decision_model", config=config)
    bone = results[0]["review"]["assessments"][1]
    assert bone["status"] == "unknown" and "per_note" not in bone["note_by_note"]
    assert len(bone["note_by_note"]["top_notes"]) == 3


def test_a_hub_adapter_must_be_pinned(config):
    config.raw["workup_note_decision_model"].update(adapter="some-org/some-adapter", adapter_revision=None)
    with pytest.raises(ValueError, match="adapter_revision"):
        workup_notes.workup_note_decision_settings(config)


def _cohort():
    from dataclasses import replace

    from matchminer_ai.population import create_patient_cohort

    summaries = pd.DataFrame({"patient_id": ["a", "b"], "cancer_history_summary": ["Lung cancer.", "Lung cancer."]})
    notes = pd.concat([NOTES.assign(patient_id="a"),
                       pd.DataFrame([{"patient_id": "b", "note_text": "Clinic visit. Chest CT planned.",
                                      "note_date": "2024-01-02", "note_type": "Progress note"}])])
    return replace(create_patient_cohort(summaries, notes.reset_index(drop=True)),
                   space={"space_trial_id": "s", "diagnostic_workup": ITEMS})


@pytest.mark.parametrize("engine, method", [("decision_model", "note_decision_model"), ("llm", "note_llm")])
def test_population_report_and_archive(monkeypatch, config, tmp_path, engine, method):
    """The population wrapper: one review per patient (the decision model keeping only its top notes), the
    extraction checks' aggregate, and an archive that reloads with the same aggregate."""
    from matchminer_ai.population import (
        load_patient_cohort, review_population_workup_note_by_note, save_patient_cohort,
    )
    from matchminer_ai.population.concordance import concordance_category

    monkeypatch.setattr(workup_notes, "load_note_decision_model", lambda settings: Model())
    monkeypatch.setattr("matchminer_ai.llm.backends.get_llm_backend", lambda _config: Backend())
    result = review_population_workup_note_by_note(_cohort(), engine=engine, config=config)
    report = result.report
    assert report["method"] == method and report["note_by_note"]["engine"] == engine
    assert [p["patient_id"] for p in report["patients"]] == ["a", "b"]
    chest = report["aggregate"][0]
    assert chest["statuses"]["met"] == 1 and chest["statuses"]["not_met"] == 1
    assert chest["documented_completion_fraction"] == 0.5
    block = report["patients"][0]["review"]["assessments"][0]["note_by_note"]
    if engine == "decision_model":
        assert "per_note" not in block and block["top_notes"][0]["note_number"] == 2
    else:
        assert block["notes_yes"] == 2 and [n["note_number"] for n in block["yes_notes"]] == [2, 3]
    assert concordance_category("met", "applies")[0] == "met"
    save_patient_cohort(result, tmp_path / "cohort.zip")
    assert load_patient_cohort(tmp_path / "cohort.zip").report["aggregate"] == report["aggregate"]
    with pytest.raises(ValueError, match="engine"):
        review_population_workup_note_by_note(_cohort(), engine="other", config=config)


def test_concordance_and_its_command_line_take_both_methods(config, tmp_path):
    """Concordance lists both methods, names their reviewer and keeps their note citations; the review CLI accepts
    them and points workup_note_llm at the review connection, the note decision model at --device."""
    from matchminer_ai.llm import connections
    from matchminer_ai.population import concordance, review

    assert {"note_llm", "note_decision_model"} <= set(concordance.METHODS)
    assert concordance._reviewer("note_decision_model", config)["model_name"] == "ksg-dfci/MatchEval-1226"
    evidence = concordance._evidence([{"note_id": "n2", "note_date": "2024-01-05", "quote": "",
                                       "explanation": "Chest CT reported."}, {"note_id": "n3", "quote": "",
                                                                             "p_done": 0.9}])
    assert evidence[0]["explanation"] == "Chest CT reported." and evidence[1]["p_done"] == 0.9
    args = review.parser().parse_args(["assess", "--output", str(tmp_path / "out"), "--prepared", str(tmp_path),
                                       "--method", "note_llm"])
    assert args.method == "note_llm"
    conn = connections.Connection(connections.LOCAL_BACKEND, "served-model", "http://review.invalid/v1",
                                  "served-model", None)
    models = review.models_config(conn, device="cpu", timeout=60, concurrency=8, cache=tmp_path / "metadata")
    assert models.remote["server_urls"] == ["http://review.invalid/v1"]
    assert models.raw["workup_note_llm"]["remote"]["model_name"] == "served-model"
    assert models.raw["workup_note_llm"]["max_concurrent_requests"] == 8
    assert models.raw["workup_note_decision_model"]["device"] == "cpu"
    assert concordance._reviewer("note_llm", models)[0] == "served-model"


def test_adapter_load_check_passes_a_loaded_adapter_and_refuses_initial_values(tmp_path):
    """A LoRA adapter whose matrices kept their initial values (lora_B zero) scores as the base: refused, not merged."""
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")

    def base():
        return torch.nn.Sequential(torch.nn.Linear(8, 8, bias=False), torch.nn.Linear(8, 2, bias=False))

    torch.manual_seed(0)
    trained = peft.get_peft_model(base(), peft.LoraConfig(r=2, target_modules=["0", "1"]))
    with torch.no_grad():
        for name, weight in trained.named_parameters():
            if "lora_B" in name:
                weight.normal_()
    trained.save_pretrained(tmp_path)

    loaded = peft.PeftModel.from_pretrained(base(), str(tmp_path), torch_device="cpu")
    assert workup_notes.check_adapter_loaded(loaded, str(tmp_path)) == 4
    with torch.no_grad():
        for name, weight in loaded.named_parameters():
            if "lora_B" in name:
                weight.zero_()
    with pytest.raises(RuntimeError, match="did not load: 2 of its 4 tensors"):
        workup_notes.check_adapter_loaded(loaded, str(tmp_path))
