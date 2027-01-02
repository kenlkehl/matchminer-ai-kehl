"""Code-written treatment-check rule proposals and their read-only source/dataset boundary."""
import json
import random
import sys
from types import ModuleType, SimpleNamespace

import pytest

from matchminer_ai.training import treatment_check as tc


def pair():
    return {
        "patient_id": "synthetic-1",
        "split": "train",
        "patient_summary": "Fabricated summary.",
        "space": {
            "space_trial_id": "space-1",
            "treatment_options": [
                {"name": "FOLFOX", "category": "Level 1", "conditions": ""},
                {"name": "Other systemic therapy", "category": "Level 2", "conditions": "Fit for therapy"},
                {"name": "Clinical trial", "category": "Optional", "conditions": ""},
            ],
        },
    }


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_rule_proposals_are_deterministic_and_cover_positive_and_negative_cases():
    rows = list(tc._rule_proposals(pair(), random.Random(7)))
    by_kind = {row["kind"]: row for row in rows}
    assert set(by_kind) == {"trial_administered", "trial_negative", "systemic_category", "systemic_member"}
    assert by_kind["trial_administered"]["proposal"] == "FOLFOX as part of a clinical trial"
    assert by_kind["trial_negative"]["proposal"] == "FOLFOX outside a clinical trial"
    assert by_kind["systemic_category"]["proposal"] == "Systemic therapy"
    assert by_kind["systemic_member"]["proposal"] == "Chemotherapy"
    assert by_kind["systemic_member"]["seed_option"] == 2
    assert rows == list(tc._rule_proposals(pair(), random.Random(7)))


def test_rule_proposals_skip_a_space_without_a_suitable_option():
    row = pair()
    row["space"]["treatment_options"] = [{"name": "Clinical trial", "category": "", "conditions": ""}]
    assert list(tc._rule_proposals(row, random.Random(7))) == []


@pytest.mark.parametrize("name,expected", [
    ("Systemic therapy", True),
    ("Other systemic therapy", True),
    ("Systemic therapy for unresectable disease", True),
    ("Systemic therapy (palliative chemotherapy)", True),
    ("Palliative chemotherapy and other systemic therapy", True),
    ("First-line systemic therapy — nivolumab", False),
    ("Systemic therapy — cisplatin plus gemcitabine", False),
    ("Nivolumab plus ipilimumab (first line, no prior systemic therapy)", False),
    ("Anthracycline-based systemic therapy (first-line)", False),
    ("Non-systemic therapy", False),
])
def test_systemic_category_does_not_include_specific_regimens_or_narrow_classes(name, expected):
    assert tc._is_systemic_category({"name": name}) is expected


def test_extend_preserves_source_omits_old_labels_and_resumes(tmp_path):
    source, data = tmp_path / "source", tmp_path / "new"
    source.mkdir()
    row = pair()
    write_jsonl(source / "pairs.jsonl", [row])
    (source / "pairs.json").write_text("{}\n")
    original = dict(patient_id=row["patient_id"], split="train", kind="own", proposal="FOLFOX")
    write_jsonl(source / "proposals.jsonl", [original])
    write_jsonl(source / "labels.jsonl", [dict(original, verdict="listed")])  # old schema: must not be copied
    before = (source / "proposals.jsonl").read_bytes()

    args = SimpleNamespace(source_dir=str(source), data_dir=str(data), ids=None, seed=23)
    tc.extend(args)
    first = (data / "proposals.jsonl").read_bytes()
    rows = read_jsonl(data / "proposals.jsonl")
    assert rows[0] == original and len(rows) == 5
    assert {r["kind"] for r in rows[1:]} == {"trial_administered", "trial_negative", "systemic_category",
                                             "systemic_member"}
    assert not (data / "labels.jsonl").exists()
    assert (source / "proposals.jsonl").read_bytes() == before
    assert (source / "labels.jsonl").exists()
    manifest = json.loads((data / "extend.json").read_text())
    assert manifest["selected_pairs"] == 1 and set(manifest["added"].values()) == {1}

    tc.extend(args)  # resume: no duplicate proposals
    assert (data / "proposals.jsonl").read_bytes() == first
    with pytest.raises(ValueError, match="read-only"):
        tc.extend(SimpleNamespace(source_dir=str(source), data_dir=str(source), ids=None, seed=23))


def test_label_refuses_to_resume_old_schema_labels(tmp_path):
    row = pair()
    write_jsonl(tmp_path / "pairs.jsonl", [row])
    write_jsonl(tmp_path / "proposals.jsonl", [])
    write_jsonl(tmp_path / "labels.jsonl", [dict(patient_id=row["patient_id"], kind="own", split="train",
                                                verdict="listed")])
    with pytest.raises(ValueError, match="predate on_clinical_trial"):
        tc.label(SimpleNamespace(data_dir=str(tmp_path), splits=None))


def test_label_deadline_is_an_aware_iso_timestamp_and_stops_later_chunks(tmp_path, monkeypatch):
    from datetime import datetime

    row = pair()
    write_jsonl(tmp_path / "pairs.jsonl", [row])
    write_jsonl(tmp_path / "proposals.jsonl", [
        dict(patient_id=row["patient_id"], split="train", kind="own", proposal="FOLFOX"),
        dict(patient_id=row["patient_id"], split="train", kind="vague", proposal="Systemic therapy"),
    ])
    parsed = tc.parser().parse_args(["label", "--data-dir", str(tmp_path), "--dispatch-before",
                                     "2026-12-31T08:40:00-05:00"])
    assert parsed.dispatch_before == datetime.fromisoformat("2026-12-31T08:40:00-05:00").timestamp()
    with pytest.raises(SystemExit):
        tc.parser().parse_args(["label", "--data-dir", str(tmp_path), "--dispatch-before", "2026-12-31T08:40:00"])

    calls = []

    def fake_check(requests, **kwargs):
        calls.append(kwargs)
        return [None] * len(requests), {"undispatched": len(requests)}

    monkeypatch.setattr("matchminer_ai.matching.treatment_check.check_proposed_treatments_with_llm", fake_check)
    tc.label(SimpleNamespace(data_dir=str(tmp_path), splits=None, model="test", reasoning_effort="high",
                             max_tokens=100, dispatch_before=parsed.dispatch_before, chunk=1, max_in_flight=2,
                             servers_file=None, endpoint=[], request_timeout=10))
    assert len(calls) == 1 and calls[0]["dispatch_before"] == parsed.dispatch_before
    assert json.loads((tmp_path / "labels.json").read_text())["dispatch_before_unix"] == parsed.dispatch_before
    history = read_jsonl(tmp_path / "label-runs.jsonl")
    assert len(history) == 1 and history[0]["dispatch_before_unix"] == parsed.dispatch_before


def test_label_records_actual_teacher_provenance(tmp_path, monkeypatch):
    row = pair()
    write_jsonl(tmp_path / "pairs.jsonl", [row])
    write_jsonl(tmp_path / "proposals.jsonl", [
        dict(patient_id=row["patient_id"], split="train", kind="own", proposal="FOLFOX"),
    ])

    def fake_check(requests, **kwargs):
        kwargs["on_result"](0, dict(
            verdict="listed", proposal_too_vague=False, on_clinical_trial=False, matches=[],
            proposal_components=["FOLFOX"], reason="Same regimen.", parse_status="parsed", attempts=1,
            finish_reason="stop", reasoning_text="Teacher reasoning.",
            response_metadata={"endpoint": "http://teacher-a/v1", "request_model": "model-a",
                               "model_root": "root-a", "row_idx": 0},
        ))
        return [{}], {"undispatched": 0}

    monkeypatch.setattr("matchminer_ai.matching.treatment_check.check_proposed_treatments_with_llm", fake_check)
    tc.label(SimpleNamespace(data_dir=str(tmp_path), splits=None, model="requested-model", reasoning_effort="high",
                             max_tokens=100, dispatch_before=None, chunk=20, max_in_flight=2,
                             servers_file=None, endpoint=["http://teacher-a/v1"], request_timeout=10))
    label = read_jsonl(tmp_path / "labels.jsonl")[0]
    assert label["teacher_provenance"] == {"endpoint": "http://teacher-a/v1", "request_model": "model-a",
                                           "model_root": "root-a"}
    assert json.loads((tmp_path / "labels.json").read_text())["model"] == "requested-model"


def test_prepare_includes_the_trial_target_on_every_question_set(tmp_path, monkeypatch):
    row = pair()
    row["space"]["catalog"] = "pdq"
    write_jsonl(tmp_path / "pairs.jsonl", [row])
    write_jsonl(tmp_path / "labels.jsonl", [dict(
        patient_id=row["patient_id"], kind="trial_administered", split="train",
        proposal="FOLFOX as part of a clinical trial", verdict="listed", proposal_too_vague=False,
        on_clinical_trial=True, matches=[],
    )])
    transformers = ModuleType("transformers")

    class Tokenizer:
        def __call__(self, texts, add_special_tokens=False):
            return {"input_ids": [[0] * len(text.split()) for text in texts]}

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return Tokenizer()

    transformers.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    tc.prepare(SimpleNamespace(data_dir=str(tmp_path), base_model="base", base_revision="revision", max_length=10000))

    examples = read_jsonl(tmp_path / "examples.jsonl")
    assert len(examples) == 1
    example = examples[0]
    assert example["answers"]["on_clinical_trial"] == "yes"
    assert "on_clinical_trial" in example["questions"]
    assert len(example["questions"]) == 2 + 4 * len(row["space"]["treatment_options"])
    manifest = json.loads((tmp_path / "prepared.json").read_text())
    assert manifest["answers"]["train:on_clinical_trial:yes"] == 1
    assert tc._family("on_clinical_trial") == "on_clinical_trial"


def test_prepare_refuses_labels_without_the_trial_target(tmp_path):
    row = pair()
    write_jsonl(tmp_path / "pairs.jsonl", [row])
    write_jsonl(tmp_path / "labels.jsonl", [dict(
        patient_id=row["patient_id"], kind="own", split="train", proposal="FOLFOX", verdict="listed",
        proposal_too_vague=False, matches=[],
    )])
    with pytest.raises(ValueError, match="predate on_clinical_trial"):
        tc.prepare(SimpleNamespace(data_dir=str(tmp_path), base_model="unused", base_revision="unused",
                                   max_length=10000))
