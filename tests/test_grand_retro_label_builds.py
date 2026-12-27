"""The label_builds stage's reading and tallies (synthetic label records)."""

import json

import pytest

from matchminer_ai.evaluation.grand_retro import fidelity_rankers as fr
from matchminer_ai.evaluation.grand_retro import label_builds as lb

A, B = "org/model-FP8", "org/model-NVFP4"


def _records(path, rows):
    path.mkdir(parents=True, exist_ok=True)
    with (path / "labels.jsonl").open("w") as f:
        for patient, cohort, build in rows:
            record = {"patient_id": patient, "cohort_id": cohort, "reasoning": "x" * 50, "endpoint": "http://h/v1/"}
            if build:
                record["served_model"] = {"id": build}
            f.write(json.dumps(record) + "\n\n")
    return path


def _scores(yes):
    out = {}
    for key, value in yes.items():
        answers = {label: "no" for label in fr.LABELS}
        answers["reasonableness"] = "yes" if value else "no"
        out[key] = {"answers": answers, "score": int(value)}
    return out


def test_read_builds_keeps_the_served_model_and_marks_a_missing_one(tmp_path):
    frame = lb.read_builds(_records(tmp_path / "a", [("p1", "c1", A), ("p2", "c1", None)]))
    assert frame.columns.tolist() == ["patient_id", "cohort_id", "build", "endpoint"]
    assert frame.build.tolist() == [A, lb.NOT_RECORDED]


def test_read_builds_refuses_two_records_of_one_pair(tmp_path):
    with pytest.raises(ValueError, match="more than one label record"):
        lb.read_builds(_records(tmp_path / "a", [("p1", "c1", A), ("p1", "c1", B)]))


def test_tally_counts_each_set_and_splits_agreement_by_build(tmp_path):
    earlier = lb.read_builds(_records(tmp_path / "e", [("p1", "c1", A), ("p2", "c1", A), ("p3", "c1", B)]))
    current = lb.read_builds(_records(tmp_path / "n", [("p1", "c1", A), ("p3", "c1", A), ("p4", "c1", B),
                                                       ("p5", "c1", B)]))
    first = _scores({("p1", "c1"): True, ("p2", "c1"): False, ("p3", "c1"): True})
    second = _scores({("p1", "c1"): True, ("p3", "c1"): False, ("p4", "c1"): True, ("p5", "c1"): False})
    t = lb.tally(earlier, current, first, second)
    assert t["builds"] == [A, B]
    s = t["sets"]
    assert s["earlier"]["pairs"] == 3 and s["earlier"]["builds"][A] == {"pairs": 2, "reasonable": 1, "share": 0.5}
    assert s["new"]["pairs"] == 2 and s["new"]["builds"] == {B: {"pairs": 2, "reasonable": 1, "share": 0.5}}
    # agreement pairs (p1, p3): first labels by A and B, second labels both by A
    assert s["agreement_first"]["builds"] == {A: {"pairs": 1, "reasonable": 1, "share": 1.0},
                                              B: {"pairs": 1, "reasonable": 1, "share": 1.0}}
    assert s["agreement_second"]["builds"] == {A: {"pairs": 2, "reasonable": 1, "share": 0.5}}
    g = t["agreement"]
    assert g["all"]["pairs"] == 2 and g["all"]["questions"]["reasonableness"]["agreement"] == 0.5
    assert g["same_build"]["pairs"] == 1 and g["same_build"]["questions"]["reasonableness"]["agreement"] == 1.0
    assert g["different_build"]["pairs"] == 1 and g["different_build"]["questions"]["reasonableness"]["agreement"] == 0
    assert [(r["first"], r["second"], r["pairs"]) for r in g["by_builds"]] == [(A, A, 1), (B, A, 1)]


def test_tally_refuses_records_and_scores_of_different_pairs(tmp_path):
    earlier = lb.read_builds(_records(tmp_path / "e", [("p1", "c1", A)]))
    current = lb.read_builds(_records(tmp_path / "n", [("p2", "c1", A)]))
    with pytest.raises(ValueError, match="different pairs"):
        lb.tally(earlier, current, _scores({("p1", "c1"): True}), _scores({("p9", "c1"): True}))
