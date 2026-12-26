"""The Benchmarking tab on a grand retrospective run (fabricated data, no PHI): its fidelity stages found three folders
down and served in the retro_fidelity layout, and its guideline concordance view (aggregates only, small cells
suppressed, no patient IDs or free text)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

LABELS = ("reasonableness", "cancer_type", "burden", "treatment_history", "biomarker")
# Free text and identifiers that must never reach the concordance endpoint.
SECRETS = ("SECRETPROPOSAL", "SECRETREASON", "SECRETAGENT", "SECRETNOTE", "PSECRET", "TPSECRET", "SUMSECRET")


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2))


def _receipt(folder, kind, content, identity=None):
    from matchminer_ai.training.trialspace import stage

    folder.mkdir(parents=True, exist_ok=True)
    stage.write_receipt(folder, kind, identity or {"synthetic": True}, [], content=content)


# --------------------------------------------------------------------------- fidelity stages


def _lists(rng, workflow, queries, candidates, cohorts_of):
    """Ranker B (TrialSpace order) and D (a reshuffle, standing in for the composite rerank) of each query."""
    from matchminer_ai.evaluation.grand_retro.fidelity import rankers

    b, d = rankers()
    rows = []
    for q in queries:
        pairs = cohorts_of(q)[:candidates]
        for rank, (patient, cohort) in enumerate(pairs, 1):
            rows.append(dict(workflow=workflow, ranker=b, query_id=q, patient_id=patient, cohort_id=cohort,
                             rank=rank))
        for rank, i in enumerate(rng.permutation(len(pairs)), 1):
            patient, cohort = pairs[i]
            rows.append(dict(workflow=workflow, ranker=d, query_id=q, patient_id=patient, cohort_id=cohort,
                             rank=rank))
    return pd.DataFrame(rows)


def _teacher_and_decide(rng, lists):
    from matchminer_ai.evaluation.retro_fidelity.metrics import match_score

    keys = sorted(set(zip(lists.patient_id, lists.cohort_id)))
    teacher, rows = {}, []
    for key in keys:
        p = {label: float(rng.uniform(0.02, 0.98)) for label in LABELS}
        answers = {label: "yes" if rng.uniform() < p[label] else "no" for label in LABELS}
        teacher[key] = dict(answers=answers, score=match_score(answers))
        rows.append(dict(patient_id=key[0], cohort_id=key[1], **{f"p_{k}": v for k, v in p.items()}))
    return teacher, pd.DataFrame(rows).set_index(["patient_id", "cohort_id"])


def make_fidelity_trials(folder, rng):
    from matchminer_ai.evaluation.grand_retro import fidelity as f

    folder.mkdir(parents=True)
    status = f.Status(folder, ["lists", "corpus", "label_match", "decide_match", "criteria_sample", "label_criteria",
                               "decide_criteria", "metrics"])
    for job in status.jobs:
        status.set(job, "running")
        status.set(job, "done", 0)
    _write_json(folder / "design_notes.json", f.design_notes(12, 6, 200, 3))
    patients = [f"SUMSECRET{i}" for i in range(12)]
    cohorts = [f"NCT0000{i:02d}-cohort" for i in range(25)]
    pc = _lists(rng, "patient_centric", [f"TPSECRET{i}" for i in range(12)], 25,
                lambda q: [(patients[int(q.removeprefix("TPSECRET"))], c) for c in cohorts])
    tc = _lists(rng, "trial_centric", [f"{c}|2025" for c in cohorts[:6]], 12,
                lambda q: [(p, q.split("|")[0]) for p in patients])
    lists = pd.concat([pc, tc], ignore_index=True)
    teacher, decide = _teacher_and_decide(rng, lists)
    top = lists[lists["rank"] <= 20].drop_duplicates(["patient_id", "cohort_id"]).head(60)
    lines = pd.DataFrame({"patient_id": top.patient_id.repeat(3).to_numpy(), "cohort_id": top.cohort_id.repeat(3).to_numpy(),
                          "stratum": top.workflow.repeat(3).to_numpy(),
                          "criterion_type": ["inclusion", "exclusion", "inclusion"] * len(top),
                          "yes": rng.uniform(size=3 * len(top)) < 0.6, "p_yes": rng.uniform(size=3 * len(top)),
                          "reasonable": rng.uniform(size=3 * len(top)) < 0.5})
    person_of = {p: i for i, p in enumerate(patients)}
    query_person = {f"TPSECRET{i}": i for i in range(12)}
    metrics = f.assemble_metrics(lists, teacher, decide, person_of,
                                 {"patient_centric": query_person.__getitem__,
                                  "trial_centric": lambda q: q.rsplit("|", 1)[0]}, lines, draws=20)
    metrics["counts"] = dict(timepoints=12, patient_centric_queries=12, trial_centric_queries=6, cohorts=25,
                             labeled_pairs=len(teacher), criteria_lines_scored=len(lines))
    metrics["criteria_sample"] = dict(kind="stratified", strata={"patient_centric/x": 90, "trial_centric/x": 90},
                                      per_stratum=100, seed=23, lines=len(lines))
    metrics["clusters"] = dict(patient_centric="person", trial_centric="trial")
    _write_json(folder / "metrics" / "metrics.json", metrics)
    (folder / "report.md").write_text(f.report("Grand retrospective: trial matching", metrics, ["Synthetic."]))
    for name, kind in (("corpus", "retro-corpus"), ("candidates_match", "retro-lists"),
                       ("candidates_criteria", "retro-lists"), ("labels/match", "retro-labels"),
                       ("labels/criteria", "retro-labels")):
        _receipt(folder / name, kind, {"pairs": 100})
    _receipt(folder, "grand-retro-fidelity_trials", metrics["counts"], {"candidates": 30, "top": 20})
    return metrics


def make_fidelity_guidelines(folder, rng):
    """In progress: no stage receipt yet (found by its folder name and jobs)."""
    from matchminer_ai.evaluation.grand_retro import fidelity as f

    folder.mkdir(parents=True)
    status = f.Status(folder, ["lists", "corpus", "label_match", "metrics"])
    for job in status.jobs:
        status.set(job, "running")
        status.set(job, "done", 0)
    _write_json(folder / "design_notes.json", ["Sample: synthetic.", "Candidates: top 20 guideline spaces."])
    patients = [f"SUMSECRET{i}" for i in range(15)]
    spaces = [f"nccn-space-{i}" for i in range(20)]
    lists = _lists(rng, "patient_centric", [f"TPSECRET{i}" for i in range(15)], 20,
                   lambda q: [(patients[int(q.removeprefix("TPSECRET"))], s) for s in spaces])
    teacher, decide = _teacher_and_decide(rng, lists)
    person_of = {p: i for i, p in enumerate(patients)}
    metrics = f.assemble_metrics(lists, teacher, decide, person_of,
                                 {"patient_centric": lambda q: int(q.removeprefix("TPSECRET")),
                                  "trial_centric": lambda q: q}, None, retrieval_tops=(1, 5), by_ranker=False,
                                 draws=20)
    metrics["counts"] = dict(timepoints=15, spaces=20, labeled_pairs=len(teacher))
    metrics["clusters"] = dict(patient_centric="person")
    _write_json(folder / "metrics" / "metrics.json", metrics)
    _receipt(folder / "corpus", "retro-corpus", {"patients": 15})
    return metrics


# --------------------------------------------------------------------------- guideline stages

# Checked decision points per guideline and their spaces' items: A has enough of everything, B is shown, C is a small
# group (fewer than 11) whose metrics must be hidden.
GUIDELINES = {"Guideline A": (30, ["CT chest", "Biopsy", "Bone scan"]), "Guideline B": (15, ["CT chest", "MRI brain"]),
              "Guideline C": (4, ["CT chest", "PET"])}


def make_workup(folder, evaluations=True):
    from matchminer_ai.evaluation.grand_retro import guidelines as g

    decisions, states = [], []
    n = 0
    for guideline, (count, items) in GUIDELINES.items():
        for i in range(count):
            n += 1
            did = f"TPSECRET{n}"
            for index, item in enumerate(items):
                if item == "Biopsy":  # 22 done, 5 not done, 3 unknown: two small cells and their complement
                    state = "done" if i < 22 else ("not_done" if i < 27 else "unknown")
                elif item == "CT chest":
                    state = "done" if (i % 4) else "not_done"
                else:
                    state = "done" if i % 2 else "unknown"
                states.append(dict(decision_id=did, space_trial_id=f"space-{guideline[-1]}", item_index=index,
                                   item=item, note_units=3, yes_units=int(state == "done"),
                                   no_units=int(state == "not_done"), failed_units=0, state=state,
                                   patient_id=f"PSECRET{n}", timepoint_id=did, disease="Disease",
                                   guideline=guideline))
            decisions.append(dict(decision_id=did, patient_id=f"PSECRET{n}", timepoint_id=did,
                                  timepoint_date=pd.Timestamp("2025-03-01"), first_start=pd.Timestamp("2025-03-10"),
                                  days_to_start=9, start_kinds=["new_agent"], space_trial_id=f"space-{guideline[-1]}",
                                  space_name=f"{guideline} space", catalog="cat", disease="Disease",
                                  guideline=guideline, match=True, has_summary=True, workup_checked=True))
    for i in range(6):  # no matched space: not checked
        n += 1
        decisions.append(dict(decision_id=f"TPSECRET{n}", patient_id=f"PSECRET{n}", timepoint_id=f"TPSECRET{n}",
                              timepoint_date=pd.Timestamp("2025-03-01"), first_start=pd.Timestamp("2025-03-10"),
                              days_to_start=9, start_kinds=["new_agent"], space_trial_id=None, space_name=None,
                              catalog=None, disease=None, guideline=None, match=False, has_summary=True,
                              workup_checked=False))
    states = pd.DataFrame(states)
    decisions = pd.DataFrame(decisions)
    per = states.groupby("decision_id").agg(items=("state", "size"), done=("state", lambda s: int((s == "done").sum())),
                                            not_done=("state", lambda s: int((s == "not_done").sum())),
                                            unknown=("state", lambda s: int((s == "unknown").sum())),
                                            note_units=("note_units", "first")).reset_index()
    decisions = decisions.merge(per, on="decision_id", how="left")
    decisions["completion"] = decisions.done / decisions["items"]
    folder.mkdir(parents=True)
    decisions.to_parquet(folder / "decision_points.parquet", index=False)
    states.to_parquet(folder / "workup_items.parquet", index=False)
    counts = g.workup_counts(decisions, states)
    _write_json(folder / "counts.json", counts)
    (folder / "report.md").write_text(g.workup_report(decisions, states, counts))
    data = folder / "label_data"
    _write_json(data / "pairs.json", {"source": "grand retrospective decision points", "pairs": {"test": 49},
                                      "note_rows": 300, "items": len(states), "lookback_days": 60})
    pd.DataFrame({"patient_id": ["TPSECRET1"], "note_id": ["n1"], "note_text": ["SECRETNOTE text"],
                  "note_date": ["2025-02-01"], "note_type": ["Clinic"]}).to_parquet(data / "notes.parquet")
    (data / "labels.jsonl").write_text(json.dumps({"patient_id": "TPSECRET1", "unit": "0.0", "item_index": 0,
                                                   "done": "yes", "reason": "SECRETREASON"}) + "\n")
    if evaluations:
        block = dict(n=1200, positives=480, auroc=0.91, average_precision=0.84, agreement=0.87, precision=0.8,
                     recall=0.78)
        for tag, adapter in (("base", None), ("lora", "/models/adapters/workup_lora_r16")):
            _write_json(data / f"metrics_{tag}.json", dict(
                tag=tag, split="test", model="google/medgemma-27b", revision="abc123", adapter=adapter, cutoff=0.5,
                seconds=12.5, states=400, per_question=block, per_patient_item=dict(block, n=300, positives=7),
                model_metadata={"device": "cuda:0"}))
    _receipt(folder, "grand-retro-workup", counts)
    return decisions, states, counts


def make_treatment(folder):
    from matchminer_ai.evaluation.grand_retro import guidelines as g

    plan = {"Guideline A": [("listed", 18), ("listed_conditions_unclear", 6), ("not_listed", 12), ("too_vague", 2),
                            ("partly_listed", 6)],
            "Guideline B": [("listed", 12), ("not_listed", 2)],
            "Guideline C": [("listed", 3), ("off_pathway_only", 2)]}
    rows, n = [], 0
    for guideline, verdicts in plan.items():
        for verdict, count in verdicts:
            for _ in range(count):
                n += 1
                options = ["Option alpha", "Option beta"] if verdict.startswith("listed") else ["Option gamma"]
                rows.append(dict(patient_id=f"PSECRET{n}", timepoint_id=f"TPSECRET{n}",
                                 timepoint_date=pd.Timestamp("2025-04-01"), summary_key=f"SUMSECRET{n}",
                                 space_trial_id="space", space_name=f"{guideline} space", disease="Disease",
                                 guideline=guideline, match=True, new_tx_30d=True, agents=["SECRETAGENT"],
                                 trial=False, proposal="SECRETPROPOSAL regimen", decision_point=n % 5 != 0,
                                 space_has_options=True, checkable=True, checked=True, verdict=verdict, parse_status="ok", matched_options=options,
                                 match_fits=["fits"] * len(options), reason="SECRETREASON because"))
    for verdict in (None, None):  # the answer could not be read
        n += 1
        rows.append(dict(rows[0], patient_id=f"PSECRET{n}", timepoint_id=f"TPSECRET{n}", verdict=verdict,
                         matched_options=[], match_fits=[], reason=None))
    for _ in range(3):  # no matched space: not checked
        n += 1
        rows.append(dict(rows[0], patient_id=f"PSECRET{n}", timepoint_id=f"TPSECRET{n}", match=False,
                         checkable=False, checked=False, verdict=None, matched_options=[], match_fits=[], reason=None))
    for _ in range(2):  # a matched space without treatment options: not checked
        n += 1
        rows.append(dict(rows[0], patient_id=f"PSECRET{n}", timepoint_id=f"TPSECRET{n}", space_has_options=False,
                         checked=False, verdict=None, matched_options=[], match_fits=[], reason=None))
    frame = pd.DataFrame(rows)
    folder.mkdir(parents=True)
    frame.to_parquet(folder / "treatment_checks.parquet", index=False)
    counts = g.treatment_counts(frame)
    _write_json(folder / "counts.json", counts)
    (folder / "report.md").write_text(g.treatment_report(frame, counts))
    return frame, counts


def make_guidelines(folder):
    diseases = ["Breast"] * 40 + ["Lung"] * 25 + ["Rare"] * 3 + [None] * 2
    rows = [dict(patient_id=f"PSECRET{i}", timepoint_id=f"TPSECRET{i}", summary_key=f"SUMSECRET{i}",
                 new_tx_30d=i % 2 == 0, fidelity_sample=False, space_trial_id="space", disease=d,
                 guideline=f"{d} guideline" if d else None, match=d is not None and i % 7 != 0,
                 match_quality_reasonableness=0.8) for i, d in enumerate(diseases)]
    frame = pd.DataFrame(rows)
    folder.mkdir(parents=True)
    frame.to_parquet(folder / "timepoint_spaces.parquet", index=False)
    counts = {"timepoints": len(frame), "distinct_summaries": len(frame), "spaces": 7, "catalogs": 3,
              "candidate_pairs": 20 * len(frame), "timepoints_matched": int(frame["match"].sum()),
              "timepoints_no_match": int((~frame["match"]).sum()), "new_tx_timepoints": int(frame.new_tx_30d.sum()),
              "new_tx_timepoints_matched": int((frame.new_tx_30d & frame["match"]).sum()), "fidelity_timepoints": 0,
              "matched_diseases": 3, "matched_spaces": 5, "median_top_reasonableness": 0.8}
    _write_json(folder / "counts.json", counts)
    return frame, counts


def make_grand_retro(root, *, evaluations=True):
    rng = np.random.default_rng(7)
    out = {"trials": make_fidelity_trials(root / "fidelity_trials", rng),
           "guideline_fidelity": make_fidelity_guidelines(root / "fidelity_guidelines", rng),
           "workup": make_workup(root / "workup", evaluations), "treatment": make_treatment(root / "treatment"),
           "guidelines": make_guidelines(root / "guidelines")}
    return out


def make_retro_fidelity(folder):
    """An older retro_fidelity run (its own layout, by-ranker tables)."""
    value = dict(value=0.9, low=0.85, high=0.95)
    family = dict(n=200, clusters=40, prevalence_yes=0.6, auroc=value)
    _write_json(folder / "run_status.json", {"jobs": {"metrics": {"state": "done", "tries": 1}}})
    _write_json(folder / "metrics" / "metrics.json", {
        "decision": {"pooled": {"reasonableness": family, "boilerplate": family},
                     "by_ranker": {"trialspace_round2": {"counts": {}, "pooled": {"reasonableness": family}}}}})
    _receipt(folder / "lists_c", "retro-lists", {"k": 100})


@pytest.fixture(scope="module")
def phi(tmp_path_factory):
    """Built once: the tests only read it."""
    root = tmp_path_factory.mktemp("grand_retro") / "phi"
    made = make_grand_retro(root / "grand_retro_test_20261223" / "sample_1")
    make_retro_fidelity(root / "evals" / "retro_soc")
    return root, made


def _client(benchmarks):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from matchminer_ai.apps.dashboard.routes.benchmarking import router

    app = FastAPI()
    app.include_router(router(benchmarks))
    return TestClient(app)


def _by_name(runs):
    return {(r["folder"], r["name"]): r for r in runs}


# --------------------------------------------------------------------------- tests


def test_grand_retro_runs_are_found_three_folders_down_beside_older_runs(phi):
    from matchminer_ai.apps.dashboard.benchmarking import Benchmarks

    root, _ = phi
    runs = _by_name(_client(Benchmarks("real", roots=[root])).get("/api/benchmarks").json()["runs"])
    assert set(runs) == {("grand_retro_test_20261223", "sample_1"), ("sample_1", "fidelity_trials"),
                         ("sample_1", "fidelity_guidelines"), ("evals", "retro_soc")}
    concordance = runs[("grand_retro_test_20261223", "sample_1")]
    assert concordance["kind"] == "concordance" and concordance["has_metrics"]
    assert concordance["stages"] == {"guidelines": True, "workup": True, "treatment": True}
    assert concordance["evaluations"] == 2
    trials = runs[("sample_1", "fidelity_trials")]
    assert trials["kind"] == "fidelity" and trials["grand_retro"] == "trials" and trials["jobs"] == {"done": 8}
    assert runs[("sample_1", "fidelity_guidelines")]["grand_retro"] == "guidelines"  # no receipt yet: name and jobs
    assert "grand_retro" not in runs[("evals", "retro_soc")]


def test_grand_retro_fidelity_pages_keep_the_retro_fidelity_layout(phi):
    from matchminer_ai.apps.dashboard.benchmarking import GRAND_RETRO_NOTE, Benchmarks
    from matchminer_ai.apps.dashboard.core.errors import InputError

    root, _ = phi
    benchmarks = Benchmarks("real", roots=[root])
    client = _client(benchmarks)
    runs = _by_name(client.get("/api/benchmarks").json()["runs"])

    trials = client.get(f"/api/benchmarks/fidelity/{runs[('sample_1', 'fidelity_trials')]['id']}").json()
    assert trials["grand_retro"] == {"kind": "trials", "folder": "sample_1", "top": 20, "candidates": 30}
    assert {"run", "corpus", "candidates_match", "candidates_criteria", "labels/match", "labels/criteria"} <= set(
        trials["stages"])
    metrics = trials["metrics"]
    assert set(metrics["retrieval"]["table"]) == {f"{w}/{r}" for w in ("patient_centric", "trial_centric")
                                                  for r in ("trialspace_round2", "trialspace_round2_composite")}
    assert metrics["retrieval"]["top"] == 20 and "retrieval_top1" not in metrics and metrics["clusters"]
    pooled = metrics["decision"]["pooled"]
    assert "criterion (all lines) - MatchEval-reasonable pairs" in pooled and "boilerplate" not in pooled
    assert set(metrics["decision"]["by_ranker"]) == {"trialspace_round2", "trialspace_round2_composite"}
    assert len(trials["design_notes"]) == 7

    guide_id = runs[("sample_1", "fidelity_guidelines")]["id"]
    guide = client.get(f"/api/benchmarks/fidelity/{guide_id}").json()
    assert guide["grand_retro"]["kind"] == "guidelines" and guide["grand_retro"]["candidates"] == 20
    assert "run" not in guide["stages"] and "corpus" in guide["stages"]
    m = guide["metrics"]
    assert m["retrieval"]["top"] == 5 and m["retrieval_top1"]["top"] == 1
    assert set(m["decision"]) == {"pooled", "patient_centric"}  # no by_ranker, no trial-centric
    assert set(m["retrieval"]["table"]) == {"patient_centric/trialspace_round2",
                                            "patient_centric/trialspace_round2_composite"}

    # The grand retrospective's Table 1 is its own stage: no Table 1 or PDF here
    assert client.get(f"/api/benchmarks/fidelity/{guide_id}/table1").json() == {"status": "unavailable",
                                                                                 "note": GRAND_RETRO_NOTE}
    with pytest.raises(InputError, match="table1 stage"):
        benchmarks.export(guide_id)

    old = client.get(f"/api/benchmarks/fidelity/{runs[('evals', 'retro_soc')]['id']}").json()
    assert old["grand_retro"] is None and set(old["stages"]) == {"lists_c"}


def test_concordance_aggregates_with_small_cells_suppressed(phi):
    from matchminer_ai.apps.dashboard.benchmarking import Benchmarks

    root, made = phi
    client = _client(Benchmarks("real", roots=[root]))
    runs = _by_name(client.get("/api/benchmarks").json()["runs"])
    view = client.get(f"/api/benchmarks/concordance/{runs[('grand_retro_test_20261223', 'sample_1')]['id']}").json()
    assert view["name"] == "sample_1" and view["small"] == 11 and "<11" in view["rule"]

    # workup: counts.json as written, small counts hidden
    workup = view["workup"]
    _, states, counts = made["workup"]
    assert workup["counts"]["decision_points"] == counts["decision_points"] == 55
    assert workup["counts"]["decision_points_checked"] == 49
    assert workup["counts"]["mean_completion"] == pytest.approx(counts["mean_completion"])
    assert workup["finished_at"]
    rows = {r["guideline"]: r for r in workup["by_guideline"]["rows"]}
    assert rows["Guideline A"]["decision_points"]["n"] == 30 and rows["Guideline A"]["items"]["n"] == 90
    b = rows["Guideline B"]  # 15, hidden (*) so that C's 4 does not follow from the total: its rates stay
    assert b["decision_points"]["text"] == "*" and b["items"] is None and b["mean_completion"] is not None
    small = rows["Guideline C"]  # 4 decision points: hidden with its metrics
    assert small["decision_points"] == {"n": None, "pct": None, "text": "<11"}
    assert small["items"] is None and small["done_share"] is None and small["mean_completion"] is None
    a = made["workup"][0]
    a = a[a.guideline == "Guideline A"]
    assert rows["Guideline A"]["mean_completion"] == pytest.approx(a.completion.mean())
    assert rows["Guideline A"]["done_share"] == pytest.approx(a.done.sum() / a["items"].sum())
    total = workup["by_guideline"]["total"]
    assert total["decision_points"]["n"] == 49 and total["items"]["n"] == len(states)

    items = {r["item"]: r for r in workup["by_item"]}
    assert set(items) == {"CT chest", "Biopsy", "Bone scan"}  # MRI brain (15), PET (4): under 20 checks
    assert items["CT chest"]["checks"] == 49
    biopsy = items["Biopsy"]  # 22 / 5 / 3: the small cells and the complement that would give them away
    assert [biopsy[s]["text"] for s in ("done", "not_done", "unknown")] == ["*", "<11", "<11"]
    assert all(biopsy[s]["n"] is None and biopsy[s]["pct"] is None for s in ("done", "not_done", "unknown"))
    ct = items["CT chest"]
    assert ct["done"]["n"] + ct["not_done"]["n"] == 49 and ct["unknown"]["n"] == 0

    bins = workup["completion"]
    assert [b["key"] for b in bins] == ["none", "lt25", "25", "50", "75", "all"]
    assert sum(b["decision_points"]["n"] or 0 for b in bins) <= 49
    assert any(b["decision_points"]["text"] for b in bins) or sum(b["decision_points"]["n"] for b in bins) == 49

    lora = workup["lora"]
    assert lora["label_data"]["decision_points"]["n"] == 49 and lora["label_data"]["labeled"]
    evaluations = {e["tag"]: e for e in lora["evaluations"]}
    assert set(evaluations) == {"base", "lora"}
    assert evaluations["base"]["adapter"] is None and evaluations["lora"]["adapter"] == "workup_lora_r16"
    assert evaluations["lora"]["per_question"]["auroc"] == 0.91
    assert evaluations["lora"]["per_patient_item"]["positives"]["text"] == "<11"  # 7 positives
    assert "model_metadata" not in evaluations["lora"]

    # treatment: verdicts, concordance overall and by guideline, matched options
    treatment = view["treatment"]
    frame, tcounts = made["treatment"]
    assert treatment["counts"]["timepoints_checked"] == tcounts["timepoints_checked"] == 65
    # 2 matched timepoints were not checked: the checked count totals the verdicts, so the matched count is hidden
    assert tcounts["timepoints_matched"] == 67 and treatment["counts"]["timepoints_matched"] == "*"
    assert treatment["counts"]["verdict_too_vague"] == "<11" and treatment["counts"]["verdict_failed"] == "<11"
    assert treatment["counts"].get("timepoints_space_without_options", "<11") == "<11"
    verdicts = {v["verdict"]: v for v in treatment["verdicts"]}
    assert verdicts["listed"]["timepoints"]["n"] == 33 and verdicts["listed"]["concordant"]
    assert verdicts["none"]["label"].startswith("No verdict") and verdicts["none"]["timepoints"]["text"] == "<11"
    assert verdicts["listed_conditions_not_met"]["timepoints"] == {"n": 0, "pct": 0.0, "text": None}
    checked = frame[frame.checked]
    decided = checked[checked.verdict.notna() & checked.verdict.ne("too_vague")]
    tp = treatment["concordance"]["timepoints"]
    assert tp["decided"]["n"] == len(decided)
    assert tp["concordant"]["pct"] == pytest.approx(100 * decided.verdict.isin(["listed", "listed_conditions_unclear"]).mean())
    assert treatment["counts"]["fraction_concordant"] == pytest.approx(tcounts["fraction_concordant"])
    by = {r["guideline"]: r for r in treatment["by_guideline"]}
    dp_a = decided[decided.decision_point & (decided.guideline == "Guideline A")]
    assert by["Guideline A"]["decision_points"]["n"] == len(dp_a)
    assert by["Guideline A"]["concordant"]["pct"] == pytest.approx(
        100 * dp_a.verdict.isin(["listed", "listed_conditions_unclear"]).mean())
    assert by["Guideline C"]["decision_points"]["text"] == "<11" and by["Guideline C"]["concordant"] is None
    assert by["Guideline B"]["decision_points"]["text"] == "*" and by["Guideline B"]["concordant"]["n"] is None
    options = {o["guideline"]: o["options"] for o in treatment["options"]}
    assert "Guideline C" not in options  # a small group's options are not listed
    assert options["Guideline A"][0]["name"] in ("Option alpha", "Option beta")
    assert {o["name"] for o in options["Guideline A"]} == {"Option alpha", "Option beta", "Option gamma"}

    # guidelines: match share and diseases
    guidelines = view["guidelines"]
    spaces, _ = made["guidelines"]
    assert guidelines["matched"]["pct"] == pytest.approx(100 * spaces["match"].mean())
    assert guidelines["counts"]["catalogs"] == 3  # catalog counts are never suppressed
    assert guidelines["new_treatment_matched"]["text"] == "*"  # 29 of 35: the 6 unmatched are a small cell
    assert guidelines["counts"]["new_tx_timepoints_matched"] == "*" and guidelines["counts"]["new_tx_timepoints"] == 35
    diseases = {d["disease"]: d["timepoints"] for d in guidelines["diseases"]}
    assert diseases["Breast"]["n"] == int((spaces["match"] & spaces.disease.eq("Breast")).sum())
    assert diseases["Rare"]["text"] == "<11"


def test_concordance_endpoint_never_returns_patient_ids_or_free_text(phi):
    from matchminer_ai.apps.dashboard.benchmarking import Benchmarks

    root, made = phi
    client = _client(Benchmarks("real", roots=[root]))
    runs = _by_name(client.get("/api/benchmarks").json()["runs"])
    run_id = runs[("grand_retro_test_20261223", "sample_1")]["id"]
    text = client.get(f"/api/benchmarks/concordance/{run_id}").text
    listing = client.get("/api/benchmarks").text
    for secret in SECRETS:
        assert secret not in text and secret not in listing
    frame, _ = made["treatment"]
    for value in (*frame.patient_id, *frame.timepoint_id, *frame.proposal, *frame.reason.dropna()):
        assert str(value) not in text
    assert "report.md" not in text and "Biopsy" in text  # catalog item names are aggregates' labels


def test_concordance_without_lora_metrics_and_with_only_some_stages(tmp_path):
    from matchminer_ai.apps.dashboard.benchmarking import Benchmarks
    from matchminer_ai.apps.dashboard.core.errors import InputError

    run = tmp_path / "phi" / "grand_retro_x" / "sample_2"
    make_workup(run / "workup", evaluations=False)
    benchmarks = Benchmarks("real", roots=[tmp_path / "phi"])
    [row] = benchmarks.runs()
    assert row["kind"] == "concordance" and row["stages"] == {"guidelines": False, "workup": True, "treatment": False}
    assert row["evaluations"] == 0
    view = benchmarks.concordance(row["id"])
    assert view["workup"]["lora"]["evaluations"] == [] and view["treatment"] is None and view["guidelines"] is None
    with pytest.raises(InputError):
        benchmarks.fidelity(row["id"])  # not a fidelity run
    # a new evaluation shows without a restart (the view is cached by the files' times)
    _write_json(run / "workup" / "label_data" / "metrics_new.json",
                dict(tag="new", split="test", per_question=dict(n=5, positives=2, auroc=0.7)))
    [evaluation] = benchmarks.concordance(row["id"])["workup"]["lora"]["evaluations"]
    assert evaluation["per_question"] == {"n": {"n": None, "pct": None, "text": "<11"}, "positives": None,
                                          "auroc": None, "average_precision": None, "agreement": None,
                                          "precision": None, "recall": None}


def test_suppression_helpers_follow_table_1():
    from matchminer_ai.apps.dashboard import concordance as c

    assert c.lone(0) == {"n": 0, "pct": None, "text": None} and c.lone(10)["text"] == "<11"
    assert c.lone(11)["n"] == 11
    assert c.rate(5, 100) == {"n": None, "pct": None, "text": "<11"}
    assert c.rate(95, 100)["text"] == "*"  # its complement is small
    assert c.rate(50, 100) == {"n": 50, "pct": 50.0, "text": None}
    assert c.rate(3, 8)["text"] == "<11" and c.rate(0, 8)["text"] == "<11"  # no rate of fewer than 11
    view = c.counts_view("treatment", {"timepoints_checked": 100, "verdict_listed": 60, "verdict_not_listed": 35,
                                       "verdict_too_vague": 5, "verdict_failed": 0, "trial_only": 3,
                                       "fraction_concordant": 0.6, "patients": 90})
    assert view["verdict_too_vague"] == "<11" and view["verdict_not_listed"] == "*" and view["verdict_listed"] == 60
    assert view["verdict_failed"] == 0 and view["trial_only"] == "<11" and view["patients"] == 90
    assert c.counts_view("guidelines", {"catalogs": 3, "spaces": 7, "timepoints": 5})["catalogs"] == 3
    # a subset beside its total: a small rest hides the subset too
    pair = c.counts_view("guidelines", {"new_tx_timepoints": 35, "new_tx_timepoints_matched": 29})
    assert pair == {"new_tx_timepoints": 35, "new_tx_timepoints_matched": "*"}
    assert c.counts_view("guidelines", {"new_tx_timepoints": 60, "new_tx_timepoints_matched": 29})[
        "new_tx_timepoints_matched"] == 29


def test_concordance_decision_model_stages_beside_the_llm(tmp_path):
    """The workup and treatment checks by MatchEval + adapters: the same views, with the engine and the agreement
    with the LLM's answers, small cells suppressed and no patient values."""
    import shutil

    from matchminer_ai.apps.dashboard.benchmarking import Benchmarks
    from matchminer_ai.evaluation.grand_retro import guidelines as g

    run = tmp_path / "phi" / "grand_retro_y" / "sample_3"
    decisions, states, _ = make_workup(run / "workup", evaluations=False)
    frame, _ = make_treatment(run / "treatment")
    dm_states = states.assign(state=["done" if s == "unknown" else s for s in states.state], max_p_done=0.7)
    folder = run / "workup_decision_model"
    folder.mkdir()
    dm_states.to_parquet(folder / "workup_items.parquet", index=False)
    shutil.copy(run / "workup" / "decision_points.parquet", folder / "decision_points.parquet")
    counts = g.workup_counts(decisions, dm_states)
    _write_json(folder / "counts.json", counts)
    _write_json(folder / "agreement.json", g.workup_agreement(states, dm_states))
    identity = {"decision_model": {"model_name": "ksg-dfci/MatchEval-1226", "revision": "6de6f5ec",
                                   "adapter": "ksg-dfci/MatchEval-Guideline-LoRA-1226",
                                   "adapter_fingerprint": "9aaf3d72", "cutoffs": {"done": 0.5, "not_done": 0.5}}}
    _receipt(folder, "grand-retro-workup_decision_model", counts, identity=identity)
    dm_frame = frame.assign(verdict=["not_listed" if v == "listed_conditions_unclear" else v for v in frame.verdict])
    folder = run / "treatment_decision_model"
    folder.mkdir()
    dm_frame.to_parquet(folder / "treatment_checks.parquet", index=False)
    _write_json(folder / "counts.json", g.treatment_counts(dm_frame))
    _write_json(folder / "agreement.json", g.treatment_agreement(frame, dm_frame))

    benchmarks = Benchmarks("real", roots=[tmp_path / "phi"])
    [row] = benchmarks.runs()
    view = benchmarks.concordance(row["id"])
    workup = view["workup_decision_model"]
    assert workup["engine"]["adapter"] == "ksg-dfci/MatchEval-Guideline-LoRA-1226" and "lora" not in workup
    assert workup["counts"]["items_unknown"] == 0 and workup["by_item"]
    agreement = workup["agreement"]
    assert agreement["items_compared"]["n"] > 0 and agreement["agreement"] == 1.0  # unknowns left out
    treatment = view["treatment_decision_model"]
    assert treatment["engine"] is None and treatment["verdicts"]  # no receipt: no engine shown
    t = treatment["agreement"]
    assert 0 < t["verdict_agreement"] < 1 and t["listed_agreement"] < 1
    unclear = next(r for r in t["confusion"] if r["verdict"] == "listed_conditions_unclear")
    assert unclear["total"]["text"] == "<11"  # 6 checks: a small cell
    text = json.dumps(view)
    for secret in SECRETS:
        assert secret not in text
