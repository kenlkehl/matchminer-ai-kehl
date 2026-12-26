"""The grand retrospective's guideline, workup and treatment stages: their pure helpers (synthetic data)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from matchminer_ai.evaluation.grand_retro import guidelines as g


def _tp(rows):
    return pd.DataFrame(rows, columns=["patient_id", "timepoint_id", "timepoint_index", "timepoint_date"]).assign(
        timepoint_date=lambda f: pd.to_datetime(f.timepoint_date))


def test_decision_points_last_timepoint_before_each_start():
    tp = _tp([("a", "a0", 0, "2025-01-01"), ("a", "a1", 1, "2025-01-10"), ("a", "a2", 2, "2025-03-01"),
              ("b", "b0", 0, "2025-02-01")])
    events = pd.DataFrame({"patient_id": ["a", "a", "a", "a", "b"],
                           "event_date": pd.to_datetime(["2025-01-15", "2025-01-20", "2025-03-01", "2025-04-15",
                                                         "2025-02-01"]),
                           "kind": ["new_agent", "trial_registration", "new_agent", "new_agent", "new_agent"]})
    d = g.decision_points(tp, events)
    # a1 precedes the starts of Jan 15 and Jan 20 (both within 30 days): one decision point, first start Jan 15.
    # The Mar 1 start is on a timepoint's day: its last timepoint strictly before is a1, 50 days earlier (none).
    # Apr 15 is 45 days after a2 (none). b's start is on its only timepoint's day (none before).
    assert d.timepoint_id.tolist() == ["a1"]
    row = d.iloc[0]
    assert row.first_start == pd.Timestamp("2025-01-15") and row.days_to_start == 5 and row.starts == 2
    assert row.start_kinds == ["new_agent", "trial_registration"]


def test_decision_points_empty():
    tp = _tp([("a", "a0", 0, "2025-01-01")])
    events = pd.DataFrame({"patient_id": ["a"], "event_date": pd.to_datetime(["2025-06-01"]), "kind": ["new_agent"]})
    assert g.decision_points(tp, events).empty


def test_treatment_proposals_agents_in_order_and_trials():
    tp = _tp([("a", "a0", 0, "2025-01-01"), ("b", "b0", 0, "2025-01-01"), ("c", "c0", 0, "2025-01-01")])
    agents = pd.DataFrame({"patient_id": ["a", "a", "a", "a", "c"],
                           "start": pd.to_datetime(["2025-01-05", "2025-01-03", "2025-02-15", "2025-01-01",
                                                    "2025-01-02"]),
                           "agent": ["Paclitaxel", "Carboplatin", "Late", "Same day", "Letrozole"]})
    events = pd.DataFrame({"patient_id": ["b", "c"], "event_date": pd.to_datetime(["2025-01-20", "2025-01-02"]),
                           "kind": ["trial_registration", "research_plan_start"]})
    p = g.treatment_proposals(tp, agents, events).set_index("timepoint_id")
    assert p.loc["a0", "agents"] == ["Carboplatin", "Paclitaxel"]       # after T, within 30 days, by start
    assert p.loc["a0", "proposal"] == "Carboplatin + Paclitaxel"
    assert p.loc["b0", "proposal"] == g.TRIAL_ONLY_PROPOSAL and p.loc["b0", "trial"]
    assert p.loc["c0", "proposal"] == "Letrozole (started on a clinical trial)"


def test_treatment_counts_leave_out_spaces_without_options():
    rows = pd.DataFrame({
        "timepoint_id": ["a", "b", "c", "d"], "patient_id": ["1", "1", "2", "3"],
        "match": [True, True, True, False], "agents": [["x"], ["y"], ["z"], []], "trial": [False] * 4,
        "checkable": [True, True, True, False], "space_has_options": [True, True, False, False],
        "decision_point": [True, False, True, False], "verdict": ["listed", "not_listed", None, None]})
    rows["checked"] = rows.checkable & rows.space_has_options
    counts = g.treatment_counts(rows)
    assert counts["timepoints_checked"] == 2
    assert counts["timepoints_space_without_options"] == 1
    assert counts["verdict_failed"] == 0
    assert counts["fraction_concordant"] == 0.5
    assert counts["decision_points_fraction_concordant"] == 1.0


def test_fidelity_timepoints_seeded_one_per_patient():
    tp = pd.DataFrame({"patient_id": [p for p in "abcdef" for _ in range(3)],
                       "timepoint_index": [i for _ in "abcdef" for i in range(3)]})
    tp["timepoint_id"] = tp.patient_id + tp.timepoint_index.astype(str)
    one = g.fidelity_timepoints(tp, n=4, seed=1)
    assert len(one) == 4 and one.patient_id.is_unique
    assert one.timepoint_id.tolist() == g.fidelity_timepoints(tp.sample(frac=1, random_state=3), n=4,
                                                              seed=1).timepoint_id.tolist()


def test_top_spaces_rank_by_score_similarity_id():
    scored = pd.DataFrame({"summary_key": ["k"] * 4, "space_trial_id": ["s3", "s2", "s1", "s4"],
                           "match_quality_score": [2.0, 3.0, 3.0, 3.0], "similarity_score": [0.9, 0.5, 0.5, 0.7]})
    ranked = g.top_spaces(scored)
    assert ranked.space_trial_id.tolist() == ["s4", "s1", "s2", "s3"] and ranked["rank"].tolist() == [1, 2, 3, 4]


def test_workup_items_drop_history_and_physical():
    space = {"diagnostic_workup": [{"name": "History and physical", "conditions": ""},
                                   {"name": " CT chest ", "conditions": "Stage II+", "evidence": [1]},
                                   {"name": "", "conditions": "x"}]}
    assert g.workup_items(space) == [{"name": "CT chest", "conditions": "Stage II+"}]


def test_item_states(tmp_path):
    rows = [{"patient_id": "d1", "space_trial_id": "s", "items": [{"name": "A"}, {"name": "B"}, {"name": "C"}]}]
    labels = tmp_path / "labels.jsonl"
    lines = [("1.0", 0, "no"), ("2.0", 0, "yes"), ("1.0", 1, "no"), ("2.0", 1, "no"), ("1.0", 2, "no"),
             ("2.0", 2, None)]
    labels.write_text("".join(json.dumps({"patient_id": "d1", "unit": u, "item_index": i, "done": d}) + "\n"
                              for u, i, d in lines))
    states = g.item_states(rows, labels, {"d1": ["1.0", "2.0"]})
    assert states.state.tolist() == ["done", "not_done", "unknown"]
    assert states.failed_units.tolist() == [0, 0, 1]


# ------------------------------------------------------------------------------------------------- fidelity


def _fidelity_lists():
    import numpy as np

    from matchminer_ai.evaluation.grand_retro import fidelity as f

    rng = np.random.default_rng(0)
    rows = []
    for q in range(12):
        for r in range(1, 31):
            rows.append(dict(workflow="patient_centric" if q < 8 else "trial_centric", query_id=f"q{q}",
                             patient_id=f"p{q % 8}" if q < 8 else f"p{r % 8}", cohort_id=f"c{(q * 7 + r) % 40}",
                             rank=r, similarity_score=1 - r / 100))
    candidates = pd.DataFrame(rows).drop_duplicates(["workflow", "query_id", "patient_id", "cohort_id"])
    pairs = candidates[["patient_id", "cohort_id"]].drop_duplicates()
    p = rng.uniform(size=len(pairs))
    decide = pd.DataFrame({"patient_id": pairs.patient_id, "cohort_id": pairs.cohort_id, "match_quality_score": 6 * p,
                           **{f"p_{label}": p for label in f.LABELS}})
    b, d = f.rankers()
    return f, candidates, decide, b, d, rng


def test_composite_lists_rerank_within_query():
    f, candidates, decide, b, d, _ = _fidelity_lists()
    lists = f.composite_lists(candidates, decide, b, d)
    assert set(lists.ranker) == {b, d}
    one = lists[(lists.ranker == d) & (lists.query_id == "q0")].sort_values("rank")
    assert one.match_quality_score.is_monotonic_decreasing and one["rank"].tolist() == list(range(1, len(one) + 1))
    assert len(lists[lists.ranker == b]) == len(candidates)


def test_assemble_metrics_layout():
    f, candidates, decide, b, d, rng = _fidelity_lists()
    lists = f.composite_lists(candidates, decide, b, d)
    teacher = {}
    for row in decide.itertuples():
        yes = "yes" if rng.uniform() < row.p_reasonableness else "no"
        answers = {label: yes for label in f.LABELS}
        teacher[(row.patient_id, row.cohort_id)] = dict(answers=answers, score=6 if yes == "yes" else 0)
    lines = pd.DataFrame({"patient_id": ["p0", "p1", "p2", "p3"] * 10, "cohort_id": ["c1"] * 40,
                          "stratum": ["patient_centric", "trial_centric"] * 20,
                          "criterion_type": ["inclusion", "exclusion"] * 20,
                          "yes": [True, False, True, True] * 10, "p_yes": rng.uniform(size=40),
                          "reasonable": [True, False] * 20})
    person_of = {f"p{i}": i for i in range(8)}
    metrics = f.assemble_metrics(lists, teacher, decide.set_index(["patient_id", "cohort_id"]), person_of,
                                 {"patient_centric": lambda q: q, "trial_centric": lambda q: q}, lines, draws=50)
    assert set(metrics["decision"]) == {"pooled", "patient_centric", "trial_centric", "by_ranker"}
    assert metrics["decision"]["pooled"]["reasonableness"]["n"] == len(teacher)
    assert "criterion (all lines) - MatchEval-reasonable pairs" in metrics["decision"]["pooled"]
    assert set(metrics["decision"]["by_ranker"]) == {b, d}
    assert f"patient_centric/{d}" in metrics["retrieval"]["table"]
    assert all(v["n"] for v in metrics["retrieval"]["paired_differences"].values())
    assert "MatchEval against Nemotron" in f.report("t", metrics, ["note"])


def test_status_file(tmp_path):
    from matchminer_ai.evaluation.grand_retro.fidelity import Status

    status = Status(tmp_path, ["a", "b"])
    status.set("a", "running")
    status.set("a", "done", 0)
    again = Status(tmp_path, ["a", "b"])
    assert again.jobs["a"]["state"] == "done" and again.jobs["a"]["tries"] == 1 and again.jobs["b"]["state"] == "pending"


def test_decision_model_agreement_with_the_llm():
    llm = pd.DataFrame({"decision_id": ["a", "a", "b", "b"], "item_index": [0, 1, 0, 1],
                        "state": ["done", "not_done", "unknown", "done"]})
    dm = pd.DataFrame({"decision_id": ["a", "a", "b", "b"], "item_index": [0, 1, 0, 1],
                       "state": ["done", "done", "done", "not_done"]})
    a = g.workup_agreement(llm, dm)  # b/0 is unsettled for the LLM: left out
    assert (a["items_compared"], a["items_unsettled"], a["both_done"], a["dm_done_only"], a["llm_done_only"]) == \
        (3, 1, 1, 1, 1) and a["agreement"] == pytest.approx(1 / 3)

    def rows(verdicts):
        return pd.DataFrame({"timepoint_id": ["t1", "t2", "t3", "t4"], "checked": [True] * 3 + [False],
                             "verdict": verdicts})

    t = g.treatment_agreement(rows(["listed", "not_listed", "listed_conditions_not_met", "listed"]),
                              rows(["listed_conditions_unclear", "not_listed", None, None]))
    assert t["checks_compared"] == 2 and t["verdict_agreement"] == 0.5
    assert t["listed_agreement"] == 1.0 and t["concordant_agreement"] == 1.0
    assert t["confusion"]["listed"]["listed_conditions_unclear"] == 1
