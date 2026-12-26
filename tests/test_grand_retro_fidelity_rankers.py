"""The fidelity_rankers stage's lists and metrics (synthetic lists and labels)."""

import math

import pandas as pd
import pytest

from matchminer_ai.evaluation.grand_retro import fidelity_rankers as fr


def _teacher(relevant, scores=None):
    out = {}
    for key, yes in relevant.items():
        answers = {label: "no" for label in fr.LABELS}
        answers["reasonableness"] = "yes" if yes else "no"
        out[key] = {"answers": answers, "score": (scores or {}).get(key, 1 if yes else 0)}
    return out


def test_average_precision_divides_by_the_pooled_relevant_count():
    assert fr.average_precision([True, False, True], 3, 2) == pytest.approx((1 + 2 / 3) / 2)
    # a relevant item another ranker found but this one missed lowers AP (R = 3)
    assert fr.average_precision([True, False, True], 3, 3) == pytest.approx((1 + 2 / 3) / 3)
    # R above k: divided by k
    assert fr.average_precision([True, True], 2, 5) == pytest.approx(1.0)
    assert math.isnan(fr.average_precision([False, False], 2, 0))


def test_rerank_breaks_ties_by_similarity_then_cohort():
    frame = pd.DataFrame({"workflow": "patient_centric", "query_id": "q", "patient_id": "p",
                          "cohort_id": ["c1", "c2", "c3"], "rank": [1, 2, 3], "similarity_score": [0.9, 0.8, 0.8],
                          "score": [0.5, 0.7, 0.7]})
    out = fr.rerank(frame, "score", "r")
    assert out.cohort_id.tolist() == ["c2", "c3", "c1"] and out["rank"].tolist() == [1, 2, 3]


def test_ranker_lists_build_four_rankers():
    a, b, c, d = fr.rankers()
    cands = pd.DataFrame({"workflow": "patient_centric", "query_id": "q", "patient_id": "p",
                          "cohort_id": ["c1", "c2"], "rank": [1, 2], "similarity_score": [0.9, 0.8]})
    decide = pd.DataFrame({"patient_id": "p", "cohort_id": ["c1", "c2"], "p_reasonableness": [0.2, 0.9],
                           "match_quality_score": [0.6, 0.1]})
    eg = pd.DataFrame({"workflow": "patient_centric", "query_id": "q", "patient_id": "p", "cohort_id": ["c3"],
                       "rank": [1], "similarity_score": [0.7]})
    lists = fr.ranker_lists(cands, decide, eg)
    first = lists[lists["rank"] == 1].set_index("ranker").cohort_id.to_dict()
    assert first == {a: "c3", b: "c1", c: "c2", d: "c1"}
    with pytest.raises(ValueError, match="no MatchEval score"):
        fr.ranker_lists(cands, decide.iloc[:1], eg)


def _lists():
    a, b, _, _ = fr.rankers()
    rows = []
    for ranker, cohorts in ((b, ["c1", "c2", "c3"]), (a, ["c4", "c1", "c5"])):
        for rank, cohort in enumerate(cohorts, 1):
            rows.append(dict(workflow="patient_centric", ranker=ranker, query_id="q1", patient_id="p1",
                             cohort_id=cohort, rank=rank, similarity_score=1 - rank / 10))
    for ranker in (b, a):
        rows.append(dict(workflow="patient_centric", ranker=ranker, query_id="q2", patient_id="p2", cohort_id="c1",
                         rank=1, similarity_score=0.5))
    return pd.DataFrame(rows)


def test_query_metrics_pool_relevance_over_rankers():
    a, b, _, _ = fr.rankers()
    teacher = _teacher({("p1", "c1"): True, ("p1", "c2"): False, ("p1", "c3"): True, ("p1", "c4"): False,
                        ("p1", "c5"): True, ("p2", "c1"): False}, scores={("p1", "c1"): 4})
    per = fr.query_metrics(_lists(), teacher, lambda w, p, c: c, ks=(1, 3), map_k=3, top=3).set_index(
        ["ranker", "query_id"])
    tb, ta = per.loc[(b, "q1")], per.loc[(a, "q1")]
    assert tb.R == 3 and ta.R == 3                     # c1, c3 (TrialSpace) and c5 (EmbeddingGemma)
    assert tb.p_at_1 == 1 and tb.p_at_3 == pytest.approx(2 / 3) and ta.p_at_1 == 0
    assert tb.ap == pytest.approx((1 + 2 / 3) / 3) and ta.ap == pytest.approx((1 / 2 + 2 / 3) / 3)
    assert tb.mean_score == pytest.approx((4 + 0 + 1) / 3) and tb.unlabeled == 0
    q2 = per.loc[(b, "q2")]
    assert q2.R == 0 and math.isnan(q2.ap) and q2.p_at_3 == 0 and q2.n == 1   # one item: P@3 divides by 1


def test_unlabeled_pairs_are_counted():
    _, b, _, _ = fr.rankers()
    per = fr.query_metrics(_lists(), _teacher({("p1", "c1"): True}), lambda w, p, c: c, ks=(1,), map_k=3, top=3)
    assert per.set_index(["ranker", "query_id"]).loc[(b, "q1")].unlabeled == 2


def test_trial_centric_items_are_patients():
    a, b, _, _ = fr.rankers()
    lists = pd.DataFrame([dict(workflow="trial_centric", ranker=b, query_id="c|2025", patient_id="t1", cohort_id="c",
                               rank=1, similarity_score=0.9),
                          dict(workflow="trial_centric", ranker=a, query_id="c|2025", patient_id="t2", cohort_id="c",
                               rank=1, similarity_score=0.9)])
    teacher = _teacher({("t1", "c"): True, ("t2", "c"): True})
    person = {"t1": 7, "t2": 7}                      # two timepoints of one patient: one relevant item
    per = fr.query_metrics(lists, teacher, lambda w, p, c: person[p], ks=(1,), map_k=1, top=1)
    assert per.R.tolist() == [1, 1] and per.ap.tolist() == [1.0, 1.0]


def test_retrieval_table_and_paired_differences():
    a, b, _, _ = fr.rankers()
    teacher = _teacher({("p1", "c1"): True, ("p1", "c2"): False, ("p1", "c3"): True, ("p1", "c4"): False,
                        ("p1", "c5"): True, ("p2", "c1"): True})
    per = fr.query_metrics(_lists(), teacher, lambda w, p, c: c, ks=(1, 3), map_k=3, top=3)
    table = fr.retrieval_table(per, {"patient_centric": lambda q: q}, ks=(1, 3), draws=50)
    cell = table["table"][f"patient_centric/{b}"]
    assert cell["queries"] == 2 and cell["clusters"] == 2 and cell["queries_without_relevant"] == 0
    assert cell["p_at_1"]["mean"] == pytest.approx(1.0)
    diff = table["paired_differences"][f"patient_centric/p_at_1/{b}-minus-{a}"]
    assert diff["mean"] == pytest.approx(0.5) and diff["n"] == 2


def test_agreement_and_kappa():
    first = _teacher({("p", "c1"): True, ("p", "c2"): False, ("p", "c3"): True, ("p", "c4"): False})
    second = _teacher({("p", "c1"): True, ("p", "c2"): False, ("p", "c3"): False, ("p", "c4"): False})
    out = fr.agreement(first, second, sorted(first))
    q = out["questions"]["reasonableness"]
    assert out["pairs"] == 4 and q["agreement"] == 0.75 and q["yes_first"] == 2 and q["yes_second"] == 1
    assert q["kappa"] == pytest.approx(0.5)
    assert out["mean_score_difference"] == pytest.approx(-0.25)
