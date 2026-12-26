"""Stage ``enrolled_rerank``: re-ranking TrialSpace's top candidates by the MatchEval composite (synthetic data)."""

import re

import numpy as np
import pandas as pd

from matchminer_ai.evaluation.grand_retro import enrolled_rerank as er
from matchminer_ai.evaluation.grand_retro.matching import MATCH_COLUMNS


def _candidates():
    # Timepoint t1: four cohorts of three trials. TrialSpace order c1 (A), c2 (B), c3 (A), c4 (C);
    # the composite puts c4 (C) first, then c3 (A), c1 (A), c2 (B).
    rows = [("t1", "s1", "c1", "A", 0.9, 1, 0.30), ("t1", "s1", "c2", "B", 0.8, 2, 0.10),
            ("t1", "s1", "c3", "A", 0.7, 3, 0.50), ("t1", "s1", "c4", "C", 0.6, 4, 0.70),
            # Timepoint t2: a tie on the composite is broken by similarity.
            ("t2", "s2", "c1", "A", 0.5, 2, 0.40), ("t2", "s2", "c4", "C", 0.6, 1, 0.40)]
    frame = pd.DataFrame(rows, columns=["timepoint_id", "summary_key", "cohort_trial_id", "trial_id",
                                        "similarity_score", "rank", "match_quality_score"])
    frame["patient_id"] = frame.timepoint_id.map({"t1": "p1", "t2": "p2"})
    frame["timepoint_date"] = pd.Timestamp("2025-03-01")
    for label in er.MATCHEVAL_LABELS:
        frame[f"match_quality_{label}"] = frame.match_quality_score
    return frame


def test_rerank_orders_by_composite_and_places_trials_at_their_best_cohort():
    c = er.rerank(_candidates())
    t1 = c[c.timepoint_id.eq("t1")].set_index("cohort_trial_id")
    assert t1.composite_rank.to_dict() == {"c1": 3, "c2": 4, "c3": 2, "c4": 1}
    assert t1.trialspace_trial_rank.to_dict() == {"c1": 1, "c2": 2, "c3": 1, "c4": 3}
    assert t1.composite_trial_rank.to_dict() == {"c1": 2, "c2": 3, "c3": 2, "c4": 1}
    t2 = c[c.timepoint_id.eq("t2")].set_index("cohort_trial_id")
    assert t2.composite_rank.to_dict() == {"c4": 1, "c1": 2}   # tie on the composite: higher similarity first



def test_list_orders_keep_their_own_members():
    # top_k = 2, top_n = 3: c4 (rank 4) is in no TrialSpace list, but is disease-agnostic, so the agnostic list has it.
    c = _candidates()
    c["agnostic"] = c.cohort_trial_id.eq("c4") & c.timepoint_id.eq("t1")
    c = er.rerank(c, top_n=3, top_k=2)
    t1 = c[c.timepoint_id.eq("t1")].set_index("cohort_trial_id")
    assert t1.composite_k_rank.dropna().to_dict() == {"c1": 1, "c2": 2}            # composite: c1 0.30 > c2 0.10
    assert t1.composite_rank.dropna().to_dict() == {"c1": 2, "c2": 3, "c3": 1}
    assert t1.agnostic_k_rank.dropna().to_dict() == {"c1": 2, "c2": 3, "c4": 1}   # c4's 0.70 tops the merged list
    assert pd.isna(t1.loc["c4", "trialspace_rank"]) and int(t1.loc["c3", "trialspace_rank"]) == 3


def test_oracle_adds_only_the_enrolled_trial_to_the_base_list():
    c = _candidates()
    c = er.rerank(c, top_n=3, top_k=2)
    pairs = pd.DataFrame({"timepoint_id": ["t1"], "trial_id": ["C"]})   # C (c4, rank 4) is outside both base lists
    o = er.oracle_ranks(c, pairs).iloc[0]
    assert o.oracle_cohort == "c4" and o.oracle_score == 0.70
    assert (o.oracle_k_rank, o.oracle_k_trial_rank) == (1, 1)             # 0.70 beats c1 0.30 and c2 0.10
    pairs = pd.DataFrame({"timepoint_id": ["t1"], "trial_id": ["B"]})   # B's c2 (0.10) under A's c1 and c3
    o = er.oracle_ranks(c, pairs).iloc[0]
    assert (o.oracle_n_rank, o.oracle_n_trial_rank) == (3, 2)             # two cohorts of one trial (A) above it
    assert (o.oracle_k_rank, o.oracle_k_trial_rank) == (2, 2)             # base top 2 without B: c1 only


def _ranks():
    return pd.DataFrame({
        "timepoint_id": ["t1", "t1", "t2", "t2"], "patient_id": ["p1", "p1", "p2", "p2"],
        "timepoint_date": pd.Timestamp("2025-03-01"), "trial_id": ["A", "D", "C", "E"],
        "within_primary": [True, True, False, True], "status": ["ranked", "ranked", "ranked", "not_open"],
        "cohort_rank": pd.array([1, 80, 1, None], dtype="Int64"), "trial_rank": pd.array([1, 60, 1, None], dtype="Int64"),
        "open_cohorts": 100, "open_trials": 60, "in_candidates": [True, False, True, False]})


def test_enrolled_reranks_finds_each_enrolled_trial_in_both_orders():
    out = er.enrolled_reranks(_ranks(), er.rerank(_candidates()), cutoff=0.5).set_index(["timepoint_id", "trial_id"])
    a = out.loc[("t1", "A")]
    assert bool(a.in_top_n) and int(a.trialspace_rank) == 1 and int(a.composite_rank) == 2
    assert int(a.composite_trial_rank) == 2 and a.best_cohort == "c3" and bool(a.reasonable)
    assert not bool(out.loc[("t1", "D")].in_top_n) and pd.isna(out.loc[("t1", "D")].composite_rank)
    assert not bool(out.loc[("t2", "E")].in_top_n)


def test_order_stats_counts_moves_and_cuts():
    out = er.enrolled_reranks(_ranks(), er.rerank(_candidates()), cutoff=0.5)
    s = er.order_stats(out)
    assert (s["pairs"], s["ranked"], s["in_top_n"], s["not_open"]) == (4, 3, 2, 1)
    assert s["trialspace"]["top_1"] == 2 and s["composite"]["top_1"] == 1
    assert s["moves"] == {"up": 0, "same": 1, "down": 1, "median_change": 0.5, "into_top_k": 0, "out_of_top_k": 0,
                          "beyond_top_k": 0, "reasonable": 1, "reasonable_beyond_top_k": 0}


def test_closest_keeps_the_latest_timepoint_per_patient_and_trial():
    rows = pd.DataFrame({"patient_id": ["p", "p", "q"], "trial_id": ["A", "A", "A"], "timepoint_id": ["1", "2", "3"],
                         "timepoint_date": pd.to_datetime(["2025-01-01", "2025-01-20", "2025-01-05"])})
    assert sorted(er.closest(rows).timepoint_id) == ["2", "3"]


def test_stored_scores_reads_only_the_wanted_pairs_and_keeps_the_later_part(tmp_path):
    def part(i, rows):
        f = pd.DataFrame(rows, columns=["summary_key", "cohort_trial_id", "match_quality_score"])
        for c in MATCH_COLUMNS[1:]:
            f[c] = 0.0
        f.to_parquet(tmp_path / f"part-{i:06d}.parquet", index=False)
    part(0, [("s1", "c1", 0.1), ("s1", "c2", 0.2)])
    part(1, [("s1", "c1", 0.3), ("s9", "c9", 0.9)])
    keys = pd.DataFrame({"summary_key": ["s1", "s1", "s5"], "cohort_trial_id": ["c1", "c2", "c5"]})
    got = er.stored_scores(tmp_path, keys, MATCH_COLUMNS).set_index("cohort_trial_id").match_quality_score
    assert got.to_dict() == {"c1": 0.3, "c2": 0.2}


def test_names_no_disease():
    assert er.names_no_disease("Inclusion criteria:\nAdvanced solid tumor that progressed after standard therapy")
    assert not er.names_no_disease("Advanced solid tumors, including NSCLC and colorectal cancer")
    assert not er.names_no_disease("Metastatic castration resistant prostate cancer")


def _report_summary():
    rng = np.random.default_rng(0)
    rows = []
    for t in range(40):
        for c in range(12):
            rows.append((f"t{t}", f"s{t}", f"c{c}", f"T{c // 2}", float(rng.random()), c + 1, float(rng.random())))
    cand = pd.DataFrame(rows, columns=["timepoint_id", "summary_key", "cohort_trial_id", "trial_id",
                                       "similarity_score", "rank", "match_quality_score"])
    cand["patient_id"] = "p" + (cand.timepoint_id.str[1:].astype(int) // 2).astype(str)
    cand["timepoint_date"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(cand.timepoint_id.str[1:].astype(int), "D")
    for label in er.MATCHEVAL_LABELS:
        cand[f"match_quality_{label}"] = rng.random(len(cand))
    cand["agnostic"] = cand.cohort_trial_id.isin(["c10", "c11"])
    cand = er.rerank(cand, top_n=8, top_k=4)
    tps = cand.drop_duplicates("timepoint_id")[["timepoint_id", "patient_id", "timepoint_date"]]
    ranks = tps.assign(trial_id=[f"T{i % 7}" for i in range(len(tps))], within_primary=[i % 3 > 0 for i in range(len(tps))],
                       status=["ranked" if i % 9 else "not_open" for i in range(len(tps))])
    ranks["cohort_rank"] = pd.array([(i % 7) * 2 + 1 if s == "ranked" else None for i, s in enumerate(ranks.status)],
                                    dtype="Int64")
    ranks["trial_rank"] = ranks.cohort_rank
    ranks["open_cohorts"], ranks["open_trials"], ranks["in_candidates"] = 12, 6, True
    enrolled = er.enrolled_reranks(ranks, cand, 0.5)
    enrolled["phase"] = ["Phase 1 or 1/2" if i % 2 else "Phase 2" for i in range(len(enrolled))]
    enrolled["names_no_disease"] = [i % 4 == 0 for i in range(len(enrolled))]
    dens = tps[["timepoint_id"]].assign(ntr=[i % 2 == 0 for i in range(len(tps))],
                                        new_tx_30d=[i % 5 > 0 for i in range(len(tps))])
    summary = {"top_n": 8, "top_k": 30, "cutoff": 0.5, "question_cutoff": 0.5, "timepoints": len(tps),
               "cohorts": 12, "agnostic_cohorts": 2, "candidate_pairs": len(cand),
               "reused_pairs": 300, "scored_pairs": 180, "scored_now": 0, "rank_mismatches": 0, "device": "cuda:1",
               "parity": {"pairs": 64, "match_quality_score": {"max_abs_diff": 0.01, "mean_abs_diff": 0.001},
                          "reasonable_agreement": 1.0},
               **er.summarize(enrolled, cand, dens)}
    return summary


def test_report_renders_a_self_contained_account():
    summary = _report_summary()
    receipts = {"matching": {"receipt_id": "abc123", "identity": {"models": {
        "trialspace": ["ts", "0123456789"], "matcheval": ["me", "abcdef0123"]}},
        "provenance": {"finished_at": "2026-12-25T08:43:00", "package_version": "0.4.0"}}}
    text = er.render_report({"run": "synthetic", "generated": "2026-12-25", "summary": summary,
                             "receipts": receipts})
    for heading in ("## Key results", "## 1. The question", "## 2. Data", "## 3. Method", "### 4.1", "### 4.2",
                    "### 4.3", "### 4.4", "### 4.5", "### 4.6", "## 5. Points to keep in mind",
                    "## 6. Files and provenance"):
        assert heading in text
    for label, _ in er.order_text(8, 30).values():
        assert label in text
    assert "P(reasonable) x (1 + P(cancer type)" in text
    assert "Phase 1 or 1/2" in text and "Every cohort names no disease" in text
    assert not re.search(r"\bnan\b|\bNone\b", text)


def test_analysis_report_section_8_5_gives_the_reranked_orders():
    from matchminer_ai.evaluation.grand_retro import report

    summary = _report_summary()
    assert report._rerank_section({}) == [] and report._rerank_key_result({"rerank": None}) == []
    text = "\n".join(report._rerank_section({"rerank": summary}) + report._rerank_key_result({"rerank": summary}))
    assert "**Re-ranked by MatchEval.**" in text and "- **Re-ranked by MatchEval** (section 8.5" in text
    for label, what in er.order_text(8, 30).values():
        assert f"| {label} | {what} |" in text
    assert "P(reasonable) x (1 + P(cancer type)" in text and "nearly automatic" in text
    assert not re.search(r"\bnan\b|\bNone\b", text)


def test_rerank_receipt_is_used_only_when_built_on_the_current_receipts(monkeypatch):
    from matchminer_ai.evaluation.grand_retro import report

    current = {"matching": {"receipt_id": "m1"}, "outcomes": {"receipt_id": "o1"}, "summaries": {"receipt_id": "s1"}}
    rerank = {"receipt_id": "r1", "identity": {"upstream": {"matching": "m1", "outcomes": "o1", "summaries": "s1"}}}
    receipts = {**current, "enrolled_rerank": rerank}
    monkeypatch.setattr(report, "_receipt", lambda root, name: receipts.get(name))
    assert report.rerank_receipt("root") is rerank
    receipts["matching"] = {"receipt_id": "m2"}                       # matching re-ran after the re-rank: stale
    assert report.rerank_receipt("root") is None
    receipts["matching"], receipts["enrolled_rerank"] = current["matching"], None   # absent or incomplete
    assert report.rerank_receipt("root") is None
