"""The grand retrospective's pure helpers, on small fabricated tables (no models, no clinical data)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from matchminer_ai.evaluation.grand_retro import (
    analysis,
    extraction,
    matching,
    outcomes,
    trials,
)


def _tp(rows):
    frame = pd.DataFrame(rows, columns=["patient_id", "timepoint_index", "timepoint_date", "summary_key"])
    frame["timepoint_date"] = pd.to_datetime(frame.timepoint_date)
    frame["timepoint_id"] = [f"{p}_{k:04d}" for p, k in zip(frame.patient_id, frame.timepoint_index)]
    return frame


def test_timepoint_records_carry_forward_and_status():
    records = pd.DataFrame({
        "patient_id": ["1", "2"], "extraction_status": ["complete", "partial"], "failed_chunks": [[], [1]],
        "segment_records": [[{"segment": 1, "chunk_index": 0, "record": {"a": 1}},
                             {"segment": 3, "chunk_index": 2, "record": {"a": 3}}],
                            [{"segment": 1, "chunk_index": 0, "record": {"b": 1}}]]})
    tps = _tp([("1", 1, "2024-01-02", "x"), ("1", 2, "2024-02-02", "x"), ("1", 3, "2024-03-02", "x"),
               ("2", 1, "2024-01-05", "y"), ("2", 2, "2024-01-06", "y")])
    out = extraction.timepoint_records(records, tps)
    assert list(out.snapshot_segment) == [1, 1, 3, 1, 1]
    assert list(out.carried_forward) == [False, True, False, False, True]
    assert json.loads(out.record_json.iloc[2]) == {"a": 3}
    assert list(out.failed_chunks.iloc[3:]) == ["[1]", "[1]"]


def test_linking_records_key_by_segment():
    per_tp = pd.DataFrame({"patient_id": ["1", "1"], "timepoint_index": [1, 2],
                           "record_json": [json.dumps({"diagnoses": []}), json.dumps({"diagnoses": [{"x": 1}]})]})
    notes = pd.DataFrame({"patient_id": ["1", "1", "1"], "segment": [1, 2, 2]})
    out = extraction.linking_records(notes, per_tp)
    assert list(out.patient_id) == ["1~0001", "1~0002"]
    assert out.record.iloc[1] == {"diagnoses": [{"x": 1}]}
    assert extraction.linking_records(notes, None) is None


def test_summarize_criteria_counts_and_lines():
    lines = pd.DataFrame({
        "summary_key": ["s", "s", "s", "t"], "cohort_trial_id": ["c", "c", "c", "c"],
        "criterion_number": [1, 2, 3, 1], "criterion_type": ["inclusion", "exclusion", "exclusion", "inclusion"],
        "boilerplate": [False, True, False, False], "criterion_pass_probability": [0.9, 0.2, 0.4, 0.8],
        "criterion_clearly_fails": [False, True, True, False]})
    out = matching.summarize_criteria(lines).set_index("summary_key")
    assert out.loc["s", "criteria_lines"] == 3 and out.loc["s", "criteria_fail"] == 2
    assert out.loc["s", "criteria_fail_key"] == 1 and out.loc["s", "criteria_fail_boilerplate"] == 1
    assert out.loc["s", "criteria_fail_exclusion"] == 2 and out.loc["s", "criteria_fail_inclusion"] == 0
    assert out.loc["s", "criteria_failing_lines"] == "[2, 3]"
    assert out.loc["t", "criteria_fail"] == 0 and out.loc["t", "criteria_failing_lines"] == "[]"
    assert out.loc["s", "criteria_min_pass_probability"] == pytest.approx(0.2)


def test_pair_cache_resumes(tmp_path):
    cache = matching.PairCache(tmp_path / "c", ["v"])
    pairs = pd.DataFrame({"summary_key": ["a", "a", "b"], "cohort_trial_id": ["x", "y", "x"]})
    assert len(cache.missing(pairs)) == 3
    cache.add(pd.DataFrame({"summary_key": ["a"], "cohort_trial_id": ["x"], "v": [0.7]}))
    again = matching.PairCache(tmp_path / "c", ["v"])
    assert len(again.missing(pairs)) == 2
    assert again.lookup(pairs).v.tolist()[0] == pytest.approx(0.7)


def _vectors(keys, dim=4, seed=0):
    rng = np.random.default_rng(seed)
    return {k: (v / np.linalg.norm(v)).astype(np.float32) for k, v in zip(keys, rng.normal(size=(len(keys), dim)))}


def test_patient_centric_candidates_respect_open_windows():
    tps = _tp([("1", 1, "2024-01-10", "s1"), ("1", 2, "2024-06-10", "s2"), ("2", 1, "2024-06-10", "s3")])
    cohorts = pd.DataFrame({"cohort_trial_id": ["A-cohort-0", "B-cohort-0", "C-cohort-0"], "trial_id": ["A", "B", "C"],
                            "open_start": pd.to_datetime(["2023-01-01", "2024-03-01", "2025-01-01"]),
                            "open_end": pd.to_datetime(["2024-12-31", "2024-12-31", "2025-12-31"])})
    vectors = _vectors(["s1", "s2", "s3"])
    cvec = _vectors(list(cohorts.cohort_trial_id), seed=1)
    pairs, counts = matching.patient_centric_candidates(tps, vectors, cohorts, cvec, k=30)
    by_tp = pairs.groupby("timepoint_id").trial_id.agg(set)
    assert by_tp["1_0001"] == {"A"}
    assert by_tp["1_0002"] == {"A", "B"} and by_tp["2_0001"] == {"A", "B"}
    assert counts.set_index("timepoint_date").open_trials.tolist() == [1, 2]
    pairs["reasonable"] = pairs.trial_id.eq("A")
    pairs["eligible"] = False
    lists = matching.timepoint_lists(tps, pairs, counts).set_index("timepoint_id")
    assert lists.loc["1_0002", "reasonable_trials"] == ["A"] and lists.loc["1_0002", "n_eligible_trials"] == 0


def test_enrolled_trial_ranks_statuses_and_ranks():
    tps = _tp([("1", 1, "2024-06-10", "s1"), ("2", 1, "2024-06-10", "s2")])
    # Trial A has two open cohorts, B one, C one closed on the day; D is not in the pool. The query points along
    # axis 0; cohort similarity falls A-1 > B-0 > A-0.
    cohorts = pd.DataFrame({"cohort_trial_id": ["A-0", "A-1", "B-0", "C-0"], "trial_id": ["A", "A", "B", "C"],
                            "open_start": pd.to_datetime(["2024-01-01"] * 3 + ["2025-01-01"]),
                            "open_end": pd.to_datetime(["2024-12-31"] * 3 + ["2025-12-31"])})
    unit = lambda *v: np.array(v, dtype=np.float32) / np.linalg.norm(v)
    cvec = {"A-0": unit(0.1, 1, 0), "A-1": unit(1, 0.1, 0), "B-0": unit(1, 0.5, 0), "C-0": unit(1, 0, 0)}
    vectors = {"s1": unit(1, 0, 0), "s2": unit(0, 1, 0)}
    outcomes_ = pd.DataFrame({"timepoint_id": ["1_0001", "2_0001"],
                              "enrolled_ncts_30d": [["B"], []], "enrolled_ncts_90d": [["B", "C", "D"], ["A"]]})
    enrolled = matching.enrolled_trials(outcomes_)
    assert sorted(map(tuple, enrolled.values.tolist())) == [
        ("1_0001", "B", True), ("1_0001", "C", False), ("1_0001", "D", False), ("2_0001", "A", False)]
    pairs = pd.DataFrame({"timepoint_id": ["1_0001"], "trial_id": ["B"]})
    ranks = matching.enrolled_trial_ranks(tps, vectors, cohorts, cvec, enrolled, pairs).set_index(
        ["timepoint_id", "trial_id"])
    b = ranks.loc[("1_0001", "B")]
    assert b.status == "ranked" and b.cohort_rank == 2 and b.trial_rank == 2 and b.in_candidates
    assert b.open_cohorts == 3 and b.open_trials == 2
    assert ranks.loc[("1_0001", "C"), "status"] == "not_open" and pd.isna(ranks.loc[("1_0001", "C"), "cohort_rank"])
    assert ranks.loc[("1_0001", "D"), "status"] == "not_in_pool"
    a = ranks.loc[("2_0001", "A")]          # s2 is nearest A-0: rank 1 among cohorts and trials
    assert a.cohort_rank == 1 and a.trial_rank == 1 and not a.in_candidates

    frame = pd.DataFrame({"timepoint_id": ["1_0001", "2_0001"], "patient_id": ["1", "2"],
                          "ntr": [True, False], "new_tx_30d": [False, False]})
    summary = analysis.enrolled_rank_summary(ranks.reset_index(), frame)
    primary, wide = summary["all"]["30d"], summary["all"]["90d"]
    assert (primary["pairs"], primary["ranked"], primary["top_30"]) == (1, 1, 1)
    assert (wide["pairs"], wide["patients"], wide["not_open"], wide["not_in_pool"], wide["ranked"]) == (4, 2, 1, 1, 2)
    assert wide["median_cohort_rank"] == 1.5
    assert summary["treatment_reasonable"]["90d"]["pairs"] == 3 and summary["new_treatment_started"]["90d"]["pairs"] == 0


def test_trial_centric_rows_representatives_and_enrollees():
    # Patient 1: two 2024 timepoints; patient 2: enrolled on trial A on 2024-06-01 (lookback 90 days).
    tps = _tp([("1", 1, "2024-02-01", "p1a"), ("1", 2, "2024-05-01", "p1b"),
               ("2", 1, "2024-01-15", "p2a"), ("2", 2, "2024-04-01", "p2b"), ("2", 3, "2024-05-20", "p2c"),
               ("2", 4, "2024-07-01", "p2d"), ("3", 1, "2025-03-01", "p3a")])
    cohorts = pd.DataFrame({"cohort_trial_id": ["A-cohort-0"], "trial_id": ["A"],
                            "open_start": pd.to_datetime(["2023-01-01"]), "open_end": pd.to_datetime(["2025-12-31"])})
    vectors = _vectors(tps.summary_key)
    cvec = {"A-cohort-0": vectors["p1b"].copy()}       # p1b is patient 1's most similar timepoint
    enroll = pd.DataFrame({"patient_id": ["2"], "trial_id": ["A"], "enroll_dt": pd.to_datetime(["2024-06-01"])})
    out, cutoffs = matching.trial_centric_rows(tps, None, vectors, cohorts, cvec, enroll, [2024, 2025], "cpu",
                                               "exhaustive", None, None)
    assert cutoffs.empty
    y24 = out[out.year == 2024]
    reps = y24[y24.representative].set_index("patient_id")
    assert reps.loc["1", "timepoint_id"] == "1_0002"
    # Patient 2's 2024 qualifying timepoints are within 90 days before enrollment: 04-01 and 05-20, not 01-15/07-01.
    p2 = y24[y24.patient_id == "2"]
    assert set(p2.timepoint_id) == {"2_0002", "2_0003"} and p2.enrolled_on_trial.all()
    assert int(p2.representative.sum()) == 1
    assert sorted(reps["rank"]) == [1, 2] and set(reps.ranked) == {2}
    # 2025: patient 3 only (patient 2 enrolled in 2024 is left out).
    y25 = out[out.year == 2025]
    assert set(y25.patient_id) == {"3"} and not y25.enrolled_on_trial.any()


def test_qualifying_hits_years_and_lookback():
    pairs = pd.DataFrame({
        "patient_id": ["1", "2", "2", "2", "3"], "trial_id": ["A"] * 5, "cohort_trial_id": ["A-cohort-0"] * 5,
        "timepoint_date": pd.to_datetime(["2024-05-01", "2024-03-01", "2024-12-20", "2025-02-01", "2025-06-01"])})
    enroll = pd.DataFrame({"patient_id": ["2", "3"], "trial_id": ["A", "A"],
                           "enroll_dt": pd.to_datetime(["2025-01-10", "2024-08-01"])})
    out = matching.qualifying_hits(pairs, enroll, [2024, 2025])
    got = sorted((r.patient_id, r.timepoint_date.strftime("%Y-%m-%d"), r.year, r.enrolled_on_trial)
                 for r in out.itertuples())
    assert got == [("1", "2024-05-01", 2024, False),
                   ("2", "2024-03-01", 2024, False),      # before enrolling the next year: a 2024 non-enrollee
                   ("2", "2024-12-20", 2024, False),
                   ("2", "2024-12-20", 2025, True)]       # in the lookback of the 2025 enrollment
    # Patient 2's 2025-02-01 is after enrolling; patient 3 enrolled in 2024, so 2025 does not count.


def test_recode_demographics_levels():
    frame = pd.DataFrame({
        "age_at_timepoint": [45, 70, np.nan], "gender_nm": ["FEMALE", "MALE", "UNKNOWN"],
        "sex_at_birth_nm": [None, None, "Female"],
        "derived_race_nm": ["White", "Black or African American/White", "Unknown - Declined"],
        "hispanic_ind": ["N", "Y", None], "prim_lang_nm": ["ENGLISH", "SPANISH", "UNKNOWN - NOT SPECIFIED"],
        "marital_status_nm": ["MARRIED/CIVIL UNION", "WIDOWED", "UNAVAILABLE"],
        "payer_at_dx": ["Private Ins: Managed care, HMO, PPO", "Medicare with Medicaid eligibility", "Insurance status unknown"], "miles_from_longwood": [5, 30, None],
        "patient_mychart_status": ["Activated", "Inactivated", None]})
    out = analysis.recode_demographics(frame)
    assert list(out.age_group) == ["<50", "65-74", "Unknown"]
    assert list(out.sex) == ["Female", "Male", "Female"]
    assert list(out.race) == ["White", "Other/multiple", "Unknown"]
    assert list(out.ethnicity) == ["Non-Hispanic", "Hispanic", "Unknown"]
    assert list(out.language) == ["English", "Non-English/unknown", "Non-English/unknown"]
    assert list(out.marital) == ["Married/partnered", "Not married/partnered", "Unknown"]
    assert list(out.distance) == ["<10 mi", "25-49 mi", "Unknown"]
    assert list(out.payer) == ["Private", "Medicaid", "Other/unknown"]
    assert list(out.portal) == ["Active", "Not active", "Unknown"]
    # Uninsured is Other/unknown (user, 2026-12-25).
    uninsured = analysis.recode_demographics(frame.assign(payer_at_dx=["Not insured", None, "Medicare"]))
    assert list(uninsured.payer) == ["Other/unknown", "Other/unknown", "Medicare"]


def test_two_by_two_and_clustered_logit():
    rng = np.random.default_rng(3)
    n = 600
    x = rng.integers(0, 2, n)
    y = (rng.random(n) < np.where(x == 1, 0.4, 0.1)).astype(int)
    frame = pd.DataFrame({"ntr": x, "new_tx_30d": y, "patient_id": rng.integers(0, 150, n).astype(str),
                          "sex": rng.choice(["Female", "Male"], n)})
    t = analysis.two_by_two(frame, "ntr", "new_tx_30d")
    assert t["tp"] + t["fp"] + t["fn"] + t["tn"] == n
    result = analysis.fit_logit(frame, "new_tx_30d ~ ntr * C(sex, Treatment(reference='Female'))")
    assert result["ok"] and result["patients"] <= 150
    row = result["table"].set_index("term").loc["ntr"]
    assert row.odds_ratio > 2
    tests = analysis.interaction_tests(result, ["sex"])
    assert tests and tests[0]["terms"] == 1 and 0 <= tests[0]["p"] <= 1
    bad = analysis.fit_logit(frame.assign(new_tx_30d=frame.ntr), "new_tx_30d ~ ntr")
    assert "ok" in bad


def test_outcome_window_is_after_the_timepoint():
    tps = pd.DataFrame({"timepoint_id": ["1_0001"], "dfci_mrn": [1], "_t": pd.to_datetime(["2024-01-10"])})
    events = pd.DataFrame({"dfci_mrn": [1, 1, 1], "event_dt": pd.to_datetime(["2024-01-10", "2024-02-09",
                                                                               "2024-02-10"])})
    hits = outcomes._in_window(tps, events, "event_dt", 30)
    assert list(hits.event_dt.dt.strftime("%m-%d")) == ["02-09"]


def test_enrolled_nct_lists_survive_nullable_strings(tmp_path):
    # The real enrollment table's nct_id is pandas' nullable "string" dtype, which groupby().agg() turns into pyarrow
    # list values; revision 1 of the outcomes stage then wrote every timepoint's enrolled NCT list empty.
    tp = pd.DataFrame({"timepoint_id": ["1_0001", "1_0002", "2_0001"], "patient_id": ["1", "1", "2"],
                       "timepoint_index": [1, 2, 1], "timepoint_date": ["2024-01-10", "2024-06-01", "2024-01-10"],
                       "batch": ["b0000"] * 3})
    enroll = pd.DataFrame({"dfci_mrn": [1, 1, 1, 2], "enroll_dt": pd.to_datetime(
        ["2024-01-20", "2024-01-25", "2024-03-01", "2024-01-15"]),
        "nct_id": pd.array(["N2", "N1", "N3", pd.NA], dtype="string")})
    none = pd.DataFrame({"dfci_mrn": pd.Series(dtype="int64"), "event_dt": pd.Series(dtype="datetime64[ns]"),
                         "kind": pd.Series(dtype=object)})
    demo = pd.DataFrame({"dfci_mrn": [1, 2], "birth_dt": pd.to_datetime(["1960-01-01"] * 2),
                         "death_dt": pd.to_datetime([None, None])})
    payer = pd.DataFrame({"dfci_mrn": pd.Series(dtype="int64"), "diagnosis_dt": pd.Series(dtype="datetime64[ns]"),
                          "payer_at_dx": pd.Series(dtype=object)})
    agents = pd.DataFrame({"dfci_mrn": pd.Series(dtype="int64"), "first_start": pd.Series(dtype="datetime64[ns]")})
    out = outcomes.timepoint_outcomes(tp, demo, payer, agents, none, enroll).set_index("timepoint_id")
    assert out.loc["1_0001", "enrolled_ncts_30d"] == ["N1", "N2"]
    assert out.loc["1_0001", "enrolled_ncts_90d"] == ["N1", "N2", "N3"]
    assert out.loc["1_0002", "enrolled_ncts_90d"] == []
    # Patient 2's enrollment has no NCT ID: enrolled, unknown protocol, empty list.
    assert out.loc["2_0001", "enrolled_any_30d"] and out.loc["2_0001", "enrolled_unknown_protocol_30d"]
    assert out.loc["2_0001", "enrolled_ncts_30d"] == []
    out.reset_index().to_parquet(tmp_path / "o.parquet")
    back = pd.read_parquet(tmp_path / "o.parquet").set_index("timepoint_id")
    assert list(back.loc["1_0001", "enrolled_ncts_90d"]) == ["N1", "N2", "N3"]


def test_trial_windows_union():
    windows = pd.DataFrame({"nct_id": ["N1", "N1", "N2"], "protocol_number": ["a", "b", "c"],
                            "open_start": pd.to_datetime(["2023-01-01", "2024-01-01", "2024-05-01"]),
                            "open_end": pd.to_datetime(["2023-12-31", "2025-06-30", "2024-04-01"]),
                            "window_source": ["accrual_dates"] * 3, "oncore_status": ["X", "Y", "Z"]})
    out = trials.trial_windows(windows).set_index("nct_id")
    assert list(out.index) == ["N1"]          # N2's window ends before it starts
    assert out.loc["N1", "open_start"] == pd.Timestamp("2023-01-01")
    assert out.loc["N1", "open_end"] == pd.Timestamp("2025-06-30")


def _regs(rows):
    frame = pd.DataFrame(rows, columns=["dfci_mrn", "registration_dt", "protocol_nbr", "masked"])
    frame["registration_dt"] = pd.to_datetime(frame.registration_dt)
    frame["protocol_nbr"] = frame.protocol_nbr.astype("Int64")
    return frame


def test_enrollment_events_sources():
    protocols = pd.DataFrame({"protocol_nbr": [10, 20, 30], "nct_id": ["N10", "N20", "N30"]})
    regs = _regs([(1, "2024-01-10", 10, False), (1, "2024-03-01", None, True), (2, "2024-05-01", None, True)])
    plans = pd.DataFrame({"dfci_mrn": [1, 3], "protocol_nbr": [20, 30],
                          "plan_start_dt": pd.to_datetime(["2024-03-05", "2024-07-01"])})
    events = outcomes.enrollment_events(regs, plans, protocols)
    got = {(r.dfci_mrn, r.source): r.nct_id for r in events.itertuples()}
    assert got[(1, "registration")] == "N10"
    assert got[(1, "masked_registration_plan")] == "N20"
    assert pd.isna(got[(2, "masked_registration")])
    assert got[(3, "research_plan")] == "N30"
    # No unexplained research plan: the plan rows are all near a registration.
    events = outcomes.enrollment_events(regs, plans[plans.dfci_mrn == 1], protocols)
    assert set(events.source) == {"registration", "masked_registration_plan", "masked_registration"}


def test_pair_cache_lookup_missing_and_order(tmp_path):
    cache = matching.PairCache(tmp_path / "c", ["v", "w"])
    cache.add(pd.DataFrame({"summary_key": ["a"], "cohort_trial_id": ["x"], "v": [0.5], "w": ["[]"]}))
    pairs = pd.DataFrame({"summary_key": ["b", "a"], "cohort_trial_id": ["x", "x"], "other": [1, 2]})
    out = cache.lookup(pairs)
    assert list(out.other) == [1, 2] and pd.isna(out.v.iloc[0]) and out.v.iloc[1] == 0.5 and out.w.iloc[1] == "[]"
    assert len(cache) == 1


def test_probe_batcher_pools_concurrent_windows():
    from concurrent.futures import ThreadPoolExecutor

    calls = []

    def score(rows):
        calls.append(len(rows))
        return rows.assign(match_quality_reasonableness=rows["rank"] / 100.0)

    batcher = matching.ProbeBatcher(score, wait=0.5)
    windows = [pd.DataFrame({"rank": list(range(i, i + 5))}) for i in range(0, 200, 5)]
    with ThreadPoolExecutor(max_workers=40) as pool:
        results = list(pool.map(batcher, windows))
    batcher.close()
    for window, result in zip(windows, results):
        assert list(result.match_quality_reasonableness) == [r / 100.0 for r in window["rank"]]
    assert sum(calls) == 200 and len(calls) < len(windows)


def test_assign_batches_longest_first():
    from matchminer_ai.evaluation.grand_retro.cohort import assign_batches

    patients = np.arange(1, 11)
    sizes = pd.Series([1, 9, 3, 9, 2, 7, 1, 1, 5, 4], index=patients)
    out = assign_batches(patients, 3, seed=1, sizes=sizes)
    assert list(sizes[out.dfci_mrn].values) == sorted(sizes.values, reverse=True)
    assert list(out.batch) == ["b0000"] * 3 + ["b0001"] * 3 + ["b0002"] * 3 + ["b0003"]
    random = assign_batches(patients, 3, seed=1)
    assert sorted(random.dfci_mrn) == list(patients)
    # ties keep the seeded random order
    tied = out[sizes[out.dfci_mrn].values == 1].dfci_mrn.tolist()
    assert tied == [p for p in random.dfci_mrn if sizes[p] == 1]


def test_chain_demand_reads_the_journal_incrementally(tmp_path):
    from matchminer_ai.evaluation.grand_retro.summaries import ChainDemand

    folder = tmp_path / "b0000"
    demand = ChainDemand(tmp_path, unknown=99)
    assert demand.remaining("b0000") == 99                      # chunks not prepared yet
    folder.mkdir()
    pd.DataFrame({"patient_id": ["a", "a", "a", "b", "c"], "chunk_index": [0, 1, 2, 0, 0]}).to_parquet(
        folder / "prepared_chunks.parquet")
    assert demand.remaining("b0000") == 3
    with open(folder / "chunk_journal.jsonl", "w") as f:
        f.write(json.dumps({"patient_id": "b", "chunk_index": 0}) + "\n")
        f.write(json.dumps({"patient_id": "a", "chunk_index": 0}) + "\n")
        f.write('{"patient_id": "c", "chu')                       # a line being written
    assert demand.remaining("b0000") == 2
    with open(folder / "chunk_journal.jsonl", "a") as f:
        f.write('nk_index": 0}\n')
    assert demand(("root", "b0000")) == 1


def test_run_elastic_admits_by_demand_and_collects_failures():
    from matchminer_ai.evaluation.grand_retro.common import run_elastic

    out = run_elastic(abs, [-1, -2, -3, -4, -5], cap=2, target=lambda: 4, demand=lambda job: 2, max_workers=3,
                      poll=0.2)
    assert out == [1, 2, 3, 4, 5]
    with pytest.raises(RuntimeError, match="1 batch"):
        run_elastic(int, ["1", "x", "3"], cap=1, target=lambda: 2, demand=lambda job: 0, max_workers=2, poll=0.2)


def test_run_elastic_sized_starts_fill_the_target_without_overshooting():
    """Sized jobs start with the room left under the target (``max(job, size)`` returns it); a job starts only when
    the room is at least ``min_share`` of the per-job limit, read live from a callable."""
    from matchminer_ai.evaluation.grand_retro.common import run_elastic

    # Room 10 with 4 per job: 4, 4, then the 2 left (2 >= 0.5 * 4), all in the first check.
    out = run_elastic(max, [0, 0, 0], cap=lambda: 4, target=lambda: 10, demand=lambda job: 4, max_workers=3,
                      poll=0.2, min_share=0.5, sized=True)
    assert out == [4, 4, 2]
    # A resumed job's known demand (1 chain left) leaves the rest of its share to the next job.
    out = run_elastic(max, [0, 0], cap=lambda: 4, target=lambda: 6, demand=lambda job: 1, max_workers=2,
                      poll=0.2, min_share=0.5, sized=True)
    assert out == [4, 4]


def test_live_capacity_follows_the_registry_and_keeps_the_last_good_value(tmp_path):
    from matchminer_ai.evaluation.grand_retro.common import live_capacity

    registry = tmp_path / "servers.json"
    registry.write_text(json.dumps({"servers": [{"url": "http://a:8000/v1", "upstream_concurrency": 224},
                                                {"url": "http://b:8002/v1", "upstream_concurrency": 64}]}))
    capacity = live_capacity(registry, 100)
    assert capacity() == 288
    registry.write_text(json.dumps({"servers": [{"url": "http://a:8000/v1", "upstream_concurrency": 224}]}))
    assert capacity() == 224
    registry.write_text('{"servers": [')                     # mid-rewrite
    assert capacity() == 224
    assert live_capacity(tmp_path / "missing.json", 100)() == 100


def test_summary_config_starts_a_client_below_its_limit_with_the_floor_of_its_limit():
    from matchminer_ai.evaluation.grand_retro.common import (
        llm_connection,
        summary_config,
    )

    connection = llm_connection("http://localhost:1/v1", model="m", tokenizer="gpt2")
    config = summary_config(connection, concurrency=224, timeout=60, cache_dir="/tmp", floor=0.5, initial=130)
    adaptive = config.remote["adaptive_concurrency"]
    assert (adaptive["initial"], adaptive["minimum"], config.remote["max_concurrent_requests"]) == (130, 112, 224)
    config = summary_config(connection, concurrency=224, timeout=60, cache_dir="/tmp", floor=0.5, initial=999)
    assert config.remote["adaptive_concurrency"]["initial"] == 224


def test_recode_demographics_with_missing_values():
    from matchminer_ai.evaluation.grand_retro.analysis import recode_demographics

    frame = pd.DataFrame({
        "age_at_timepoint": [70.0, None, 40.0], "gender_nm": ["FEMALE", None, "MALE"], "sex_at_birth_nm": [None] * 3,
        "derived_race_nm": ["White", None, "Asian"], "hispanic_ind": ["N", None, "Y"],
        "prim_lang_nm": ["ENGLISH", None, "SPANISH"], "marital_status_nm": [None, "MARRIED/CIVIL UNION", "SINGLE"],
        "payer_at_dx": ["Insurance, NOS", None, "Private Ins: HMO"], "miles_from_longwood": [5.0, None, 60.0],
        "patient_mychart_status": [None, "Activated", "Inactivated"]})
    frame = frame.astype({c: "string[pyarrow]" for c in frame.columns if frame[c].dtype == object})
    out = recode_demographics(frame)
    assert list(out.payer) == ["Private", "Other/unknown", "Private"]
    assert list(out.age_group) == ["65-74", "Unknown", "<50"]
    assert list(out.portal) == ["Unknown", "Active", "Not active"]


def test_question_lists_count_reasonable_specific_trials():
    tps = _tp([("1", 1, "2024-01-10", "s1"), ("2", 1, "2024-01-10", "s2")])
    pairs = pd.DataFrame({
        "timepoint_id": ["1_0001"] * 3 + ["2_0001"], "trial_id": ["A", "A", "B", "A"],
        "cohort_trial_id": ["A-0", "A-1", "B-0", "A-0"], "reasonable": [True, True, False, True],
        "eligible": [True, False, False, False],
        **{f"match_quality_{q}": [0.9, 0.2, 0.9, 0.4] for q in matching.QUESTIONS}})
    counts = pd.DataFrame({"timepoint_date": pd.to_datetime(["2024-01-10"]), "open_cohorts": [3], "open_trials": [2]})
    lists = matching.timepoint_lists(tps, matching.question_matches(pairs), counts).set_index("timepoint_id")
    # B's biomarker answer is yes but B is not reasonable; A counts once though two of its cohorts are reasonable.
    assert lists.loc["1_0001", "biomarker_trials"] == ["A"] and lists.loc["1_0001", "n_reasonable_trials"] == 1
    assert lists.loc["1_0001", "reasonable_cohorts"] == 2 and lists.loc["2_0001", "n_cancer_type_trials"] == 0

    from matchminer_ai.evaluation.grand_retro.analysis import list_sizes

    sizes = list_sizes(pd.DataFrame({"n_reasonable_trials": [0, 2, 4], "n_biomarker_trials": [0, 0, 1]}))
    assert sizes["reasonable"]["with_any"] == 2 and sizes["reasonable"]["median"] == 2.0
    assert sizes["biomarker"]["with_any"] == 1 and "eligible" not in sizes


def test_analytic_table_enrolled_on_each_list(tmp_path):
    from matchminer_ai.evaluation.grand_retro.analysis import analytic_table

    for name in ("cohort", "summaries", "outcomes", "matching"):
        (tmp_path / name).mkdir()
    (tmp_path / "cohort" / "batches.json").write_text(json.dumps({"batches": ["b0000"]}))
    ids = ["1_0001", "2_0001"]
    pd.DataFrame({"timepoint_id": ids, "new_treatment_reasonable": [True, False],
                  "carried_forward": [False, False]}).to_parquet(tmp_path / "summaries" / "b0000.parquet")
    demo = {"age_at_timepoint": [60.0, 70.0], "gender_nm": ["FEMALE", "MALE"], "sex_at_birth_nm": [None, None],
            "derived_race_nm": ["White", "Asian"], "hispanic_ind": ["N", "N"], "prim_lang_nm": ["ENGLISH"] * 2,
            "marital_status_nm": ["SINGLE"] * 2, "payer_at_dx": ["Medicare", None], "miles_from_longwood": [3.0, 30.0],
            "patient_mychart_status": ["Activated", None]}
    pd.DataFrame({"timepoint_id": ids, "patient_id": ["1", "2"], "timepoint_date": pd.to_datetime(["2024-02-01"] * 2),
                  "enrolled_ncts_30d": [["NCT1"], []], "enrolled_ncts_90d": [["NCT1"], ["NCT2"]],
                  **demo}).to_parquet(tmp_path / "outcomes" / "timepoint_outcomes.parquet")
    lists = {"timepoint_id": ids, "open_cohorts": [5, 5], "open_trials": [4, 4], "candidates": [3, 3]}
    for k, listed in (("reasonable", [["NCT1", "NCT3"], ["NCT2"]]), ("eligible", [["NCT1"], []]),
                      ("cancer_type", [[], []]), ("burden", [["NCT1"], []]),
                      ("treatment_history", [[], []]), ("biomarker", [["NCT3"], ["NCT2"]])):
        lists[f"{k}_trials"], lists[f"n_{k}_trials"] = listed, [len(t) for t in listed]
    pd.DataFrame(lists).to_parquet(tmp_path / "matching" / "timepoint_lists.parquet")
    frame = analytic_table(tmp_path).set_index("timepoint_id")
    assert frame.loc["1_0001", "enrolled_on_burden_30d"] and not frame.loc["1_0001", "enrolled_on_biomarker_30d"]
    assert frame.loc["2_0001", "enrolled_on_biomarker_90d"] and not frame.loc["2_0001", "enrolled_on_eligible_90d"]
    assert frame.loc["1_0001", "n_reasonable_trials"] == 2 and not frame.loc["2_0001", "any_eligible_trial"]


def _run_with_a_worker(queue):
    """A stand-in for a run: one spawned batch worker (started as the stages start theirs) busy for a minute."""
    import multiprocessing
    import os
    import time
    from concurrent.futures import ProcessPoolExecutor

    from matchminer_ai.evaluation.grand_retro.common import worker_init

    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"), initializer=worker_init) as pool:
        queue.put(pool.submit(os.getpid).result())
        pool.submit(time.sleep, 60)
        time.sleep(60)


def test_batch_workers_exit_when_their_run_is_killed():
    import multiprocessing
    import os
    import signal
    import time
    from pathlib import Path

    def gone(pid):
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            return True
        return state in ("Z", "X")                    # exited, not yet reaped by init

    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    run = ctx.Process(target=_run_with_a_worker, args=(queue,))
    run.start()
    worker = queue.get(timeout=120)
    os.kill(run.pid, signal.SIGKILL)                   # the run dies without cleaning up
    run.join(10)
    deadline = time.monotonic() + 30
    while not gone(worker) and time.monotonic() < deadline:
        time.sleep(0.5)
    if not gone(worker):
        os.kill(worker, signal.SIGKILL)
        pytest.fail("the batch worker outlived its run")


def test_report_renders_a_self_contained_account():
    # Synthetic analytic table through the real models; the report must explain and number every part.
    from matchminer_ai.evaluation.grand_retro import report

    rng = np.random.default_rng(5)
    n = 3000
    frame = pd.DataFrame({"patient_id": rng.integers(0, 600, n).astype(str), "year": rng.choice([2025, 2026], n),
                          "carried_forward": rng.random(n) < 0.01})
    frame["timepoint_id"] = [f"{p}_{i:04d}" for i, p in enumerate(frame.patient_id)]
    frame["age_at_timepoint"] = np.where(rng.random(n) < 0.01, np.nan, rng.uniform(30, 90, n))
    frame["ntr"] = pd.array(rng.random(n) < 0.25, dtype="boolean")
    frame["new_tx_30d"] = rng.random(n) < np.where(frame.ntr, 0.3, 0.05)
    levels = {"age_group": ["<50", "50-64", "65-74", "75+"], "sex": ["Female", "Male"],
              "race": ["White", "Black", "Asian"], "ethnicity": ["Non-Hispanic", "Hispanic"],
              "language": ["English", "Non-English/unknown"], "marital": ["Married/partnered", "Not married/partnered"],
              "payer": ["Private", "Medicare", "Medicaid", "Other/unknown"], "distance": ["<10 mi", "10-24 mi"],
              "portal": ["Active", "Not active"]}
    for f, values in levels.items():
        frame[f] = rng.choice(values, n)
    for days in (30, 90):
        frame[f"enrolled_any_{days}d"] = frame.new_tx_30d & (rng.random(n) < (0.3 if days == 30 else 0.4))
        for k in analysis.LIST_LABELS:
            frame[f"enrolled_on_{k}_{days}d"] = frame[f"enrolled_any_{days}d"] & (rng.random(n) < 0.5)
    for k in analysis.LIST_LABELS:
        frame[f"n_{k}_trials"] = rng.integers(0, 10, n)
        frame[f"any_{k}_trial"] = frame[f"n_{k}_trials"] > 0
    t_models, t_summary, tests = analysis.treatment_analysis(frame)
    e_models, e_rates, e_summary = analysis.enrollment_analysis(frame)
    e_summary["all"]["enrolled_trial_ranks"] = {"30d": {
        "pairs": 50, "timepoints": 40, "patients": 30, "trials": 20, "not_in_pool": 2, "not_open": 3, "ranked": 45,
        "in_candidates": 25, "top_30": 25, "top_100": 35, "top_300": 44, "median_cohort_rank": 26.0,
        "q1_cohort_rank": 9.0, "q3_cohort_rank": 85.0, "median_trial_rank": 19.0, "median_open_cohorts": 1650.0,
        "median_open_trials": 750.0}}
    trial_table = pd.DataFrame({"trial_id": ["NCT1", "NCT2"], "year": [2025, 2025], "potentially_eligible": [40, 10],
                                "potentially_eligible_after_criteria": [20, 5],
                                "enrolled_with_qualifying_timepoint": [4, 1],
                                "enrolled_and_flagged": [3, 1], "enrolled_not_flagged": [1, 0],
                                "enrolled_and_flagged_after_criteria": [2, 0], "patients_ranked": [500, 300],
                                "enrolled": [5, 1], "enrolled_no_qualifying_timepoint": [1, 0]})
    receipts = {
        "cohort": {"identity": {"sample": 600, "seed": 23, "inputs": {"clinical": "1:1"}},
                   "content": {"patients_in_window": 1000, "patients_selected": 600, "notes": 9000,
                               "notes_by_source": {"clinical": 5000, "imaging": 3000, "path": 1000}}},
        "summaries": {"identity": {"llm": {"model": "an-llm"}, "summary": {"chunk_size": 50000,
                                                                          "reasoning_effort": "xhigh"}},
                      "content": {"batches": [{"carried_forward": 3, "chunks": 3100}]}},
        "outcomes": {"identity": {"inputs": {"protocol_enrollment": "1:1"}},
                     "content": {"timepoints": n, "new_tx_30d": 300,
                                 "enrollment_events_by_source": {"registration": 9}}},
        "trials": {"content": {"protocols": 50, "trials": 45, "universe_trials": 30,
                               "protocol_window_sources": {"accrual_dates": 40, "ctgov_window": 10}}},
        "trial_cohorts": None,
        "matching": {"identity": {"models": {"trialspace": ["ts", "0123456789"], "matcheval": ["me", "abcdef0123"]},
                                  "lookback_days": 90}, "content": {"cohorts": 70}, "receipt_id": "r" * 64}}
    ctx = {"run": "synthetic", "generated": "2026-12-25", "receipts": receipts,
           "summary": {"cohort": analysis.cohort_description(frame), "treatment": t_summary,
                       "interaction_tests": tests, "enrollment": e_summary},
           "treatment_models": t_models, "enrollment_models": e_models, "enrollment_rates": e_rates,
           "trial_table": trial_table, "software": {"statsmodels": "x", "pandas": "y"},
           "files": ["report.md", "summary.json", "analytic_table.parquet", "treatment_models.parquet",
                     "enrollment_models.parquet", "enrollment_rates.parquet", "trial_centric.parquet"]}
    text = report.render(ctx)
    for heading in ("## Summary of findings", "## 1. MatchMiner-AI in brief", "### 1.4 Terms used in this report",
                    "## 2. Study design and data", "### 2.2 Data sources", "### 2.3 Patients and timepoints",
                    "### 2.4 Outcomes", "### 2.5 Patient characteristics", "### 2.6 Statistical methods",
                    "## 3. What the pipeline did at each timepoint", "### 3.3 Trial matching",
                    "## 4. Does the \"new treatment reasonable\" call", "## 5. Trials suggested at each timepoint",
                    "## 6. Where did the trial a patient enrolled on rank?", "## 7. Patient characteristics and enrollment",
                    "## 8. The trial-centric view", "## 9. Limitations", "## Appendix A. How the models were trained",
                    "## Appendix B. Files and provenance", "**Question.**", "### Methods", "### Results"):
        assert heading in text, heading
    # each analysis gives its methods, then its results, before the next analysis begins
    for start, end in (("## 4.", "## 5."), ("## 5.", "## 6."), ("## 8.", "## 9.")):
        body = text[text.index(start):text.index(end)]
        assert body.index("### Methods") < body.index("### Results")
    assert "⟦" not in text and "an omitted section" not in text
    assert "(section 4;" in text and "(section 2.3)" in text      # references resolved to the numbered sections
    assert "Patients (at first timepoint)" in text and "**Age at the first timepoint** (the study entry" in text
    o = t_summary["overall"]
    assert f"| Yes | {o['tp']:,} | {o['fp']:,} |" in text
    assert "Primary language: Non-English/unknown vs English" in text      # model terms read as words
    assert "me (revision abcdef01)" in text and "4 of 5 (80.0%)" in text     # model ids; flagged before enrolling
    import re

    assert "C(" not in text and not re.search(r"\bnan\b|\bNone\b", text)


def test_per_patient_counts_place_each_patient_once_at_their_first_timepoint():
    from matchminer_ai.evaluation.grand_retro import guideline_analysis as ga

    # Patient a turns 65 between timepoints (listed out of date order); b stays 50-64; c has one timepoint.
    frame = pd.DataFrame({
        "patient_id": ["a", "a", "a", "b", "c"], "timepoint_id": ["a3", "a1", "a2", "b1", "c1"],
        "timepoint_date": pd.to_datetime(["2025-09-01", "2025-01-10", "2025-05-01", "2025-02-01", "2025-03-01"]),
        "age_at_timepoint": [65.2, 64.5, 64.8, 55.0, None],
        "age_group": ["65-74", "50-64", "50-64", "50-64", "Unknown"], "enrolled": [1, 0, 0, 0, 1]})
    assert ga.first_timepoints(frame).timepoint_id.tolist() == ["a1", "b1", "c1"]
    rates = analysis.group_rates(frame, "enrolled", ["age_group"]).set_index("level")
    assert rates.timepoints.to_dict() == {"50-64": 3, "65-74": 1, "Unknown": 1}
    assert rates.patients.to_dict() == {"50-64": 2, "65-74": 0, "Unknown": 1}       # a counted once, at entry
    assert rates.patients.sum() == frame.patient_id.nunique()
    assert rates.events.to_dict() == {"50-64": 0, "65-74": 1, "Unknown": 1}         # events stay per timepoint
    dist = analysis._distribution(ga.first_timepoints(frame).age_at_timepoint)
    assert dist == {"n": 2, "unknown": 1, "median": 59.75, "q1": 57.375, "q3": 62.125}
