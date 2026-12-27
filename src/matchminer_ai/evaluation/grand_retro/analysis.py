"""Stage ``analysis``: the analytic table, the models and the report.

**Treatment.** Does the summary's "New treatment reasonable" call (Yes/No at the timepoint) predict a new treatment
start within ``NEW_TREATMENT_DAYS`` (outcomes stage)? Rates, the 2x2 table's sensitivity, specificity, PPV and NPV,
and logistic regressions of ``new_tx_30d`` on the call alone, adjusted for demographics, and with the call
interacting with every demographic factor (joint Wald test per factor). Standard errors are robust, clustered by
patient (a patient contributes many timepoints).

**Enrollment.** Outcomes: enrolled on any trial, on a trial of the timepoint's reasonable list, and on a trial of its
potentially eligible list (matching stage), within ``ENROLLMENT_DAYS`` (and ``ENROLLMENT_SENSITIVITY_DAYS``). Three
denominators: all timepoints, timepoints whose summary says new treatment is reasonable, and timepoints followed by a
new treatment start. In each: rates, rates by demographic group, and a logistic regression on the demographics
(patient-clustered).

**Trial-centric.** Per trial and calendar year: patients ranked, potentially eligible (MatchEval reasonable for any
of its cohorts at a qualifying timepoint, matching stage), potentially eligible after the per-criterion screen,
enrolled (first enrollment on the trial in that year, among the cohort's patients), enrolled and flagged before
enrolling, enrolled without being flagged, and enrolled with no qualifying timepoint.

Model fits that fail (such as separation in small samples) are recorded, not raised.

**Guideline outcomes** (``guideline_analysis``, v8; when the guideline stages are complete). The treatment started
after each timepoint against the matched NCCN space (concordant, partly concordant, not concordant, clinical trial)
and the workup documented before each treatment decision, overall, by guideline and by covariate, with
patient-clustered models (multinomial for the treatment category, logistic for workup items).

**Report.** ``report.md`` (``report.py``, v9): a self-contained account of the run's data sources, cohort,
pipeline, outcomes, denominators, covariates, statistical methods and results, from the outputs above and
the upstream stages' receipts. Since v9 (user, 2026-12-25: "add the re-rank summary to 8.5") section 8.5 also gives
the enrolled trial's rank in the ``enrolled_rerank`` stage's orders when that stage is complete and built on this
run's matching, outcomes and summaries; its receipt is then part of this stage's identity.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import definitions as d
from . import genomics_report
from .common import (
    ANALYSIS,
    ENROLLED_RERANK,
    MATCHING,
    OUTCOMES,
    SUMMARIES,
    log,
    receipt_id,
    stage,
    stage_dir,
    write_json,
    write_parquet,
)
from .report import (
    fidelity_receipts,
    rerank_receipt,
    run_figures,
    run_notes,
    write_report,
)

FACTORS = ["age_group", "sex", "race", "ethnicity", "language", "marital", "payer", "distance", "portal"]
DENOMINATORS = {"all": None, "treatment_reasonable": "ntr", "new_treatment_started": "new_tx_30d"}
#: A timepoint's trial lists (matching.LIST_KINDS) as the report names them.
LIST_LABELS = {"reasonable": "Reasonable (MatchEval)", "eligible": "Potentially eligible (after criteria)",
               "cancer_type": "Cancer type specific", "burden": "Burden specific",
               "treatment_history": "Treatment history specific", "biomarker": "Biomarker specific"}


# ------------------------------------------------------------------------------------------------- recodes


def _upper(series) -> pd.Series:
    return series.astype("string").str.strip().str.upper()


def _select(conditions, choices, default) -> np.ndarray:
    """``np.select`` over pandas conditions (nullable booleans; missing is False)."""
    return np.select([pd.Series(c).fillna(False).to_numpy(dtype=bool) for c in conditions], choices, default)


def recode_demographics(frame: pd.DataFrame) -> pd.DataFrame:
    """Analysis categories from the extract's demographic fields (reference level first in each)."""
    out = pd.DataFrame(index=frame.index)
    age = frame.age_at_timepoint
    out["age_group"] = pd.cut(age, [-np.inf, 50, 65, 75, np.inf], right=False,
                              labels=["<50", "50-64", "65-74", "75+"]).astype("string").fillna("Unknown")
    # Gender is recorded for nearly everyone; sex at birth mostly is not.
    sex = _upper(frame.gender_nm)
    sex = sex.where(sex.isin(["FEMALE", "MALE"]), _upper(frame.sex_at_birth_nm))
    out["sex"] = _select([sex.isin(["FEMALE"]), sex.isin(["MALE"])], ["Female", "Male"], "Other/unknown")
    # One race recorded; several (with a slash) or another race are Other/multiple; unknown or declined, Unknown.
    race = _upper(frame.derived_race_nm)
    unknown = race.isna() | race.str.startswith("UNKNOWN", na=False) | race.isin(["", "DECLINED"])
    out["race"] = _select(
        [race.eq("WHITE"), race.eq("BLACK OR AFRICAN AMERICAN"), race.eq("ASIAN"), unknown],
        ["White", "Black", "Asian", "Unknown"], "Other/multiple")
    hisp = _upper(frame.hispanic_ind)
    out["ethnicity"] = _select([hisp.eq("Y"), hisp.eq("N")], ["Hispanic", "Non-Hispanic"], "Unknown")
    # English, else Non-English/unknown: another language, or unknown, declined or missing (user, 2026-12-25: alone,
    # Unknown was 0.2% of timepoints with no enrollments, which separated every enrollment model).
    lang = _upper(frame.prim_lang_nm)
    out["language"] = _select([lang.eq("ENGLISH")], ["English"], "Non-English/unknown")
    marital = _upper(frame.marital_status_nm)
    out["marital"] = _select(
        [marital.isin(["MARRIED/CIVIL UNION", "LIFE PARTNER"]),
         marital.notna() & ~marital.isin(["UNAVAILABLE", "DECLINED", ""])],
        ["Married/partnered", "Not married/partnered"], "Unknown")
    # Registry payer at diagnosis: Medicaid (dual eligibility included), Medicare, private; the rest (uninsured,
    # unknown, NOS-unknown, TRICARE, VA, military, IHS) Other/unknown. Uninsured joined Other/unknown (user,
    # 2026-12-25): alone it had no enrollments on most trial lists, which separated those models.
    payer = _upper(frame.payer_at_dx)
    out["payer"] = _select(
        [payer.str.contains("UNKNOWN", na=False), payer.str.contains("MEDICAID", na=False),
         payer.str.contains("MEDICARE", na=False),
         payer.str.startswith("PRIVATE INS", na=False) | payer.isin(["INSURANCE, NOS"])],
        ["Other/unknown", "Medicaid", "Medicare", "Private"], "Other/unknown")
    miles = pd.to_numeric(frame.miles_from_longwood, errors="coerce")
    out["distance"] = pd.cut(miles, [-np.inf, 10, 25, 50, np.inf], right=False,
                             labels=["<10 mi", "10-24 mi", "25-49 mi", "50+ mi"]).astype("string").fillna("Unknown")
    portal = _upper(frame.patient_mychart_status)
    out["portal"] = _select([portal.eq("ACTIVATED"), portal.notna()], ["Active", "Not active"], "Unknown")
    return out


REFERENCE = {"age_group": "50-64", "sex": "Female", "race": "White", "ethnicity": "Non-Hispanic",
             "language": "English", "marital": "Married/partnered", "payer": "Private", "distance": "<10 mi",
             "portal": "Active"}


# ------------------------------------------------------------------------------------------------- analytic table


def analytic_table(root) -> pd.DataFrame:
    from .summaries import load_summaries

    outcomes = pd.read_parquet(stage_dir(root, OUTCOMES) / "timepoint_outcomes.parquet")
    summaries = load_summaries(root)[["timepoint_id", "new_treatment_reasonable", "carried_forward"]]
    lists = pd.read_parquet(stage_dir(root, MATCHING) / "timepoint_lists.parquet")
    kinds = [k for k in LIST_LABELS if f"n_{k}_trials" in lists]
    lists = lists[["timepoint_id", "open_cohorts", "open_trials", "candidates",
                   *[f"{k}_trials" for k in kinds], *[f"n_{k}_trials" for k in kinds]]]
    frame = outcomes.merge(summaries, on="timepoint_id", how="inner").merge(lists, on="timepoint_id", how="left")
    frame["ntr"] = frame.new_treatment_reasonable.astype("boolean")
    # Enrolled (within the window) on a trial on the timepoint's list, for each list.
    for days in (d.ENROLLMENT_DAYS, d.ENROLLMENT_SENSITIVITY_DAYS):
        for name in kinds:
            frame[f"enrolled_on_{name}_{days}d"] = [
                bool(set(e) & set(t)) if isinstance(e, (list, np.ndarray)) and isinstance(t, (list, np.ndarray))
                else False for e, t in zip(frame[f"enrolled_ncts_{days}d"], frame[f"{name}_trials"])]
    for k in kinds:
        frame[f"n_{k}_trials"] = frame[f"n_{k}_trials"].fillna(0).astype(int)
        frame[f"any_{k}_trial"] = frame[f"n_{k}_trials"] > 0
    frame = pd.concat([frame, recode_demographics(frame)], axis=1)
    frame["year"] = pd.to_datetime(frame.timepoint_date).dt.year
    return frame


# ------------------------------------------------------------------------------------------------- statistics


def two_by_two(frame, predictor, outcome) -> dict:
    x, y = frame[predictor].astype(bool), frame[outcome].astype(bool)
    tp, fp = int((x & y).sum()), int((x & ~y).sum())
    fn, tn = int((~x & y).sum()), int((~x & ~y).sum())

    def ratio(a, b):
        return float(a / (a + b)) if (a + b) else None

    return {"n": len(frame), "patients": int(frame.patient_id.nunique()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "outcome_rate_if_yes": ratio(tp, fp), "outcome_rate_if_no": ratio(fn, tn),
            "sensitivity": ratio(tp, fn), "specificity": ratio(tn, fp), "ppv": ratio(tp, fp), "npv": ratio(tn, fn)}


def _term(factor: str) -> str:
    return f"C({factor}, Treatment(reference={REFERENCE[factor]!r}))"


def usable_factors(frame, factors, min_level=1) -> list[str]:
    """Factors with at least two levels present (a one-level factor cannot be estimated)."""
    out = []
    for f in factors:
        counts = frame[f].value_counts()
        if (counts >= min_level).sum() >= 2 and REFERENCE[f] in counts.index:
            out.append(f)
    return out


def fit_logit(frame, formula, cluster="patient_id") -> dict:
    """A patient-clustered logistic regression; odds ratios with 95% CIs, or the failure."""
    import statsmodels.formula.api as smf
    from statsmodels.genmod.families import Binomial

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = frame.reset_index(drop=True)
            groups = pd.factorize(data[cluster])[0]
            model = smf.glm(formula, data=data, family=Binomial())
            fit = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
            ci = fit.conf_int()  # exp() of a separated model's bounds overflows to inf (shown as >1000)
            table = pd.DataFrame({"term": fit.params.index, "coef": fit.params.values, "se": fit.bse.values,
                                  "odds_ratio": np.exp(fit.params.values), "ci_low": np.exp(ci[0].values),
                                  "ci_high": np.exp(ci[1].values), "p": fit.pvalues.values})
        return {"ok": True, "formula": formula, "n": int(fit.nobs), "patients": len(set(groups)),
                "table": table, "fit": fit, **fit_diagnostics(fit, groups)}
    except Exception as exc:  # separation, singular matrices and the like in small samples
        return {"ok": False, "formula": formula, "error": f"{type(exc).__name__}: {exc}"[:500]}


MIN_EVENTS_PER_PARAMETER = 10


def fit_diagnostics(fit, groups) -> dict:
    """Whether a fit's Wald inference can be trusted: at least ``MIN_EVENTS_PER_PARAMETER`` of the rarer outcome per
    parameter, more patients (clusters) than parameters, a full-rank cluster-robust covariance, and no (quasi-)
    separation (fitted probabilities at 0 or 1, or a coefficient beyond +-15). Small samples with many interaction
    terms fail these, and their joint Wald statistics are then meaningless."""
    y = np.asarray(fit.model.endog)
    k = len(fit.params)
    events = int(y.sum())
    rarer = min(events, len(y) - events)
    clusters = len(set(groups))
    cov_rank = int(np.linalg.matrix_rank(np.asarray(fit.cov_params())))
    mu = np.asarray(fit.fittedvalues)
    separated = bool(((mu < 1e-6) | (mu > 1 - 1e-6)).any() or np.abs(np.asarray(fit.params)).max() > 15)
    epp = rarer / k
    reasons = [r for r, bad in (("few events per parameter", epp < MIN_EVENTS_PER_PARAMETER),
                                ("clusters <= parameters", clusters <= k), ("singular covariance", cov_rank < k),
                                ("separation", separated)) if bad]
    return {"parameters": k, "events": events, "events_per_parameter": float(epp), "clusters": clusters,
            "cov_rank": cov_rank, "separation": separated, "stable": not reasons, "unstable_because": reasons}


def interaction_tests(result, factors) -> list[dict]:
    """Joint Wald test of the call's interactions with each factor."""
    if not result["ok"]:
        return []
    fit = result["fit"]
    names = list(fit.params.index)
    tests = []
    for f in factors:
        terms = [n for n in names if ":" in n and "ntr" in n and f"C({f}," in n]
        if not terms:
            continue
        R = np.zeros((len(terms), len(names)))
        for i, t in enumerate(terms):
            R[i, names.index(t)] = 1.0
        try:
            w = fit.wald_test(R, scalar=True)
            tests.append({"factor": f, "terms": len(terms), "chi2": float(w.statistic), "df": len(terms),
                          "p": float(w.pvalue), "model_stable": result["stable"]})
        except Exception as exc:
            tests.append({"factor": f, "terms": len(terms), "error": f"{type(exc).__name__}: {exc}"[:300]})
    return tests


def group_rates(frame, outcome, factors) -> pd.DataFrame:
    """Per covariate level: timepoints, patients (each counted once, in the level of their first timepoint in
    ``frame``; age and payer can change later) and the outcome's events and rate over the level's timepoints."""
    from .guideline_analysis import patients_once

    rows = []
    for f in factors:
        once = patients_once(frame, f)
        for level, sub in frame.groupby(f):
            rows.append({"factor": f, "level": level, "timepoints": len(sub),
                         "patients": int(once.get(level, 0)), "events": int(sub[outcome].sum()),
                         "rate": float(sub[outcome].mean()) if len(sub) else None})
    return pd.DataFrame(rows)


def _table_rows(result, label, **extra) -> pd.DataFrame:
    if not result["ok"]:
        return pd.DataFrame([{"model": label, "term": None, "error": result["error"], **extra}])
    return result["table"].assign(model=label, n=result["n"], patients=result["patients"], stable=result["stable"],
                                  events_per_parameter=result["events_per_parameter"],
                                  unstable_because="; ".join(result["unstable_because"]), **extra)


# ------------------------------------------------------------------------------------------------- analyses


def treatment_analysis(frame) -> tuple[pd.DataFrame, dict, list[dict]]:
    data = frame[frame.ntr.notna()].copy()
    data["ntr"] = data.ntr.astype(bool).astype(int)
    data["new_tx_30d"] = data.new_tx_30d.astype(int)
    summary = {"overall": two_by_two(data, "ntr", "new_tx_30d"),
               "by_year": {int(y): two_by_two(g, "ntr", "new_tx_30d") for y, g in data.groupby("year")},
               "excluding_carried_forward": two_by_two(data[~data.carried_forward.astype(bool)], "ntr",
                                                       "new_tx_30d")}
    factors = usable_factors(data, FACTORS)
    terms = " + ".join(_term(f) for f in factors)
    models = {"crude": "new_tx_30d ~ ntr",
              "adjusted": f"new_tx_30d ~ ntr + {terms}" if terms else "new_tx_30d ~ ntr",
              "interactions": f"new_tx_30d ~ ntr * ({terms})" if terms else "new_tx_30d ~ ntr"}
    tables, tests = [], []
    for label, formula in models.items():
        result = fit_logit(data, formula)
        tables.append(_table_rows(result, label))
        if label == "interactions":
            tests = interaction_tests(result, factors)
    # The call's association within each level of each factor (stratified crude models).
    for f in factors:
        for level, sub in data.groupby(f):
            if sub.ntr.nunique() == 2 and sub.new_tx_30d.nunique() == 2:
                tables.append(_table_rows(fit_logit(sub, "new_tx_30d ~ ntr"), "stratified", factor=f, level=level))
    return pd.concat(tables, ignore_index=True), summary, tests


def list_sizes(data) -> dict:
    """Per trial list: timepoints with at least one trial on it, and the number of its trials per timepoint."""
    out = {}
    for k in LIST_LABELS:
        if f"n_{k}_trials" not in data:
            continue
        n = data[f"n_{k}_trials"]
        out[k] = {"with_any": int((n > 0).sum()), "fraction_with_any": float((n > 0).mean()) if len(n) else None,
                  "median": float(n.median()) if len(n) else None, "q1": float(n.quantile(.25)) if len(n) else None,
                  "q3": float(n.quantile(.75)) if len(n) else None, "mean": float(n.mean()) if len(n) else None}
    return out


def enrollment_analysis(frame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    tables, rates, summary = [], [], {}
    outcomes = [f"enrolled_{kind}_{days}d"
                for days in (d.ENROLLMENT_DAYS, d.ENROLLMENT_SENSITIVITY_DAYS)
                for kind in ["any", *[f"on_{k}" for k in LIST_LABELS]]
                if f"enrolled_{kind}_{days}d" in frame]
    for name, column in DENOMINATORS.items():
        data = frame if column is None else frame[frame[column].fillna(False).astype(bool)]
        data = data.copy()
        summary[name] = {"timepoints": len(data), "patients": int(data.patient_id.nunique()),
                         "with_reasonable_trial": int(data.any_reasonable_trial.sum()),
                         "with_eligible_trial": int(data.any_eligible_trial.sum()), "lists": list_sizes(data)}
        factors = usable_factors(data, FACTORS)
        terms = " + ".join(_term(f) for f in factors)
        for outcome in outcomes:
            data[outcome] = data[outcome].astype(int)
            summary[name][outcome] = {"events": int(data[outcome].sum()),
                                      "rate": float(data[outcome].mean()) if len(data) else None}
            rates.append(group_rates(data, outcome, factors).assign(denominator=name, outcome=outcome))
            if data[outcome].nunique() < 2:
                continue
            formula = f"{outcome} ~ {terms}" if terms else f"{outcome} ~ 1"
            tables.append(_table_rows(fit_logit(data, formula), "demographics", denominator=name, outcome=outcome))
        # Having any reasonable / potentially eligible trial and enrolling on any trial.
        primary = f"enrolled_any_{d.ENROLLMENT_DAYS}d"
        if data[primary].nunique() == 2:
            for flag in ("any_reasonable_trial", "any_eligible_trial"):
                if data[flag].nunique() == 2:
                    data[flag] = data[flag].astype(int)
                    summary[name][f"{primary}_by_{flag}"] = two_by_two(data, flag, primary)
    return (pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(),
            pd.concat(rates, ignore_index=True) if rates else pd.DataFrame(), summary)


RANK_THRESHOLDS = tuple(sorted({d.TOP_K, 100, 300}))


def load_enrolled_ranks(root) -> pd.DataFrame | None:
    path = stage_dir(root, MATCHING) / "enrolled_trial_ranks.parquet"
    return pd.read_parquet(path) if path.exists() else None


def enrolled_rank_summary(ranks: pd.DataFrame, frame: pd.DataFrame) -> dict:
    """Per denominator and enrollment window: where the trials enrolled on ranked at the timepoints before (matching
    stage's ``enrolled_trial_ranks``): pairs of timepoint and trial, why unranked ones were not ranked, and the
    ranked ones within each of ``RANK_THRESHOLDS`` among open cohorts."""
    out = {}
    for name, column in DENOMINATORS.items():
        data = frame if column is None else frame[frame[column].fillna(False).astype(bool)]
        mine = ranks[ranks.timepoint_id.isin(set(data.timepoint_id))]
        out[name] = {}
        for days, rows in ((d.ENROLLMENT_DAYS, mine[mine.within_primary]), (d.ENROLLMENT_SENSITIVITY_DAYS, mine)):
            ranked = rows[rows.status.eq("ranked")]
            rank = ranked.cohort_rank.astype(float)
            q = (lambda x: float(rank.quantile(x)) if len(rank) else None)
            out[name][f"{days}d"] = {
                "pairs": len(rows), "timepoints": int(rows.timepoint_id.nunique()),
                "patients": int(rows.patient_id.nunique()), "trials": int(rows.trial_id.nunique()),
                "not_in_pool": int(rows.status.eq("not_in_pool").sum()), "not_open": int(rows.status.eq("not_open").sum()),
                "ranked": len(ranked), "in_candidates": int(rows.in_candidates.sum()),
                **{f"top_{t}": int((rank <= t).sum()) for t in RANK_THRESHOLDS},
                "median_cohort_rank": q(.5), "q1_cohort_rank": q(.25), "q3_cohort_rank": q(.75),
                "median_trial_rank": float(ranked.trial_rank.astype(float).median()) if len(ranked) else None,
                "median_open_cohorts": float(ranked.open_cohorts.median()) if len(ranked) else None,
                "median_open_trials": float(ranked.open_trials.median()) if len(ranked) else None}
    return out


def trial_centric_table(root) -> pd.DataFrame:
    """Per trial and year: patients ranked, flagged, enrolled, and enrolled with and without being flagged."""
    out = stage_dir(root, MATCHING)
    path = out / "trial_centric_rankings.parquet"
    if not path.exists():
        return pd.DataFrame()
    rk = pd.read_parquet(path)
    hits = pd.read_parquet(out / "trial_centric_patient_centric_hits.parquet")
    keys = ["trial_id", "year", "patient_id"]
    flags = pd.concat([rk[keys + ["reasonable", "eligible"]], hits[keys + ["reasonable", "eligible"]]])
    flags["reasonable"] = flags.reasonable.fillna(False).astype(bool)
    flags["eligible"] = flags.eligible.fillna(False).astype(bool)
    per_patient = flags.groupby(keys)[["reasonable", "eligible"]].any().reset_index()
    # Every cohort of a trial shares its open window, so each ranks the same patients; rows carry the ranking's size.
    ranked = rk.groupby(["trial_id", "year"]).ranked.max().rename("patients_ranked")
    scored = rk[keys].drop_duplicates().groupby(["trial_id", "year"]).size().rename("patients_scored")
    enrolled = rk[rk.enrolled_on_trial][keys].drop_duplicates()
    per_patient = per_patient.merge(enrolled.assign(enrolled=True), on=keys, how="left")
    per_patient["enrolled"] = per_patient.enrolled.fillna(False).astype(bool)
    table = per_patient.groupby(["trial_id", "year"]).apply(lambda g: pd.Series({
        "potentially_eligible": int(g.reasonable.sum()),
        "potentially_eligible_after_criteria": int(g.eligible.sum()),
        "enrolled_with_qualifying_timepoint": int(g.enrolled.sum()),
        "enrolled_and_flagged": int((g.enrolled & g.reasonable).sum()),
        "enrolled_not_flagged": int((g.enrolled & ~g.reasonable).sum()),
        "enrolled_and_flagged_after_criteria": int((g.enrolled & g.eligible).sum())}),
        include_groups=False).reset_index()
    table = table.merge(ranked.reset_index(), on=["trial_id", "year"], how="left")
    table = table.merge(scored.reset_index(), on=["trial_id", "year"], how="left")
    # Enrollments among the cohort's patients with no qualifying timepoint (no summary in the lookback).
    events = pd.read_parquet(stage_dir(root, OUTCOMES) / "enrollment_events.parquet")
    events = events[events.nct_id.notna()]
    first = events.groupby(["dfci_mrn", "nct_id"]).enroll_dt.min().reset_index()
    first = pd.DataFrame({"patient_id": first.dfci_mrn.astype(str), "trial_id": first.nct_id,
                          "year": pd.to_datetime(first.enroll_dt).dt.year})
    first = first[first.year.between(pd.Timestamp(d.WINDOW_START).year, pd.Timestamp(d.WINDOW_END).year)]
    first = first[first.trial_id.isin(set(rk.trial_id))]
    all_enrolled = first.groupby(["trial_id", "year"]).patient_id.nunique().rename("enrolled")
    table = table.merge(all_enrolled.reset_index(), on=["trial_id", "year"], how="outer")
    for c in table.columns:
        if c not in ("trial_id", "year"):
            table[c] = table[c].fillna(0).astype(int)
    table["enrolled_no_qualifying_timepoint"] = table.enrolled - table.enrolled_with_qualifying_timepoint
    return table.sort_values(["year", "potentially_eligible"], ascending=[True, False]).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------- stage


def cohort_description(frame) -> dict:
    """Timepoints and patients of the analytic table: per patient, by year, with each outcome, and age at the first
    timepoint (study entry) and at every timepoint."""
    from .guideline_analysis import first_timepoints

    per = frame.groupby("patient_id").size()
    flags = {"ntr": frame.ntr.fillna(False).astype(bool), "new_tx_30d": frame.new_tx_30d.astype(bool),
             **{f"enrolled_any_{days}d": frame[f"enrolled_any_{days}d"].astype(bool)
                for days in (d.ENROLLMENT_DAYS, d.ENROLLMENT_SENSITIVITY_DAYS)}}
    return {"timepoints": len(frame), "patients": int(frame.patient_id.nunique()),
            "timepoints_per_patient": {"median": float(per.median()), "q1": float(per.quantile(.25)),
                                       "q3": float(per.quantile(.75)), "min": int(per.min()), "max": int(per.max())},
            "timepoints_by_year": {str(int(y)): int(n) for y, n in frame.year.value_counts().sort_index().items()},
            "carried_forward": int(frame.carried_forward.fillna(False).astype(bool).sum()),
            "timepoints_with": {k: int(v.sum()) for k, v in flags.items()},
            "patients_with": {k: int(frame.patient_id[v].nunique()) for k, v in flags.items()},
            **({"age": {"first_timepoint": _distribution(first_timepoints(frame).age_at_timepoint),
                        "timepoints": _distribution(frame.age_at_timepoint)}}
               if "age_at_timepoint" in frame else {})}


def _distribution(values) -> dict:
    """Median, quartiles and the count known and unknown of a numeric column."""
    v = pd.to_numeric(values, errors="coerce")
    known = v.dropna()
    return {"n": int(len(known)), "unknown": int(v.isna().sum()),
            **({"median": float(known.median()), "q1": float(known.quantile(.25)), "q3": float(known.quantile(.75))}
               if len(known) else {})}


def covariate_terms(data) -> str:
    """The model terms of the covariates with at least two categories present in ``data``."""
    return " + ".join(_term(f) for f in usable_factors(data, FACTORS))


def build_analysis(root) -> dict:
    from . import guideline_analysis as ga

    upstream = {"outcomes": receipt_id(root, OUTCOMES), "summaries": receipt_id(root, SUMMARIES),
                "matching": receipt_id(root, MATCHING)}
    # The guideline stages (guidelines, workup, treatment) run after this one in STAGES; their outcomes are analysed
    # when they are complete, and the identity records which were.
    guideline = {name: r["receipt_id"] for name, r in ga.guideline_receipts(root).items()}
    upstream.update(guideline)
    # enrolled_rerank (also after this stage) feeds section 8.5 when it is complete and built on this run's matching.
    rerank = rerank_receipt(root)
    if rerank:
        upstream[ENROLLED_RERANK] = rerank["receipt_id"]
    # v10: the guideline checks by MatchEval and its adapters (sensitivity analyses and agreement with the LLM), and
    # the distillation-fidelity stages the report reads, each when complete and built on this run's current stages.
    upstream.update({name: r["receipt_id"] for name, r in ga.decision_model_receipts(root).items()})
    upstream.update({name: r["receipt_id"] for name, r in fidelity_receipts(root).items()})
    identity = {"definitions": d.as_identity(), "factors": FACTORS, "reference": REFERENCE, "upstream": upstream,
                "treatment_categories": {k: list(v) for k, v in ga.CATEGORY_VERDICTS.items()},
                "guideline_pooling": [ga.MIN_GUIDELINE_TIMEPOINTS, ga.MIN_GUIDELINE_DECISIONS],
                "labelers": list(ga.LABELERS), "run_notes": run_notes(root),
                "companions": {genomics_report.KEY: genomics_report.fingerprint(root)},
                "figures": {k: f["sha256"] for k, f in run_figures(root).items()}, "analysis": "v17"}
    out = stage_dir(root, ANALYSIS)

    def work():
        frame = analytic_table(root)
        log(f"Analytic table: {len(frame)} timepoints, {frame.patient_id.nunique()} patients")
        write_parquet(frame.drop(columns=[c for c in frame.columns if c.endswith("_trials") and
                                          frame[c].dtype == object] + ["enrolled_ncts_30d", "enrolled_ncts_90d"],
                                 errors="ignore"), out / "analytic_table.parquet")
        t_models, t_summary, tests = treatment_analysis(frame)
        e_models, e_rates, e_summary = enrollment_analysis(frame)
        ranks = load_enrolled_ranks(root)
        if ranks is not None:
            for name, v in enrolled_rank_summary(ranks, frame).items():
                e_summary[name]["enrolled_trial_ranks"] = v
        trial_table = trial_centric_table(root)
        write_parquet(t_models.astype({c: str for c in ("level",) if c in t_models}), out / "treatment_models.parquet")
        write_parquet(e_models, out / "enrollment_models.parquet")
        write_parquet(e_rates.astype({"level": str}) if len(e_rates) else e_rates, out / "enrollment_rates.parquet")
        write_parquet(trial_table, out / "trial_centric.parquet")
        factor_counts = {f: {str(k): int(v) for k, v in frame[f].value_counts().items()} for f in FACTORS}
        summary = {"cohort": cohort_description(frame), "treatment": t_summary, "interaction_tests": tests,
                   "enrollment": e_summary, "factor_levels": factor_counts}
        names = ["analytic_table.parquet", "treatment_models.parquet", "enrollment_models.parquet",
                 "enrollment_rates.parquet", "trial_centric.parquet"]
        counts = {"timepoints": len(frame), "patients": int(frame.patient_id.nunique())}
        loaded = ga.load_guideline_outputs(root)
        if "treatment" in loaded:
            c_models, c_rates, c_summary = ga.treatment_concordance_analysis(frame, loaded["treatment"], FACTORS,
                                                                             covariate_terms)
            write_parquet(c_models, out / "treatment_concordance_models.parquet")
            write_parquet(c_rates, out / "treatment_concordance_rates.parquet")
            names += ["treatment_concordance_models.parquet", "treatment_concordance_rates.parquet"]
            summary["treatment_concordance"] = c_summary
            counts["concordance_assessable"] = c_summary["assessable"]
            log(f"Treatment concordance: {c_summary['assessable']} assessable timepoints")
        if "items" in loaded:
            w_models, w_rates, w_summary = ga.workup_analysis(frame, loaded["items"], loaded["points"], FACTORS,
                                                              covariate_terms, fit_logit, _table_rows)
            write_parquet(w_models, out / "workup_models.parquet")
            write_parquet(w_rates, out / "workup_rates.parquet")
            names += ["workup_models.parquet", "workup_rates.parquet"]
            summary["workup"] = w_summary
            counts["workup_decision_points"] = w_summary["decision_points"]
            log(f"Workup: {w_summary['decision_points']} checked decision points")
        # The same checks by MatchEval and its adapters: the same analyses on their answers, and agreement.
        dm = ga.load_guideline_outputs(root, "decision_model")
        agreement = {}
        if "treatment" in dm:
            c_models, c_rates, c_summary = ga.treatment_concordance_analysis(frame, dm["treatment"], FACTORS,
                                                                             covariate_terms)
            write_parquet(c_models, out / "treatment_concordance_dm_models.parquet")
            write_parquet(c_rates, out / "treatment_concordance_dm_rates.parquet")
            names += ["treatment_concordance_dm_models.parquet", "treatment_concordance_dm_rates.parquet"]
            summary["treatment_concordance_dm"] = c_summary
            if "treatment" in loaded:
                agreement["treatment"] = ga.treatment_agreement(frame, loaded["treatment"], dm["treatment"], FACTORS)
            log(f"Treatment concordance (decision model): {c_summary['assessable']} assessable timepoints")
        if "items" in dm:
            w_models, w_rates, w_summary = ga.workup_analysis(frame, dm["items"], dm["points"], FACTORS,
                                                              covariate_terms, fit_logit, _table_rows)
            write_parquet(w_models, out / "workup_dm_models.parquet")
            write_parquet(w_rates, out / "workup_dm_rates.parquet")
            names += ["workup_dm_models.parquet", "workup_dm_rates.parquet"]
            summary["workup_dm"] = w_summary
            if "items" in loaded:
                agreement["workup"] = ga.workup_agreement(loaded["items"], dm["items"], loaded["points"], dm["points"])
            log(f"Workup (decision model): {w_summary['decision_points']} checked decision points")
        if agreement:
            summary["labeler_agreement"] = agreement
        write_json(summary, out / "summary.json")
        write_report(root, out)
        return ([*names, "summary.json", "report.md"], {**counts, "treatment_2x2": t_summary["overall"]})

    return stage(root, ANALYSIS, identity, work, upstream=upstream)
