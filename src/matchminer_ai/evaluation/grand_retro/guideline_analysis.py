"""The analysis stage's guideline outcomes: the treatment started vs the matched NCCN space, and the workup documented
before treatment decisions, overall and by covariate.

User, 2026-12-25: "this repo's functions for ascertaining guideline workup components and assessing treatment
recommendations run on all the timepoints in the n=25K cohort that were followed by a new treatment start. the
treatment concordance outcome can be categorized as concordant, non-concordant (not listed for patient's NCCN
guideline space), or clinical trial. this should also go in report, and we should analyze by demographic factors,
like we did the clinical trial enrollment outcome." The user then chose (same day) a fourth category for partial
matches, and the workup check as the workup stage ran it (one per treatment start, at the last timepoint before it).

Inputs (read only): the ``treatment`` stage's ``treatment_checks.parquet`` (every timepoint followed by a new
treatment within its window: the treatment started, the matched space, the LLM's verdict) and the ``workup`` stage's
``decision_points.parquet`` and ``workup_items.parquet`` (each recommended workup item of the matched space, done /
not done / unknown in the notes before the decision).

**Treatment category** (``treatment_category``), per timepoint:

- ``clinical_trial``: a trial registration, trial treatment start or research plan started in the window (whatever
  else started);
- otherwise, by the verdict (``CATEGORY_VERDICTS``): ``concordant`` (one of the space's options, its conditions met or
  not settled by the summary), ``partial`` (partly matches a listed option, or listed under conditions the summary
  shows unmet), ``non_concordant`` (not one of the space's options);
- not assessable: no matched space, a space listing no treatment options, an unreadable answer, or a verdict of too
  vague.

**Models.** Treatment category: multinomial logistic regression on the covariates, concordant the reference
category (relative risk ratios), patient-clustered sandwich standard errors; then adjusted for the guideline too, and
at decision points only (one row per treatment start). Workup: logistic regression of an item being documented done
(items with an unknown state left out) on the covariates, patient-clustered; then adjusted for the guideline.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .common import GUIDELINES, KIND, TREATMENT, WORKUP, completed_receipt, stage_dir

TREATMENT_CATEGORIES = ("concordant", "partial", "non_concordant", "clinical_trial")
CATEGORY_VERDICTS = {"concordant": ("listed", "listed_conditions_unclear"),
                     "partial": ("partly_listed", "listed_conditions_not_met"),
                     "non_concordant": ("not_listed", "off_pathway_only")}
#: Guidelines with fewer assessable timepoints (treatment) or checked decision points (workup) are pooled as
#: "Other guidelines" in the by-guideline tables and the guideline-adjusted models.
MIN_GUIDELINE_TIMEPOINTS = 100
MIN_GUIDELINE_DECISIONS = 50
OTHER_GUIDELINES = "Other guidelines"
NO_SPACE = "No matched space"
GUIDELINE_RECEIPTS = (GUIDELINES, WORKUP, TREATMENT)


def guideline_receipts(root) -> dict:
    """The receipts of the guideline stages that are complete (an absent or incomplete one is left out)."""
    out = {}
    for name in GUIDELINE_RECEIPTS:
        try:
            out[name] = completed_receipt(stage_dir(root, name), KIND.format(name))
        except (ValueError, OSError):
            continue
    return out


def load_guideline_outputs(root) -> dict:
    """``treatment`` (treatment_checks), ``items`` and ``points`` (workup) for the stages that are complete."""
    receipts = guideline_receipts(root)
    out = {}
    if TREATMENT in receipts:
        out["treatment"] = pd.read_parquet(stage_dir(root, TREATMENT) / "treatment_checks.parquet")
    if WORKUP in receipts:
        out["items"] = pd.read_parquet(stage_dir(root, WORKUP) / "workup_items.parquet")
        out["points"] = pd.read_parquet(stage_dir(root, WORKUP) / "decision_points.parquet")
    return out


# ------------------------------------------------------------------------------------------------- treatment


def treatment_category(rows: pd.DataFrame) -> pd.Series:
    """Each timepoint's category of ``TREATMENT_CATEGORIES``, or missing when not assessable."""
    checked = rows.checked.fillna(False).astype(bool)
    cat = pd.Series(None, index=rows.index, dtype=object)
    for name, verdicts in CATEGORY_VERDICTS.items():
        cat[checked & rows.verdict.isin(verdicts)] = name
    cat[rows.trial.fillna(False).astype(bool)] = "clinical_trial"
    return cat


def not_assessable(rows: pd.DataFrame) -> dict:
    """Why the timepoints without a trial start could not be categorized."""
    r = rows[~rows.trial.fillna(False).astype(bool)]
    matched = r["match"].fillna(False).astype(bool)
    checked = r.checked.fillna(False).astype(bool)
    return {"no_matched_space": int((~matched).sum()),
            "space_without_options": int((matched & ~r.space_has_options.fillna(False).astype(bool)).sum()),
            "unreadable_answer": int((checked & r.verdict.isna()).sum()),
            "too_vague": int((checked & r.verdict.eq("too_vague")).sum())}


def guideline_term(groups: pd.Series) -> str:
    """The pooled guideline as a model term, its largest group the reference."""
    reference = groups.value_counts().index[0]
    return f"C(guideline_group, Treatment(reference={reference!r}))"


def guideline_group(names: pd.Series, eligible: pd.Series, minimum: int) -> pd.Series:
    """``names`` with guidelines of fewer than ``minimum`` ``eligible`` rows pooled; missing -> ``NO_SPACE``."""
    counts = names[eligible].value_counts()
    keep = set(counts[counts >= minimum].index)
    return names.map(lambda g: NO_SPACE if pd.isna(g) else (g if g in keep else OTHER_GUIDELINES))


def treatment_table(frame: pd.DataFrame, rows: pd.DataFrame, factors) -> pd.DataFrame:
    """The treatment checks with their category, covariates (analytic table) and pooled guideline."""
    keep = ["timepoint_id", "year", *factors]
    data = rows.drop(columns=[c for c in ("patient_id",) if c in frame]).merge(
        frame[["timepoint_id", "patient_id", *[c for c in keep if c != "timepoint_id"]]], on="timepoint_id",
        how="inner")
    data["category"] = treatment_category(data)
    data["guideline_group"] = guideline_group(data.guideline.where(data["match"].fillna(False).astype(bool)),
                                              data.category.notna(), MIN_GUIDELINE_TIMEPOINTS)
    return data


def _counts(data: pd.DataFrame) -> dict:
    n = int(data.category.notna().sum())
    out = {"assessable": n, "assessable_patients": int(data.patient_id[data.category.notna()].nunique())}
    for c in TREATMENT_CATEGORIES:
        k = int(data.category.eq(c).sum())
        out[c] = {"timepoints": k, "share": k / n if n else None,
                  "patients": int(data.patient_id[data.category.eq(c)].nunique())}
    no_trial = data[data.category.notna() & data.category.ne("clinical_trial")]
    out["without_trial"] = {"assessable": len(no_trial), **{
        c: {"timepoints": int(no_trial.category.eq(c).sum()),
            "share": float(no_trial.category.eq(c).mean()) if len(no_trial) else None}
        for c in TREATMENT_CATEGORIES if c != "clinical_trial"}}
    return out


def category_rates(data: pd.DataFrame, factors) -> pd.DataFrame:
    """Per covariate level: assessable timepoints, patients, and the count and share of each category."""
    rows = []
    a = data[data.category.notna()]
    for f in factors:
        for level, sub in a.groupby(f):
            row = {"factor": f, "level": str(level), "timepoints": len(sub), "patients": int(sub.patient_id.nunique())}
            for c in TREATMENT_CATEGORIES:
                row[c] = int(sub.category.eq(c).sum())
                row[f"{c}_share"] = float(sub.category.eq(c).mean()) if len(sub) else None
            rows.append(row)
    return pd.DataFrame(rows)


MIN_EVENTS_PER_PARAMETER = 10


def fit_mnlogit(data: pd.DataFrame, formula_rhs: str, cluster: str = "patient_id") -> dict:
    """A patient-clustered multinomial logistic regression of ``category`` (concordant the reference) on
    ``formula_rhs``: relative risk ratios with 95% CIs per non-reference category, or the failure."""
    import statsmodels.formula.api as smf

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frame = data[data.category.notna()].reset_index(drop=True).copy()
            present = [c for c in TREATMENT_CATEGORIES if (frame.category == c).any()]
            frame["y"] = frame.category.map({c: i for i, c in enumerate(present)}).astype(int)
            groups = pd.factorize(frame[cluster])[0]
            fit = smf.mnlogit(f"y ~ {formula_rhs}", frame).fit(method="newton", maxiter=200, disp=0,
                                                                cov_type="cluster", cov_kwds={"groups": groups})
            ci = fit.conf_int()
            rows = []
            for j, column in enumerate(fit.params.columns):
                category = present[j + 1]
                for term in fit.params.index:
                    lo, hi = ci.loc[(str(j + 1), term)]   # conf_int labels categories 1..J-1 as strings
                    coef = float(fit.params.loc[term, column])
                    rows.append({"category": category, "term": term, "coef": coef,
                                 "se": float(fit.bse.loc[term, column]), "rrr": float(np.exp(coef)),
                                 "ci_low": float(np.exp(lo)), "ci_high": float(np.exp(hi)),
                                 "p": float(fit.pvalues.loc[term, column])})
            table = pd.DataFrame(rows)
            k = int(fit.params.shape[0])
            counts = frame.category.value_counts()
            rarest = int(counts.min())
            cov_rank = int(np.linalg.matrix_rank(np.asarray(fit.cov_params())))
            probs = np.asarray(fit.predict())
            separated = bool((probs < 1e-6).any() or np.abs(np.asarray(fit.params)).max() > 15)
            epp = rarest / k
            clusters = len(set(groups))
            reasons = [r for r, bad in (("few events per parameter", epp < MIN_EVENTS_PER_PARAMETER),
                                        ("clusters <= parameters", clusters <= k * (len(present) - 1)),
                                        ("singular covariance", cov_rank < k * (len(present) - 1)),
                                        ("separation", separated)) if bad]
        return {"ok": True, "formula": f"category ~ {formula_rhs}", "n": int(fit.nobs), "patients": clusters,
                "table": table, "parameters": k, "events_per_parameter": float(epp), "stable": not reasons,
                "unstable_because": reasons, "categories": present}
    except Exception as exc:  # separation, singular matrices and the like
        return {"ok": False, "formula": f"category ~ {formula_rhs}", "error": f"{type(exc).__name__}: {exc}"[:500]}


def _mn_rows(result, label) -> pd.DataFrame:
    if not result["ok"]:
        return pd.DataFrame([{"model": label, "term": None, "error": result["error"]}])
    return result["table"].assign(model=label, n=result["n"], patients=result["patients"], stable=result["stable"],
                                  events_per_parameter=result["events_per_parameter"],
                                  unstable_because="; ".join(result["unstable_because"]))


def by_guideline(data: pd.DataFrame) -> list[dict]:
    """Category counts per (pooled) guideline, largest first, pooled groups last."""
    a = data[data.category.notna() & data.guideline_group.ne(NO_SPACE)]
    rows = []
    for g, sub in a.groupby("guideline_group"):
        rows.append({"guideline": g, "timepoints": len(sub), "patients": int(sub.patient_id.nunique()),
                     **{c: int(sub.category.eq(c).sum()) for c in TREATMENT_CATEGORIES}})
    rows.sort(key=lambda r: (r["guideline"] == OTHER_GUIDELINES, -r["timepoints"]))
    return rows


def treatment_concordance_analysis(frame: pd.DataFrame, rows: pd.DataFrame, factors, terms_for) -> tuple:
    """Models, rates by covariate and the summary of the treatment categories. ``terms_for(data)`` gives the
    covariate terms of a model (the analysis stage's usable factors and reference categories)."""
    data = treatment_table(frame, rows, factors)
    verdicts = {}
    for v, sub in data[data.checked.fillna(False).astype(bool)].groupby(data.verdict.fillna("unreadable")):
        verdicts[str(v)] = {"trial": int(sub.trial.astype(bool).sum()), "no_trial": int((~sub.trial.astype(bool)).sum())}
    dp = data[data.decision_point.fillna(False).astype(bool)]
    summary = {"timepoints": len(data), "patients": int(data.patient_id.nunique()),
               "trial": int(data.trial.astype(bool).sum()),
               "trial_only": int((data.trial.astype(bool) & data.agents.map(len).eq(0)).sum()),
               "matched": int(data["match"].fillna(False).astype(bool).sum()),
               **_counts(data), "not_assessable": not_assessable(data), "verdicts": verdicts,
               "decision_points": {"total": len(dp), **_counts(dp)},
               "by_guideline": by_guideline(data), "by_year": {str(int(y)): _counts(g) for y, g in data.groupby("year")}}
    rates = category_rates(data, factors)
    tables = []
    assessable = data[data.category.notna()]
    terms = terms_for(assessable)
    rhs = terms or "1"
    tables.append(_mn_rows(fit_mnlogit(assessable, rhs), "demographics"))
    # Timepoints without a matched space are assessable only through a trial start, so they are left out of the
    # guideline-adjusted model (their group would predict the trial category perfectly).
    spaced = assessable[assessable.guideline_group.ne(NO_SPACE)]
    tables.append(_mn_rows(fit_mnlogit(spaced, f"{rhs} + {guideline_term(spaced.guideline_group)}"),
                           "demographics_guideline"))
    dpa = assessable[assessable.decision_point.fillna(False).astype(bool)]
    tables.append(_mn_rows(fit_mnlogit(dpa, terms_for(dpa) or "1"), "decision_points"))
    return pd.concat(tables, ignore_index=True), rates, summary


# ------------------------------------------------------------------------------------------------- workup


def workup_tables(frame: pd.DataFrame, items: pd.DataFrame, points: pd.DataFrame, factors) -> tuple:
    """Checked decision points and their decided items (done or not done), with covariates and pooled guideline."""
    cov = frame[["timepoint_id", "year", *factors]]
    pts = points[points.workup_checked.fillna(False).astype(bool)].merge(cov, on="timepoint_id", how="inner")
    pts["guideline_group"] = guideline_group(pts.guideline, pd.Series(True, index=pts.index),
                                             MIN_GUIDELINE_DECISIONS)
    it = items[items.state.isin(["done", "not_done"])].drop(columns=["patient_id"], errors="ignore").merge(
        pts[["decision_id", "patient_id", "timepoint_id", "guideline_group", "year", *factors]].rename(
            columns={"timepoint_id": "_tp"}), on="decision_id", how="inner").drop(columns=["_tp"])
    it["done"] = it.state.eq("done").astype(int)
    return pts, it


def _workup_counts(pts: pd.DataFrame, items_all: pd.DataFrame) -> dict:
    ids = set(pts.decision_id)
    it = items_all[items_all.decision_id.isin(ids)]
    states = it.state.value_counts()
    decided = int(states.get("done", 0) + states.get("not_done", 0))
    return {"decision_points": len(pts), "patients": int(pts.patient_id.nunique()), "items": len(it),
            "done": int(states.get("done", 0)), "not_done": int(states.get("not_done", 0)),
            "unknown": int(states.get("unknown", 0)),
            "fraction_done": float(states.get("done", 0) / decided) if decided else None,
            "mean_completion": float(pts.completion.mean()) if len(pts) else None,
            "median_completion": float(pts.completion.median()) if len(pts) else None,
            "all_done": int((pts.completion >= 1).sum()),
            "median_items": float(pts["items"].median()) if len(pts) else None}


def workup_rates(pts: pd.DataFrame, it: pd.DataFrame, factors) -> pd.DataFrame:
    rows = []
    for f in factors:
        for level, sub in pts.groupby(f):
            items = it[it[f] == level]
            rows.append({"factor": f, "level": str(level), "decision_points": len(sub),
                         "patients": int(sub.patient_id.nunique()), "items": len(items),
                         "fraction_done": float(items.done.mean()) if len(items) else None,
                         "mean_completion": float(sub.completion.mean()) if len(sub) else None,
                         "all_done": int((sub.completion >= 1).sum())})
    return pd.DataFrame(rows)


def workup_analysis(frame: pd.DataFrame, items: pd.DataFrame, points: pd.DataFrame, factors, terms_for,
                    fit_logit, table_rows) -> tuple:
    """Models, rates by covariate and the summary of the workup documented before treatment decisions."""
    pts, it = workup_tables(frame, items, points, factors)
    summary = {"decision_points_total": len(points), "patients_total": int(points.patient_id.nunique()),
               "matched": int(points["match"].fillna(False).astype(bool).sum()),
               **_workup_counts(pts, items),
               "by_guideline": sorted(
                   [{"guideline": g, **_workup_counts(sub, items)} for g, sub in pts.groupby("guideline_group")],
                   key=lambda r: (r["guideline"] == OTHER_GUIDELINES, -r["decision_points"])),
               "by_year": {str(int(y)): _workup_counts(g, items) for y, g in pts.groupby("year")}}
    rates = workup_rates(pts, it, factors)
    terms = terms_for(it)
    rhs = terms or "1"
    tables = [table_rows(fit_logit(it, f"done ~ {rhs}"), "demographics"),
              table_rows(fit_logit(it, f"done ~ {rhs} + {guideline_term(it.guideline_group)}"),
                         "demographics_guideline")]
    return pd.concat(tables, ignore_index=True), rates, summary
