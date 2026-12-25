"""The analysis report's guideline sections (v8): the guideline space, workup and treatment checks at treatment
decisions (4.5), the treatment-concordance and workup outcomes (5.3, 5.4), their models (section 7) and results (8.8,
8.9), from ``guideline_analysis``'s outputs and the guideline stages' receipts. Each function returns no lines when
the guideline outputs are absent (a run whose guideline stages have not finished)."""

from __future__ import annotations

import pandas as pd

from . import definitions as d
from .common import GUIDELINES, TREATMENT, WORKUP
from .guideline_analysis import (
    CATEGORY_VERDICTS,
    MIN_GUIDELINE_DECISIONS,
    MIN_GUIDELINE_TIMEPOINTS,
    OTHER_GUIDELINES,
    TREATMENT_CATEGORIES,
)

CATEGORY_TEXT = {
    "concordant": ("Concordant", "one of the matched space's treatment options, its conditions met or not settled by "
                                 "the summary"),
    "partial": ("Partly concordant", "partly matches one of the space's options (an agent added, missing or "
                                     "substituted), or one of its options under conditions the summary shows the "
                                     "patient does not meet"),
    "non_concordant": ("Not concordant", "not one of the space's treatment options"),
    "clinical_trial": ("Clinical trial", "a trial registration, trial treatment start or research plan started in the "
                                         "same days, whatever else started (takes precedence over the verdict)"),
}
VERDICT_TEXT = {
    "listed": "One of this space's treatment options",
    "listed_conditions_unclear": "One of this space's options, if its conditions hold (the summary does not settle "
                                 "them)",
    "listed_conditions_not_met": "Listed in this space, under conditions the summary shows the patient does not meet",
    "partly_listed": "Partly matches this space's treatment options",
    "not_listed": "Not one of this space's treatment options",
    "off_pathway_only": "Listed only among regimens chosen off pathway (pathway catalogs only)",
    "too_vague": "Too vague to compare with this space's options",
    "unreadable": "No verdict (the answer could not be read)",
}
MODEL_TEXT = {
    "demographics": "Covariates (all assessable timepoints)",
    "demographics_guideline": "Covariates and the matched guideline (timepoints with a matched space)",
    "decision_points": "Covariates, decision points only (one row per treatment start)",
}
WORKUP_MODEL_TEXT = {
    "demographics": "Covariates",
    "demographics_guideline": "Covariates and the matched guideline",
}


def _has(ctx, key) -> bool:
    return bool(ctx["summary"].get(key))


def _category_of(verdict: str) -> str:
    for c, verdicts in CATEGORY_VERDICTS.items():
        if verdict in verdicts:
            return CATEGORY_TEXT[c][0]
    return "Not assessable"


def _model_name(identity) -> str:
    return str(identity.get("model", "-")).split("/")[-1]


# ------------------------------------------------------------------------------------------------- section 4.5


def pipeline(ctx) -> list[str]:
    from .report import _content, _identity, _n, _num, _rate

    if not (_has(ctx, "treatment_concordance") or _has(ctx, "workup")):
        return []
    gi, gc = _identity(ctx, GUIDELINES), _content(ctx, GUIDELINES)
    wi, wc = _identity(ctx, WORKUP), _content(ctx, WORKUP)
    ti = _identity(ctx, TREATMENT)
    window = int(ti.get("treatment_window_days", wi.get("treatment_window_days", d.NEW_TREATMENT_DAYS)))
    tcs = ctx["summary"].get("treatment_concordance") or {}
    ws = ctx["summary"].get("workup") or {}
    lines = ["### 4.5 Guideline checks at treatment decisions", "",
             f"For timepoints followed by a new treatment start within {window} days (section 5.1), the pipeline "
             "found the patient's best-matching guideline population and compared the patient's record with it: the "
             "workup the guideline recommends, and the treatment that started.", "",
             f"- **Timepoints:** every timepoint followed by a new treatment start within {window} days: "
             f"{_n(tcs.get('timepoints', gc.get('new_tx_timepoints')))} timepoints of {_n(tcs.get('patients'))} "
             "patients. A **decision point** is the last timepoint before a treatment start, when the start is within "
             f"{window} days of it: one per start (starts within {window} days of the same last timepoint share it), "
             f"{_n(ws.get('decision_points_total', wc.get('decision_points')))} decision points.",
             f"- **Guideline spaces:** the NCCN Guidelines, as {_n(gc.get('catalogs'))} catalogs (the latest audited "
             "version of each disease's guideline that recommends workup) of "
             f"{_n(gc.get('spaces'))} *spaces*. A space is one guideline population (a disease, setting and line of "
             "therapy) with key criteria written like trial eligibility criteria, the workup the guideline recommends "
             "for it and its treatment options.",
             f"- **The timepoint's space:** TrialSpace retrieves the {_n(gi.get('candidate_k'))} spaces whose key "
             "criteria are most similar to the summary's Cancer history section; MatchEval scores them (section 4.3) "
             "and they are re-ranked by its composite match score (P(reasonable) x (1 + P(cancer type) + P(burden) + "
             "P(treatment history) + 2 P(biomarker)) / 6; ties by similarity). The top one is the timepoint's space, "
             f"or *no match* when its P(reasonable) < {gi.get('min_reasonableness', '-')}: "
             f"{_rate(gc.get('new_tx_timepoints_matched'), gc.get('new_tx_timepoints'))} of these timepoints had a "
             f"matched space. Over all {_n(gc.get('timepoints'))} timepoints the guidelines stage scored (these and "
             "a distillation-fidelity sample), the matched spaces were "
             f"{_n(gc.get('matched_spaces'))} distinct spaces of {_n(gc.get('matched_diseases'))} guidelines.",
             f"- **Workup check (decision points):** the matched space's recommended workup items (without history and "
             "physical items) were checked against the patient's clinical notes, imaging reports and pathology reports "
             f"dated from {_n(wi.get('lookback_days'))} days before the decision point through it. A language model "
             f"({_model_name(wi)}, reasoning effort {wi.get('reasoning_effort', '-')}, on self-hosted servers) read one "
             "note (or one part of a long note) at a time and answered, for each item, whether the note documents it "
             "as done. An item is *done* when any note documents it, *not done* when every note was read and none "
             "does, and *unknown* when a note's answer could not be read and none says done. A median of "
             f"{_num(wc.get('median_note_units'))} note parts were read per decision point.",
             f"- **Treatment check (timepoints):** the treatment started is the antineoplastic agents first given in "
             f"the {window} days after the timepoint (section 5.1), in order of first administration, plus \"started "
             "on a clinical trial\" when a trial registration, trial treatment start or research plan started then "
             f"(a trial start with no agent recorded reads \"treatment on a clinical trial\"). The language model "
             f"({_model_name(ti)}) compared it with the matched space's treatment options, given the timepoint's "
             "summary to judge the options' conditions, and returned a verdict and the options it matched "
             "(section 5.3).", ""]
    return lines


# ------------------------------------------------------------------------------------------------- 5.3, 5.4


def outcomes(ctx) -> list[str]:
    from .report import _table

    lines = []
    if _has(ctx, "treatment_concordance"):
        lines += ["### 5.3 Treatment concordance with the matched guideline space", "",
                  "Each timepoint followed by a new treatment start gets one category, from the treatment check of "
                  "section 4.5:", ""]
        lines += _table(["Category", "Definition"], [CATEGORY_TEXT[c] for c in TREATMENT_CATEGORIES])
        lines += ["The verdicts and their categories:", ""]
        lines += _table(["Verdict", "Category (when no trial started)"],
                        [(text, _category_of(v)) for v, text in VERDICT_TEXT.items() if v != "off_pathway_only"])
        lines += ["*Not assessable* (left out of the shares and models): no trial start and no matched space, a "
                  "matched space that lists no treatment options, an unreadable answer, or a verdict of too vague. "
                  "Every timepoint before the same treatment start checks the same treatment (against its own "
                  "matched space), so a treatment start can contribute several timepoints; the decision-point rows "
                  "count each start once.", ""]
    if _has(ctx, "workup"):
        lines += ["### 5.4 Workup documented before treatment decisions", "",
                  "Per decision point with a matched space: each recommended workup item is done, not done or unknown "
                  "(section 4.5). *Items done* is the share of the items with a known state that were done; a "
                  "decision point's *completion* is its done items / (done + not done). Workup done but not documented "
                  "in the notes read, or documented only before the look-back window, counts as not done.", ""]
    return lines


# ------------------------------------------------------------------------------------------------- section 7


def methods(ctx) -> list[str]:
    lines = []
    if _has(ctx, "treatment_concordance"):
        lines += ["- **Treatment concordance (8.8):** the share of assessable timepoints in each category, overall, at "
                  "decision points, by year, by guideline and by covariate. A multinomial logistic regression of the "
                  "category on all covariates, *concordant* the reference category: each covariate category gets a "
                  "relative risk ratio (RRR, with 95% Wald CI and p) for each other category vs concordant, with "
                  "cluster-robust standard errors clustered by patient. The same model adjusted for the matched "
                  f"guideline (guidelines with fewer than {MIN_GUIDELINE_TIMEPOINTS} assessable timepoints pooled as "
                  "one; timepoints without a matched space left out), and the covariates-only model at decision "
                  "points (one row per treatment start). Its stability rule counts the rarest category's timepoints "
                  "per parameter of one equation."]
    if _has(ctx, "workup"):
        lines += ["- **Workup (8.9):** items done and mean completion, overall, by year, by guideline and by covariate. "
                  "A logistic regression of an item being documented done (items of unknown state left out) on all "
                  "covariates, patient-clustered; then adjusted for the matched guideline (guidelines with fewer than "
                  f"{MIN_GUIDELINE_DECISIONS} decision points pooled)."]
    return lines + ([""] if lines else [])


# ------------------------------------------------------------------------------------------------- key results


def key_results(ctx) -> list[str]:
    from .report import _n, _pct

    lines = []
    s = ctx["summary"].get("treatment_concordance")
    if s:
        n = s["assessable"]
        parts = ", ".join(f"{CATEGORY_TEXT[c][0].lower()} {_pct(s[c]['share'])}" for c in TREATMENT_CATEGORIES)
        wt = s["without_trial"]
        lines.append(f"- **Treatment concordance with the matched NCCN space** ({_n(n)} assessable timepoints followed "
                     f"by a new treatment within {d.NEW_TREATMENT_DAYS} days, {_n(s['assessable_patients'])} patients): "
                     f"{parts}. Without a trial start ({_n(wt['assessable'])}): "
                     + ", ".join(f"{CATEGORY_TEXT[c][0].lower()} {_pct(wt[c]['share'])}"
                                 for c in TREATMENT_CATEGORIES if c != "clinical_trial") + ".")
    w = ctx["summary"].get("workup")
    if w:
        lines.append(f"- **Workup before treatment decisions** ({_n(w['decision_points'])} decision points with a "
                     f"matched space, {_n(w['patients'])} patients): {_pct(w['fraction_done'])} of recommended items "
                     f"documented as done; mean completion {_pct(w['mean_completion'])}; every item done at "
                     f"{_n(w['all_done'])} decision points.")
    return lines


# ------------------------------------------------------------------------------------------------- 8.8, 8.9


def _rrr(r) -> str:
    from .report import _or, _p

    if pd.isna(r.rrr):
        return "-"
    return f"{_or(r.rrr)} ({_or(r.ci_low)} to {_or(r.ci_high)}); p {_p(r.p)}"


def _covariate_terms(m: pd.DataFrame) -> pd.DataFrame:
    return m[m.term.notna() & m.term.ne("Intercept") & ~m.term.astype(str).str.startswith("C(guideline_group")]


def _treatment_results(ctx) -> list[str]:
    from .report import (
        FACTOR_TEXT,
        _level_term,
        _n,
        _num,
        _pct,
        _rate,
        _sorted_levels,
        _table,
        _term_rank,
    )

    s = ctx["summary"]["treatment_concordance"]
    n = s["assessable"]
    na = s["not_assessable"]
    dp = s["decision_points"]
    lines = ["### 8.8 Treatment concordance with the matched guideline space", "",
             f"{_n(s['timepoints'])} timepoints of {_n(s['patients'])} patients were followed by a new treatment within "
             f"{d.NEW_TREATMENT_DAYS} days; {_n(s['trial'])} by a trial start ({_n(s['trial_only'])} with no agent "
             f"recorded). Assessable: {_n(n)} timepoints of {_n(s['assessable_patients'])} patients. Not assessable "
             f"(no trial start): {_n(na['no_matched_space'])} without a matched space, "
             f"{_n(na['space_without_options'])} whose space lists no treatment options, "
             f"{_n(na['unreadable_answer'])} with an unreadable answer, {_n(na['too_vague'])} too vague.", ""]
    rows = [(CATEGORY_TEXT[c][0], _rate(s[c]["timepoints"], n), _n(s[c]["patients"]),
             _rate(dp[c]["timepoints"], dp["assessable"])) for c in TREATMENT_CATEGORIES]
    rows.append(("Total", _n(n), _n(s["assessable_patients"]), _n(dp["assessable"])))
    lines += _table(["Category", "Timepoints (share)", "Patients with at least one", "Decision points (share)"], rows)
    wt = s["without_trial"]
    lines += [f"Without a trial start ({_n(wt['assessable'])} timepoints): "
              + "; ".join(f"{CATEGORY_TEXT[c][0].lower()} {_rate(wt[c]['timepoints'], wt['assessable'])}"
                          for c in TREATMENT_CATEGORIES if c != "clinical_trial") + ".", "",
              "**Verdicts** (checked timepoints; the clinical trial category takes precedence over the verdict):", ""]
    verdicts = s.get("verdicts") or {}
    lines += _table(["Verdict", "No trial start", "Trial start"],
                    [(VERDICT_TEXT.get(v, v), _n(c["no_trial"]), _n(c["trial"]))
                     for v, c in sorted(verdicts.items(), key=lambda kv: list(VERDICT_TEXT).index(kv[0])
                                        if kv[0] in VERDICT_TEXT else 99)])
    heads = [CATEGORY_TEXT[c][0] for c in TREATMENT_CATEGORIES]
    by_year = s.get("by_year") or {}
    if by_year:
        lines += ["**By year:**", ""]
        lines += _table(["Year", "Assessable", *heads],
                        [(y, _n(v["assessable"]), *[_pct(v[c]["share"]) for c in TREATMENT_CATEGORIES])
                         for y, v in by_year.items()])
    lines += [f"**By guideline** (assessable timepoints with a matched space; guidelines with fewer than "
              f"{MIN_GUIDELINE_TIMEPOINTS} pooled as \"{OTHER_GUIDELINES}\"):", ""]
    lines += _table(["Guideline", "Timepoints", "Patients", *heads],
                    [(g["guideline"], _n(g["timepoints"]), _n(g["patients"]),
                      *[_pct(g[c] / g["timepoints"]) if g["timepoints"] else "-" for c in TREATMENT_CATEGORIES])
                     for g in s.get("by_guideline") or []])
    rates = ctx.get("concordance_rates")
    if rates is not None and len(rates):
        lines += ["**By covariate** (assessable timepoints; count and share of each category):", ""]
        lines += _table(["Factor", "Category", "Timepoints", "Patients", *heads],
                        [(FACTOR_TEXT.get(r.factor, (r.factor,))[0], r.level, _n(r.timepoints), _n(r.patients),
                          *[_rate(getattr(r, c), r.timepoints) for c in TREATMENT_CATEGORIES])
                         for r in _sorted_levels(rates).itertuples()])
    models = ctx.get("concordance_models")
    if models is not None and len(models) and "term" in models:
        others = [c for c in TREATMENT_CATEGORIES if c != "concordant"]
        for label, title in MODEL_TEXT.items():
            m = models[models.model.eq(label)]
            if not len(m):
                continue
            if m.term.isna().all():
                lines += [f"**{title}:** the fit failed ({m.error.iloc[0]}).", ""]
                continue
            r0 = m.iloc[0]
            note = "" if bool(r0.stable) else f" **Unstable fit ({r0.unstable_because}): not interpretable.**"
            lines += [f"**Multinomial model: {title}.** n = {_n(r0.n)} timepoints, {_n(r0.patients)} patients; "
                      f"{_num(r0.events_per_parameter)} of the rarest category per parameter. RRR (95% CI) vs "
                      f"concordant.{note}", ""]
            terms = _covariate_terms(m)
            order = sorted(terms.term.unique(), key=_term_rank)
            rows = []
            for term in order:
                cells = []
                for c in others:
                    hit = terms[terms.term.eq(term) & terms.category.eq(c)]
                    cells.append(_rrr(hit.iloc[0]) if len(hit) else "-")
                rows.append((_level_term(term), *cells))
            lines += _table(["Term", *[CATEGORY_TEXT[c][0] for c in others]], rows)
    return lines


def _workup_results(ctx) -> list[str]:
    from .report import (
        FACTOR_TEXT,
        _ci,
        _level_term,
        _n,
        _num,
        _p,
        _pct,
        _sorted_levels,
        _sorted_terms,
        _table,
    )

    w = ctx["summary"]["workup"]
    lines = ["### 8.9 Workup documented before treatment decisions", "",
             f"{_n(w['decision_points_total'])} decision points of {_n(w['patients_total'])} patients; "
             f"{_n(w['matched'])} with a matched space; {_n(w['decision_points'])} checked ({_n(w['patients'])} "
             f"patients; a median of {_num(w['median_items'])} recommended items each).", ""]
    lines += _table(["", "Value"], [
        ("Recommended items checked", _n(w["items"])),
        ("Done", _n(w["done"])), ("Not done", _n(w["not_done"])), ("Unknown", _n(w["unknown"])),
        ("Items done (of done + not done)", _pct(w["fraction_done"])),
        ("Completion per decision point, mean (median)", f"{_pct(w['mean_completion'])} "
                                                          f"({_pct(w['median_completion'])})"),
        ("Decision points with every item done", _n(w["all_done"]))])
    by_year = w.get("by_year") or {}
    if by_year:
        lines += ["**By year:**", ""]
        lines += _table(["Year", "Decision points", "Items", "Items done", "Mean completion"],
                        [(y, _n(v["decision_points"]), _n(v["items"]), _pct(v["fraction_done"]),
                          _pct(v["mean_completion"])) for y, v in by_year.items()])
    lines += [f"**By guideline** (guidelines with fewer than {MIN_GUIDELINE_DECISIONS} checked decision points pooled "
              f"as \"{OTHER_GUIDELINES}\"):", ""]
    lines += _table(["Guideline", "Decision points", "Items", "Items done", "Mean completion", "Every item done"],
                    [(g["guideline"], _n(g["decision_points"]), _n(g["items"]), _pct(g["fraction_done"]),
                      _pct(g["mean_completion"]), _n(g["all_done"])) for g in w.get("by_guideline") or []])
    rates = ctx.get("workup_rates")
    if rates is not None and len(rates):
        lines += ["**By covariate:**", ""]
        lines += _table(["Factor", "Category", "Decision points", "Patients", "Items", "Items done", "Mean completion"],
                        [(FACTOR_TEXT.get(r.factor, (r.factor,))[0], r.level, _n(r.decision_points), _n(r.patients),
                          _n(r.items), _pct(r.fraction_done),
                          _pct(r.mean_completion)) for r in _sorted_levels(rates).itertuples()])
    models = ctx.get("workup_models")
    if models is not None and len(models) and "term" in models:
        for label, title in WORKUP_MODEL_TEXT.items():
            m = models[models.model.eq(label)]
            if not len(m):
                continue
            if m.term.isna().all():
                lines += [f"**{title}:** the fit failed ({m.error.iloc[0]}).", ""]
                continue
            r0 = m.iloc[0]
            note = "" if bool(r0.stable) else f" **Unstable fit ({r0.unstable_because}): not interpretable.**"
            lines += [f"**Logistic model of an item documented done: {title}.** n = {_n(r0.n)} items, "
                      f"{_n(r0.patients)} patients.{note}", ""]
            lines += _table(["Term", "OR (95% CI)", "p"],
                            [(_level_term(r.term), _ci(r), _p(r.p))
                             for r in _sorted_terms(_covariate_terms(m)).itertuples()])
    return lines


def results(ctx) -> list[str]:
    lines = []
    if _has(ctx, "treatment_concordance"):
        lines += _treatment_results(ctx)
    if _has(ctx, "workup"):
        lines += _workup_results(ctx)
    return lines


def caveats(ctx) -> list[str]:
    if not (_has(ctx, "treatment_concordance") or _has(ctx, "workup")):
        return []
    return ["- The guideline space is the pipeline's best-matching NCCN space for the summary, not a clinician's "
            "assignment; where it is wrong, that timepoint's workup and treatment checks compare the record with the "
            "wrong population.",
            "- Workup and treatment are judged by a language model from documentation: workup done but not documented "
            "in the notes read (or documented only before the look-back window) counts as not done, and a treatment "
            "the model misreads gets the wrong verdict.",
            "- The treatment started is the antineoplastic agents first given to the patient (medication "
            "administrations) and trial starts; surgery, radiation, agents given before (re-treatment) and "
            "medications not administered or recorded at the cancer center are not captured.",
            "- *Partly concordant* joins two verdicts: a regimen that differs from a listed option by an agent, and a "
            "listed option whose conditions the summary shows unmet."]
