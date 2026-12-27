"""The analysis report's guideline checks at treatment decisions (v8; v16: one section with its shared methods, then
treatment concordance, workup and the checks by MatchEval with its adapters, each with its methods followed by its
results), from ``guideline_analysis``'s outputs and the guideline stages' receipts. Each function returns no lines
when the guideline outputs are absent (a run whose guideline stages have not finished).

v10: the same checks by MatchEval and its LoRA adapters (the ``workup_decision_model`` and ``treatment_decision_model``
stages) when they are complete: the analyses repeated on their answers and their agreement with the language model's.
"""

from __future__ import annotations

import pandas as pd

from . import definitions as d
from .common import GUIDELINES, TREATMENT, TREATMENT_DM, WORKUP, WORKUP_DM
from .guideline_analysis import (
    CATEGORY_VERDICTS,
    MIN_GUIDELINE_DECISIONS,
    MIN_GUIDELINE_TIMEPOINTS,
    NOT_ASSESSABLE,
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
    "decision_points": "Covariates, decision points only (one row per decision point)",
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


def present(ctx) -> bool:
    """Whether the run has the language model's guideline checks (treatment concordance or workup)."""
    return _has(ctx, "treatment_concordance") or _has(ctx, "workup")


def _dm_present(ctx) -> bool:
    return _has(ctx, "treatment_concordance_dm") or _has(ctx, "workup_dm")


# ------------------------------------------------------------------------------------------------- shared methods


def _window(ctx) -> int:
    from .report import _identity

    wi, ti = _identity(ctx, WORKUP), _identity(ctx, TREATMENT)
    return int(ti.get("treatment_window_days", wi.get("treatment_window_days", d.NEW_TREATMENT_DAYS)))


def _shared_methods(ctx) -> list[str]:
    from .report import H, _content, _identity, _n, sec

    gi, gc = _identity(ctx, GUIDELINES), _content(ctx, GUIDELINES)
    wc = _content(ctx, WORKUP)
    window = _window(ctx)
    tcs = ctx["summary"].get("treatment_concordance") or {}
    ws = ctx["summary"].get("workup") or {}
    return [H(3, "guideline_spaces", "Guideline spaces, matched spaces and decision points (shared methods)"), "",
            f"- **Timepoints:** every timepoint followed by a new treatment start within {window} days "
            f"({sec('outcomes')}): {_n(tcs.get('timepoints', gc.get('new_tx_timepoints')))} timepoints of "
            f"{_n(tcs.get('patients'))} patients.",
            "- **Decision point:** the last timepoint before a treatment start, when the start is within "
            f"{window} days of it: one per start (starts within {window} days of the same last timepoint share it), "
            f"{_n(ws.get('decision_points_total', wc.get('decision_points')))} decision points. The treatment check "
            "is made at each of these timepoints, the workup check only at decision points.",
            f"- **Guideline spaces:** the NCCN Guidelines, as {_n(gc.get('catalogs'))} catalogs (the latest audited "
            "version of each disease's guideline that recommends workup) of "
            f"{_n(gc.get('spaces'))} *spaces*. A space is one guideline population (a disease, setting and line of "
            "therapy) with key criteria written like trial eligibility criteria, the workup the guideline recommends "
            "for it and its treatment options.",
            f"- **The timepoint's matched space:** TrialSpace retrieves the {_n(gi.get('candidate_k'))} spaces whose "
            "key criteria are most similar to the summary's Cancer history section; MatchEval answers its five match "
            f"questions for each ({sec('matching')}) and they are re-ranked by the composite match score (ties by "
            "similarity). The top one is the timepoint's space, or *no match* when its P(reasonable) < "
            f"{gi.get('min_reasonableness', '-')}: {_n(gc.get('new_tx_timepoints_matched'))} of these "
            f"{_n(gc.get('new_tx_timepoints'))} timepoints "
            f"({_share(gc.get('new_tx_timepoints_matched'), gc.get('new_tx_timepoints'))}) had a matched space. Over "
            f"all {_n(gc.get('timepoints'))} timepoints the guideline matching scored {_scored_text(gc)}, the matched "
            f"spaces were {_n(gc.get('matched_spaces'))} distinct spaces of {_n(gc.get('matched_diseases'))} "
            "guidelines.", ""]


def _share(a, b) -> str:
    from .report import _pct

    return _pct(a / b) if a is not None and b else "-"


def _scored_text(gc) -> str:
    """``(the N timepoints followed by a new treatment start and the M of the fidelity sample, K in both)``."""
    total, new_tx, fid = (gc.get(k) for k in ("timepoints", "new_tx_timepoints", "fidelity_timepoints"))
    if None in (total, new_tx, fid):
        return "(these and a distillation-fidelity sample)"
    from .report import _n

    return (f"(the {_n(new_tx)} followed by a new treatment start and the {_n(fid)} of the distillation-fidelity "
            f"sample, {_n(new_tx + fid - total)} of them in both)")


def _adapter(identity) -> str:
    dm = identity.get("decision_model") or {}
    name = str(dm.get("model_name", "MatchEval")).split("/")[-1]
    adapter = dm.get("adapter")
    return f"{name} + {str(adapter).split('/')[-1]}" if adapter else name


def _dm_label(ctx, stage) -> str:
    """``MatchEval-1226 + <adapter>`` for a decision-model stage, from its receipt."""
    from .report import _identity

    return _adapter(_identity(ctx, stage))


def _adapters_text(ctx) -> str:
    parts = []
    if _has(ctx, "treatment_concordance_dm"):
        parts.append(f"the treatment check by {_dm_label(ctx, TREATMENT_DM)}")
    if _has(ctx, "workup_dm"):
        parts.append(f"the workup check by {_dm_label(ctx, WORKUP_DM)}")
    return " and ".join(parts)


def _treatment_methods(ctx) -> list[str]:
    from .report import _identity, _table, sec

    ti = _identity(ctx, TREATMENT)
    window = _window(ctx)
    lines = [f"- **The treatment that started:** the antineoplastic agents first given in the {window} days after the "
             f"timepoint ({sec('outcomes')}), in order of first administration, plus \"started on a clinical trial\" "
             "when a trial registration, trial treatment start or research plan started then (a trial start with no "
             "agent recorded reads \"treatment on a clinical trial\").",
             f"- **The check:** a language model ({_model_name(ti)}, on self-hosted servers) compared that treatment "
             "with the matched space's treatment options, given the timepoint's summary to judge the options' "
             "conditions, and returned a verdict and the options it matched.",
             "- **Categories:** each timepoint gets one category:", ""]
    lines += _table(["Category", "Definition"], [CATEGORY_TEXT[c] for c in TREATMENT_CATEGORIES])
    lines += ["The verdicts and their categories:", ""]
    lines += _table(["Verdict", "Category (when no trial started)"],
                    [(text, _category_of(v)) for v, text in VERDICT_TEXT.items() if v != "off_pathway_only"])
    lines += ["- **Not assessable** (left out of the shares and models): no trial start and no matched space, a "
              "matched space that lists no treatment options, an unreadable answer, or a verdict of too vague. "
              "Every timepoint before the same treatment start checks the same treatment (against its own matched "
              "space), so a treatment start can contribute several timepoints; the decision-point rows count each "
              "start once.",
              "- **Analysis:** the share of assessable timepoints in each category, overall, at decision points, by "
              "year, by guideline and by patient characteristic. A multinomial logistic regression of the category "
              f"on all the characteristics ({sec('covariates')}), *concordant* the reference category: each "
              "characteristic's category gets a relative risk ratio (RRR, with 95% Wald CI and p) for each other "
              "category vs concordant, with cluster-robust standard errors clustered by patient. The same model "
              f"adjusted for the matched guideline (guidelines with fewer than {MIN_GUIDELINE_TIMEPOINTS} assessable "
              "timepoints pooled as one; timepoints without a matched space left out), and the characteristics-only "
              "model at decision points (one row per decision point, so a treatment start counts once). Its "
              "stability rule counts the rarest category's rows per parameter of one equation.", ""]
    return lines


def _workup_methods(ctx) -> list[str]:
    from .report import _content, _identity, _n, _num

    wi, wc = _identity(ctx, WORKUP), _content(ctx, WORKUP)
    return [f"- **The check:** the matched space's recommended workup items (without history and physical items) "
            "were checked against the patient's clinical notes, imaging reports and pathology reports dated from "
            f"{_n(wi.get('lookback_days'))} days before the decision point through it. A language model "
            f"({_model_name(wi)}, reasoning effort {wi.get('reasoning_effort', '-')}, on self-hosted servers) read "
            "one note (or one part of a long note) at a time and answered, for each item, whether the note documents "
            "it as done. An item is *done* when any note documents it, *not done* when every note was read and none "
            "does, and *unknown* when a note's answer could not be read and none says done. A median of "
            f"{_num(wc.get('median_note_units'))} note parts were read per checked decision point "
            f"({_n(wc.get('decision_points_checked'))} checked).",
            "- **Measures:** *items done* is the share of the items with a known state that were done; a decision "
            "point's *completion* is its done items / (done + not done). Workup done but not documented in the notes "
            "read, or documented only before the look-back window, counts as not done.",
            "- **Analysis:** items done and mean completion, overall, by year, by guideline and by patient "
            "characteristic. A logistic regression of an item being documented done (items of unknown state left "
            "out) on all the characteristics, patient-clustered; then adjusted for the matched guideline (guidelines "
            f"with fewer than {MIN_GUIDELINE_DECISIONS} decision points pooled).", ""]


def _dm_methods(ctx) -> list[str]:
    from .report import _identity, sec

    wi, ti = _identity(ctx, WORKUP_DM), _identity(ctx, TREATMENT_DM)
    lines = ["- **The models:** MatchEval-1226 with a LoRA adapter for each check, trained on the language-model "
             "check's answers for synthetic patients and NCI PDQ guideline spaces (PDQ, not NCCN; "
             f"{sec('training')}), answered the same checks with no language model, on the same timepoints, spaces, "
             "treatments, notes and items."]
    if _has(ctx, "workup_dm"):
        cut = ((wi.get("decision_model") or {}).get("cutoffs") or {}).get("done", "-")
        lines.append(f"- **Workup:** {_adapter(wi)} read the same note parts and gave, for each item, P(the note "
                     f"documents it as done); an item is done when its highest P(done) over the note parts is at least "
                     f"{cut}, else not done (the adapter leaves no item unknown).")
    if _has(ctx, "treatment_concordance_dm"):
        lines.append(f"- **Treatment:** {_adapter(ti)} answered, for each of the space's options, whether the "
                     "treatment is that option, partly that option, and its conditions met or not met, and whether the "
                     "treatment is too vague to compare (each a P(yes), cutoff 0.5); the verdict follows from those "
                     "answers by the language-model check's rules.")
    lines += [f"- **Analysis:** the analyses of {sec('concordance')} and {sec('workup')} repeated on these answers "
              "(the characteristics-only models shown). Agreement with the language model: the treatment category of "
              "each timepoint both could assess (overall, and without a trial start, since a trial start is the "
              "clinical trial category for both), the verdict of each timepoint both checked, and the state of each "
              "workup item both settled (done or not done), each as the share agreeing and Cohen's kappa; and each "
              "decision point's completion under both. MatchEval without an adapter was not run on these checks; for "
              f"the workup check its answers on the same note parts are compared in {sec('fidelity_workup')}.", ""]
    return lines


# ------------------------------------------------------------------------------------------------- key results


def key_results(ctx) -> list[str]:
    from .report import _n, _of, _pct, sec

    lines = []
    s = ctx["summary"].get("treatment_concordance")
    if s:
        n = s["assessable"]
        parts = ", ".join(f"{CATEGORY_TEXT[c][0].lower()} {_pct(s[c]['share'])}" for c in TREATMENT_CATEGORIES)
        wt = s["without_trial"]
        lines.append(f"- **Treatments started, compared with the matched NCCN guideline population** "
                     f"({sec('concordance')}; {_n(n)} assessable of the "
                     f"{_n(s['timepoints'])} timepoints followed by a new treatment within {d.NEW_TREATMENT_DAYS} days, "
                     f"{_n(s['assessable_patients'])} patients; shares of the {_n(n)}): {parts}. Of the "
                     f"{_n(wt['assessable'])} assessable timepoints without a trial start: "
                     + ", ".join(f"{CATEGORY_TEXT[c][0].lower()} {_pct(wt[c]['share'])}"
                                 for c in TREATMENT_CATEGORIES if c != "clinical_trial") + ".")
    w = ctx["summary"].get("workup")
    if w:
        known = w["done"] + w["not_done"]
        lines.append(f"- **Recommended workup documented before treatment decisions** "
                     f"({_n(w['decision_points'])} decision points checked "
                     f"of the {_n(w['decision_points_total'])}, {_n(w['patients'])} patients; {sec('workup')}): "
                     f"{_of(w['done'], known)} recommended items with a known state documented as done "
                     f"({_n(w['unknown'])} more unknown); mean completion per decision point "
                     f"{_pct(w['mean_completion'])}; every item done at {_of(w['all_done'], w['decision_points'])} "
                     "decision points.")
    return lines + _dm_key_results(ctx)


def _dm_key_results(ctx) -> list[str]:
    from .report import _n, _num, _pct, sec

    a = ctx["summary"].get("labeler_agreement") or {}
    parts = []
    s = ctx["summary"].get("treatment_concordance_dm")
    if s:
        parts.append(f"treatment (shares of its {_n(s['assessable'])} assessable timepoints) "
                     + ", ".join(f"{CATEGORY_TEXT[c][0].lower()} {_pct(s[c]['share'])}" for c in TREATMENT_CATEGORIES))
        t = a.get("treatment")
        if t:
            c, ct = t["categories"], t["categories_without_trial"]
            parts[-1] += (f" (category agreement with the language model on the {_n(c['n'])} timepoints both could "
                          f"assess {_pct(c['agreement'])}, kappa {_num(c['kappa'], 2)}; on the {_n(ct['n'])} of them "
                          f"without a trial start {_pct(ct['agreement'])}, kappa {_num(ct['kappa'], 2)})")
    w = ctx["summary"].get("workup_dm")
    if w:
        parts.append(f"workup items done {_pct(w['fraction_done'])} (of all {_n(w['items'])} items; the adapter "
                     f"leaves none unknown), mean completion {_pct(w['mean_completion'])}")
        k = a.get("workup")
        if k:
            parts[-1] += (f" (item agreement on the {_n(k['n'])} items the language model settled "
                          f"{_pct(k['agreement'])}, kappa {_num(k['kappa'], 2)})")
    if not parts:
        return []
    return ["- **The same checks by the small model with its trained adapters** (" + _adapters_text(ctx)
            + f"; no language model; {sec('adapters')}): " + "; ".join(parts) + "."]


# ------------------------------------------------------------------------------------------------- results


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
        _n,
        _of,
        _pct,
        _rate,
        _sorted_levels,
        _table,
    )

    s = ctx["summary"]["treatment_concordance"]
    n = s["assessable"]
    na = s["not_assessable"]
    dp = s["decision_points"]
    lines = [f"{_n(s['timepoints'])} timepoints of {_n(s['patients'])} patients were followed by a new treatment within "
             f"{d.NEW_TREATMENT_DAYS} days; {_n(s['trial'])} by a trial start ({_n(s['trial_only'])} with no agent "
             f"recorded). Assessable: {_of(n, s['timepoints'])} timepoints, of {_n(s['assessable_patients'])} "
             f"patients. Not assessable: {_n(s['timepoints'] - n)}, all without a trial start (a trial start is "
             f"always assessable): {_not_assessable_text(na)}.", "",
             f"*Timepoints* shares are of the {_n(n)} assessable timepoints. *Decision points* (the last timepoint "
             f"before a treatment start) shares are of the {_n(dp.get('assessable'))} assessable decision points of the "
             f"{_n(dp.get('total'))}" + (f"; not assessable: {_not_assessable_text(dp['not_assessable'])}"
                                         if dp.get("not_assessable") else "") + ".", ""]
    rows = [(CATEGORY_TEXT[c][0], _rate(s[c]["timepoints"], n), _n(s[c]["patients"]),
             _rate(dp[c]["timepoints"], dp["assessable"])) for c in TREATMENT_CATEGORIES]
    rows.append(("Total", _n(n), _n(s["assessable_patients"]), _n(dp["assessable"])))
    lines += _table(["Category", "Timepoints (share)", "Patients with at least one", "Decision points (share)"], rows)
    wt = s["without_trial"]
    verdicts = s.get("verdicts") or {}
    checked = sum(c["no_trial"] + c["trial"] for c in verdicts.values())
    lines += [f"Without a trial start ({_n(wt['assessable'])} assessable timepoints, the shares' denominator): "
              + "; ".join(f"{CATEGORY_TEXT[c][0].lower()} {_rate(wt[c]['timepoints'], wt['assessable'])}"
                          for c in TREATMENT_CATEGORIES if c != "clinical_trial") + ".", "",
              f"**Verdicts** (the {_n(checked)} checked timepoints: those whose matched space lists treatment options, "
              "with or without a trial start; the clinical trial category takes precedence over the verdict):", ""]
    order = sorted(verdicts.items(), key=lambda kv: list(VERDICT_TEXT).index(kv[0]) if kv[0] in VERDICT_TEXT else 99)
    lines += _table(["Verdict", "No trial start", "Trial start"],
                    [(VERDICT_TEXT.get(v, v), _n(c["no_trial"]), _n(c["trial"])) for v, c in order]
                    + [("Total", _n(sum(c["no_trial"] for c in verdicts.values())),
                        _n(sum(c["trial"] for c in verdicts.values())))])
    heads = [CATEGORY_TEXT[c][0] for c in TREATMENT_CATEGORIES]
    by_year = s.get("by_year") or {}
    if by_year:
        lines += ["**By year** (shares of each year's assessable timepoints):", ""]
        lines += _table(["Year", "Assessable timepoints", *heads],
                        [(y, _n(v["assessable"]), *[_pct(v[c]["share"]) for c in TREATMENT_CATEGORIES])
                         for y, v in by_year.items()])
    groups = s.get("by_guideline") or []
    in_groups = sum(g["timepoints"] for g in groups)
    lines += [f"**By guideline** ({_n(in_groups)} assessable timepoints with a matched space"
              + (f"; the other {_n(n - in_groups)} assessable timepoints, trial starts without a matched space, are "
                 "left out" if n > in_groups else "")
              + "; *Patients* counts each patient once, in the guideline of their first such timepoint"
              + f"; shares of each row's timepoints; guidelines with fewer than {MIN_GUIDELINE_TIMEPOINTS} assessable "
              f"timepoints pooled as \"{OTHER_GUIDELINES}\"):", ""]
    lines += _table(["Guideline", "Timepoints", "Patients", *heads],
                    [(g["guideline"], _n(g["timepoints"]), _n(g["patients"]),
                      *[_pct(g[c] / g["timepoints"]) if g["timepoints"] else "-" for c in TREATMENT_CATEGORIES])
                     for g in s.get("by_guideline") or []])
    rates = ctx.get("concordance_rates")
    if rates is not None and len(rates):
        lines += ["**By covariate** (assessable timepoints; count and share of each row's timepoints; *Patients* counts "
                  "each patient once, in their category at their first assessable timepoint):", ""]
        lines += _table(["Factor", "Category", "Timepoints", "Patients", *heads],
                        [(FACTOR_TEXT.get(r.factor, (r.factor,))[0], r.level, _n(r.timepoints), _n(r.patients),
                          *[_rate(getattr(r, c), r.timepoints) for c in TREATMENT_CATEGORIES])
                         for r in _sorted_levels(rates).itertuples()])
    return lines + _mn_tables(ctx.get("concordance_models"), MODEL_TEXT)


def _checked_text(s) -> str:
    """`` (of the N checked)`` from the language model's verdict counts, or nothing."""
    from .report import _n

    verdicts = (s or {}).get("verdicts") or {}
    checked = sum(c["no_trial"] + c["trial"] for c in verdicts.values())
    return f" (of the {_n(checked)} checked)" if checked else ""


def _not_assessable_text(na) -> str:
    from .report import _n

    return (f"{_n(na.get('no_matched_space'))} without a matched space, {_n(na.get('space_without_options'))} whose "
            f"space lists no treatment options, {_n(na.get('unreadable_answer'))} with an unreadable answer, "
            f"{_n(na.get('too_vague'))} too vague")


def _mn_tables(models, titles, prefix="") -> list[str]:
    """The multinomial models' RRR tables, one per ``titles`` label present in ``models``."""
    from .report import _level_term, _n, _num, _table, _term_rank

    lines = []
    if models is None or not len(models) or "term" not in models:
        return lines
    others = [c for c in TREATMENT_CATEGORIES if c != "concordant"]
    for label, title in titles.items():
        m = models[models.model.eq(label)]
        if not len(m):
            continue
        if m.term.isna().all():
            lines += [f"**{prefix}{title}:** the fit failed ({m.error.iloc[0]}).", ""]
            continue
        r0 = m.iloc[0]
        note = "" if bool(r0.stable) else f" **Unstable fit ({r0.unstable_because}): not interpretable.**"
        unit = "decision points" if label == "decision_points" else "timepoints"
        lines += [f"**{prefix}Multinomial model: {title}.** n = {_n(r0.n)} {unit}, {_n(r0.patients)} patients; "
                  f"{_num(r0.events_per_parameter)} of the rarest category per parameter. RRR (95% CI) vs "
                  f"concordant.{note}", ""]
        terms = _covariate_terms(m)
        rows = []
        for term in sorted(terms.term.unique(), key=_term_rank):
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
        _n,
        _num,
        _of,
        _pct,
        _sorted_levels,
        _table,
    )

    w = ctx["summary"]["workup"]
    known = w["done"] + w["not_done"]
    lines = [f"{_n(w['decision_points_total'])} decision points of {_n(w['patients_total'])} patients; "
             f"{_n(w['matched'])} with a matched space; {_n(w['decision_points'])} checked ({_n(w['patients'])} "
             f"patients; a median of {_num(w['median_items'])} recommended items each)"
             + (f". The other {_n(w['matched'] - w['decision_points'])} matched spaces recommend no workup item "
                "beyond history and physical, or the patient had no note in the look-back window"
                if w["matched"] > w["decision_points"] else "") + ". Every count below is of the checked decision "
             "points and their items.", ""]
    lines += _table(["", "Value"], [
        ("Recommended items checked", _n(w["items"])),
        ("Done", _n(w["done"])), ("Not done", _n(w["not_done"])), ("Unknown", _n(w["unknown"])),
        ("Items done (of the items done or not done)", _of(w["done"], known)),
        ("Completion per decision point (its done / (done + not done)), mean (median)",
         f"{_pct(w['mean_completion'])} ({_pct(w['median_completion'])})"),
        ("Decision points with every item done", _of(w["all_done"], w["decision_points"]))])
    by_year = w.get("by_year") or {}
    if by_year:
        lines += ["**By year** (checked decision points; items done of the items done or not done):", ""]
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
        lines += ["**By covariate** (checked decision points; *Patients* counts each patient once, in their category at "
                  "their first checked decision point):", ""]
        lines += _table(["Factor", "Category", "Decision points", "Patients", "Items", "Items done", "Mean completion"],
                        [(FACTOR_TEXT.get(r.factor, (r.factor,))[0], r.level, _n(r.decision_points), _n(r.patients),
                          _n(r.items), _pct(r.fraction_done),
                          _pct(r.mean_completion)) for r in _sorted_levels(rates).itertuples()])
    return lines + _logit_tables(ctx.get("workup_models"), WORKUP_MODEL_TEXT)


def _logit_tables(models, titles, prefix="") -> list[str]:
    """The workup item models' OR tables, one per ``titles`` label present in ``models``."""
    from .report import _ci, _level_term, _n, _p, _sorted_terms, _table

    lines = []
    if models is None or not len(models) or "term" not in models:
        return lines
    for label, title in titles.items():
        m = models[models.model.eq(label)]
        if not len(m):
            continue
        if m.term.isna().all():
            lines += [f"**{prefix}{title}:** the fit failed ({m.error.iloc[0]}).", ""]
            continue
        r0 = m.iloc[0]
        note = "" if bool(r0.stable) else f" **Unstable fit ({r0.unstable_because}): not interpretable.**"
        lines += [f"**{prefix}Logistic model of an item documented done: {title}.** n = {_n(r0.n)} items (the "
                  f"checked decision points' items done or not done), {_n(r0.patients)} patients.{note}", ""]
        lines += _table(["Term", "OR (95% CI)", "p"],
                        [(_level_term(r.term), _ci(r), _p(r.p))
                         for r in _sorted_terms(_covariate_terms(m)).itertuples()])
    return lines


def _dm_results(ctx) -> list[str]:
    from .report import _n, _num, _of, _pct, _rate, _table

    s_llm, s_dm = ctx["summary"].get("treatment_concordance") or {}, ctx["summary"].get("treatment_concordance_dm")
    w_llm, w_dm = ctx["summary"].get("workup") or {}, ctx["summary"].get("workup_dm")
    a = ctx["summary"].get("labeler_agreement") or {}
    treat, workup = _dm_label(ctx, TREATMENT_DM), _dm_label(ctx, WORKUP_DM)
    lines = []
    if s_dm:
        lines += [f"**Treatment concordance**, language model vs {treat}, on the same "
                  f"{_n(s_dm['timepoints'])} timepoints. Each column's shares are of its own assessable timepoints "
                  "(they differ because each checker leaves different timepoints too vague or unreadable); the "
                  "clinical trial category comes from trial starts, the same for both:", ""]
        rows = [(CATEGORY_TEXT[c][0], _rate(s_llm.get(c, {}).get("timepoints"), s_llm.get("assessable")),
                 _rate(s_dm[c]["timepoints"], s_dm["assessable"])) for c in TREATMENT_CATEGORIES]
        rows.append(("Assessable", _n(s_llm.get("assessable")), _n(s_dm["assessable"])))
        rows.append(("Not assessable", _n(s_llm["timepoints"] - s_llm["assessable"]) if s_llm else "-",
                     _n(s_dm["timepoints"] - s_dm["assessable"])))
        lines += _table(["Category", "Language model", treat], rows)
        t = a.get("treatment")
        if t:
            c, ct, v = t["categories"], t["categories_without_trial"], t["verdicts"]
            lines += [f"Agreement: the category of {_n(c['n'])} timepoints both could assess, {_pct(c['agreement'])} "
                      f"(kappa {_num(c['kappa'], 2)}); of the {_n(ct['n'])} without a trial start, "
                      f"{_pct(ct['agreement'])} (kappa {_num(ct['kappa'], 2)}). The verdict of the {_n(v['n'])} timepoints "
                      f"both checked with a readable answer{_checked_text(s_llm)}, {_pct(v['agreement'])} (kappa "
                      f"{_num(v['kappa'], 2)}).", "",
                      f"*Categories, language model (rows) by {treat} (columns):*", ""]
            labels = [*TREATMENT_CATEGORIES, NOT_ASSESSABLE]
            text = {**{k: CATEGORY_TEXT[k][0] for k in TREATMENT_CATEGORIES}, NOT_ASSESSABLE: "Not assessable"}
            conf = t["category_confusion"]
            lines += _table(["Language model", *[text[k] for k in labels]],
                            [(text[r], *[_n(conf[r][k]) for k in labels]) for r in labels])
        lines += _mn_tables(ctx.get("concordance_dm_models"), {"demographics": MODEL_TEXT["demographics"]},
                            f"{treat}, categories. ")
    if w_dm:
        llm_known = w_llm.get("done", 0) + w_llm.get("not_done", 0)
        dm_known = w_dm["done"] + w_dm["not_done"]
        lines += [f"**Workup documented**, language model vs {workup}, on the same {_n(w_dm['decision_points'])} "
                  f"checked decision points and {_n(w_dm['items'])} items. *Items done* is of each checker's own "
                  "settled items (done or not done); the language model leaves an item unknown when a note's answer "
                  "could not be read, the adapter never does:", ""]
        lines += _table(["", "Language model", workup], [
            ("Items settled (done or not done)", _n(llm_known), _n(dm_known)),
            ("Items done", _of(w_llm.get("done"), llm_known), _of(w_dm["done"], dm_known)),
            ("Completion per decision point, mean (median)",
             f"{_pct(w_llm.get('mean_completion'))} ({_pct(w_llm.get('median_completion'))})",
             f"{_pct(w_dm['mean_completion'])} ({_pct(w_dm['median_completion'])})"),
            ("Decision points with every item done", _of(w_llm.get("all_done"), w_llm.get("decision_points")),
             _of(w_dm["all_done"], w_dm["decision_points"]))])
        k = a.get("workup")
        if k:
            dp = k["decision_points"]
            dm_done = k["both_done"] + k["dm_done_only"]
            lines += [f"Agreement on the {_n(k['n'])} items both settled (the {_n(k['items_unsettled'])} others are "
                      f"the language model's unknowns): {_pct(k['agreement'])} (kappa {_num(k['kappa'], 2)}). On "
                      f"these same items the language model calls {_of(k['both_done'] + k['llm_done_only'], k['n'])} "
                      f"done and the adapter {_of(dm_done, k['n'])}.", ""]
            lines += _table(["Language model", "Adapter: done", "Adapter: not done"],
                            [("Done", _n(k["both_done"]), _n(k["llm_done_only"])),
                             ("Not done", _n(k["dm_done_only"]), _n(k["neither_done"]))])
            mad = dp.get("mean_absolute_difference")
            lines += [f"Per decision point ({_n(dp['n'])}): mean completion {_pct(dp['mean_completion_llm'])} by the "
                      f"language model and {_pct(dp['mean_completion_dm'])} by {workup}; mean absolute difference "
                      f"{_num(None if mad is None else 100 * mad)} percentage points; correlation "
                      f"{_num(dp['correlation'], 2)}.", ""]
        lines += _logit_tables(ctx.get("workup_dm_models"), {"demographics": WORKUP_MODEL_TEXT["demographics"]},
                               f"{workup}, item states. ")
    return lines


def analysis(ctx) -> list[str]:
    """The guideline section: its shared methods, then each check with its methods and results."""
    from .report import H, analysis_section, sec

    if not present(ctx):
        return []
    lines = [H(2, "guidelines", "Guideline checks at treatment decisions"), "",
             "The same retrieval and scoring that match patients to trials can match a patient to a clinical practice "
             "guideline population. Here, at each timepoint followed by a new treatment start, the pipeline found the "
             "patient's best-matching NCCN guideline population and compared the record with it in two ways: was the "
             "treatment that started one of the population's listed options, and was the workup the guideline "
             "recommends documented beforehand? These describe documentation and guideline listing, not the quality of "
             "care: a treatment outside the listed options can be right for a patient.", ""]
    lines += _shared_methods(ctx)
    if _has(ctx, "treatment_concordance"):
        lines += analysis_section(
            3, "concordance", "Was the treatment that started one of the guideline's options?",
            "When a new treatment started, was it one of the treatment options the matched NCCN guideline population "
            "lists, and did that differ by year, guideline or patient characteristic?",
            _treatment_methods(ctx), _treatment_results(ctx))
    if _has(ctx, "workup"):
        lines += analysis_section(
            3, "workup", "Was the recommended workup documented before treatment decisions?",
            "Before a treatment decision, how much of the workup the matched guideline recommends (imaging, "
            "pathology, biomarker testing, laboratory tests and the like) was documented in the notes, and did that "
            "differ by year, guideline or patient characteristic?",
            _workup_methods(ctx), _workup_results(ctx))
    if _dm_present(ctx):
        lines += analysis_section(
            3, "adapters", "The same checks by MatchEval with trained adapters (sensitivity analysis)",
            "Can the small model, MatchEval with an adapter trained for each check, stand in for the large language "
            f"model in these checks, and would the conclusions of {sec('concordance')} and {sec('workup')} change?",
            _dm_methods(ctx), _dm_results(ctx))
    return lines


def caveats(ctx) -> list[str]:
    from .report import sec

    if not present(ctx):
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
            "listed option whose conditions the summary shows unmet."] + (
        [f"- MatchEval's adapters ({sec('adapters')}) were trained to reproduce the language model's checks; where they "
         "disagree, "
         "neither is a clinician reference, so the disagreement bounds how much the outcome depends on the checker, "
         "not which checker is right."] if _dm_present(ctx) else [])
