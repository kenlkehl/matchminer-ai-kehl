"""The analysis stage's guideline outcomes and report sections (synthetic data)."""

import re

import numpy as np
import pandas as pd

from matchminer_ai.evaluation.grand_retro import analysis as A
from matchminer_ai.evaluation.grand_retro import guideline_analysis as ga
from matchminer_ai.evaluation.grand_retro import guideline_report as gr


def test_treatment_category_maps_verdicts_and_gives_trials_precedence():
    rows = pd.DataFrame({
        "trial": [False, False, False, False, False, True, False, False, False],
        "checked": [True, True, True, True, True, True, False, True, True],
        "verdict": ["listed", "listed_conditions_unclear", "partly_listed", "listed_conditions_not_met", "not_listed",
                    "too_vague", None, "too_vague", None]})
    got = ga.treatment_category(rows).tolist()
    assert got[:6] == ["concordant", "concordant", "partial", "partial", "non_concordant", "clinical_trial"]
    assert all(pd.isna(x) for x in got[6:])


def _synthetic(n_patients=400, seed=0):
    rng = np.random.default_rng(seed)
    rows, frame = [], []
    for p in range(n_patients):
        sex = "Male" if p % 2 else "Female"
        for t in range(int(rng.integers(1, 4))):
            tp = f"t{p}-{t}"
            trial = bool(rng.random() < .2)
            verdict = rng.choice(["listed", "partly_listed", "not_listed", "listed_conditions_unclear"])
            rows.append({"timepoint_id": tp, "patient_id": f"p{p}", "trial": trial, "checked": True,
                         "verdict": verdict, "match": True, "space_has_options": True, "agents": [] if trial else ["x"],
                         "decision_point": t == 0, "guideline": ["Breast Cancer", "Colon Cancer", "Rare"][p % 3]})
            frame.append({"timepoint_id": tp, "patient_id": f"p{p}", "year": 2025 + t % 2, "sex": sex,
                          **{f: A.REFERENCE[f] for f in A.FACTORS if f != "sex"}})
    return pd.DataFrame(frame), pd.DataFrame(rows)


def test_treatment_concordance_analysis_fits_a_multinomial_model():
    frame, rows = _synthetic()
    models, rates, summary = ga.treatment_concordance_analysis(frame, rows, A.FACTORS, A.covariate_terms)
    assert summary["assessable"] == len(rows)
    assert sum(summary[c]["timepoints"] for c in ga.TREATMENT_CATEGORIES) == len(rows)
    demo = models[models.model.eq("demographics")]
    assert set(demo.category) == {"partial", "non_concordant", "clinical_trial"}
    sex = demo[demo.term.str.contains("sex", na=False)]
    assert len(sex) == 3 and (sex.rrr > 0).all() and (sex.ci_low <= sex.rrr).all() and (sex.rrr <= sex.ci_high).all()
    assert set(rates.factor) >= {"sex"}
    assert {g["guideline"] for g in summary["by_guideline"]} == {"Breast Cancer", "Colon Cancer", "Rare"}


def test_guideline_group_pools_small_guidelines():
    names = pd.Series(["A"] * 5 + ["B"] * 2 + [None])
    got = ga.guideline_group(names, pd.Series(True, index=names.index), 3).tolist()
    assert got == ["A"] * 5 + [ga.OTHER_GUIDELINES] * 2 + [ga.NO_SPACE]


def test_workup_analysis_models_items_done():
    frame, rows = _synthetic()
    rng = np.random.default_rng(1)
    points = rows[rows.decision_point].assign(decision_id=lambda x: "d" + x.timepoint_id, workup_checked=True)
    items = []
    for dp in points.itertuples():
        for i in range(4):
            items.append({"decision_id": dp.decision_id, "patient_id": dp.patient_id, "item_index": i,
                          "state": rng.choice(["done", "not_done", "unknown"], p=[.5, .45, .05])})
    items = pd.DataFrame(items)
    done = items.groupby("decision_id").state.agg(lambda s: (s == "done").sum() / max(1, s.isin(["done", "not_done"]).sum()))
    points["completion"] = points.decision_id.map(done)
    points["items"] = 4
    models, rates, summary = ga.workup_analysis(frame, items, points, A.FACTORS, A.covariate_terms, A.fit_logit,
                                                A._table_rows)
    assert summary["decision_points"] == len(points) and summary["items"] == len(items)
    assert summary["done"] + summary["not_done"] + summary["unknown"] == len(items)
    assert set(models.model) == {"demographics", "demographics_guideline"}
    assert models[models.term.str.contains("sex", na=False)].odds_ratio.notna().all()
    ctx = {"summary": {"workup": summary, "treatment_concordance": None}, "receipts": {},
           "workup_rates": rates, "workup_models": models}
    text = "\n".join(gr.results(ctx) + gr.key_results(ctx) + gr.outcomes(ctx) + gr.methods(ctx))
    assert "### 8.9" in text and "### 5.4" in text and "### 8.8" not in text


def test_guideline_sections_render_without_gaps():
    frame, rows = _synthetic()
    models, rates, summary = ga.treatment_concordance_analysis(frame, rows, A.FACTORS, A.covariate_terms)
    receipts = {"guidelines": {"identity": {"candidate_k": 20, "min_reasonableness": 0.5},
                               "content": {"catalogs": 3, "spaces": 30, "timepoints": 900, "new_tx_timepoints": 800,
                                           "new_tx_timepoints_matched": 790, "matched_spaces": 12,
                                           "matched_diseases": 3}},
                "workup": {"identity": {"model": "org/model-x", "reasoning_effort": "high", "lookback_days": 60,
                                        "treatment_window_days": 30}, "content": {"median_note_units": 8}},
                "treatment": {"identity": {"model": "org/model-x", "treatment_window_days": 30}}}
    ctx = {"summary": {"treatment_concordance": summary}, "receipts": receipts, "concordance_rates": rates,
           "concordance_models": models}
    text = "\n".join(gr.key_results(ctx) + gr.pipeline(ctx) + gr.outcomes(ctx) + gr.methods(ctx) + gr.results(ctx)
                     + gr.caveats(ctx))
    for heading in ("### 4.5", "### 5.3", "### 8.8", "Multinomial model"):
        assert heading in text
    for label, _ in gr.CATEGORY_TEXT.values():
        assert label in text
    assert "model-x" in text and "Sex: Male vs Female" in text
    assert not re.search(r"\bnan\b|\bNone\b|C\(", text)
    assert gr.pipeline({"summary": {}, "receipts": {}}) == [] and gr.results({"summary": {}}) == []
