"""The analysis stage's guideline outcomes and report sections (synthetic data)."""

import re

import numpy as np
import pandas as pd

from matchminer_ai.evaluation.grand_retro import analysis as A
from matchminer_ai.evaluation.grand_retro import guideline_analysis as ga
from matchminer_ai.evaluation.grand_retro import guideline_report as gr
from matchminer_ai.evaluation.grand_retro import report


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
    text = report.number_sections("\n".join(gr.analysis(ctx) + gr.key_results(ctx)))
    assert "### 1.2 Was the recommended workup documented" in text and "Was the treatment that started" not in text
    assert "*completion*" in text and "#### Methods" in text and "⟦" not in text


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
    text = report.number_sections("\n".join(gr.key_results(ctx) + gr.analysis(ctx) + gr.caveats(ctx)))
    for heading in ("## 1. Guideline checks at treatment decisions", "### 1.1 Guideline spaces, matched spaces",
                    "### 1.2 Was the treatment that started one of the guideline's options?", "**Question.**",
                    "#### Methods", "#### Results", "Multinomial model", "(section 1.2;"):
        assert heading in text, heading
    for label, _ in gr.CATEGORY_TEXT.values():
        assert label in text
    assert "model-x" in text and "Sex: Male vs Female" in text
    assert not re.search(r"\bnan\b|\bNone\b|C\(", text) and "⟦" not in text
    assert gr.analysis({"summary": {}, "receipts": {}}) == [] and gr.key_results({"summary": {}}) == []


def _workup_inputs(rows, seed=1):
    rng = np.random.default_rng(seed)
    points = rows[rows.decision_point].assign(decision_id=lambda x: "d" + x.timepoint_id, workup_checked=True)
    items = []
    for dp in points.itertuples():
        for i in range(4):
            items.append({"decision_id": dp.decision_id, "patient_id": dp.patient_id, "item_index": i,
                          "state": rng.choice(["done", "not_done", "unknown"], p=[.5, .45, .05])})
    items = pd.DataFrame(items)
    done = items.groupby("decision_id").state.agg(
        lambda s: (s == "done").sum() / max(1, s.isin(["done", "not_done"]).sum()))
    points = points.assign(completion=points.decision_id.map(done), items=4)
    return items, points


def test_labelers_are_compared_by_category_verdict_and_item():
    frame, llm = _synthetic()
    dm = llm.copy()
    flip = dm.index[(~dm.trial) & dm.verdict.eq("listed")][:20]
    dm.loc[flip, "verdict"] = "not_listed"                              # 20 concordant -> not concordant
    a = ga.treatment_agreement(frame, llm, dm, A.FACTORS)
    conf = a["category_confusion"]
    assert sum(sum(r.values()) for r in conf.values()) == len(llm)
    assert conf["concordant"]["non_concordant"] == 20
    assert conf["clinical_trial"]["clinical_trial"] == int(llm.trial.sum())
    assert a["categories"]["n"] == len(llm) and a["categories_without_trial"]["n"] == int((~llm.trial).sum())
    assert abs(a["categories"]["agreement"] - (1 - 20 / len(llm))) < 1e-9 and 0 < a["categories"]["kappa"] < 1
    assert a["verdicts"]["confusion"]["listed"]["not_listed"] == 20
    assert ga.kappa(pd.Series(list("aabb")), pd.Series(list("aabb"))) == 1.0
    assert ga.kappa(pd.Series(list("aabb")), pd.Series(list("abab"))) == 0.0

    items, points = _workup_inputs(llm)
    dm_items = items.copy()
    dm_items["state"] = items.state.replace({"unknown": "not_done"})
    first = dm_items.index[dm_items.state.eq("done")][:10]
    dm_items.loc[first, "state"] = "not_done"
    w = ga.workup_agreement(items, dm_items, points, points)
    settled = int(items.state.isin(["done", "not_done"]).sum())
    assert w["n"] == settled and w["items_unsettled"] == len(items) - settled
    assert w["llm_done_only"] == 10 and w["dm_done_only"] == 0
    assert w["both_done"] + w["llm_done_only"] + w["dm_done_only"] + w["neither_done"] == settled
    assert w["decision_points"]["n"] == len(points) and w["decision_points"]["mean_absolute_difference"] == 0


def test_decision_model_receipts_need_the_current_llm_stage(monkeypatch):
    llm = {"treatment": {"receipt_id": "t1"}, "workup": {"receipt_id": "w1"}}
    dm = {"treatment_decision_model": {"receipt_id": "d1", "identity": {"upstream": {"treatment": "t1"}}},
          "workup_decision_model": {"receipt_id": "d2", "identity": {"upstream": {"workup": "w0"}}}}   # stale
    monkeypatch.setattr(ga, "guideline_receipts", lambda root: llm)
    monkeypatch.setattr(ga, "completed_receipt", lambda folder, kind: dm[folder.name])
    got = ga.decision_model_receipts("/run")
    assert list(got) == ["treatment_decision_model"]


def test_decision_model_sections_render_without_gaps():
    frame, llm = _synthetic()
    dm = llm.copy()
    dm.loc[dm.index[(~dm.trial) & dm.verdict.eq("listed")][:20], "verdict"] = "not_listed"
    c_models, c_rates, c_llm = ga.treatment_concordance_analysis(frame, llm, A.FACTORS, A.covariate_terms)
    d_models, _, c_dm = ga.treatment_concordance_analysis(frame, dm, A.FACTORS, A.covariate_terms)
    items, points = _workup_inputs(llm)
    w_models, w_rates, w_llm = ga.workup_analysis(frame, items, points, A.FACTORS, A.covariate_terms, A.fit_logit,
                                                  A._table_rows)
    dm_items = items.assign(state=items.state.replace({"unknown": "not_done"}))
    wd_models, _, w_dm = ga.workup_analysis(frame, dm_items, points, A.FACTORS, A.covariate_terms, A.fit_logit,
                                            A._table_rows)
    agreement = {"treatment": ga.treatment_agreement(frame, llm, dm, A.FACTORS),
                 "workup": ga.workup_agreement(items, dm_items, points, points)}
    dm_identity = {"decision_model": {"model_name": "org/MatchEval-x", "adapter": "org/Adapter-y",
                                      "cutoffs": {"done": 0.5}}}
    receipts = {"guidelines": {"identity": {"candidate_k": 20, "min_reasonableness": 0.5}, "content": {}},
                "workup": {"identity": {"model": "org/model-x"}, "content": {}},
                "treatment": {"identity": {"model": "org/model-x"}},
                "workup_decision_model": {"identity": dm_identity},
                "treatment_decision_model": {"identity": dm_identity}}
    ctx = {"summary": {"treatment_concordance": c_llm, "treatment_concordance_dm": c_dm, "workup": w_llm,
                       "workup_dm": w_dm, "labeler_agreement": agreement},
           "receipts": receipts, "concordance_models": c_models, "concordance_rates": c_rates,
           "concordance_dm_models": d_models, "workup_models": w_models, "workup_rates": w_rates,
           "workup_dm_models": wd_models}
    text = report.number_sections("\n".join(gr.key_results(ctx) + gr.analysis(ctx) + gr.caveats(ctx)))
    for marker in ("### 1.4 The same checks by MatchEval with trained adapters", "MatchEval-x + Adapter-y", "kappa",
                   "MatchEval-x + Adapter-y, categories. Multinomial model",
                   "MatchEval-x + Adapter-y, item states. Logistic model",
                   "*Categories, language model (rows) by MatchEval-x + Adapter-y",
                   "the treatment check by MatchEval-x + Adapter-y", "MatchEval without an adapter was not run",
                   "compared in an omitted section", "MatchEval's adapters (section 1.4)"):
        assert marker in text, marker
    assert not re.search(r"\bnan\b|\bNone\b|C\(", text) and "⟦" not in text
