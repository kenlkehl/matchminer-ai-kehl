"""The analysis report's companion MatchMiner-Genomics comparison (synthetic metrics)."""

import json
import re

from matchminer_ai.evaluation.grand_retro import genomics_report as gr
from matchminer_ai.evaluation.grand_retro import report


def _rate(k, n):
    return {"count": k, "of": n, "percent": round(100 * k / n, 1)}


def _judge(k, n):
    endpoints = {e: _rate(k // 2, n) for e in gr.ENDPOINTS}
    return {"A_patients_with_positive_trial": _rate(8, 10), "B_suggestions_positive": _rate(k, n),
            "best_score_distribution": {"0": n - k, "2": k // 2, "5": k - k // 2}, "endpoints_yes": endpoints,
            "endpoints_yes_among_reasonable": {e: _rate(k // 3, k) for e in list(gr.ENDPOINTS)[1:]},
            "suggestions_unjudged": 0}


def _list(n, patients=10):
    dm = {e: {"mean_p_yes": 0.5, "share_p_ge_0_5": _rate(n // 2, n)} for e in gr.ENDPOINTS}
    return {"pairs": n, "suggestions": n, "patients_with_suggestions": patients,
            "judges": {j: _judge(n // 2, n) for j in ("j1", "j2", "both")}, "decision_model": dm}


def _study(tmp_path):
    study = tmp_path / "study"
    (study / "results").mkdir(parents=True)
    summary = {"patients": 10, "lists": {"mmai": _list(40), "mmai_no_ccti_phase1": _list(30), "mmg": _list(20, 7)},
               "agreement": {e: {"pairs": 80, "percent_agree": 90.0, "kappa": 0.8} for e in gr.ENDPOINTS},
               "june": {"mmg": {"patients": "7/10 (70%)", "suggestions": "9/20 (45%)"}}, "missing": {"j1": 1}}
    patients = {"set": "a test set", "summarized": 12, "notes_through": "2025-12-31",
                "denominator_rule": "the sequenced patients"}
    design = {"run_date": "2026-01-01", "patients": patients,
              "summary_model": "org/llm", "trials": {"denominator_trials": 50, "pull_date": "2025-12-01",
                                                     "mmg_extra_trials": 2, "trials": 52, "trials_with_cohorts": 49,
                                                     "not_cancer_treatment": 3, "cohorts": 90},
              "mmg": {"pull_date": "2025-12-02", "suggestions": 20, "trials": 9, "patients": 7, "cohort_pairs": 30},
              "mmai": {"candidates_k": 50, "shown": 20, "trials": 25, "sensitivity_filter": "Exclude X",
                       "trials_sensitivity": 20},
              "models": {"trialspace": "TS", "matcheval": "ME"}, "judged_pairs": 80,
              "judges": [{"key": "j1", "name": "Judge One", "service": "svc1"},
                         {"key": "j2", "name": "Judge Two", "service": "svc2"}],
              "june": {"judge": "Old judge", "pipeline": "the old pipeline"}}
    (study / "results" / "summary.json").write_text(json.dumps(summary))
    (study / "results" / "design.json").write_text(json.dumps(design))
    (tmp_path / "run_notes.json").write_text(json.dumps({"notes": [], "companions": {gr.KEY: str(study)}}))
    return tmp_path


def test_companion_sections_render_from_the_study_folder(tmp_path):
    root = _study(tmp_path)
    ctx = {"genomics": gr.load(root)}
    text = report.number_sections("\n".join(gr.analysis(ctx) + gr.key_results(ctx) + gr.caveats(ctx)
                                            + gr.provenance(ctx)))
    assert "## 1. Companion study" in text and "### Methods" in text and "### Results" in text
    assert "both judges, section 1;" in text and "⟦" not in text
    assert "Judge One (svc1) and Judge Two (svc2)" in text and "Both judges" in text
    assert "20/40 (50.0%)" in text and "June 2026 (Old judge" in text and "Judge One: 1" in text
    assert not re.search(r"\b(nan|None)\b", text)
    assert set(gr.fingerprint(root)) == {"summary", "design"}


def test_companion_sections_are_left_out_without_the_study(tmp_path):
    assert gr.load(tmp_path) == {} and gr.fingerprint(tmp_path) == {}
    (tmp_path / "run_notes.json").write_text(json.dumps({"notes": ["x"], "companions": {gr.KEY: str(tmp_path / "no")}}))
    ctx = {"genomics": gr.load(tmp_path)}
    assert gr.analysis(ctx) == gr.key_results(ctx) == gr.caveats(ctx) == gr.provenance(ctx) == []
    assert report.run_notes(tmp_path) == ["x"]
