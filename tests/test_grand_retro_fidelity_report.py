"""The analysis report's distillation-fidelity sections and run notes (synthetic metrics)."""

import json
import re

from matchminer_ai.evaluation.grand_retro import fidelity_report as fr
from matchminer_ai.evaluation.grand_retro import report


def _cell(v):
    return {"value": v, "low": v - 0.01, "high": v + 0.01}


def _question(n=100, prev=0.4, auroc=0.95):
    return {"n": n, "prevalence_yes": prev, "auroc": _cell(auroc), "auprc_yes": _cell(0.9), "auprc_no": _cell(0.8),
            "brier": _cell(0.05), "ece": _cell(0.01)}


def _retrieval(top, workflows):
    table, paired = {}, {}
    for w in workflows:
        for r, p in (("trialspace_round2", 0.5), ("trialspace_round2_composite", 0.65)):
            table[f"{w}/{r}"] = {"queries": 20, "precision_at_top": {"mean": p, "low": p - .02, "high": p + .02},
                                 "mean_score": {"mean": 1 + p, "low": p + .9, "high": p + 1.1}}
        paired[f"{w}/precision/trialspace_round2_composite-minus-trialspace_round2"] = {"mean": .15, "low": .1,
                                                                                         "high": .2}
    return {"top": top, "table": table, "paired_differences": paired}


def _ctx():
    questions = {k: _question() for k in ("reasonableness", "cancer_type", "burden", "treatment_history",
                                          "biomarker", "criterion (all lines)",
                                          "criterion (all lines) - MatchEval-reasonable pairs")}
    trials = {"metrics": {"retrieval": _retrieval(20, ("patient_centric", "trial_centric")),
                          "decision": {"pooled": questions, "patient_centric": questions,
                                       "trial_centric": questions}},
              "identity": {"patients": 50, "seed": 23, "teacher": "org/teacher", "candidates": 30,
                           "trial_queries": 10},
              "content": {"patient_centric_queries": 50, "trial_centric_queries": 10, "labeled_pairs": 1800,
                          "criteria_lines_scored": 400, "criteria_lines_of_reasonable_pairs": 200,
                          "cohort_years_available": 40}}
    spaces = {"metrics": {"retrieval_top1": _retrieval(1, ("patient_centric",)),
                          "retrieval": _retrieval(5, ("patient_centric",)),
                          "decision": {"pooled": {k: questions[k] for k in list(questions)[:5]}}},
              "identity": {"patients": 50, "seed": 23, "teacher": "org/teacher", "candidates": 20},
              "content": {"timepoints": 50, "labeled_pairs": 1000, "spaces": 80, "top_space_teacher_reasonable": 45,
                          "top_space_labeled": 50}}
    level = {"n": 1000, "positives": 200, "auroc": .9, "average_precision": .7, "agreement": .85, "precision": .7,
             "recall": .6}
    workup = {"evaluations": [{"model": "org/MatchEval-x", "adapter": None, "cutoff": .5, "states": 300,
                               "per_question": level, "per_patient_item": level},
                              {"model": "org/MatchEval-x", "adapter": "/some/folder/adapter_z", "cutoff": .5,
                               "states": 300, "per_question": {**level, "auroc": .97},
                               "per_patient_item": level, "model_metadata": {"adapter_fingerprint": "f"}}],
              "labels": {"model": "org/teacher", "reasoning_effort": "high"}}
    return {"fidelity": {"fidelity_trials": trials, "fidelity_guidelines": spaces, "workup_adapter": workup},
            "summary": {}}


def test_fidelity_sections_render_without_gaps():
    ctx = _ctx()
    text = report.number_sections("\n".join(fr.analysis(ctx) + fr.key_results(ctx) + fr.caveats(ctx)))
    for marker in ("## 1. Distillation fidelity", "### 1.1 Sample, candidates and teacher labels",
                   "### 1.2 MatchEval's answers against the teacher's", "#### Methods", "#### Results",
                   "### 1.5 The workup adapter", "**Question.**", "Precision at 20 (95% CI)", "Precision at 1 (95% CI)",
                   "Criteria lines: all (of MatchEval-reasonable pairs)", "*AUROC by workflow* (each workflow",
                   "MatchEval-x, no adapter", "MatchEval-x + adapter_z", "org/teacher", "0.500 to 0.650"):
        assert marker in text, marker
    assert not re.search(r"\bnan\b|\bNone\b", text) and "⟦" not in text
    assert fr.analysis({"summary": {}}) == [] and fr.key_results({}) == []


def test_published_adapter_names_replace_folder_names(monkeypatch):
    monkeypatch.setitem(fr.PUBLISHED_ADAPTERS, "f", "org/Published-Adapter")
    m = _ctx()["fidelity"]["workup_adapter"]["evaluations"][1]
    assert fr._adapter_name(m) == "MatchEval-x + Published-Adapter"


def test_run_notes_are_read_from_the_run_folder(tmp_path):
    assert report.run_notes(tmp_path) == []
    (tmp_path / "run_notes.json").write_text(json.dumps({"notes": ["Served by build B.", " "]}))
    assert report.run_notes(tmp_path) == ["Served by build B."]


def _training_ctx(trialspace="ksg-dfci/TrialSpace-1226", adapters=True):
    from matchminer_ai.evaluation.grand_retro import training_report as tr
    from matchminer_ai.evaluation.grand_retro.common import MATCHING, SUMMARIES, TREATMENT_DM, WORKUP_DM

    receipts = {MATCHING: {"identity": {"models": {"trialspace": [trialspace, "a" * 40],
                                                   "matcheval": [tr.MATCHEVAL, "b" * 40]}}},
                SUMMARIES: {"identity": {"llm": {"model": tr.TEACHER}}}}
    if adapters:
        receipts[WORKUP_DM] = {"identity": {"decision_model": {"adapter": tr.GUIDELINE_ADAPTER,
                                                               "adapter_fingerprint": "c" * 40}}}
        receipts[TREATMENT_DM] = {"identity": {"decision_model": {"adapter": tr.TREATMENT_ADAPTER,
                                                                  "adapter_fingerprint": "d" * 40}}}
    return {"receipts": receipts}


def test_training_section_covers_the_release_and_the_adapters_used():
    from matchminer_ai.evaluation.grand_retro import training_report as tr

    text = "\n".join(tr.methods(_training_ctx()))
    assert report.number_sections(text).startswith("## Appendix A. How the models were trained")
    for step in ("1. **Trial pull.**", "9. **TrialSpace.**", "10. **MatchEval.**", "11. **Workup adapter",
                 "12. **Treatment adapter"):
        assert step in text
    assert "which also wrote this study's summaries, ⟦s:summary⟧" in text and "revision cccccccc" in text
    assert not re.search(r"\b(nan|None)\b", text)

    bare = "\n".join(tr.methods(_training_ctx(adapters=False)))
    assert "Workup adapter" not in bare and "Treatment adapter" not in bare and "(below)" not in bare


def test_training_section_points_elsewhere_for_other_models():
    from matchminer_ai.evaluation.grand_retro import training_report as tr

    lines = tr.methods(_training_ctx(trialspace="org/OtherSpace"))
    assert "docs/training" in "\n".join(lines) and not any(line.startswith("1. ") for line in lines)
    assert tr.methods({"receipts": {}}) == []


def test_training_caveat_only_when_adapters_were_used():
    from matchminer_ai.evaluation.grand_retro import training_report as tr

    assert "PDQ" in tr.caveats(_training_ctx())[0]
    assert tr.caveats(_training_ctx(adapters=False)) == []


def test_run_figures_link_the_trial_selection_diagram(tmp_path):
    import pytest

    from matchminer_ai.evaluation.grand_retro import training_report as tr

    figures, out = tmp_path / "figures", tmp_path / "run" / "analysis"
    figures.mkdir()
    out.mkdir(parents=True)
    pdf = figures / "trial_selection_consort.pdf"
    pdf.write_bytes(b"%PDF-1.4 synthetic")
    for k in (2, 1, 10):
        (figures / f"trial_selection_consort_page{k}.png").write_bytes(b"png")
    (figures / "trial_selection_consort_page1.svg").write_text("svg")
    run = tmp_path / "run"
    assert report.run_figures(run) == {}
    (run / "run_notes.json").write_text(json.dumps({"figures": {"trial_selection": str(pdf)}}))

    found = report.run_figures(run, out)["trial_selection"]
    assert [p.rsplit("_", 1)[1] for p in found["pages"]] == ["page1.png", "page2.png", "page10.png"]
    assert found["links"]["pdf"] == "../../figures/trial_selection_consort.pdf"
    assert len(found["sha256"]) == 64 and "links" not in report.run_figures(run)["trial_selection"]

    ctx = {**_training_ctx(), "figures": report.run_figures(run, out)}
    text = "\n".join(tr.methods(ctx))
    assert ("Flow diagram of steps 1-2, with every exclusion's count: [PDF](../../figures/trial_selection_consort.pdf)"
            "; PNG [page 1](../../figures/trial_selection_consort_page1.png)") in text
    assert "Flow diagram" not in "\n".join(tr.methods(_training_ctx()))

    (run / "run_notes.json").write_text(json.dumps({"figures": {"trial_selection": str(figures / "gone.pdf")}}))
    with pytest.raises(ValueError, match="not an existing PDF"):
        report.run_figures(run)
    (run / "run_notes.json").write_text(json.dumps({"figures": {"other": str(pdf)}}))
    with pytest.raises(ValueError, match="unknown figure"):
        report.run_figures(run)


def test_single_page_figure_links_its_png(tmp_path):
    pdf = tmp_path / "flow.pdf"
    pdf.write_bytes(b"%PDF")
    (tmp_path / "flow.png").write_bytes(b"png")
    (tmp_path / "run_notes.json").write_text(json.dumps({"figures": {"trial_selection": str(pdf)}}))
    ctx = {"figures": report.run_figures(tmp_path, tmp_path)}
    assert report.figure_links(ctx, "trial_selection") == "[PDF](flow.pdf); [PNG](flow.png)"
    assert report.figure_links({}, "trial_selection") == ""


def _rankers_metrics():
    names = ["embeddinggemma2", "trialspace_round2", "trialspace_round2_decision", "trialspace_round2_composite"]
    table, diffs = {}, {}
    for w, q in (("patient_centric", 50), ("trial_centric", 10)):
        for i, r in enumerate(names):
            p = 0.3 + 0.1 * i
            table[f"{w}/{r}"] = {"queries": q, "clusters": q, "queries_without_relevant": 2,
                                 "queries_shorter_than_top": 1 if w == "trial_centric" else 0, "unlabeled_pairs": 0,
                                 **{f"p_at_{k}": {"mean": p, "low": p - .02, "high": p + .02, "n": q}
                                    for k in (1, 5, 10, 20)},
                                 "ap": {"mean": p + .05, "low": p, "high": p + .1, "n": q - 2},
                                 "mean_score": {"mean": 1 + p, "low": p + .9, "high": p + 1.1, "n": q}}
        for m in ("p_at_20", "ap"):
            for x, y in ((1, 0), (2, 1), (3, 1), (3, 0), (3, 2)):
                diffs[f"{w}/{m}/{names[x]}-minus-{names[y]}"] = {"mean": .1, "low": .05, "high": .15, "n": q}
    return {"metrics": {"rankers": names, "embedder": ["google/embeddinggemma-2", "914f7f89" + "0" * 32],
                        "candidates": 30,
                        "retrieval": {"top": 20, "ks": [1, 5, 10, 20], "map_k": 20, "table": table,
                                      "paired_differences": diffs},
                        "agreement": {"pairs": 200, "questions": {"reasonableness": {
                            "agreement": .9, "kappa": .8, "yes_first": 80, "yes_second": 84}},
                            "same_score": .7, "mean_score_difference": .05},
                        "labels": {"teacher": "org/teacher-fp8", "existing_teacher": "org/teacher"},
                        "counts": {"patient_centric_queries": 50, "trial_centric_queries": 10, "new_pairs_labeled": 300,
                                   "agreement_pairs": 200}},
            "identity": {}, "content": {}, "notes": []}


def test_four_ranker_sections_replace_the_two_ranker_table():
    ctx = _ctx()
    ctx["fidelity"]["fidelity_rankers"] = _rankers_metrics()
    text = report.number_sections("\n".join(fr.analysis(ctx) + fr.key_results(ctx) + fr.caveats(ctx)))
    for marker in ("**Four rankers on the same queries**", "### 1.3 Ranking trial candidates", "*AP@20*", "min(20, R)", "*Retrieval by four rankers.*",
                   "| Ranker | Queries | P@1 | P@5 | P@10 | P@20 | Queries in MAP | MAP@20 |",
                   "EmbeddingGemma 2 (base model, not fine-tuned; similarity)",
                   "TrialSpace, re-ranked by MatchEval's P(reasonable)",
                   "50 queries, sampled timepoints (one per sampled patient)",
                   "2 of the 50 queries had no relevant candidate", "1 had fewer than 20 qualifying patients (a shorter list for every ranker)",
                   "TrialSpace minus EmbeddingGemma 2 (the fine-tuning) P@20 +0.100",
                   "the reasonable-consideration answer was the same for 90.0% of the pairs",
                   "base EmbeddingGemma 2 / TrialSpace / TrialSpace re-ranked by MatchEval's composite",
                   "served by `org/teacher-fp8`"):
        assert marker in text, marker
    assert "Precision at 20 (95% CI)" not in "\n".join(fr._ranking_results(ctx["fidelity"]["fidelity_trials"],
                                                                          ctx["fidelity"]["fidelity_rankers"]))
    assert "Precision at 20 (95% CI)" in "\n".join(fr._ranking_results(_ctx()["fidelity"]["fidelity_trials"]))
    assert not re.search(r"\bnan\b|\bNone\b", text) and "⟦" not in text


def _builds_metrics():
    a, b = "org/teacher-FP8", "org/teacher-NVFP4"

    def cell(pairs, yes):
        return {"pairs": pairs, "reasonable": yes, "share": yes / pairs}

    def agreed(pairs, share, kappa):
        return {"pairs": pairs, "questions": {"reasonableness": {"agreement": share, "kappa": kappa}}}

    return {"metrics": {"builds": [a, b],
                        "sets": {"earlier": {"pairs": 1000, "builds": {a: cell(400, 40), b: cell(600, 66)}},
                                 "new": {"pairs": 300, "builds": {a: cell(170, 10), b: cell(130, 9)}},
                                 "agreement_first": {"pairs": 200, "builds": {a: cell(80, 30), b: cell(120, 50)}},
                                 "agreement_second": {"pairs": 200, "builds": {a: cell(110, 44), b: cell(90, 40)}}},
                        "agreement": {"all": agreed(200, .9, .8), "same_build": agreed(90, .92, .83),
                                      "different_build": agreed(110, .88, .76),
                                      "by_builds": [{"first": a, "second": a, **agreed(40, .95, .9)},
                                                    {"first": b, "second": a, **agreed(70, .87, .74)}]}},
            "identity": {}, "content": {}, "notes": []}


def test_label_builds_replace_the_single_served_model_name():
    ctx = _ctx()
    ctx["fidelity"]["fidelity_rankers"] = _rankers_metrics()
    ctx["fidelity"]["label_builds"] = _builds_metrics()
    text = report.number_sections("\n".join(fr.analysis(ctx) + fr.key_results(ctx) + fr.caveats(ctx)))
    for marker in ("*Teacher builds* (stage `label_builds`", "- **Teacher builds** (stage `label_builds`",
                   "FP8, `org/teacher-FP8`; NVFP4, `org/teacher-NVFP4`",
                   "Of the 1,000 earlier labels (TrialSpace's candidates), 400 by FP8 and 600 by NVFP4",
                   "of the 300 new labels, 170 by FP8 and 130 by NVFP4",
                   "| Label set | Labels | FP8: labels (reasonable, share) | NVFP4: labels (reasonable, share) |",
                   "| New labels (pairs only EmbeddingGemma 2 found) | 300 | 170 (10, 5.9%) | 130 (9, 6.9%) |",
                   "the same for 92.0% of the 90 pairs whose two labels came from the same build (kappa 0.83) and "
                   "for 88.0% of the 110 pairs whose labels came from different builds (kappa 0.76)",
                   "87.0% of the 70 pairs first labeled by NVFP4 and then by FP8 (kappa 0.74)",
                   "two quantizations of the teacher model (FP8 and NVFP4; counts per label set there)",
                   "In the four-ranker comparison (section 1.3)",
                   "(92.0% when both labels came from the same build, 88.0% when from different builds)"):
        assert marker in text, marker
    assert "served by `org/teacher-fp8`" not in text
    assert not re.search(r"\bnan\b|\bNone\b", text)
