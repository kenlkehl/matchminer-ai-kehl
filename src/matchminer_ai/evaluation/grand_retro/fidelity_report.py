"""The analysis report's distillation-fidelity section (v10; v16: one section, its shared sample and teacher, then
MatchEval's answers, the rankers, guideline-space matching and the workup adapter, each with its methods followed by
its results).

User, 2026-12-26: "can we please add all the distillation fidelity evals to the report?"

Inputs (read only), each used when present and built on this run's current stages:

- the ``fidelity_trials`` and ``fidelity_guidelines`` stages' ``metrics/metrics.json`` and receipts (MatchEval and
  TrialSpace's rankings against the teacher's labels of this run's candidates; ``fidelity.py``);
- the ``fidelity_rankers`` stage's ``metrics/metrics.json`` (v14: four rankers on fidelity_trials' queries, P@k and
  MAP@20; ``fidelity_rankers.py``), which then replaces the two-ranker retrieval table;
- the ``label_builds`` stage's ``metrics/metrics.json`` (v15: the teacher build that served each match label of
  fidelity_trials and fidelity_rankers, and the agreement pairs' agreement by build; ``label_builds.py``), which then
  replaces the single served-model name of the ranker methods, results and caveat;
- the workup adapter evaluation in the ``workup`` stage's ``label_data/`` (``metrics_<tag>.json``, written by
  ``training.workup_notes evaluate`` on the workup stage's own LLM labels: MatchEval with no adapter and with the workup
  adapter, question by question).

The guideline checks by MatchEval and its adapters against the LLM checks (also distillation fidelity: the adapters
were trained on the LLM check's answers) are reported with the guideline checks (``guideline_report``).
Every function returns no lines when its inputs are absent.
"""

from __future__ import annotations

import json

from .common import (
    FIDELITY_GUIDELINES,
    FIDELITY_RANKERS,
    FIDELITY_TRIALS,
    LABEL_BUILDS,
    WORKUP,
    stage_dir,
)

FIDELITY_STAGES = (FIDELITY_TRIALS, FIDELITY_GUIDELINES, FIDELITY_RANKERS, LABEL_BUILDS)
QUESTION_TEXT = {
    "reasonableness": "Reasonable consideration",
    "cancer_type": "Cancer type",
    "burden": "Burden (extent of disease)",
    "treatment_history": "Treatment history",
    "biomarker": "Biomarker",
    "criterion (all lines)": "Criteria lines: all",
    "criterion (inclusion lines)": "Criteria lines: inclusion",
    "criterion (exclusion lines)": "Criteria lines: exclusion",
}
REASONABLE_SUFFIX = " - MatchEval-reasonable pairs"
RANKER_TEXT = {"embeddinggemma2": "EmbeddingGemma 2 (base model, not fine-tuned; similarity)",
               "trialspace_round2": "TrialSpace (similarity)",
               "trialspace_round2_decision": "TrialSpace, re-ranked by MatchEval's P(reasonable)",
               "trialspace_round2_composite": "TrialSpace, re-ranked by MatchEval's composite"}
WORKFLOW_TEXT = {"patient_centric": "Patient-centric", "trial_centric": "Trial-centric"}
#: Workup adapters evaluated from a local folder whose weights are those of a published adapter (``adapter_fingerprint``
#: of ``training.decision_lora``, the SHA-256 of the adapter's files).
# Training-contract fingerprint (adapter_contract.json) -> the published adapter trained under it. Checked 2026-12-26:
# the local adapter folder with this contract has the same adapter_model.safetensors (SHA-256) as the Hub revision
# 9aaf3d72 of the published adapter.
PUBLISHED_ADAPTERS: dict[str, str] = {
    "40c0f49edd5ce2e7aed03ae0faf776b58659a17b142edfd55e4d68f7186246ed": "ksg-dfci/MatchEval-Guideline-LoRA-1226",
}


def fidelity_receipts(root) -> dict:
    """The fidelity stages' receipts that are complete and built on this run's current stages."""
    from .report import current_receipt

    out = {}
    for name in FIDELITY_STAGES:
        r = current_receipt(root, name)
        if r:
            out[name] = r
    return out


def _read(path):
    return json.loads(path.read_text()) if path.exists() else None


def workup_adapter_evaluations(root) -> dict | None:
    """The workup stage's adapter evaluation: every ``metrics_<tag>.json`` of its ``label_data`` (no adapter first),
    with the labels' settings, or None."""
    from .guideline_analysis import guideline_receipts

    if WORKUP not in guideline_receipts(root):
        return None
    folder = stage_dir(root, WORKUP) / "label_data"
    evaluations = [m for p in sorted(folder.glob("metrics_*.json")) if "INVALID" not in p.name
                   for m in [_read(p)] if m and m.get("per_question")]
    if not evaluations:
        return None
    evaluations.sort(key=lambda m: m.get("adapter") is not None)
    return {"evaluations": evaluations, "labels": _read(folder / "labels.json") or {},
            "prepared": _read(folder / "prepared.json") or {}}


def load(root) -> dict:
    """``ctx["fidelity"]``: per fidelity stage its metrics, identity, content and design notes; and the workup adapter
    evaluation."""
    out = {}
    for name, r in fidelity_receipts(root).items():
        folder = stage_dir(root, name)
        metrics = _read(folder / "metrics" / "metrics.json")
        if metrics:
            out[name] = {"metrics": metrics, "identity": r.get("identity") or {}, "content": r.get("content") or {},
                         "notes": _read(folder / "design_notes.json") or []}
    workup = workup_adapter_evaluations(root)
    if workup:
        out["workup_adapter"] = workup
    return out


# ------------------------------------------------------------------------------------------------- formatting


def _v(x, digits=3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _ci(cell, digits=3, key="value") -> str:
    """``value (low to high)`` of a metric cell ({value|mean, low, high})."""
    if not cell or cell.get(key) is None:
        return "-"
    return f"{cell[key]:.{digits}f} ({cell['low']:.{digits}f} to {cell['high']:.{digits}f})"


def _val(cell, digits=3) -> str:
    return "-" if not cell or cell.get("value") is None else f"{cell['value']:.{digits}f}"


def _ranker(key: str) -> tuple[str, str]:
    workflow, ranker = key.split("/", 1)
    return WORKFLOW_TEXT.get(workflow, workflow), RANKER_TEXT.get(ranker, ranker)


def _question(key: str) -> str:
    if key.endswith(REASONABLE_SUFFIX):
        return QUESTION_TEXT.get(key[: -len(REASONABLE_SUFFIX)], key) + " (of MatchEval-reasonable pairs)"
    return QUESTION_TEXT.get(key, key)


def _adapter_name(m) -> str:
    adapter = m.get("adapter")
    if not adapter:
        return f"{str(m.get('model', 'MatchEval')).split('/')[-1]}, no adapter"
    fingerprint = (m.get("model_metadata") or {}).get("adapter_fingerprint")
    name = PUBLISHED_ADAPTERS.get(fingerprint) or str(adapter).rstrip("/").split("/")[-1]
    return f"{str(m.get('model', 'MatchEval')).split('/')[-1]} + {name.split('/')[-1]}"


# ------------------------------------------------------------------------------------------------- methods


def _shared_methods(f) -> list[str]:
    from .report import H, _n, sec

    trials, spaces = f.get(FIDELITY_TRIALS), f.get(FIDELITY_GUIDELINES)
    any_stage = trials or spaces
    if not any_stage:
        return []
    ident = any_stage["identity"]
    lines = [H(3, "fidelity_sample", "Sample, candidates and teacher labels (shared methods)"), "",
             f"- **Sample:** {_n(ident.get('patients'))} patients, one seeded timepoint each (seed "
             f"{ident.get('seed', '-')}) among the timepoints with a summary. The same timepoints serve trial matching "
             "and guideline-space matching.",
             f"- **Teacher:** `{ident.get('teacher', '-')}` through the training pipeline's labeler and label "
             "contracts: the same prompts and answer schema that labeled the training data; one request per candidate "
             "pair answers the five match questions, and one request per sampled criteria line answers that line."]
    if trials:
        ti, tc = trials["identity"], trials["content"]
        lines.append(
            f"- **Trial candidates** (stage `fidelity_trials`): *patient-centric*, each sampled timepoint's top "
            f"{_n(ti.get('candidates'))} cohorts open that day by TrialSpace similarity (as the matching stage ranks "
            f"them); *trial-centric*, {_n(ti.get('trial_queries'))} seeded (cohort, calendar year) queries among the "
            f"{_n(tc.get('cohort_years_available'))} with a qualifying patient, each with its top "
            f"{_n(ti.get('candidates'))} qualifying patients ({sec('trial_centric')}). The trials sampled to generate "
            f"the training data are not in the cohort table. {_n(tc.get('labeled_pairs'))} candidate pairs got the "
            f"teacher's five match answers. {_n(tc.get('criteria_lines_scored'))} criteria lines got the "
            "per-criterion answer (yes = the patient does not clearly fail the line): the lines of composite-ranked "
            "top-20 pairs in a seeded order, every checkable line of a sampled pair, half patient-centric and half "
            f"trial-centric ({_n(tc.get('criteria_lines_of_reasonable_pairs'))} of them from pairs MatchEval calls "
            "reasonable, the pairs the matching stage checks line by line).")
    if spaces:
        si, sc = spaces["identity"], spaces["content"]
        lines.append(f"- **Guideline-space candidates** (stage `fidelity_guidelines`): the same timepoints' top "
                     f"{_n(si.get('candidates'))} NCCN spaces by TrialSpace similarity ({sec('guideline_spaces')}), "
                     f"{_n(sc.get('labeled_pairs'))} pairs ({_n(sc.get('spaces'))} distinct spaces), each with the "
                     "teacher's five match answers.")
    return lines + [""]


DECISION_METRICS = ("- **Metrics:** for each question, MatchEval's P(yes) against the teacher's yes or no, over every "
                    "labeled pair (or sampled criteria line): AUROC; the average precision (AUPRC) of the yes class "
                    "and of the no class (scored by 1 - P(yes); for criteria lines the no class is *clearly fails*); "
                    "Brier score; and expected calibration error (ECE) over 10 equal-mass bins of P(yes). AUROC and "
                    "the average precisions are threshold-free.")


def _decision_methods(trials) -> list[str]:
    return [DECISION_METRICS + " A pair in both workflows' lists counts once in the pooled rows and once in each "
            "workflow's. 95% CIs by cluster bootstrap over patients (pooled rows) or queries (per-workflow rows).", ""]


def _two_ranker_methods(stage, pool, lists, extra="",
                        clusters="patient-centric queries clustered by patient, trial-centric by trial") -> list[str]:
    """The rankers and retrieval-metric bullets of a two-ranker (TrialSpace vs re-ranked) comparison."""
    return ["- **Rankers:** *TrialSpace* orders candidates by similarity; *re-ranked by the composite* orders the same "
            f"candidates ({pool}) by MatchEval's composite match score, as the app ranks them, so both rankers choose "
            f"from the same pool. {lists}",
            "- **Retrieval metrics:** for each query, *precision at k* is the number of its top k candidates the "
            "teacher calls a reasonable consideration, divided by the number of those candidates the teacher "
            f"labeled{_short_text(stage)}; the *mean teacher score* 0-6 is the mean over the same candidates (0 unless "
            "reasonable, else 1 + cancer type + burden + treatment history + 2 x biomarker, the teacher's own "
            f"answers). Each is then averaged over the workflow's queries, each query counting once.{extra} 95% CIs "
            f"by cluster bootstrap ({clusters}), and the paired difference between the rankers.", ""]


def _ranking_methods(f) -> list[str]:
    from .report import _n

    trials = f[FIDELITY_TRIALS]
    if f.get(FIDELITY_RANKERS):
        return _rankers_methods(f[FIDELITY_RANKERS], trials, f.get(LABEL_BUILDS)) + [""]
    return _two_ranker_methods(trials, f"each query's TrialSpace top {_n(trials['identity'].get('candidates'))}",
                               "Trial lists are each ranker's top 20.")


def _guideline_methods(spaces) -> list[str]:
    from .report import _n, sec

    return _two_ranker_methods(
        spaces, f"each timepoint's TrialSpace top {_n(spaces['identity'].get('candidates'))}",
        "Lists are their top 1 (the space the pipeline uses) and top 5.",
        " Precision at 1 counts every sampled timepoint, including those whose top space falls below the pipeline's "
        "match cutoff (no match).", "clustered by patient")[:-1] + [
        f"- **MatchEval's answers** against the teacher's on every labeled pair, by the metrics of "
        f"{sec('fidelity_decisions')} (all pairs pooled; 95% CIs by cluster bootstrap over patients).", ""]


def _workup_methods(workup) -> list[str]:
    from .report import _n, sec

    ev = workup["evaluations"]
    m0 = ev[0]
    lab = workup["labels"]
    return [
        f"- **Labels:** every note part and recommended item the workup stage's language model labeled "
        f"({sec('workup')}; `{lab.get('model', '-')}`, reasoning effort {lab.get('reasoning_effort', '-')}): "
        f"{_n(m0.get('states'))} note parts, {_n(m0['per_question']['n'])} item questions.",
        "- **Models:** " + " and ".join(f"*{_adapter_name(m)}*" for m in ev)
        + " answered the same questions, one pass per note part.",
        "- **Comparisons:** per question (P(done) for an item in a note part against the language model's readable "
        "answer for it; note parts too long for MatchEval left out) and per decision point and item (the highest "
        "P(done) over the item's note parts against *done* when any of the language model's readable answers for the "
        f"item says done, else *not done*): AUROC, average precision, and agreement, precision and recall at cutoff "
        f"{m0.get('cutoff', '-')}.", ""]


# ------------------------------------------------------------------------------------------------- results


def _short_text(*stages) -> str:
    """How many queries' lists were short of k or held unlabeled candidates (none: say so)."""
    from .report import _n

    short = unlabeled = 0
    for st in stages:
        for key in ("retrieval", "retrieval_top1"):
            for v in (((st or {}).get("metrics") or {}).get(key) or {}).get("table", {}).values():
                short += int(v.get("queries_with_fewer_than_top") or 0)
                unlabeled += int(v.get("unlabeled_pairs") or 0)
    if not (short or unlabeled):
        return " (here always k: every query had at least k candidates and every one was labeled)"
    return (f" (fewer than k for {_n(short)} query lists shorter than k and where {_n(unlabeled)} candidates had no "
            "readable label)")


def _retrieval_table(block) -> list[str]:
    from .report import _n, _table

    rows = []
    for key, v in (block.get("table") or {}).items():
        workflow, ranker = _ranker(key)
        rows.append((workflow, ranker, _n(v.get("queries")), _ci(v.get("precision_at_top"), key="mean"),
                     _ci(v.get("mean_score"), 2, key="mean")))
    top = block.get("top")
    return _table(["Workflow", "Ranker", "Queries", f"Precision at {top} (95% CI)", "Mean teacher score 0-6 (95% CI)"],
                  rows)


def _paired(block) -> str:
    parts = []
    for key, v in (block.get("paired_differences") or {}).items():
        workflow, metric, _ = key.split("/", 2)
        what = "precision" if metric == "precision" else "mean score"
        digits = 3 if metric == "precision" else 2
        parts.append(f"{WORKFLOW_TEXT.get(workflow, workflow).lower()} {what} {v['mean']:+.{digits}f} "
                     f"({v['low']:+.{digits}f} to {v['high']:+.{digits}f})")
    return "; ".join(parts)


def _decision_table(block) -> list[str]:
    from .report import _n, _table

    rows = []
    for key, v in block.items():
        if not v.get("n"):
            continue
        rows.append((_question(key), _n(v["n"]), _v(v.get("prevalence_yes")), _ci(v.get("auroc")),
                     _val(v.get("auprc_yes")), _val(v.get("auprc_no")), _val(v.get("brier")), _val(v.get("ece"))))
    return _table(["Question", "Pairs (lines)", "Teacher yes", "AUROC (95% CI)", "AUPRC yes", "AUPRC no", "Brier",
                   "ECE"], rows)


def _queries_text(t) -> str:
    from .report import _n

    c = t["content"]
    return (f"{_n(c.get('patient_centric_queries'))} patient-centric queries (one sampled timepoint per patient, each "
            f"ranking the cohorts open that day) and {_n(c.get('trial_centric_queries'))} trial-centric queries (one "
            "sampled cohort and calendar year each, ranking the patients qualifying for it)")


def _decision_results(t) -> list[str]:
    from .report import _n, _table

    m, c = t["metrics"], t["content"]
    lines = [f"{_queries_text(t)}; {_n(c.get('labeled_pairs'))} candidate (patient timepoint, cohort) pairs with the "
             f"teacher's five match answers; {_n(c.get('criteria_lines_scored'))} criteria lines with the teacher's "
             "per-criterion answer.", ""]
    dec = m.get("decision") or {}
    if dec.get("pooled"):
        lines += ["*MatchEval against the teacher, every labeled pair* (both workflows pooled; per-criterion rows over "
                  "the sampled lines; *Teacher yes* is the share of the pairs or lines the teacher answered yes):", ""]
        lines += _decision_table(dec["pooled"])
        flows = [w for w in WORKFLOW_TEXT if dec.get(w)]
        if flows:
            both = sum((dec[w].get("reasonableness") or {}).get("n") or 0 for w in flows) - \
                ((dec["pooled"].get("reasonableness") or {}).get("n") or 0)
            lines += ["*AUROC by workflow* (each workflow's labeled pairs, or sampled criteria lines; the "
                      f"{_n(both)} pairs in both workflows' lists are in both columns):", ""]
            heads = [h for w in flows for h in (f"{WORKFLOW_TEXT[w]} pairs (lines)", f"{WORKFLOW_TEXT[w]} AUROC (95% CI)")]
            lines += _table(["Question", *heads],
                            [(_question(k), *[cell for w in flows for cell in
                                              (_n((dec[w].get(k) or {}).get("n")), _ci((dec[w].get(k) or {}).get("auroc")))])
                             for k in dec["pooled"]])
    return lines


def _ranking_results(t, rankers=None, builds=None) -> list[str]:
    if rankers:
        return _rankers_results(rankers, builds)
    m = t["metrics"]
    lines = [f"{_queries_text(t)}.", "",
             "*Retrieval* (the teacher's judgment of each ranker's top 20; each cell is the mean over the workflow's "
             "queries of the share of a query's top 20 candidates the teacher calls a reasonable consideration):", ""]
    lines += _retrieval_table(m.get("retrieval") or {})
    paired = _paired(m.get("retrieval") or {})
    if paired:
        lines += [f"Re-ranked by the composite minus TrialSpace, paired by query: {paired}.", ""]
    return lines


def _guideline_results(g) -> list[str]:
    from .report import _n

    m, c = g["metrics"], g["content"]
    lines = [f"{_n(c.get('timepoints'))} sampled timepoints (the queries), "
             f"{_n(c.get('labeled_pairs'))} labeled (timepoint, space) pairs. The space the pipeline uses (composite "
             f"top 1) is one the teacher calls a reasonable consideration for {_n(c.get('top_space_teacher_reasonable'))} "
             f"of {_n(c.get('top_space_labeled'))} timepoints, counting those where the pipeline reports no match.",
             ""]
    for key in ("retrieval_top1", "retrieval"):
        block = m.get(key)
        if block:
            lines += [f"*Retrieval, top {block.get('top')}:*", ""]
            lines += _retrieval_table(block)
            paired = _paired(block)
            if paired:
                lines += [f"Re-ranked minus TrialSpace, paired: {paired}.", ""]
    dec = (m.get("decision") or {}).get("pooled")
    if dec:
        lines += ["*MatchEval against the teacher:*", ""]
        lines += _decision_table(dec)
    return lines


def _workup_results(w, summary=None) -> list[str]:
    from .report import Sec, _n, _pct, _table

    rows = []
    for level, title in (("per_question", "Item in a note part"), ("per_patient_item", "Item at a decision point")):
        for m in w["evaluations"]:
            v = m.get(level) or {}
            if not v:
                continue
            rows.append((title, _adapter_name(m), _n(v.get("n")), _v(v["positives"] / v["n"] if v.get("n") else None),
                         _v(v.get("auroc")), _v(v.get("average_precision")), _v(v.get("agreement")),
                         _v(v.get("precision")), _v(v.get("recall"))))
    lines = ["*The workup adapter and MatchEval without it, against the workup stage's language model* (every "
             "labeled note part; *LLM done*: "
             "the share of the questions the language model answered done; agreement, precision (of the questions the "
             "model calls done, the share the language model calls done) and recall (the reverse) at P(done) >= "
             f"{w['evaluations'][0].get('cutoff', '-')}):", ""]
    lines += _table(["Comparison", "Model", "Questions", "LLM done", "AUROC", "Average precision", "Agreement",
                     "Precision", "Recall"], rows)
    items = (w["evaluations"][-1].get("per_patient_item") or {}).get("n")
    wk = (summary or {}).get("workup") or {}
    agree = ((summary or {}).get("labeler_agreement") or {}).get("workup") or {}
    if items and wk.get("items"):
        lines += [f"*Item at a decision point* counts the {_n(items)} of the {_n(wk['items'])} checked items with at "
                  "least one readable note-part answer. An item whose readable answers all say not done is *not "
                  "done* here even when another note part's answer could not be read, the state the workup stage "
                  f"calls *unknown* ({_n(wk.get('unknown'))} items). {Sec('adapters')} leaves the unknown items out "
                  f"({_n(agree.get('n'))} items), so its agreement ({_pct(agree.get('agreement'))}) differs slightly "
                  "from this table's.", ""]
    return lines


def analysis(ctx) -> list[str]:
    """The distillation-fidelity section: the shared sample and teacher, then each comparison with its methods and
    results."""
    from .report import H, analysis_section, sec

    f = ctx.get("fidelity") or {}
    trials, spaces, workup = f.get(FIDELITY_TRIALS), f.get(FIDELITY_GUIDELINES), f.get("workup_adapter")
    if not (trials or spaces or workup):
        return []
    lines = [H(2, "fidelity", "Distillation fidelity: do the trained models reproduce their teacher?"), "",
             "TrialSpace, MatchEval and MatchEval's adapters were trained on a teacher language model's answers about "
             f"synthetic patients and trials ({sec('training')}), a process called distillation. Distillation fidelity "
             "asks how closely they reproduce the same teacher's answers on this study's real patients: the teacher "
             "labeled a sample of the pipeline's own candidates, and the models' outputs were compared with those "
             "labels. The teacher is one model's reading of the summaries, not a clinician reference, so these "
             "numbers measure agreement with the teacher, not accuracy."
             + (f" The guideline checks by MatchEval with its adapters ({sec('adapters')}) are distillation fidelity "
                "too, since the adapters were trained on that check's answers."
                if (ctx.get("summary") or {}).get("labeler_agreement") else ""), ""]
    lines += _shared_methods(f)
    if trials:
        lines += analysis_section(
            3, "fidelity_decisions", "MatchEval's answers against the teacher's, trial candidates",
            "For a (patient timepoint, trial cohort) pair, how well do MatchEval's probabilities for the five match "
            "questions, and for single eligibility criteria, separate the pairs the teacher answers yes from those it "
            "answers no, and how well calibrated are they?",
            _decision_methods(trials), _decision_results(trials))
        lines += analysis_section(
            3, "fidelity_ranking", "Ranking trial candidates: base embedding model, TrialSpace and re-ranking",
            "Judged by the teacher, how many of each ranker's top candidates are reasonable considerations: does "
            "fine-tuning (TrialSpace against the model it was trained from) and re-ranking by MatchEval put more of "
            "them at the top?",
            _ranking_methods(f), _ranking_results(trials, f.get(FIDELITY_RANKERS), f.get(LABEL_BUILDS)))
    if spaces:
        lines += analysis_section(
            3, "fidelity_guidelines", "Guideline-space matching against the teacher",
            "Is the NCCN guideline population the pipeline picks for a timepoint one the teacher calls a reasonable "
            "match, and how well do MatchEval's answers on guideline spaces agree with the teacher's?",
            _guideline_methods(spaces), _guideline_results(spaces))
    if workup:
        lines += analysis_section(
            3, "fidelity_workup", "The workup adapter against the workup check's language model",
            "On the workup check's own note parts, how closely does MatchEval, with and without its workup adapter, "
            "reproduce the language model's answer to whether a note documents a workup item as done?",
            _workup_methods(workup), _workup_results(workup, ctx.get("summary")))
    return lines


# ------------------------------------------------------------------------------------------------- four rankers

#: What a query and a candidate are in each workflow (the denominators of the four-ranker tables).
UNIT_TEXT = {"patient_centric": ("sampled timepoints (one per sampled patient)", "the cohorts open at DFCI that day"),
             "trial_centric": ("sampled (cohort, calendar year) pairs", "the patients qualifying for the cohort that "
                                                                         "year, each at one timepoint")}


def _build_name(model_id) -> str:
    """A teacher build's short name: the quantization its model id ends in (FP8, NVFP4, ...), else the id."""
    tail = str(model_id).rsplit("-", 1)[-1]
    return tail if tail.isupper() and 2 <= len(tail) <= 6 else str(model_id)


def _build_mix(builds, name) -> str:
    """``n by FP8 and m by NVFP4``: the labels of a label_builds set by build."""
    from .report import _n

    parts = [f"{_n(v['pairs'])} by {_build_name(b)}"
             for b, v in ((((builds or {}).get("metrics") or {}).get("sets") or {}).get(name, {}).get("builds")
                          or {}).items()]
    return "-" if not parts else parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _builds_methods(builds) -> str:
    from .report import _n

    m = builds["metrics"]
    sets = m.get("sets") or {}
    named = "; ".join(f"{_build_name(b)}, `{b}`" for b in m.get("builds") or [])
    return (f"- **Teacher builds** (stage `label_builds`, from each label's record of the model its server reported): "
            f"two quantizations of the teacher model served these labels ({named}), each request going to whichever "
            "server had capacity when it was ready, not assigned at random. Of the "
            f"{_n((sets.get('earlier') or {}).get('pairs'))} earlier labels (TrialSpace's candidates), "
            f"{_build_mix(builds, 'earlier')}; of the {_n((sets.get('new') or {}).get('pairs'))} new labels, "
            f"{_build_mix(builds, 'new')}; of the {_n((sets.get('agreement_second') or {}).get('pairs'))} second "
            f"labels of the agreement pairs, {_build_mix(builds, 'agreement_second')} (their first labels: "
            f"{_build_mix(builds, 'agreement_first')}).")


def _rankers_methods(r, trials, builds=None) -> list[str]:
    from .report import _n

    m = r["metrics"]
    ret, c, lab = m.get("retrieval") or {}, m.get("counts") or {}, m.get("labels") or {}
    model, revision = (m.get("embedder") or ["-", "-"])[:2]
    top, k_map, cand = ret.get("top"), ret.get("map_k"), m.get("candidates")
    ks = ", ".join(str(k) for k in ret.get("ks") or [])
    pc, tc = _n(c.get("patient_centric_queries")), _n(c.get("trial_centric_queries"))
    return [
        f"- **Four rankers on the same queries** (stage `fidelity_rankers`): each of the {pc} patient-centric and {tc} "
        f"trial-centric queries above is ranked four ways. (1) *EmbeddingGemma 2*: `{model}` at revision "
        f"{str(revision)[:8]} as released, the model TrialSpace was fine-tuned from, encoded exactly as TrialSpace is "
        "(the same prompts, input fitting and encoder settings; only the weights differ), with its own candidates: "
        "for a patient-centric query the cohorts open that day, and for a trial-centric query each qualifying "
        "patient's most similar qualifying timepoint by its own similarity. (2) *TrialSpace*, similarity order. "
        f"(3) *TrialSpace, re-ranked by P(reasonable)*: TrialSpace's top {cand} re-ordered by MatchEval's "
        "probability that the pair is a reasonable consideration. (4) *TrialSpace, re-ranked by the composite*: the "
        f"same {cand} re-ordered by MatchEval's composite match score (as the app ranks them). Every pair in any "
        f"ranker's top {top} has the teacher's five match answers: the labels above cover TrialSpace's top {cand} "
        f"(and so rankers 2-4), and {_n(c.get('new_pairs_labeled'))} more pairs, those of EmbeddingGemma's top "
        f"{top} lists that TrialSpace's top {cand} lacked, were labeled with the same labeler and prompts"
        + ("." if builds else f" (served by `{lab.get('teacher', '-')}`).")
        + f" {_n(c.get('agreement_pairs'))} of the earlier labeled pairs, drawn at random (seeded), were labeled "
        "again in the same run, to measure how far the two labelings agree.",
        *([_builds_methods(builds)] if builds else []),
        "- **Ranking metrics** (four rankers): a candidate is *relevant* when the teacher calls the pair a reasonable "
        "consideration. Each metric is computed for each query, then averaged over the workflow's queries, each "
        f"query counting once: the {pc} sampled timepoints (patient-centric) or the {tc} sampled cohort-years "
        f"(trial-centric). *P@k* (k = {ks}): the number of relevant candidates among the query's top k, divided by k "
        "(by the list's length for a trial-centric query with fewer than k qualifying patients). "
        f"*AP@{k_map}*: the precision at each rank from 1 to {k_map} that holds a relevant candidate, summed, and "
        f"divided by the most relevant candidates the query's top {k_map} could hold, min({k_map}, R), where R is the "
        "number of distinct relevant candidates among every pair judged for that query (the union of the four "
        f"rankers' lists: TrialSpace's top {cand} and EmbeddingGemma's top {top}; pooled relevance, as in TREC "
        f"evaluations). *MAP@{k_map}*: the mean of AP@{k_map} over the queries with at least one relevant "
        "candidate (R >= 1); queries with none are counted in the tables and left out of MAP, but are in P@k (as 0 "
        "for every ranker). In the trial-centric workflow a candidate is a patient: R counts the patients with any "
        f"relevant judged timepoint for the query. The *mean teacher score* (0-6) is over the top {top}. 95% CIs by "
        "cluster bootstrap (patient-centric queries clustered by patient, trial-centric by trial); differences "
        "between rankers are paired by query.",
    ]


def _diff(diffs, workflow, metric, first, second, digits=3) -> str:
    v = diffs.get(f"{workflow}/{metric}/{first}-minus-{second}") or {}
    if v.get("mean") is None:
        return "-"
    return f"{v['mean']:+.{digits}f} ({v['low']:+.{digits}f} to {v['high']:+.{digits}f})"


def _builds_results(builds) -> list[str]:
    """The label_builds table (labels and reasonable-consideration answers per build in each label set) and the
    agreement pairs' agreement by build."""
    from .report import _n, _table

    m = builds["metrics"]
    names, sets, ag = m.get("builds") or [], m.get("sets") or {}, m.get("agreement") or {}
    set_text = {"earlier": "Earlier labels (fidelity_trials: TrialSpace's candidates)",
                "new": "New labels (pairs only EmbeddingGemma 2 found)",
                "agreement_first": "Agreement pairs, first label", "agreement_second": "Agreement pairs, second label"}
    rows = []
    for key, text in set_text.items():
        s = sets.get(key) or {}
        cells = []
        for b in names:
            v = (s.get("builds") or {}).get(b)
            cells.append("-" if not v else f"{_n(v['pairs'])} ({_n(v['reasonable'])}, {v['share']:.1%})")
        rows.append((text, _n(s.get("pairs")), *cells))
    lines = ["*Teacher builds* (stage `label_builds`). Each build cell gives the labels that build served in the set, "
             "then (in parentheses) how many of them the teacher called a reasonable consideration and that count's "
             "share of the build's labels. Builds followed server availability, not random assignment, so the "
             "shares of different builds compare different pairs (except on the agreement pairs, the same pairs).",
             ""]
    lines += _table(["Label set", "Labels", *[f"{_build_name(b)}: labels (reasonable, share)" for b in names]], rows)

    def said(block, pairs_text):
        """``92.0% of the 90 <pairs_text> (kappa 0.83)``, or None when the block has no pairs."""
        q = ((block or {}).get("questions") or {}).get("reasonableness") or {}
        if not block or not block.get("pairs") or q.get("agreement") is None:
            return None
        kappa = "" if q.get("kappa") is None or q["kappa"] != q["kappa"] else f" (kappa {q['kappa']:.2f})"
        return f"{q['agreement']:.1%} of the {_n(block['pairs'])} {pairs_text}{kappa}"

    same = said(ag.get("same_build"), "pairs whose two labels came from the same build")
    different = said(ag.get("different_build"), "pairs whose labels came from different builds")
    if same or different:
        per = "; ".join(said(x, f"pairs first labeled by {_build_name(x['first'])} and then by "
                                f"{_build_name(x['second'])}") for x in ag.get("by_builds") or [] if x.get("pairs"))
        lines += ["On the agreement pairs, the reasonable-consideration answer was the same for "
                  + " and for ".join(t for t in (same, different) if t) + f". By the builds of the two labels: {per}.",
                  ""]
    return lines


def _rankers_results(r, builds=None) -> list[str]:
    from .report import _n, _table

    m = r["metrics"]
    ret = m.get("retrieval") or {}
    ks, k_map, top = ret.get("ks") or [], ret.get("map_k"), ret.get("top")
    names = m.get("rankers") or []
    lines = [f"*Retrieval by four rankers.* Each cell is a mean over the workflow's queries, with its "
             f"95% CI: P@k over every query; MAP@{k_map} over the queries with at least one relevant candidate among "
             f"the pairs judged for them (column \"Queries in MAP\"); the mean teacher score (0-6) over each query's "
             f"top {top}.", ""]
    for workflow in WORKFLOW_TEXT:
        cells = [(n, (ret.get("table") or {}).get(f"{workflow}/{n}")) for n in names]
        cells = [(n, v) for n, v in cells if v]
        if not cells:
            continue
        first = cells[0][1]
        query, candidate = UNIT_TEXT[workflow]
        short = first.get("queries_shorter_than_top") or 0
        note = (f"; {_n(short)} had fewer than {top} qualifying patients (a shorter list for every ranker)"
                if short and workflow == "trial_centric" else "")
        lines += [f"{WORKFLOW_TEXT[workflow]}: {_n(first['queries'])} queries, {query}; candidates are {candidate}. "
                  f"{_n(first.get('queries_without_relevant'))} of the {_n(first['queries'])} queries had no relevant "
                  f"candidate among their judged pairs{note}.", ""]
        rows = [(RANKER_TEXT.get(n, n), _n(v["queries"]), *[_ci(v.get(f"p_at_{k}"), key="mean") for k in ks],
                 _n((v.get("ap") or {}).get("n")), _ci(v.get("ap"), key="mean"), _ci(v.get("mean_score"), 2, key="mean"))
                for n, v in cells]
        lines += _table(["Ranker", "Queries", *[f"P@{k}" for k in ks], "Queries in MAP", f"MAP@{k_map}",
                         f"Mean teacher score, top {top}"], rows)
    if len(names) == 4:
        a, b, c, d = names
        diffs = ret.get("paired_differences") or {}
        for workflow in WORKFLOW_TEXT:
            if not any(k.startswith(workflow + "/") for k in diffs):
                continue
            lines.append(
                f"{WORKFLOW_TEXT[workflow]}, differences paired by query (P@{top} over all queries; MAP@{k_map} over "
                f"those with a relevant candidate): TrialSpace minus EmbeddingGemma 2 (the fine-tuning) P@{top} "
                f"{_diff(diffs, workflow, f'p_at_{top}', b, a)}, MAP@{k_map} {_diff(diffs, workflow, 'ap', b, a)}; "
                f"re-ranked by the composite minus TrialSpace P@{top} {_diff(diffs, workflow, f'p_at_{top}', d, b)}, "
                f"MAP@{k_map} {_diff(diffs, workflow, 'ap', d, b)}; re-ranked by P(reasonable) minus TrialSpace "
                f"P@{top} {_diff(diffs, workflow, f'p_at_{top}', c, b)}, MAP@{k_map} "
                f"{_diff(diffs, workflow, 'ap', c, b)}; the composite minus P(reasonable) P@{top} "
                f"{_diff(diffs, workflow, f'p_at_{top}', d, c)}.")
            lines.append("")
    ag, lab = m.get("agreement") or {}, m.get("labels") or {}
    q = (ag.get("questions") or {}).get("reasonableness") or {}
    if ag.get("pairs") and q.get("agreement") is not None:
        served = ("" if builds else f" (served by `{lab.get('teacher', '-')}`; the earlier labels' settings name "
                                    f"`{lab.get('existing_teacher', '-')}`)")
        lines += [f"*The two labelings of the same pairs:* of the {_n(ag['pairs'])} earlier labeled pairs labeled again"
                  f"{served}, the reasonable-consideration answer was the same for "
                  f"{q['agreement']:.1%} of the pairs (Cohen's kappa {q['kappa']:.2f}; yes for {_n(q.get('yes_first'))} "
                  f"of the {_n(ag['pairs'])} the first time and {_n(q.get('yes_second'))} the second), and the 0-6 score "
                  f"the same for {ag['same_score']:.1%} (mean change {ag['mean_score_difference']:+.2f}).", ""]
    if builds:
        lines += _builds_results(builds)
    return lines


def _rankers_key(r) -> str:
    m = r["metrics"]
    ret = m.get("retrieval") or {}
    table, top, k_map = ret.get("table") or {}, ret.get("top"), ret.get("map_k")
    names = m.get("rankers") or []
    if len(names) != 4:
        return ""
    a, b, _, d = names

    def cell(workflow, ranker, metric):
        v = ((table.get(f"{workflow}/{ranker}") or {}).get(metric) or {}).get("mean")
        return _v(v)

    parts = []
    for workflow, query in (("patient_centric", "sampled timepoints"), ("trial_centric", "sampled cohort-years")):
        n = (table.get(f"{workflow}/{b}") or {}).get("queries")
        if n:
            parts.append(f"{WORKFLOW_TEXT[workflow].lower()} ({n:,} {query}) P@{top} {cell(workflow, a, f'p_at_{top}')} "
                         f"/ {cell(workflow, b, f'p_at_{top}')} / {cell(workflow, d, f'p_at_{top}')} and MAP@{k_map} "
                         f"{cell(workflow, a, 'ap')} / {cell(workflow, b, 'ap')} / {cell(workflow, d, 'ap')}")
    return ("Ranking against the teacher's reasonable-consideration answers, base EmbeddingGemma 2 / TrialSpace / "
            "TrialSpace re-ranked by MatchEval's composite: " + "; ".join(parts) + ".")


def _rankers_caveat(r, builds=None) -> str:
    from .report import sec

    m = r["metrics"]
    lab, ag = m.get("labels") or {}, m.get("agreement") or {}
    q = (ag.get("questions") or {}).get("reasonableness") or {}
    agreed = f"; on {ag['pairs']:,} pairs labeled both ways the reasonable-consideration answers agreed for " \
             f"{q['agreement']:.1%}" if ag.get("pairs") and q.get("agreement") is not None else ""
    if builds:
        bag = (builds["metrics"].get("agreement") or {})

        def share(block):
            v = (((block or {}).get("questions") or {}).get("reasonableness") or {}).get("agreement")
            return "-" if v is None else f"{v:.1%}"

        names = " and ".join(_build_name(b) for b in builds["metrics"].get("builds") or [])
        return (f"- In the four-ranker comparison ({sec('fidelity_ranking')}), the teacher's labels came from two "
                f"quantizations of the teacher model ({names}; counts per label set there), each request served by "
                "whichever server "
                f"had capacity{agreed} ({share(bag.get('same_build'))} when both labels came from the same build, "
                f"{share(bag.get('different_build'))} when from different builds). Relevance is pooled over the four "
                "rankers' lists, so R and MAP count only the relevant candidates some ranker found, not every "
                "relevant cohort or patient.")
    return (f"- In the four-ranker comparison ({sec('fidelity_ranking')}), the labels of the pairs only "
            "EmbeddingGemma 2 found were "
            f"served by `{lab.get('teacher', '-')}`, those of TrialSpace's candidates by the earlier labeling (its "
            f"settings name `{lab.get('existing_teacher', '-')}`; see also the run note on serving){agreed}. "
            "Relevance is pooled over the four rankers' lists, so R and MAP count only the relevant candidates some "
            "ranker found, not every relevant cohort or patient.")


# ------------------------------------------------------------------------------------------------- key results


def key_results(ctx) -> list[str]:
    f = ctx.get("fidelity") or {}
    parts = []
    t, g, w = f.get(FIDELITY_TRIALS), f.get(FIDELITY_GUIDELINES), f.get("workup_adapter")

    from .report import _n, sec

    def cell(block, key):
        return (((block or {}).get("metrics") or {}).get("decision") or {}).get("pooled", {}).get(key, {})

    def auroc(block, key):
        return _val(cell(block, key).get("auroc"))

    if t:
        parts.append(f"MatchEval's reasonable-consideration AUROC {auroc(t, 'reasonableness')} on "
                     f"{_n(cell(t, 'reasonableness').get('n'))} labeled trial candidate pairs (per-criterion: "
                     f"{auroc(t, 'criterion (all lines)')} on {_n(cell(t, 'criterion (all lines)').get('n'))} "
                     "sampled criteria lines)")
    if g:
        parts.append(f"{auroc(g, 'reasonableness')} on {_n(cell(g, 'reasonableness').get('n'))} labeled "
                     "(timepoint, NCCN space) pairs")
    if w:
        ev = {m.get("adapter") is not None: m for m in w["evaluations"]}
        if True in ev:
            base = f" ({_v(ev[False]['per_question']['auroc'])} without it)" if False in ev else ""
            parts.append(f"the workup adapter's AUROC {_v(ev[True]['per_question']['auroc'])}{base} on "
                         f"{_n(ev[True]['per_question'].get('n'))} (note part, item) questions")
    if not parts:
        return []
    line = ("- **Distillation fidelity: the trained models against their teacher on this study's patients** "
            f"({sec('fidelity')}): " + "; ".join(parts) + ".")
    r = f.get(FIDELITY_RANKERS)
    if r:
        line += " " + _rankers_key(r)
    elif t:
        table = ((t["metrics"].get("retrieval") or {}).get("table") or {})
        a, b = (table.get("patient_centric/trialspace_round2") or {}), \
            (table.get("patient_centric/trialspace_round2_composite") or {})
        if a and b:
            line += (f" Re-ranking by the composite raised the teacher's precision at 20 from "
                     f"{_v(a['precision_at_top']['mean'])} to {_v(b['precision_at_top']['mean'])} (patient-centric "
                     f"trial lists: the mean over {a.get('queries', '-'):,} sampled timepoints of the share of each "
                     "one's top 20 cohorts the teacher calls a reasonable consideration).")
    return [line]


def caveats(ctx) -> list[str]:
    f = ctx.get("fidelity")
    if not f:
        return []
    out = ["- Distillation fidelity is agreement with the teacher language model, one model's reading of the "
           "summaries and notes, not accuracy against clinicians; where the teacher errs, a faithful model errs "
           "with it."]
    if f.get(FIDELITY_RANKERS):
        out.append(_rankers_caveat(f[FIDELITY_RANKERS], f.get(LABEL_BUILDS)))
    return out
