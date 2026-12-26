"""The analysis report's distillation-fidelity sections (v10): their methods (4.7) and results (8.11).

User, 2026-12-26: "can we please add all the distillation fidelity evals to the report?"

Inputs (read only), each used when present and built on this run's current stages:

- the ``fidelity_trials`` and ``fidelity_guidelines`` stages' ``metrics/metrics.json`` and receipts (MatchEval and
  TrialSpace's rankings against the teacher's labels of this run's candidates; ``fidelity.py``);
- the workup adapter evaluation in the ``workup`` stage's ``label_data/`` (``metrics_<tag>.json``, written by
  ``training.workup_notes evaluate`` on the workup stage's own LLM labels: MatchEval with no adapter and with the workup
  adapter, question by question).

The guideline checks by MatchEval and its adapters against the LLM checks (also distillation fidelity: the adapters
were trained on the LLM check's answers) are reported with the guideline outcomes (``guideline_report``, 8.10).
Every function returns no lines when its inputs are absent.
"""

from __future__ import annotations

import json

from .common import FIDELITY_GUIDELINES, FIDELITY_TRIALS, WORKUP, stage_dir

FIDELITY_STAGES = (FIDELITY_TRIALS, FIDELITY_GUIDELINES)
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
RANKER_TEXT = {"trialspace_round2": "TrialSpace (similarity)",
               "trialspace_round2_composite": "TrialSpace, re-ranked by the composite"}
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


# ------------------------------------------------------------------------------------------------- section 4.7


def methods(ctx) -> list[str]:
    from .report import _n

    f = ctx.get("fidelity") or {}
    trials, spaces, workup = f.get(FIDELITY_TRIALS), f.get(FIDELITY_GUIDELINES), f.get("workup_adapter")
    if not (trials or spaces or workup):
        return []
    any_stage = trials or spaces
    ident = any_stage["identity"] if any_stage else {}
    lines = ["### 4.7 Distillation fidelity: the trained models against their teacher", "",
             "MatchEval and its adapters were trained on a teacher language model's answers about synthetic patients "
             "(section 4.6). Distillation fidelity asks how closely they reproduce the same teacher's answers on this "
             "run's real patients: the teacher labeled a sample of the pipeline's own candidates, and the models' "
             "probabilities were compared with those labels. The teacher is one model's reading of the summaries, not "
             "a clinician reference, so these numbers measure agreement with the teacher, not accuracy.", ""]
    if any_stage:
        lines.append(f"- **Sample:** {_n(ident.get('patients'))} patients, one seeded timepoint each (seed "
                     f"{ident.get('seed', '-')}) among the timepoints with a summary. The same timepoints serve trial "
                     "matching and guideline-space matching.")
        lines.append(f"- **Teacher:** `{ident.get('teacher', '-')}` through the training pipeline's labeler and label "
                     "contracts: the same prompts and answer schema that labeled the training data; one request per "
                     "candidate pair answers the five match questions, and one request per sampled criteria line "
                     "answers that line.")
    if trials:
        ti, tc = trials["identity"], trials["content"]
        lines.append(
            f"- **Trial matching** (stage `fidelity_trials`): *patient-centric*, each sampled timepoint's top "
            f"{_n(ti.get('candidates'))} cohorts open that day by TrialSpace similarity (as the matching stage ranks "
            f"them); *trial-centric*, {_n(ti.get('trial_queries'))} seeded (cohort, calendar year) queries among the "
            f"{_n(tc.get('cohort_years_available'))} with a qualifying patient, each with its top "
            f"{_n(ti.get('candidates'))} qualifying patients (section 4.4). The trials sampled to generate the "
            f"training data are not in the cohort table. {_n(tc.get('labeled_pairs'))} candidate pairs got the "
            f"teacher's five match answers. {_n(tc.get('criteria_lines_scored'))} criteria lines got the "
            "per-criterion answer (yes = the patient does not clearly fail the line): the lines of composite-ranked "
            "top-20 pairs in a seeded order, every checkable line of a sampled pair, half patient-centric and half "
            f"trial-centric ({_n(tc.get('criteria_lines_of_reasonable_pairs'))} of them from pairs MatchEval calls "
            "reasonable, the pairs the matching stage checks line by line).")
    if spaces:
        si, sc = spaces["identity"], spaces["content"]
        lines.append(f"- **Guideline-space matching** (stage `fidelity_guidelines`): the same timepoints' top "
                     f"{_n(si.get('candidates'))} NCCN spaces by TrialSpace similarity (section 4.5), "
                     f"{_n(sc.get('labeled_pairs'))} pairs ({_n(sc.get('spaces'))} distinct spaces), each with the "
                     "teacher's five match answers.")
    if any_stage:
        lines += ["- **Rankers:** *TrialSpace* orders candidates by similarity; *re-ranked by the composite* orders "
                  "the same candidates by MatchEval's composite match score, as the app ranks them. Trial lists are "
                  "each ranker's top 20; guideline-space lists their top 1 (the space the pipeline uses) and top 5.",
                  "- **Retrieval metrics:** *precision at k*, the share of a list's top k candidates the teacher calls "
                  "a reasonable consideration, averaged over queries; and the *mean teacher score* 0-6 of those "
                  "candidates (0 unless reasonable, else 1 + cancer type + burden + treatment history + 2 x "
                  "biomarker, the teacher's own answers). 95% CIs by cluster bootstrap (patient-centric queries "
                  "clustered by patient, trial-centric by trial), and the paired difference between the rankers.",
                  "- **Decision metrics:** for each question, MatchEval's P(yes) against the teacher's yes or no: "
                  "AUROC; the average precision (AUPRC) of the yes class and of the no class (scored by 1 - P(yes); "
                  "for criteria lines the no class is *clearly fails*); Brier score; and expected calibration error "
                  "(ECE) over 10 equal-mass bins of P(yes). 95% CIs by cluster bootstrap over patients (pooled rows) "
                  "or queries (per-workflow rows)."]
    if workup:
        ev = workup["evaluations"]
        m0 = ev[0]
        lab = workup["labels"]
        lines.append(
            f"- **Workup adapter** (the workup stage's own labels): every note part and recommended item the workup "
            f"stage's language model labeled (section 4.5; `{lab.get('model', '-')}`, reasoning effort "
            f"{lab.get('reasoning_effort', '-')}): {_n(m0.get('states'))} note parts, "
            f"{_n(m0['per_question']['n'])} item questions. "
            + " and ".join(f"*{_adapter_name(m)}*" for m in ev)
            + " answered the same questions, one pass per note part. They are compared per question (P(done) for "
            "an item in a note part against the language model's answer for it) and per decision point and item "
            "(the highest P(done) over the item's note parts against the language model's item state), with "
            f"cutoff {m0.get('cutoff', '-')} for agreement, precision and recall.")
    if (ctx.get("summary") or {}).get("labeler_agreement"):
        lines.append("- **The guideline checks by MatchEval** (section 8.10) compare the adapters' item states and "
                     "verdicts with the language model's: distillation fidelity of the adapters too, since they were "
                     "trained on that check's answers.")
    return lines + [""]


# ------------------------------------------------------------------------------------------------- section 8.11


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


def _trial_results(t) -> list[str]:
    from .report import _n, _table

    m, c = t["metrics"], t["content"]
    lines = ["**Trial matching.** "
             f"{_n(c.get('patient_centric_queries'))} patient-centric and {_n(c.get('trial_centric_queries'))} "
             f"trial-centric queries; {_n(c.get('labeled_pairs'))} labeled candidate pairs; "
             f"{_n(c.get('criteria_lines_scored'))} labeled criteria lines.", "",
             "*Retrieval* (the teacher's judgment of each ranker's top 20):", ""]
    lines += _retrieval_table(m.get("retrieval") or {})
    paired = _paired(m.get("retrieval") or {})
    if paired:
        lines += [f"Re-ranked by the composite minus TrialSpace, paired by query: {paired}.", ""]
    dec = m.get("decision") or {}
    if dec.get("pooled"):
        lines += ["*MatchEval against the teacher, every labeled pair* (both workflows pooled; per-criterion rows over "
                  "the sampled lines):", ""]
        lines += _decision_table(dec["pooled"])
        flows = [w for w in WORKFLOW_TEXT if dec.get(w)]
        if flows:
            lines += ["*AUROC by workflow:*", ""]
            lines += _table(["Question", *[f"{WORKFLOW_TEXT[w]} (95% CI)" for w in flows]],
                            [(_question(k), *[_ci((dec[w].get(k) or {}).get("auroc")) for w in flows])
                             for k in dec["pooled"]])
    return lines


def _guideline_results(g) -> list[str]:
    from .report import _n

    m, c = g["metrics"], g["content"]
    lines = [f"**Guideline-space matching.** {_n(c.get('timepoints'))} timepoints, {_n(c.get('labeled_pairs'))} "
             f"labeled pairs. The space the pipeline uses (composite top 1) is one the teacher calls a reasonable "
             f"consideration for {_n(c.get('top_space_teacher_reasonable'))} of {_n(c.get('top_space_labeled'))} "
             "timepoints.", ""]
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


def _workup_results(w) -> list[str]:
    from .report import _n, _table

    rows = []
    for level, title in (("per_question", "Item in a note part"), ("per_patient_item", "Item at a decision point")):
        for m in w["evaluations"]:
            v = m.get(level) or {}
            if not v:
                continue
            rows.append((title, _adapter_name(m), _n(v.get("n")), _v(v["positives"] / v["n"] if v.get("n") else None),
                         _v(v.get("auroc")), _v(v.get("average_precision")), _v(v.get("agreement")),
                         _v(v.get("precision")), _v(v.get("recall"))))
    lines = ["**Workup adapter against the workup stage's language model** (every labeled note part; agreement, "
             f"precision and recall at P(done) >= {w['evaluations'][0].get('cutoff', '-')}):", ""]
    return lines + _table(["Comparison", "Model", "Questions", "LLM done", "AUROC", "Average precision", "Agreement",
                           "Precision", "Recall"], rows)


def results(ctx) -> list[str]:
    f = ctx.get("fidelity") or {}
    if not f:
        return []
    lines = ["### 8.11 Distillation fidelity", "",
             "Agreement of the trained models with their teacher on this run's candidates (section 4.7). AUROC and "
             "the average precisions are threshold-free; the guideline checks by MatchEval against the language "
             "model are in section 8.10.", ""]
    if f.get(FIDELITY_TRIALS):
        lines += _trial_results(f[FIDELITY_TRIALS])
    if f.get(FIDELITY_GUIDELINES):
        lines += _guideline_results(f[FIDELITY_GUIDELINES])
    if f.get("workup_adapter"):
        lines += _workup_results(f["workup_adapter"])
    return lines


# ------------------------------------------------------------------------------------------------- key results


def key_results(ctx) -> list[str]:
    f = ctx.get("fidelity") or {}
    parts = []
    t, g, w = f.get(FIDELITY_TRIALS), f.get(FIDELITY_GUIDELINES), f.get("workup_adapter")

    def auroc(block, key):
        return _val((((block or {}).get("metrics") or {}).get("decision") or {}).get("pooled", {}).get(key, {})
                    .get("auroc"))

    if t:
        parts.append(f"MatchEval's reasonable-consideration AUROC {auroc(t, 'reasonableness')} on trial candidates "
                     f"(per-criterion lines {auroc(t, 'criterion (all lines)')})")
    if g:
        parts.append(f"{auroc(g, 'reasonableness')} on NCCN spaces")
    if w:
        ev = {m.get("adapter") is not None: m for m in w["evaluations"]}
        if True in ev:
            base = f" ({_v(ev[False]['per_question']['auroc'])} without it)" if False in ev else ""
            parts.append(f"the workup adapter's AUROC per note question {_v(ev[True]['per_question']['auroc'])}{base}")
    if not parts:
        return []
    line = "- **Distillation fidelity** (the trained models against their teacher on this run's candidates, section " \
           "8.11): " + "; ".join(parts) + "."
    if t:
        table = ((t["metrics"].get("retrieval") or {}).get("table") or {})
        a, b = (table.get("patient_centric/trialspace_round2") or {}), \
            (table.get("patient_centric/trialspace_round2_composite") or {})
        if a and b:
            line += (f" Re-ranking by the composite raised the teacher's precision at 20 from "
                     f"{_v(a['precision_at_top']['mean'])} to {_v(b['precision_at_top']['mean'])} (patient-centric "
                     "trial lists).")
    return [line]


def caveats(ctx) -> list[str]:
    if not ctx.get("fidelity"):
        return []
    return ["- Distillation fidelity is agreement with the teacher language model, one model's reading of the "
            "summaries and notes, not accuracy against clinicians; where the teacher errs, a faithful model errs "
            "with it."]
