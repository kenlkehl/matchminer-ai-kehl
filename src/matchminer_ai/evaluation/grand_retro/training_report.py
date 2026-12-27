"""The analysis report's appendix on how the pipeline's trained models were made.

The text describes the 1226 release (TrialSpace-1226, MatchEval-1226 and MatchEval's Guideline and TreatmentCheck
LoRA adapters), from the training runs' receipts (``docs/training``). Every count below is of synthetic or public
data. A run whose matching receipt names other models gets a pointer to ``docs/training`` instead, and an adapter's
step appears only when this run used that adapter. Step 2 links to the training trials' flow diagram when
the run notes name it (``report.run_figures``).
"""

from __future__ import annotations

from .common import MATCHING, SUMMARIES, TREATMENT_DM, WORKUP_DM

TEACHER = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4"
TRIALSPACE = "ksg-dfci/TrialSpace-1226"
MATCHEVAL = "ksg-dfci/MatchEval-1226"
GUIDELINE_ADAPTER = "ksg-dfci/MatchEval-Guideline-LoRA-1226"
TREATMENT_ADAPTER = "ksg-dfci/MatchEval-TreatmentCheck-LoRA-1226"

CTGOV_TERMS = ("cancer, tumor, oncology, lymphoma, leukemia, carcinoma, sarcoma, melanoma, myelodysplastic, "
               "myeloproliferative, myeloma, malignancy")


def _name(identity, key) -> str | None:
    value = (identity.get("models") or {}).get(key)
    return value[0] if isinstance(value, (list, tuple)) and value else None


def adapters_used(ctx) -> dict[str, str]:
    """Published adapter name -> the Hub revision this run used ("" when only its local copy was evaluated)."""
    from .fidelity_report import PUBLISHED_ADAPTERS
    from .report import _identity

    used = {}
    for m in ((ctx.get("fidelity") or {}).get("workup_adapter") or {}).get("evaluations", []):
        name = PUBLISHED_ADAPTERS.get((m.get("model_metadata") or {}).get("adapter_fingerprint"))
        if name:
            used[name] = ""
    for stage in (WORKUP_DM, TREATMENT_DM):
        dm = _identity(ctx, stage).get("decision_model") or {}
        if dm.get("adapter"):
            used[dm["adapter"]] = str(dm.get("adapter_fingerprint") or "")[:8]
    return used


def _adapter_title(name, revision) -> str:
    return f"{name}" + (f", revision {revision}" if revision else "")


def methods(ctx) -> list[str]:
    from .report import _identity, appendix, figure_links, sec

    mi = _identity(ctx, MATCHING)
    if not mi:
        return []
    head = [appendix("training", "How the models were trained"), ""]
    if (_name(mi, "trialspace"), _name(mi, "matcheval")) != (TRIALSPACE, MATCHEVAL):
        return head + [f"This run used {_name(mi, 'trialspace') or '-'} and {_name(mi, 'matcheval') or '-'}; their "
                       "training is described in the repository's docs/training (this report describes the 1226 "
                       "release only).", ""]
    used = adapters_used(ctx)
    models = f"TrialSpace, MatchEval and MatchEval's adapters ({sec('adapters')})" if used else "TrialSpace and MatchEval"
    same = f", which also wrote this study's summaries, {sec('summary')}" if (_identity(ctx, SUMMARIES).get("llm") or {}).get("model") == TEACHER else ""
    figure = figure_links(ctx, "trial_selection")
    diagram = f" Flow diagram of steps 1-2, with every exclusion's count: {figure}." if figure else ""
    lines = head + [
        f"{models} were trained on synthetic data only: no record of any real patient, from this cancer center or "
        f"elsewhere, was used. A language model, the *teacher* ({TEACHER}{same}; some requests were served by its "
        "FP8 build), wrote the synthetic trials and patients and labeled them, and the models were trained to give "
        f"the teacher's answers (distillation; {sec('fidelity')} measures how closely they do on this study's patients). "
        "The language model itself is used as released and was not trained. The steps, in order:",
        "",
        f"1. **Trial pull.** A ClinicalTrials.gov export of 2026-10-15, searched for {CTGOV_TERMS}: 148,056 trials. "
        "Kept: interventional trials of phase early 1 through 4, first posted in 2020 or later (30,167). Removed: the "
        "trials open at this cancer center in 2025-2026, so that this study's trials were not used in training (the "
        f"trial set of {sec('trials')} also leaves out any trial used in training).",
        "2. **Screen and sample.** The teacher read each remaining listing and kept 21,789 cancer treatment trials "
        "(an intervention meant to kill, reduce or control an established cancer; not trials of diagnosis, "
        "screening, supportive care or prevention). 5,000 were sampled at random. They were split about 80/10/10 "
        "(4,033, 493 and 474 trials) into training, validation and test trials for pilot fits; the released models "
        f"were trained on all 5,000.{diagram}",
        "3. **Synthetic protocols.** For each sampled trial the teacher wrote a full sponsor-style protocol, using "
        "the listing as a seed rather than a specification, so that a protocol differs from its listing in wording, "
        "layout and detail. The layout of the eligibility section was one of four, drawn with weights from a survey "
        "of 59 real multi-cohort protocols.",
        "4. **Cohorts and criteria.** From each protocol, and separately from each listing, the teacher extracted the "
        "cohorts in three steps: whether the trial is a cancer treatment trial, the names of its cohorts, then for "
        "each cohort its eligibility criteria copied verbatim. One more request per multi-cohort trial grouped the "
        "cohorts whose criteria are essentially the same, and each group became one cohort. Each criteria line was "
        "then tagged inclusion or exclusion, and key or boilerplate (550,584 lines). The protocols gave 8,789 cohorts "
        "(13,345 before grouping) of 4,978 trials, and the listings 6,474 cohorts: 15,263 cohorts of 4,987 trials "
        "in all.",
        "5. **Synthetic patients.** For each protocol cohort the teacher wrote 10 patients, 5 who meet all of its "
        "criteria and 5 who narrowly miss at least one: 87,890 patients. Each patient is a dated history of events "
        "(diagnoses, systemic therapies, surgeries, radiation, adverse events, progress notes, and imaging, "
        "pathology and NGS reports; 1,852,762 events), and the teacher then wrote the full text of each note and "
        "report: 1,202,492 documents.",
        f"6. **Summaries.** The teacher summarized each synthetic patient's documents serially, as in {sec('summary')}, "
        "into a summary with the Cancer history and Other relevant history sections (with the summary prompt of "
        "November 2026; every record fit one 50,000-token chunk)." + (" The adapters (below) read summaries written "
        "with the prompt of December 2026." if used else ""),
        "7. **Candidate pairs (three rounds).** Each round drew 500 of the trials at random and paired each patient "
        "with their 20 most similar cohorts of those trials by the current TrialSpace (the base model in round 1), "
        "5 more by TF-IDF similarity and 5 at random; each of those cohorts with its 40 most similar patients, plus "
        "5 and 5 likewise; and each patient with the cohorts of their own trial, from protocol and listing. About "
        "3.3 million pairs per round.",
        "8. **Teacher labels.** Three kinds, for every round:",
        f"   - *Match labels:* one request per pair answered the five match questions of {sec('matching')}, each yes or no "
        "with a reason (round 2 reused 555,492 round-1 answers). They give each pair a score from 0 to 6: 0 unless "
        "a reasonable consideration, else 1, plus 1 each for cancer type, burden and treatment history, plus 2 for "
        "biomarker.",
        "   - *Boilerplate labels:* for each distinct combination of a patient's Other relevant history and a "
        "cohort's boilerplate criteria (8.36 million in all), whether the patient clearly fails any of the criteria.",
        "   - *Per-criterion labels:* for a fixed 1% sample of pairs (about 33,000 per round), one request per "
        "criteria line (2.93 million lines in all): does the patient not clearly fail it? These were labeled again "
        "with a revised prompt that adds worked examples of how alternatives, sub-items and branches of a criterion "
        "apply, and MatchEval was trained on the revised labels.",
        "9. **TrialSpace.** Fine-tuned from google/embeddinggemma-2 in two fits: fit 1 from the base model on round "
        "1's pairs, and fit 2 from fit 1 on round 2's; round 3's pairs (found with fit 2) served MatchEval only. "
        "Loss: CoSENT on each pair's 0-6 score (scaled to -1 to 1), plus a multiple-negatives ranking loss over the "
        "pairs scoring at least 1 (other in-batch cohorts as negatives, known matches excluded). One epoch per fit, "
        "learning rate 2e-5 (linear decay after 1% warmup), 768 pairs per step on 8 GPUs, texts cut at 4,096 tokens. "
        f"{TRIALSPACE} is fit 2 (same weights).",
        "10. **MatchEval.** A full fine-tune (not an adapter) of LiquidAI/d1-2B on every teacher label of the three "
        "rounds: 8.49 million match states (a patient-cohort pair with its five questions), 8.36 million "
        "boilerplate states and 85,361 per-criterion states (2.93 million criteria lines): 16.9 million states, "
        "29 billion tokens. Up to 16 questions follow each state and are read with it in one pass (d1's set "
        "attention), giving P(yes) for each; the loss is the cross-entropy of the teacher's yes or no at each "
        "answer, and where rounds disagreed on a pair the later round's label was used. One epoch, learning rate "
        "1e-5 (cosine decay after 3% warmup), 256 states per step on 8 GPUs. No synthetic data was held out from "
        f"{MATCHEVAL} (same weights), so it has no synthetic test result; {sec('fidelity')} compares it with the teacher "
        "on this study's patients."]
    if GUIDELINE_ADAPTER in used:
        lines.append(
            f"11. **Workup adapter ({_adapter_title(GUIDELINE_ADAPTER, used[GUIDELINE_ADAPTER])}).** A LoRA adapter "
            "on MatchEval-1226 for the workup check. Data: 3,398 synthetic patients, each with their nearest NCI PDQ "
            "guideline space by TrialSpace and up to 12 of its workup items (93 PDQ catalogs extracted by the "
            "teacher; PDQ, not the NCCN spaces of this study). The teacher (reasoning effort high) read each "
            "patient's documents in parts of up to 24,000 characters (500 overlapping) and answered, for each item, "
            "whether the part documents it as done: 474,168 answers for 2,998 training patients, the rest for 200 "
            "validation and 200 test patients. LoRA rank 16 (alpha 32, dropout 0.05) on the model's projection "
            "layers (7.0 million trainable parameters), one epoch, learning rate 1e-4, 32 states per step. On the "
            "200 test patients (32,277 answers in 2,774 note parts) it agreed with the teacher on 96.7% of the "
            "answers (AUROC 0.995; MatchEval without the adapter 0.900).")
    if TREATMENT_ADAPTER in used:
        step = 12 if GUIDELINE_ADAPTER in used else 11
        lines.append(
            f"{step}. **Treatment adapter ({_adapter_title(TREATMENT_ADAPTER, used[TREATMENT_ADAPTER])}).** A second "
            "adapter, with the same settings, for the treatment check. Data: 3,500 synthetic patients (3,000 "
            "training, 200 validation and 300 test), each with their nearest PDQ space that lists treatment options "
            "(505 spaces), and up to six proposed treatments per patient (20,656 proposals): one of the space's options, "
            "an altered version of one, an option of a sibling space, an option for another cancer, the patient's own "
            f"treatment from the summary, and a vague phrase. The language-model check of {sec('concordance')} (the "
            "teacher's FP8 build, with an NVFP4 server added during "
            "labeling; reasoning effort high) judged each proposal: 218,790 answers. On the 300 test patients "
            "(1,774 proposals) the adapter's verdict agreed with the check's for 85.5% of the proposals (MatchEval "
            "without the adapter 23.7%), and on a separate synthetic set of 500 patients with NCCN spaces (2,950 "
            "proposals, labeled the same way) for 72.4%.")
    lines += ["", "The cutoffs (0.5) were not tuned on this study's patients, and the composite score's weights are "
              "those of the teacher's 0-6 score (step 8). The trained models are published on Hugging Face "
              f"(ksg-dfci); TrialSpace and MatchEval at the revisions of {sec('matching')}.", ""]
    return lines


def caveats(ctx) -> list[str]:
    """The limitations' line: the adapters were trained with PDQ guideline spaces and are applied here to NCCN spaces."""
    from .report import sec

    used = adapters_used(ctx) if ctx.get("receipts") else {}
    if not used:
        return []
    return [f"- MatchEval's adapters were trained with synthetic patients and NCI PDQ guideline spaces ({sec('training')}); "
            "this study's spaces are NCCN's, so the adapters are used outside the guideline set they were trained "
            "on."]
