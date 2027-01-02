# Guideline Treatment Check with the Decision Model

`matchminer_ai.matching.treatment_check_decision` answers the [guideline treatment check](treatment-check.md) with the
decision model instead of an LLM: is a proposed treatment one of a guideline space's treatment options, and do that
option's own conditions hold for the patient? The answers are probabilities read in one forward pass, with no LLM.

**Version boundary:** this version always asks the binary `on_clinical_trial` target and uses the revised
broad-systemic-category rule. It requires an adapter retrained on the revised labels; the published 1226 adapter
predates that target and is not compatible with this question set. Preparation, training, evaluation and inference all
use the same complete question set.

```python
from matchminer_ai import load_default_preset
from matchminer_ai.matching.treatment_check_decision import check_proposed_treatments_with_decision_model

config = load_default_preset()
config.raw["treatment_check_decision_model"].update(
    adapter="/path/to/retrained-adapter", adapter_revision=None)  # or a Hub adapter pinned to a commit
results, metadata = check_proposed_treatments_with_decision_model(
    [{"space": space, "proposal": "FOLFOX + bev", "patient_summary": summary}], config=config)
# results[0]: verdict, headline, proposal_too_vague, on_clinical_trial, p_too_vague, p_on_clinical_trial, matches
# (index, option, fit, conditions and the P(yes) behind them), scores (every question's P(yes))
```

## State and questions

One state per check: a condensed form of the LLM check's rules, then the space's source, name and population, its
numbered options with their categories and conditions (the LLM check's own layout), the patient summary and the
proposal (`decision.treatment_check.state.txt`). Its questions:

| Question | Yes means |
| --- | --- |
| `vague` | the proposal names no drug, regimen, drug class or type of local treatment |
| `on_clinical_trial` | the proposal names a treatment and explicitly says it is given, administered or received on a clinical trial |
| `same_<n>` | the proposal is option n, or one of the choices it allows |
| `partial_<n>` | with no option the same, the proposal partly matches option n, as one of the closest |
| `met_<n>` | option n matches, and the summary shows its own conditions hold (or it states none) |
| `not_met_<n>` | option n matches, and the summary shows one of its conditions does not hold |

The answers become the LLM check's answer shape: the options read as the same (or, with none the same, those read as
partly matching), each with conditions `met`, `not_met` or `unclear`. A positive trial answer forces `listed` while
ordinary matches and conditions remain reported. The verdict otherwise comes from the LLM check's own rules
(`treatment_verdict`). `prompts_digest()` hashes the texts; results record it with the model, the adapter and the
cutoffs.

## Settings

The `treatment_check_decision_model` preset section: `model_name`/`revision` (MatchEval-1226, pinned), `adapter`/
`adapter_revision` (the published [ksg-dfci/MatchEval-TreatmentCheck-LoRA-1226](https://huggingface.co/ksg-dfci/MatchEval-TreatmentCheck-LoRA-1226), pinned; `null` asks the questions
zero-shot; a local adapter directory, or a Hub repository pinned to a commit; the adapter is merged into a private copy of the model, so match scoring is unchanged), `device`, `dtype`,
`token_budget`, `batch_size` and the `cutoffs` (`vague`, `on_clinical_trial`, `same`, `partial`, `met`, `not_met`;
P(yes) at or above each reads as yes). Configure `adapter`/`adapter_revision` to the retrained adapter before using
this version. Without an adapter the questions are asked zero-shot, which MatchEval was not trained for.

## In the dashboard

The Treatment tab of Patient-centric Guidelines runs it when the session's **Checks with** toggle is on
**MatchEval + adapter** (the default; `POST /api/guidelines/treatment-check` with `method: "decision_model"`), as a
job on the app's decision-model device, with the preset section plus the site config's
`dashboard.<mode>.treatment_check_decision_model` (`enabled: false` turns it off). The result is the one above with
`engine: "decision_model"` and `model` (model, revision, adapter, adapter fingerprint, cutoffs); see the
[dashboard](../apps/dashboard.md#guideline-checks-matcheval-or-llm).

## Training

`python -m matchminer_ai.training.treatment_check pairs|proposals|extend|label|prepare|train|evaluate` trains the adapter:

- **Pairs:** synthetic patients sampled per split (the synthetic run's patient split), each with the nearest NCI PDQ
  guideline space that lists treatment options (TrialSpace cosine between the summary and the spaces' cohort-style
  key criteria). Given pairs (`--pairs-file`) make an evaluation set on another guideline source.
- **Proposals:** six per pair: two of the space's own options (one changed on purpose: a drug added, left out or
  replaced, or another form of local treatment), an option of another space of the same guideline summary, an option
  of another cancer's guideline, the treatment the patient's summary names, and a broad or vague phrase. It also adds
  deterministic trial-administered, trial-negative and systemic-category cases when the space has a suitable option.
  The LLM rewrites the options as an oncologist might type them (`treatment_check.proposal_rewrite.txt`) and reads the
  summary's treatment (`treatment_check.proposal_from_summary.txt`). `extend` adds the rule cases to an existing
  pair/proposal set without copying its old labels.
- **Labels:** the package's own LLM check of every proposal (`check_proposed_treatments_with_llm`).
- **Examples:** each labeled proposal's state with every question, as the check asks them, and the loss on the ones
  its answer settles (`answer_labels`): `vague`, `on_clinical_trial` and `same_<n>` always; `partial_<n>` only when no
  option is the same (the LLM reports partial matches only then); `met_<n>` and `not_met_<n>` only for matched options.
  Every example therefore has a yes/no trial label. Questions answered together see each other, so asking only the
  settled ones would give the answer away. Preparation rejects label files that predate `on_clinical_trial`.
- **Training and evaluation:** the shared LoRA training (`training.decision_lora`); evaluation reports each question
  family's AUROC, average precision and agreement, and the verdict's agreement with the teacher's, overall and per
  proposal kind.

**Published adapter** ([card](https://huggingface.co/ksg-dfci/MatchEval-TreatmentCheck-LoRA-1226)): these historical
metrics describe the previous question set, not the revised trial target. It was trained on PDQ and evaluated on NCCN
spaces (agreement with the teacher, cutoffs 0.5): verdict agreement 0.72 with synthetic patients and 0.75 with real
patients, against 0.37 and 0.33 for base d1-2B zero-shot; which option a proposal is reads well (AUROC 0.99), its
conditions less so (`not_met` recall about 0.47). The retrained adapter needs fresh metrics, including trial-target
performance and verdict agreement.

Research use only: the verdict compares a proposal with the listed options only. It does not judge whether a
treatment is good care, and it is a screening signal for review.

::: matchminer_ai.matching.treatment_check_decision.check_proposed_treatments_with_decision_model
