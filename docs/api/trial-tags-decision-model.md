# Trial Screening and Criteria Tags with the Decision Model

`matchminer_ai.trials.decision_tags` answers the questions of two LLM steps of cohort extraction with the decision
model instead, as probabilities read in one forward pass and with no LLM:

| Step | LLM step | Question (yes means) |
| --- | --- | --- |
| Screen | `screen_trials` (`trial.cohorts.screen.user.txt`) | the trial evaluates a cancer treatment |
| Criteria tags | `remove_boilerplate_criteria` (`trial.cohorts.deboilerplate.user.txt`) | a criteria line is an exclusion criterion (else inclusion); a line is boilerplate (else a key criterion) |

```python
from matchminer_ai import load_default_preset
from matchminer_ai.trials.decision_tags import screen_trials_with_decision_model, tag_criteria_with_decision_model

config = load_default_preset()
config.raw["trial_tags_decision_model"].update(adapter="ksg-dfci/MatchEval-TrialTags-LoRA-1226",
                                               adapter_revision="<commit>")
screened, metadata = screen_trials_with_decision_model([trial_text], config=config)
tagged, metadata = tag_criteria_with_decision_model([(cohort_name, eligibility_criteria)], config=config)
# screened[0]: p_cancer_treatment_trial, cancer_treatment_trial ("yes" | "no")
# tagged[0]: one dict per line: number, heading, text, p_exclusion, p_boilerplate, criterion_type, boilerplate
```

## States and questions

- **Screen:** one state per trial document (a ClinicalTrials.gov listing as `ctgov_trial_text` builds it: title,
  brief summary and eligibility criteria; or a protocol's text) with one question, a condensed form of the LLM
  screen's rules (`decision.trial_screen.state.txt`, `decision.trial_screen.question.txt`).
- **Criteria tags:** one state per cohort: its name and its lines (`split_criteria`) numbered as the LLM step shows
  them (`number_criteria`), after the definitions of inclusion/exclusion and boilerplate
  (`decision.criteria_tags.state.txt`); two short questions per line, naming it by number and text
  (`decision.criteria_tags.exclusion.txt`, `decision.criteria_tags.boilerplate.txt`).

`prompts_digest()` hashes these texts; results record it with the model, the adapter and the cutoffs.

## Settings

The `trial_tags_decision_model` preset section: `model_name`/`revision` (MatchEval-1226, pinned), `adapter`/
`adapter_revision` (a local adapter directory, or a Hub repository pinned to a commit; the adapter is merged into a
private copy of the model, so match scoring is unchanged), `device`, `dtype`, `token_budget`, `batch_size` and the
`cutoffs` (`cancer_treatment_trial`, `exclusion`, `boilerplate`; P(yes) at or above each cutoff reads as yes).
Without an adapter the questions are asked zero-shot, which MatchEval was not trained for.

## Training

`python -m matchminer_ai.training.trial_tags prepare|train|evaluate` trains the adapter from the synthetic training
run's own LLM answers (Nemotron 3.5 Super): the screen of every ClinicalTrials.gov listing the ctgov rule kept, and
the per-line tags of every merged cohort of the 5,000 sampled trials (from their synthetic protocols and listings),
with the run's trial-level train/validation/test split. The LoRA training is shared with the note-by-note adapter
(`training.decision_lora`). See the adapter's model card for the data, method and metrics.

Research use only: the answers are screening signals for human review, as the LLM steps' are.
