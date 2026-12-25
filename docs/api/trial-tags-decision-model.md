# Trial Screening and Criteria Tags with the Decision Model

`matchminer_ai.trials.decision_tags` answers two questions of LLM steps of cohort extraction with the decision model
instead, as probabilities read in one forward pass and with no LLM:

| Step | LLM step | Question (yes means) |
| --- | --- | --- |
| Screen | `screen_trials` (`trial.cohorts.screen.user.txt`) | the trial evaluates a cancer treatment |
| Key or boilerplate | `remove_boilerplate_criteria` (`trial.cohorts.deboilerplate.user.txt`) | a criteria line is boilerplate (else a key criterion) |

The LLM step also tags each line inclusion or exclusion; that tag is not asked here, since a line's
"Inclusion criteria:" or "Exclusion criteria:" heading gives it (`cohort_boilerplate.heading_type`).

```python
from matchminer_ai import load_default_preset
from matchminer_ai.trials.decision_tags import screen_trials_with_decision_model, tag_criteria_with_decision_model

config = load_default_preset()  # MatchEval-1226 + ksg-dfci/MatchEval-TrialTags-LoRA-1226, both pinned
screened, metadata = screen_trials_with_decision_model([trial_text], config=config)
tagged, metadata = tag_criteria_with_decision_model([(cohort_name, eligibility_criteria)], config=config)
# screened[0]: p_cancer_treatment_trial, cancer_treatment_trial ("yes" | "no")
# tagged[0]: one dict per line: number, heading, text, p_boilerplate, boilerplate (True | False)
```

## States and questions

- **Screen:** one state per trial document (a ClinicalTrials.gov listing as `ctgov_trial_text` builds it: title,
  brief summary and eligibility criteria; or a protocol's text) with one question, a condensed form of the LLM
  screen's rules (`decision.trial_screen.state.txt`, `decision.trial_screen.question.txt`).
- **Key or boilerplate:** one state per cohort: its name and its lines (`split_criteria`) numbered as the LLM step
  shows them (`number_criteria`), after the definition of boilerplate (`decision.criteria_tags.state.txt`); one short
  question per line, naming it by number and text (`decision.criteria_tags.boilerplate.txt`).

`prompts_digest()` hashes these texts; results record it with the model, the adapter and the cutoffs.

## Settings

The `trial_tags_decision_model` preset section: `model_name`/`revision` (MatchEval-1226, pinned), `adapter`/
`adapter_revision` (by default the published
[`ksg-dfci/MatchEval-TrialTags-LoRA-1226`](https://huggingface.co/ksg-dfci/MatchEval-TrialTags-LoRA-1226), pinned;
a local adapter directory, or a Hub repository pinned to a commit; the adapter is merged into a private copy of the
model, so match scoring is unchanged), `device`, `dtype`, `token_budget`, `batch_size` and the
`cutoffs` (`cancer_treatment_trial`, `boilerplate`; P(yes) at or above each cutoff reads as yes). Without an adapter
the questions are asked zero-shot, which MatchEval was not trained for.

## Training

`python -m matchminer_ai.training.trial_tags prepare|external|train|evaluate` trains the adapter from the synthetic
training run's own LLM answers (Nemotron 3.5 Super): the screen of every ClinicalTrials.gov listing the ctgov rule
kept, and the per-line boilerplate tags of every merged cohort of the 5,000 sampled trials (from their synthetic
protocols and listings), with the run's trial-level train/validation/test split. `external` adds a test split of
trials neither MatchEval-1226 nor the adapter saw, from the later all-ClinicalTrials.gov extraction. The LoRA training
is shared with the note-by-note adapter (`training.decision_lora`).

Agreement with the teacher's labels (AUROC): on the test split's trials, 0.998 for the screen and 0.993 for
boilerplate; on the external trials, 0.997 and 0.990 (zero-shot MatchEval-1226: 0.74 and 0.69 on the test split). See
the adapter's model card for the data, method and metrics.

Research use only: the answers are screening signals for human review, as the LLM steps' are.
