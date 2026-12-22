# Decision-Model Workup Checks

`matchminer_ai.patients.workup_decision` checks a guideline space's `diagnostic_workup` items against a patient's
notes with a small decision model instead of an LLM. The model is the base
[`LiquidAI/d1-2B`](https://huggingface.co/LiquidAI/d1-2B) (LFM Open License v1.0), a System One model that reads a
*state* and any number of named questions and answers them all from one forward pass, without generating text. It
runs in the calling process (on a GPU by default), so no patient text leaves it.

It is not the published match model (`decision_model`, MatchEval-1226). That model is d1-2B fine-tuned on the seven
match question families, and workup review is a different task. Workup checks have their own configuration section,
`workup_decision_model` (see [Configuration](../reference/configuration.md#workup_decision_model)).

## How a patient is checked

1. **Excerpts.** The notes, oldest first, are cut into excerpts of at most `chunk_tokens` tokens (16,384 by default;
   the model card says answers get less reliable past about 64K tokens of state). A long note is split with
   `chunk_overlap` tokens of overlap. Each excerpt is one state: a short header, then each note's bracketed header
   (its number, date and type) and its verbatim text.
2. **Every item at once, over every excerpt.** Three questions per workup item are read in one pass over each
   excerpt, `set_size` at a time after the state:
    - *done*: do the notes document that the step was performed, resulted, completed or given? Ordered, planned,
      recommended or discussed does not count. P(yes).
    - *planned*: was it ordered, scheduled, planned, recommended or referred? P(yes).
    - *quote*: which words document it being done? A span read from the excerpt.
3. **Applicability**, from the patient summary and the guideline population: does the step apply to this patient?
   P(yes), one question per item over the summary. Without a summary it is not assessed and every item is taken to
   apply.
4. **Advice against**, from the item's own text: does the recommendation advise against the step? P(yes), one
   question per distinct item.
5. **Combined.** An item's P(done) and P(planned) are their highest over the excerpts. Its evidence is the span read
   from the excerpt with the highest P(done), mapped back to its note and character offsets, so a reviewer can open
   the exact passage.

The states and questions are prompt files (`prompts/decision.workup.*.txt`); their digest is part of each result's
metadata (`prompts_sha256`).

## Results

Results use the extraction checks' vocabulary, so [population reports](../user-guide/population-workup.md) and
[anchored concordance](../user-guide/population-concordance.md) treat them as they treat compiled queries:

| Status | When | Reason |
| --- | --- | --- |
| `not_applicable` | P(applies) < `cutoffs.not_applicable` (applicability `not_applicable`) | `documented_not_applicable` |
| `met` | P(done) ≥ `cutoffs.met` | `documented` |
| `done_not_recommended` | P(done) ≥ `cutoffs.met` for a step the guideline advises against | `documented_not_recommended` |
| `not_met` | P(done) < `cutoffs.not_met` | `planned_only` when P(planned) ≥ `cutoffs.planned`, else `not_documented` |
| `unknown` | P(done) between the two cutoffs | `uncertain_probability` |

Applicability is `applies` at P(applies) ≥ `cutoffs.applies` and `uncertain` between the applicability cutoffs (a
met or not-met result with uncertain applicability counts as unknown in concordance). Each assessment also carries
`probabilities` (`done`, `planned`, `applies`, `recommends_against`), `recommends_against`, `bottom_line`,
`evidence` (note number in the order supplied, note id, date, type, the quote and its offsets) and `limitations`.

The default cutoffs are zero-shot guesses. The model card asks for thresholds calibrated on data from one's own
use: compare results with reviewed ones, then set `cutoffs` in the configuration.

## Use

```python
from matchminer_ai import load_default_preset
from matchminer_ai.patients import review_patient_workup_with_decision_model, review_workups_with_decision_model

config = load_default_preset()
review = review_patient_workup_with_decision_model(
    notes,                                   # raw text, or one patient's notes (note_text, note_date, note_type, note_id)
    space["diagnostic_workup"],
    config=config,
    patient_summary=summary,                 # for applicability
    population_context=space["cohort_key_criteria"],
)

# Many patients batched on the model: [{"patient_id", "review"}], and the run's metadata
patients, metadata = review_workups_with_decision_model(
    [{"patient_id": pid, "notes": frame, "summary": text} for pid, frame, text in rows],
    space["diagnostic_workup"], config=config, population_context=space["cohort_key_criteria"],
)
```

- **Cohorts:** `matchminer_ai.population.review_population_workup_with_decision_model(cohort, config=config)` reviews
  a `PatientCohort` and returns it with a report (`method: decision_model`, the extraction aggregate, and the run's
  `decision_model` metadata).
- **Anchored concordance:** `assess_concordance(..., method="decision_model")`, or
  `python -m matchminer_ai.population.review assess --method decision_model --device cuda`.
- **Dashboard:** "Decision model (local, no LLM)" in the Patient-centric Guidelines view and in Guideline concordance
  reporting. It runs on the app's own device and needs no model connection.

## Cost and limits

- **Compute:** each excerpt is read once per `set_size` questions (three questions per item), and requests are
  batched (`batch_size`, `token_budget`). Memory is that of the match model: about 4 GB of weights plus the
  activations of one `token_budget`.
- **What it can miss:** a 2B model reads well but reasons little. Steps documented only by their results (a lab value
  with no test name), conditions that need clinical inference, and counseling implied rather than stated are likely
  misses. P(done) is the highest over the excerpts, so a patient with many notes has more chances of a false
  positive.
- **Self-check:** like the match model, the checkpoint loads through `matching.decision_model.load_decision_model`.
  The canary file holds d1-2B's answers at the pinned revision, so a library change that moves them stops the load
  (`self_check: error`).
- **Research use only.** A result is a review aid for a clinician, not a determination; not documented does not mean
  not done.

::: matchminer_ai.patients.workup_decision
    options:
      members:
        - review_patient_workup_with_decision_model
        - review_workups_with_decision_model
        - workup_decision_settings
        - excerpts
