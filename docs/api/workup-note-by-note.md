# Note-by-Note Workup Checks

`matchminer_ai.patients.workup_notes` answers "was this guideline workup step done?" by asking every note on its own,
one workup item at a time, and combining the patient-level answer in code. Two engines ask the same question: an LLM
(workup method `note_llm`) or a decision model (workup method `note_decision_model`).

```python
from matchminer_ai.patients import review_patient_workup_note_by_note

review = review_patient_workup_note_by_note(notes, space["diagnostic_workup"], engine="llm", config=config)
for item in review["assessments"]:
    item["status"], item["bottom_line"], item["note_by_note"]
```

`notes` is raw text or a single-patient DataFrame with `note_text` and optional `note_date`, `note_type` and `note_id`.
Notes are numbered in the order supplied and read oldest first. A note longer than `max_note_chars` is read in parts
that overlap by `note_overlap_chars`; a note's answer is its parts' (yes when any part says yes, or the parts' highest
probability). `review_workups_note_by_note` reviews many patients at once.

## LLM

One request per item and note (prompts `patient.workup_note.system.txt` and `patient.workup_note.user.txt`): the
note's header (number, date, type) and its text, then the item's name and details. With the note first, a server with
prefix caching can reuse a note across its items. The model answers one JSON object,
`explanation` (quoting the words that document the step when it was done) and `done` (`yes` or `no`), decoded under
`ANSWER_SCHEMA` on remote backends and always validated; an invalid answer is asked again with the validation error,
up to `max_attempts`.

Done means the note documents the step as performed, resulted, completed or given, including a result it reports and
a mention that it was done earlier in the patient's history. Ordered, scheduled, planned, recommended, declined,
discussed or pending does not count, nor does a different test that only shares a word with the step. A step that
requires several tests is done in a note only when that note documents all of them.

Per item, in code: the notes that say yes, the notes answered and their proportion. The item is documented as done
(`met`) when at least `min_yes_notes` notes say yes, not documented (`not_met`) when every note was answered and fewer
did, and `unknown` when some notes could not be read and none said yes. The yes notes keep their explanations as the
item's evidence.

Requests stay `max_concurrent_requests` in flight. The cost grows with notes times items: a patient with 200 notes and
8 items is 1,600 requests.

## Decision model

Each note is one state (`decision.workup_note.state.txt`) with one yes/no question per item
(`decision.workup_note.done.txt`), all read in one pass, giving P(yes) per item and note. The default is
[MatchEval-1226](https://huggingface.co/ksg-dfci/MatchEval-1226) with the LoRA adapter
[MatchEval-Guideline-LoRA-1226](https://huggingface.co/ksg-dfci/MatchEval-Guideline-LoRA-1226), trained by
`training.workup_notes` (`adapter: null` reads with `model_name` alone). The adapter is merged into a
private copy of `model_name`, so a copy of the same checkpoint used for match scoring is never changed, and the base
checkpoint is self-checked first.

Per item, in code: the highest P(done) over the notes and which note gave it (the item's evidence when documented), and
the distribution: mean, median and 90th percentile, the notes at or above the cutoff, a 10-bin histogram and each
note's P(done) (`keep_per_note`; otherwise the five highest notes). The item is documented as done at `cutoffs.done`
or above, not documented below `cutoffs.not_done`, and `unknown` between them (no band by default: both are 0.5).

## Results

Each assessment carries the extraction checks' fields (`status`, `applicability`, `reason`, `bottom_line`,
`evidence`, `limitations`), so population reports and concordance treat these methods like the others, plus the
combined `note_by_note` block. Applicability is not assessed: every item is taken to apply.

With the LLM, every note goes to the configured endpoint, which must be approved for the notes' sensitivity. The
decision model runs in this process. Nothing is written to disk.

## Training an adapter

`python -m matchminer_ai.training.workup_notes` builds labels and trains a LoRA adapter for the decision model:

1. `pairs`: a seeded sample of synthetic patients per split, each paired with its nearest guideline space by
   TrialSpace; the items are the space's own workup items, then other distinct items of the same catalog, up to
   `--max-items`.
2. `label`: the LLM engine above, with this module's own prompt and schema, for every item and note unit; answers and
   the model's reasoning are appended as they settle, and a rerun asks only the unanswered questions.
3. `prepare`: one example per note unit, its state and questions rendered with the decision model's own text.
4. `train`: a LoRA adapter on the decision model (default the published MatchEval-1226), with the decision-model
   training's packing and answer-slot loss.
5. `evaluate`: AUROC, average precision and agreement against the labels, per question and per patient item.

The labels come from an LLM on synthetic notes; an adapter trained on them has not been evaluated against clinicians'
judgments.

::: matchminer_ai.patients.workup_notes.review_patient_workup_note_by_note

::: matchminer_ai.patients.workup_notes.review_workups_note_by_note
