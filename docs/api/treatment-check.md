# Guideline Treatment Check

`matchminer_ai.matching.treatment_check` asks an LLM whether a proposed treatment is one of a guideline space's
treatment options. A space is one population of a guideline catalog (NCCN Guidelines, NCI PDQ or DFCI Pathways), with
the options its source lists. The check compares the proposal with those options only. It does not judge whether the
treatment is good care, and it does not add options from the model's own knowledge.

```python
from matchminer_ai.matching import check_proposed_treatment_with_llm

result = check_proposed_treatment_with_llm(space, "carboplatin, pemetrexed and pembrolizumab",
                                           patient_summary=summary, config=config)
result["verdict"], result["headline"], result["matches"]
```

## The request

One request per check (prompts `guideline.treatment_check.system.txt` and `guideline.treatment_check.user.txt`)
carries the space's source, name and population, its options numbered with each option's category and conditions,
the patient summary (optional) and the proposal (at most 2,000 characters). The model:

1. **Reads the proposal** into its drugs (generic names; brand names, abbreviations and regimen acronyms expanded)
   and local treatments. A proposal is too vague only when it names no drug, regimen, drug class or type of local
   treatment at all.
2. **Compares it with each option:** `same` when the proposal is the option or one of the choices it allows (the
   same drugs in any order and under any name; a drug of a class the option names; one of the alternatives it
   offers; a more specific form of its local treatment; a substitution the space lists), or `partial` when it shares
   a main component but adds, leaves out or replaces one, or differs in a dose or schedule the option specifies. An
   open-ended option ("other agents including irinotecan") allows only what it names. Partial matches are returned
   only when no option is the same.
3. **Checks each matched option's own conditions** against the summary: `met`, `not_met`, `unclear` or `none`.
   Conditions that restate the space's population are not checked (the space was chosen for the patient), nor are
   DFCI Pathways' navigation conditions, which define the space itself. Without a summary, conditions are `unclear`.

On a remote backend the answer is decoded under `ANSWER_SCHEMA` (structured outputs), and it is always validated:
option numbers must exist and appear once, a partial match must say what differs, an unclear or unmet condition must
be named, and a proposal that matches an option cannot be too vague. An invalid answer is asked again with the
validation error, up to `max_attempts`.

## The verdict

The verdict comes from the matches, in code:

| Verdict | When |
| --- | --- |
| `listed` | a `same` match whose conditions are met or that has none |
| `listed_conditions_unclear` | `same` matches whose conditions the summary does not settle (none met) |
| `listed_conditions_not_met` | `same` matches only under conditions the summary shows do not hold |
| `off_pathway_only` | every `same` match is a regimen chosen off pathway (DFCI Pathways' `Chosen off pathway`), not a pathway regimen |
| `partly_listed` | only `partial` matches |
| `not_listed` | no option corresponds to the proposal |
| `too_vague` | the proposal names nothing comparable |

`same` matches in other categories decide first, so an on-pathway match outranks an off-pathway one.

## Configuration

Section `guideline_treatment_check`: `structured_outputs`, `max_attempts`, the sampling profile, the reasoning effort
and the model (`local`, `remote`), like the other LLM checks. The dashboard sends it to the browser session's
**Guideline treatment checks** connection when the session's **Checks with** toggle is on LLM
(`POST /api/guidelines/treatment-check` with `method: "llm"`, the default when omitted).

## With the decision model

[The decision-model check](treatment-check-decision-model.md) asks the same questions of the decision model (MatchEval-1226 with a treatment-check LoRA adapter trained on this check's answers), per option, and derives the verdict by the same rules, with no LLM.

## Evaluation

The prompt was developed on a pilot of real NCCN, PDQ and DFCI Pathways spaces with fabricated summaries and
proposals, chosen to probe regimen acronyms, brand names, class and umbrella options, added or missing drugs, dose
differences, option conditions, off-pathway regimens, vague proposals and an instruction inside the proposal, with
Nemotron 3.5 Super and Claude Haiku 5.5. It has not been evaluated against clinicians' judgments.

::: matchminer_ai.matching.treatment_check.check_proposed_treatment_with_llm
