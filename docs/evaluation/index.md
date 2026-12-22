# Evaluations

`matchminer_ai.evaluation` holds the evaluations of the pipeline on real patients. Their inputs and outputs are
clinical data (PHI): they read and write only under the data root's `phi/` tree (or a PHI directory the site config
names, `paths.phi_roots`), create files 600 and directories 700, and log counts only. Run them only where that data is
authorized, with LLM endpoints approved for it (the site config's `endpoints.*`).

Install with the evaluation extra: `uv pip install -e ".[training,evaluation]"`.

| Module | What it does |
| --- | --- |
| `evaluation.retro_cohorts` | Retrospective denominators from an institution's structured EHR extract (its location is the site config's `paths.retro_source_root`): trial-treatment starts and standard-of-care (SOC) treatment starts with their index dates (`pull_denominators`), the SOC trial sample (`sample_soc_trials`), note-level datasets cut before the index date with the event's own trial identifiers masked (`build_note_level_dataset`), and their serial summaries on the site's teacher server (`summarize_retro_cohorts`, `endpoints.teacher.url`). |
| `evaluation.retro_fidelity` | Distillation fidelity on those patients, with the teacher's labels as the reference: P@20 and the mean teacher score of four rankers' top-20 lists (base EmbeddingGemma 2; TrialSpace; TrialSpace reranked by the decision model's P(reasonable); TrialSpace reranked by the app's composite match score), and the decision model's AUROC, AUPRC, Brier score and calibration for every question family, pooled and per ranker. |
| `evaluation.demographics` | Table 1 and fidelity metrics by demographic group for a real fidelity run (the dashboard's PDF export): links the run's patients to the EHR extract's registration and treatment plan tables, and suppresses small cells. |
| `evaluation.dual_judge` | Two frontier LLM judges (Claude Opus through a Databricks AI Gateway and Gemini on Vertex AI; GPT on Azure before 2026-11-23) grade cohort extraction, patient summaries and the decision questions; the user adjudicates disagreements on the dashboard's Benchmarking tab. |
| `evaluation.grand_retro` | Every patient with a clinical note in 2024-2025, at every note day: summaries and extraction records current at each timepoint, new treatment and trial enrollment in the next 30 days, DFCI trials open then (TrialSpace top 30, MatchEval, per-criterion screen), demographic models, and a per-trial, per-year view ([Grand retrospective](grand-retrospective.md)). |
| `evaluation.cohort_lineitems` | One row per cohort for a table of ctgov-style listings, extracted with training's ctgov extractor (`training.trials.extract_ctgov_cohorts`), under the column names the evaluations read. |

## Retrospective fidelity

The stages (`cohorts`, `prepare`, `embed`, `retrieve`, `lists`, `label`, `decide`, `metrics`) are modules of
`evaluation.retro_fidelity`. Each writes a path-free `stage_receipt.json` last and answers `--check` (0 complete, 10
not yet, 20 begun under other settings); the orchestrator runs them in dependency order and resumes:

```bash
python -m matchminer_ai.evaluation.retro_fidelity.run --root <data root>/phi/<evaluation> \
    --trials <denominators>/soc_trial_sample.csv --summaries <denominators>/summaries/soc_validation/summaries \
    --denominator <denominators>/soc_validation/processed_soc_treatments.csv
```

Teacher servers come from the site config (`endpoints.teacher.url`, and optionally `endpoints.secondary_teacher.url`,
reached through `retro_fidelity.teacher_proxy`) or `--teacher-url` / `--secondary-teacher-url`. By default the trial
cohorts are extracted with the training run's frozen programs, so they match training's ctgov cohort tables; with
`--extraction-source SNAPSHOT` they are extracted by a code snapshot (`git archive` with a `commits.json`) instead.
Results go to `metrics.json` and `report.md`; progress to `run_status.json` and `logs/`.
`--extraction-workers N` passes `--workers N` to the extraction job (part of its identity with `--extraction-source`),
so an extraction made with other settings can be linked in.

**Full-denominator mode.** By default the queries are a seeded sample (`--patient-queries 500`, `--cohort-queries
200`). With `--all-queries --comparison-patient-queries N --comparison-cohort-queries M`, every patient and every
cohort is a query: TrialSpace's top K is reranked by the decision model (ranker (c), the full pipeline) and labeled by
the teacher for all of them, and rankers (a) and (b) run only for a seeded comparison subset of N patients and M
cohorts (`corpus/sample.json` `comparison_patient_queries` / `comparison_cohort_queries`, the same draw a default run
with those counts makes). `report.md` then has the ranker comparison ((a), (b), (c), paired differences) over the
comparison queries, a full-pipeline table of (c)'s P@20 and mean score over every query (95% CIs from bootstrapping
persons, or trials for the trial-centric workflow), and the decision-model metrics over every labeled pair, as before.
Its Design section says which queries each table covers. `--no-criteria` (or `--criteria-lines 0`) leaves out
per-criterion checking entirely: no line sample, no teacher labels or decision scores for it, and no per-criterion
rows in the metrics. Without these options a run's stages, identities and outputs are unchanged.

**Rankers.** Every run compares four rankers, each a top-20 list per query (`lists.py`; stages `lists_ab`,
`lists_c`, `lists_d`):

| | Ranker | List |
| --- | --- | --- |
| A | `embeddinggemma2` | base EmbeddingGemma 2, cosine top 20 |
| B | `trialspace_round2` | TrialSpace round 2, cosine top 20 |
| C | `trialspace_round2_decision` | TrialSpace's top K (`--k`, 100) reranked by the decision model's P(reasonable) |
| D | `trialspace_round2_composite` | the same top K reranked by the composite match score, as the app ranks |

D exists because C is not the ordering users see: `score_match_quality` and the dashboard rank pairs by
`match_quality_score` = P(reasonable) x (1 + P(cancer type) + P(burden) + P(treatment history) + 2 P(biomarker)) / 6,
the expected fraction of the teacher's 0-6 score (`matching.rerank`; `lists.py` calls the same formula). C and D
rerank the same candidates, ties by TrialSpace rank, and both read the decision model's match scores, so D needs no
new decision-model work. Each list stage adds the pairs the earlier ones did not have (`union_c_extra.jsonl`,
`union_d_extra.jsonl`), and only those get new teacher labels (`labels/match_d`, `labels/boilerplate_d`); the
boilerplate decisions cover the union of all four (`lists_d/union.jsonl`). D has no per-criterion strata. In
full-denominator mode C and D rank every query and A and B the comparison subset (all of them with `--compare-all`).
`--reuse-run` reuses an earlier run's decision scores and teacher labels for all four, so only new pairs are labeled.
The retrieval tables and paired differences (D-C, D-B, D-A beside B-A, C-B, C-A) include D; the full-pipeline table
over every query stays C's.

**By ranker denominator (metrics v4, 2026-11-26; D since v5).** Besides the merged union of the rankers' top-20 lists,
the metrics stage scores the decision model against the teacher on each ranker's own lists:
`decision.by_ranker.<ranker>` in `metrics.json` (A to D), with `pooled`,
`patient_centric` and `trial_centric` tables of the five match questions and boilerplate (no per-criterion rows), the
union tables' fields and clusters, and `counts`: list rows, unique pairs, pairs with match labels, and the boilerplate
combinations among the ranker's pairs, those scored and those labeled. `report.md` has a section per ranker. A run
with `--no-new-boilerplate` has boilerplate labels only for the combinations an earlier run labeled, so a ranker's
boilerplate rows can cover only part of its combinations; the counts give that coverage. To add D or these tables
to a finished run, run `lists.py d` (and, for D's boilerplate rows, `decide.py boilerplate` over `lists_d/union.jsonl`
with the run's own `--reuse`), label `union_d_extra.jsonl` like `labels/match_c`, move `metrics/` aside and rerun the
metrics stage with `--lists lists_d` and the new label directory beside its receipt's other arguments
(`provenance.argv`).

### Demographics

`evaluation.demographics.run_demographics(run_dir, extract_root)` gives a real fidelity run's Table 1 and its
headline metrics by demographic group, aggregates only, with small cells suppressed (the dashboard's Export results
draws them into the PDF):

- **Linkage.** The run's patients are its corpus's index events. The patients stage's receipt names the denominator
  CSV it read (checked against the receipt's size and mtime stamp), which gives each event's patient, index date (the
  treatment plan's start) and plan. From the extract's `structured_data/` it reads selected columns of `PT_INFO.csv`
  (birth date, sex), `PT_DEMOGRAPHICS.csv` (race, ethnicity) and `TREATMENT_PLAN.csv` (the index plan's ICD-10
  codes). The categories are v22's (`real_eval_code/eval_phi_*/demographics_utils.py`): age at treatment start in
  `<40, 40-49, 50-59, 60-69, 70-79, 80+, Unknown`; race from the derived race (several races: Multiple); ethnicity
  from the Hispanic indicator; sex from the gender, else the sex at birth. Cancer type groups the plan's ICD-10 codes
  by site, a primary cancer code first.
- **Table 1.** A patients column (race, ethnicity and sex; age and cancer type at each patient's first treatment start
  in the eval) and a treatment-starts column (every index event), with the median (IQR) age.
- **By group.** For age group, race, ethnicity and sex: the full pipeline's (ranker (c)) P@20 and mean teacher score
  over the group's patient-centric queries, and the decision model's reasonableness AUROC over the teacher-labeled
  pairs of the group's patients (both workflows pooled), with person-cluster bootstrap 95% intervals. Trial-centric
  queries are cohorts, so trial-centric retrieval is not split by group.
- **Small cells.** Counts of 1 to 10 show as <11 without a percentage; zero shows as 0; totals are exact. Within each
  section of a column, larger counts are also hidden (*), smallest first, until no hidden count can be worked out
  from the total: at least two are hidden, they add up to 11 or more, and their sum has more than one split. A
  group's metrics are hidden (n<11) when it has fewer than 11 patients.
- **Cache.** The unsuppressed aggregates are cached in the run's `reports/demographics.json` (file 600, directory 700,
  inside the run's own PHI directory) and reused while the run's metrics, its denominator file and the three extract
  tables are unchanged; suppression is applied each time the tables are read.

### On synthetic data

A synthetic run shows how the evaluation works without PHI, for the dashboard's synthetic mode. Its patients are one
generator split of the n=5000 run (`test`: the decision model never trained on them), and its cohorts are the run's
ctgov cohorts, both taken from its TrialSpace corpus instead of the extraction, patients and cohort table stages:

```bash
python -m matchminer_ai.evaluation.retro_fidelity.run --root <data root>/no_phi/benchmarks/<evaluation> \
    --synthetic-corpus <n=5000 run>/trialspace/trialspace_corpus --synthetic-split test \
    --patient-queries 100 --cohort-queries 50 --criteria-lines 1000 --embed-device cuda:0,cuda:1 --gpu 0 \
    --no-proxy --teacher-after <files that must exist first>
```

`--embed-device` encodes on GPUs instead of the CPU. `--teacher-after` holds the label jobs until other teacher work
is done (such as builds whose manifests it names). TrialSpace round 2 was fine-tuned on every synthetic patient, the
test split included, so its synthetic retrieval results are optimistic; the run's `design_notes.json` says so. The
real-patient evaluation is the meaningful one.

### Over guideline spaces

`--guideline-catalogs <catalog root>` runs the same evaluation on real patients with guideline spaces in place of
trials: the spaces of the latest complete, audited catalog of each disease, framed as trial cohorts. Each space's
cohort-style key criteria are its cohort text (what TrialSpace and the decision model read), its typed key-criteria
lines are its criteria items, and its guideline edition is its trial, which the trial-centric bootstrap clusters by.
There is no extraction stage and no `--trials`. Guideline spaces state no general exclusions, so the run has no
boilerplate labels, scores or tables (`metrics --boilerplate-labels/--decide-boilerplate` are optional for such a
corpus). The patients come from the same `--summaries` and `--denominator` as a trial run, so they are the same
index events:

```bash
python -m matchminer_ai.evaluation.retro_fidelity.run --root <phi>/<evaluation> \
    --guideline-catalogs <data root>/no_phi/space_paradigms_nccn/<catalog run> \
    --summaries <denominators>/summaries/soc/summaries --denominator <denominators>/processed_soc_treatments.csv \
    --all-queries --compare-all --no-criteria
```

## Dual judge

```bash
python -m matchminer_ai.evaluation.dual_judge.build_items --run-dir RUN ...    # where the data is
python -m matchminer_ai.evaluation.dual_judge.judge_worker --run-dir RUN --judge databricks
python -m matchminer_ai.evaluation.dual_judge.judge_worker --run-dir RUN --judge gemini
python -m matchminer_ai.evaluation.dual_judge.compare --run-dir RUN          # [--judges databricks,gemini]
python -m matchminer_ai.evaluation.dual_judge.metrics --run-dir RUN
```

`compare` compares the two judges whose answers the run holds (while only one has answered, the other is the first
of Databricks and Gemini not taken, and its units wait); name them with `--judges` when a run has more. It queues
disputed and single-judge units for adjudication; `--audit-fraction` also queues a seeded sample of agreed units
(off by default). The judge,
comparison, adjudication and metrics modules need only the package and the standard library (plus `anthropic` and
`databricks-sdk` for the Databricks judge, and `google-auth` for Gemini), so they can run on another machine that can read and write the run
directory. Claude judges only through the Databricks gateway (Claude Opus 5.5): the site config's `databricks.host`
and `databricks.profile`, and `--model` or `databricks.endpoints.opus` for the endpoint name. Runs judged before
2026-11-21 through Vertex keep those answers (`responses/vertex`), which compare and metrics still read. The second
judge is Gemini 4 Neon (`--model`, default `google/gemini-4-neon`) on Vertex's OpenAI-compatible route in the site
config's `vertex.project`, with Application Default Credentials and the answer schema enforced. GPT-6.1 Sol on Azure
(`--judge azure`, the second judge until 2026-11-23) uses `--endpoint` and `--deployment` (or `AZURE_OPENAI_ENDPOINT`
and `AZURE_OPENAI_DEPLOYMENT`) with an Entra token from the Azure CLI (`--az`), refreshed every 30 minutes and on a
401 or 403; a run that holds its answers too compares the pair `--judges` names. `judge_worker --dry-run` prices the remaining
requests without sending any, and `--max-usd` caps a judge's spending. Claude's answers are checked against the schema written in the request; `--structured` also has the gateway enforce it (for answers that break it the same way on every retry), with the request unchanged and the journal row marked. The judge prompts are `prompts/judge.*.txt`.

**Blind tags** (user, 2026-12-07). The pipeline's categorical tags are judged blind, so that a judge (and the
adjudicator) cannot lean toward the answer shown:
- **Extraction line tags:** the lines are shown without their inclusion/exclusion and key/boilerplate tags, and each
  judge tags every line itself under the extractor's step-5 rules (`inclusion_or_exclusion`, `key_or_boilerplate`).
  The two judges' tags are compared with each other; the reference (agreed or adjudicated) scores the extraction's
  own tags in the metrics (wrong key/boilerplate tag, in each direction, and wrong inclusion/exclusion tag). The
  screen, the cohort set, fidelity and missing criteria are still audits of what the extraction produced. Answers
  collected earlier, which audited the shown tags, give no tag units.
- **New treatment reasonable:** the summary's section is left out of the statements shown, and each judge answers its
  question from the notes under the summarizer's rules (`new_treatment_reasonable`: yes, no, or not_applicable
  without the section). That answer is a `new_treatment` unit; metrics report how often the summary's own answer
  differs from the reference, and in which direction.

A synthetic judge run builds its items from a synthetic fidelity run: `build_items --synthetic-notes
<all_synthetic_notes.parquet> --synthetic-summaries <patient_summaries_with_spaces.parquet> --synthetic-prompts
<the prompts of the code snapshot that wrote the summaries> --components summary decision`. The extraction component
needs the extraction stage's per-trial checkpoints, which the n=5000 run did not keep; a ctgov extraction that kept
them (such as the all-ctgov one) can be judged as a real-style build of the extraction component alone, from a folder
laid out as a fidelity run's `extraction/`.

**A run on a fidelity run's ranker lists and newer outputs** (2026-12-05):
- **Decision pairs:** `python -m matchminer_ai.evaluation.dual_judge.pairs --fidelity-dir E --lists E/lists_d
  --output RUN/pairs --pairs 100 --lines-per-pair 5` samples candidate pairs.
  - The strata are workflow x ranker over the four rankers' top-20 lists, with an equal share each.
  - Each pair is judged on its match request, its boilerplate request and 5 seeded criteria lines.
  - Weights estimate over the union of the lists. The metrics resample pairs and add a table per ranker (the pairs
    on its lists).
  - What the fidelity run lacks is labeled and scored into `RUN/teacher/<task>` and `RUN/decide/<task>`. The commands
    are in the module's docstring: `label.py` with `--skip-labeled` and `decide.py` with `--reuse`.
  - `build_items --decision-pairs RUN/pairs` then builds the decision component from them.
- **Cohorts from a code snapshot:** `--extraction-prompts` names the snapshot's prompt folder (a fidelity run made
  with `--extraction-source`). Its hashes are checked against the extraction's manifest and checkpoints.
- **Newer summaries:**
  1. `build_items --list-summary-events FILE` writes the drawn events.
  2. `summarize_retro_cohorts --cohorts soc_validation --events FILE --out DIR` summarizes them with the current
     summarizer (with its New treatment reasonable section).
  3. `build_items --summaries DIR/soc_validation/summaries` judges those summaries. The events are still drawn from
     the evaluation's own summaries.

**OA trials: protocols and their listings** (2026-12-05): `build_items --run-dir RUN --oa-trials <OA trial folder>
--extraction-prompts <prompts> --components extraction --extraction-trials 50` judges a seeded, stratified sample
of OA trials twice, as `<id>-protocol` and `<id>-ctgov` items.
- **Documents:** each judge sees the document as the extractor read it. For a protocol this is the whole protocol
  text, with the same rubric worded for a protocol.
- **Large extractions:** one review covers at most 300 numbered lines. Gemini 4 Neon writes about 180 output tokens
  a line, and one answer is capped at 65,536 tokens. A larger extraction gets the lines of a seeded subset of whole
  cohorts judged; its other cohorts are shown with their criteria, so the cohort set and merges are still judged
  whole. Its line units are weighted by lines / lines shown.
- **Metrics:** reported separately for the protocol and listing extractions.

**New treatment reasonable calls** (user, 2026-12-08): the `new_treatment` component judges the summaries' New
treatment reasonable call alone, blind, on its own sample.
- **Judges:** Claude Opus 5.5 through the Databricks gateway, with the schema enforced (`judge_worker --judge
  databricks --structured`), and Gemini 4 Neon.
- **What a judge sees:** the patient's notes as the summarizer read them (sorted, repeated sentences removed, Epic
  plan headers labeled) and the summarizer primer's own rules for the section. A record over 1.2M characters keeps
  its most recent notes, and the request says from which date. The summary's call never appears.
- **Answer:** yes or no, the rule it rests on (conditions 1-5 for yes; hospice or a decision to stop, observation or
  deferral, or no condition for no), dated verbatim quotes, a reason, and whether the case is borderline.
- **Sample:** `build_items --components new_treatment --oa-summaries <OA summaries/> --oa-patients
  <patients.parquet> --oa-notes <the run's local notes/> --summarizer-prompts <the prompts that wrote them>
  --new-treatment-yes 100 --new-treatment-no 100 --recent-days 90`. The patients are OA
  patients summarized as of their latest note, with a note in the 90 days before the snapshot's latest note. They are
  drawn per summary call, in proportion to note volume within each call, and weighted back to that population. With
  the `--synthetic-*` sources and `--fidelity-dir` it draws a synthetic pilot instead.
- **Adjudication:** run `compare --audit-fraction 0.1`, so a tenth of the agreed calls are queued too. The summary's
  call and its reason appear after a decision.
- **Metrics:** how often the call differs from the reference, the weighted prevalence of a reference Yes, PPV, NPV,
  sensitivity and specificity, the difference rate by note volume, and counts by the rule the reference rests on.

**Guideline workup items** (user, 2026-12-22): the `workup` component judges whether a patient's notes document each
workup item of their guideline space as done, the question the [anchored concordance
review](../user-guide/population-concordance.md)'s methods answer, so the methods (compiled extraction queries, Claude
reading the full notes, the [decision model](../api/workup-decision-model.md)) can be scored against one reference.
- **Judges:** Claude Opus 5.5 through the Databricks gateway (`--structured`) and Gemini 4 Neon.
- **What a judge sees:** the patient's notes through the anchor note, verbatim, oldest first, each under its number,
  date and type; the anchor date; the guideline space's name; and its workup items (history and physical left out, as
  the review leaves it out), each with its conditions. The methods' answers never appear.
- **Answer per item:** `done` (the whole item, as it is described, documented as performed or resulted by the anchor
  date; ordered or planned is not done; one alternative is enough), `partly_done` (some components of a compound item),
  `not_done` (not documented as done), `not_applicable` (the notes show the item's stated condition does not hold) or
  `unclear`, with dated verbatim quotes and a reason. Each item is a unit.
- **Sample:** `build_items --components workup --concordance-dir <concordance run folder> --workup-patients 60`. A
  concordance run folder holds `prepared/` and the three methods' `item_results.parquet` (`assessment/`,
  `assessment_full_notes/`, `assessment_decision_model/`). Patients are stratified by the share of their items on
  which the methods' categories are not all equal (under 1/3, 1/3 to 2/3, over 2/3), the same number drawn from each,
  weighted back. Records over 1.2M characters are not drawn. The items are in a seeded random order, so
  `judge_worker --limit N` judges a random few first.
- **Adjudication:** `compare --audit-fraction 0.1`. After a decision the methods' answers appear: the decision
  model's with its P(done), then the extraction queries' and Claude's, each with its own status.
- **Metrics:** per method, agreement with the reference (unclear references left out), done sensitivity and PPV, not
  done NPV, and how often it gives no decision; for the decision model, the AUROC of P(done) for a reference done
  against not done and the agreement at cutoffs from 0.2 to 0.7.

Adjudication, browsing runs and rerunning compare and metrics are on the [dashboard](../apps/dashboard.md)'s
Benchmarking tab, which finds runs under the site config's `dashboard.<mode>.benchmark_roots`. Real mode serves this
PHI on loopback only, with the access token. Decisions are appended to the run's `adjudications.jsonl` (owner only)
under the server account's user name.

Units judged blind are adjudicated blind: the item view and the unit leave out the pipeline's own tag or answer, the
choices are the tags themselves (key or boilerplate; inclusion or exclusion; yes or no), and the pipeline's answer is
shown with the judges' names after the decision. The screen is decided as yes or no, each marked "as screened" or
"the screen is wrong", and stored in the judges' terms (correct or incorrect). A decision that is not one of its
unit's choices is flagged on its unit and counts as pending until it is decided again.

## Caveats

The teacher is the reference, not clinician review: these numbers measure agreement with the teacher on real
summaries, not clinical accuracy. MatchMiner-AI is a research prioritization tool; its scores are screening signals
for human review.
