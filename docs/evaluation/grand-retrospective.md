# Grand retrospective

`matchminer_ai.evaluation.grand_retro` runs the v23 pipeline over every patient of an institution's EHR extract who
had a clinical note in the study window (2025-01-01 through 2026-06-01, `definitions.WINDOW_*`; 2024-2025 before 2026-12-23), at **every timepoint** (each day with a new clinical note), and
relates its outputs to what happened next:

- Does the summary's **New treatment reasonable** call predict a new treatment start within 30 days, and do
  demographic factors modify that association?
- Which DFCI trials open at the timepoint did TrialSpace and MatchEval surface, and did the patient **enroll** on any
  trial, or on one of those, within 30 days (90 as a sensitivity analysis)? In all timepoints, treatment-ready
  timepoints and timepoints followed by a new treatment, and by demographic group.
- **Per trial and year:** how many patients were potentially eligible, how many of them enrolled, and how many
  enrolled without having been flagged.

Like the other evaluations it reads and writes only under a PHI root, creates files 600 and directories 700, and logs
counts (digit runs masked). Train/validation/test splits play no part. The trial universe drops the synthetic-training
trial sample (no training trials in a real evaluation).

## Running

```bash
export MMAI_SITE_CONFIG=<site config>  HF_HUB_CACHE=<hub cache>  HF_HUB_OFFLINE=1
python -m matchminer_ai.evaluation.grand_retro.run --root <data root>/phi/grand_retro_<date>/pilot100 \
    --sample-patients 100 --llm-url http://<server>:8000/v1 --device cuda:1
```

Without `--sample-patients` every eligible patient is included. With `--sample-part k` as well, the patients are put in one seeded random order and part k is its k-th block of N, so parts 0, 1, ... never share a patient (a second sample of the same size is `--sample-part 1` in a new run folder). `--stages` picks stages (comma-separated) and
`--until` stops after one. Each stage writes a path-free `stage_receipt.json` last, is skipped once complete,
refuses to overwrite a stage made with other settings, and resumes from its checkpoints. The LLM is any
OpenAI-compatible server approved for PHI; its model is read from `/v1/models` unless `--llm-model` names it.
TrialSpace-1226 and MatchEval-1226 are pinned at the preset's revisions and run on `--device`.

The full cohort runs as below. Each patient's summaries form a serial chain, one LLM call per timepoint, so a batch
lasts as long as its longest chain, and once only those chains are left, most of the batch's connections sit
idle. `--batch-order longest_first` puts the patients with the most timepoints in the first batches, which start
first. With `--parallel-batches` above 1, summaries run as continuous batching across batches:
- each batch has at most `--batch-concurrency` requests in flight (default: the larger of `--concurrency` divided
  by the number of parallel batches and a quarter of `--concurrency`; with `--llm-servers`, the registry's
  `upstream_concurrency`, summed, followed live as servers are added or dropped);
- its load is the smaller of that limit and the number of its patients with chunks left, read from its checkpoint
  journal;
- the next batch starts once the running batches' load leaves at least `--llm-floor` of a batch's limit free
  under `--concurrency`. It starts with the requests that are free, not its whole limit, and grows toward its limit
  only while the server has room, so starting a batch does not push the server past the target.

On a shared server, writing a number into `<root>/llm_concurrency.txt` changes that target while the run is going.
Every LLM stage also reads the server's vLLM `/metrics` every 15 seconds. While the server queues requests, its
KV cache is nearly full, or it preempts requests, each client halves its limit, down to `--llm-floor` of its
limit (default an eighth). Limits grow again only when nothing is waiting and the KV cache is under 80% full, so a
run gives way to the server's other users.
To stop a run, stop its main process. Its batch workers check for it every 5 seconds and exit once it is gone,
so killing the main process doesn't leave workers sending requests.
A later run can link the pilot's trial stages with `--reuse-trials-from`.

```bash
python -m matchminer_ai.evaluation.grand_retro.run --root <data root>/phi/grand_retro_<date>/full \
    --stages cohort --batch-order longest_first
python -m matchminer_ai.evaluation.grand_retro.run --root <data root>/phi/grand_retro_<date>/full \
    --stages summaries --llm-url http://<server>:8000/v1 --concurrency 896 --parallel-batches 16
```

## Stages

| Stage | What it does |
| --- | --- |
| `cohort` | Patients with a clinical note in the window (optionally a seeded sample), split into batches. Their clinical notes, imaging and pathology reports through the window's end; timepoints (days with a clinical note in the window); each note's `segment` (the first timepoint at or after it; history before the window belongs to the first). |
| `summaries` | A serial summary current at every timepoint: the package's chunking helpers run per segment, so every timepoint ends a chunk, then `summarize_patient_notes` runs the chain unchanged; the summary after a timepoint's last chunk (`serial_trace`) is its summary. |
| `extraction` | Patient-level records current at every timepoint (`extract_patient_records(..., segments="segment")` keeps the record after each segment), and note-level records of the study-window notes (`extract_document_records`), each linked to the patient record current at its own timepoint. |
| `outcomes` | From the structured extract: new treatment (first dose of an antineoplastic agent never given before, NCIt C274 descendants by systemic route, or a therapeutic trial registration, treatment start or research plan start) and trial enrollment (registrations; masked registrations matched to research plans) in (T, T+30] and (T, T+90]; demographics and registry payer as of T. |
| `trials` | Each OnCore therapeutic protocol's DFCI open window (accrual dates where known; otherwise first research plan or ctgov start through the extract if still accruing, else the last plan or ctgov completion), the union per NCT ID, and the cohorts of trials open in the window. |
| `trial_cohorts` | Cohorts for universe trials without an earlier extraction, from their ctgov listings with `process_trials`. |
| `matching` | Patient-centric: TrialSpace top 30 among the cohorts open on the timepoint's date (a summary over TrialSpace's 4,096-token input has the middle of its treatment history replaced by a `<history truncated>` line, or when that is not enough the middle of its current extent by `<extent truncated>`, instead of losing its end; counts in `embeddings/summaries.fit.json`), MatchEval reasonableness, then MatchEval's per-criterion check of the reasonable pairs (potentially eligible = reasonable and no line clearly failed). Trial-centric, per cohort and year: each patient's most similar qualifying timepoint, ranked, scored above the package's adaptive cutoff (`find_trial_centric_cutoff`) or exhaustively; enrollees' timepoints in the 90 days before enrolling are always scored. | Each timepoint also gets lists from MatchEval's four specificity questions: cancer type, burden, treatment history and biomarker. A reasonable cohort is on a list when the model says, with P(yes) of at least 0.5, that the cohort specifically requires that dimension and the patient meets it. For every timepoint followed by an enrollment within 90 days, `enrolled_trial_ranks.parquet` records where the enrolled trial ranked that day among the open cohorts (the same ranking, over every open cohort, the trial at its best cohort), or why it was not ranked (no cohorts in the pool, or none open).
| `analysis` | The analytic table; the 2x2 table and patient-clustered logistic regressions (crude, adjusted, and with the call interacting with each demographic factor, with joint Wald tests); enrollment rates and models per denominator; the per-trial, per-year table; `report.md`. | For each denominator: the timepoints with at least one trial on each list, and the median, IQR and mean number of trials per timepoint. Enrollment within 30 and 90 days on a trial on each list is an outcome too. A table shows where the enrolled trials ranked: how many were unranked and why, and how many ranked within the top 30, 100 and 300 open cohorts.

**Guideline checks by MatchEval.** The `workup_decision_model` and `treatment_decision_model` stages answer the
`workup` and `treatment` stages' checks with MatchEval-1226 and its LoRA adapters instead of the LLM, on the same note
units, items and treatments (presets `workup_note_decision_model` and `treatment_check_decision_model`; GPU, no LLM;
`--device`). An item is done when its highest P(done) over the note units reaches the done cutoff; verdicts follow the
LLM check's rules. Each writes the LLM stage's files plus `agreement.json` (aggregate agreement with the LLM's
answers), and the dashboard's Benchmarking page has a toggle between the two.

## Table 1

`python -m matchminer_ai.evaluation.grand_retro.table1 --root <run folder>` builds the run's Table 1 from the
structured data once its outcomes stage is complete. It writes to `<run>/table1/`, or to `--out`, which must be
under a PHI root. It isn't a stage.

- **Columns.** Patients are described at their first timepoint; the timepoints column covers every timepoint.
- **Demographics, payer, distance and portal.** These use the analysis stage's categories (`recode_demographics`).
- **Cancer type.**
  - The first source is the tumor registry. Behavior 2 or 3 counts. The latest diagnosis on or before the first
    timepoint is used, else the first one after it. Hematologic, melanoma and neuroendocrine tumors are typed by
    ICD-O-3 histology, other tumors by site.
  - Same-day primaries: invasive wins over in situ, a typed primary over an untyped one, and then the lower site
    code.
  - Without a registry diagnosis, the treatment plans' ICD-10 codes are used, by the fidelity Table 1's rule.
    Same-day plans count as one, so a primary-cancer code in any of them wins over in situ or secondary codes.
  - These rules make the result independent of the input files' row order.
  - Also reported: the source of the cancer type and the number of malignant registry primaries.
- **Disease center.** This is the center of the departments where the patient had the most study-window clinical
  notes. Ties go to the latest note.
  - Departments map to centers by name (`CENTER_RULES`).
  - Departments that name no disease form one general-oncology group: general medical or hematology-oncology at
    DFCI regional campuses or other MGB and affiliate sites.
  - Psychosocial oncology, cardio-oncology, pediatric oncology and surgical oncology without a disease in the
    department name form "Other".
  - `department_centers.csv` lists each department's center, with note and patient counts, for review.
- **Prior antineoplastic therapy.**
- **Events after a timepoint.** New treatment, research treatment start and enrollment within 30 days, enrollment
  within 90 days, and death within 30 days.

Counts of 1 to 10 are suppressed, with complementary cells as in `evaluation.demographics`, in `table1.md` and
`table1.csv`. `table1_counts.json` has the unsuppressed counts, with the input file stamps and the outcomes
receipt.

## Definitions

The windows, cutoffs and code lists are in `grand_retro/definitions.py` and are part of every stage's identity.
`ENROLLMENT_SENSITIVITY_DAYS` gives the 90-day results beside the 30-day ones.

## Caveats

- Enrollment is under-ascertained for protocols still active at the extract, whose registrations are masked; a
  masked registration names its protocol only through a research chemotherapy plan starting 14 days before to 90
  days after it.
- The open-window rule is approximate where DFCI accrual dates are missing.
- The "enrolled on a listed trial" outcomes depend on the top-30 cut, a small fraction of the open cohorts (about
  1,700 to 1,900 on a pilot day). In the pilot, every enrolled trial was open and in the pool, yet ranked between
  68th and 418th, so none was listed. The enrolled-trial rank table shows how much the cut matters.
- A timepoint's summary reads every note dated on or before it, including notes written later that day.
- The trial-centric view represents a patient by one timepoint per cohort and year (the most similar), plus any
  patient-centric hits at qualifying timepoints, unless run exhaustively.
- Every model's row records whether its Wald inference can be trusted (`stable`, `unstable_because`): at least
  10 of the rarer outcome per parameter, more patients than parameters, a full-rank cluster-robust covariance, and
  no separation. The report marks unstable models as not interpretable. The interaction model has about twice the
  adjusted model's parameters, so small samples (the 100-patient pilot) cannot support it.
- The cutoff search scores a few windows of each cohort-year's ranking and then every patient above the cutoff.
  It can miss reasonable patients ranked below the cutoff. `--trial-centric both` measures that recall
  (`cutoff_recall_of_reasonable`); in a synthetic check with about 25 ranked patients per cohort-year it found 73%
  of reasonable patients while scoring 10% of them.
