# Dashboard

`matchminer_ai.apps.dashboard` is the MatchMiner-AI web app: trials, patient populations, single patients and
benchmarks in one FastAPI server with a React frontend. The frontend's source is in `frontend/dashboard/`, and it is
built into the package's `static/` folder. It is for research: scores and guideline considerations are screening
signals for review, not eligibility determinations or treatment recommendations.

## Two modes

The mode is chosen only on the command line (`--mode`, required), never by the environment. It decides where the data
come from and how the server is reached.

| | `real` | `synthetic` |
| --- | --- | --- |
| Trials | A site's extracted trial cohorts (an extraction run and its trial table) | The synthetic training run's trials (ClinicalTrials.gov listings and synthetic protocols), grouped by cancer type |
| Patients | A preprocessed population cache of real patients | The synthetic run's patients |
| Populations | The population cache, a sample from a population DuckDB database, uploaded tables, cohort archives | A sample of the synthetic population, uploaded tables, cohort archives |
| Benchmarking | Evaluation runs under `dashboard.real.benchmark_roots` | Runs under `dashboard.synthetic.benchmark_roots` (the tab is hidden without any) |
| Serving | Loopback only (`127.0.0.1:8781`); a non-loopback `--host` is refused; the access token is always required | `0.0.0.0:8034` by default; any Host unless `--allowed-hosts` names them; a token only with `--require-token` |
| [MCP](#connect-your-own-llm-mcp) (`/mcp`) | Off unless started with `--mcp`; loopback and the access token as above | On (`--no-mcp` turns it off) |
| Data side | Writes never go to a `no_phi` folder | Never reads or writes a `phi` folder |

TrialSpace, its rounds and the decision model come from the synthetic run in both modes. Real mode compares the
population cache's vectors with cohort vectors made by the round's encoder, so it requires both to be the same
TrialSpace model and says so on Data and models if they differ.

## Tabs

- **Clinical trial management:** per disease center (real mode) or cancer type (synthetic mode), an accordion of trial groups, one row
  per cohort with its key criteria, the trial's drugs and mechanisms (from a GoodOption catalog), contacts and
  **Find patients**. Trial details show both versions' cohorts (protocol and ClinicalTrials.gov). Find patients ranks
  the mode's patients nearest a cohort's key criteria in TrialSpace, scored by the decision model or the LLM (see
  [Decision model or LLM](#decision-model-or-llm)); the per-criterion check and the GoodOption check run on demand.
  Its sidebar's **Match requirements** show only the patients that meet every requirement checked (see
  [Match requirements](#match-requirements)).
  **PDF** and **CSV** beside the Matched Patients heading download the patients shown (after the match requirements
  and "hide failing"), in order (see [Downloads](#downloads)): the PDF has the search's settings, the cohort's
  criteria, a results table and a section per patient (scores, the LLM's reasons in LLM mode, records failures, the
  summary); the CSV has one row per patient.
  **Screen with structured data** checks each of the cohort's criteria on the structured records of every candidate the
  mode's extraction store holds (each criterion's query is compiled once; see
  [Structured-Record Criteria Screening](../api/structured-criteria.md)), and the search can be limited to patients
  with stored records. Trials not open to enrollment (OnCore status other than open to accrual; ClinicalTrials.gov
  status other than recruiting or not yet recruiting) are hidden until **Show closed trials** is checked, here and in
  the Patient-centric Trials view. **Trial management** opens a sidebar beside the groups for the trials' enrollment
  slots, edited criteria, subcohorts and group placements (see [Trial management](#trial-management) below); each
  group row shows its slots.
- **Guideline concordance reporting:** load a population, choose a guideline space (of a [guideline source](#guideline-sources)
  with recommended workup), fetch its matching patients (TrialSpace and the
  decision model's reasonableness, 0.75 by default, or the LLM's reasonableness answer), and check guideline concordance across the
  cohort (full-note review, compiled extraction queries, the SQL agent over extraction records, the
  [decision model](../api/workup-decision-model.md), which runs in the app with no LLM, or a
  [note-by-note check](../api/workup-note-by-note.md): the LLM, or a decision model in the app, asked about each
  workup item in each note on its own). Drill into a
  workup item or a patient, and export the cohort and its results. In synthetic mode the sample comes from
  `synthetic.population_split` (the run's test split, which the decision model never trained on); **Include training
  patients** samples every split, with the decision model's scores for training patients optimistic.
- **Patient-centric search:** one patient for three views. The patient is a corpus patient, an entered summary, or clinical
  notes (pasted, uploaded as PDF/CSV/TXT up to 100 MB, or a synthetic example) that are summarized.
  - *Trials:* the ranked trial cohorts with the decision model's or the LLM's scores, and the GoodOption check. A
    trial's criteria check runs on the decision model or the LLM (the toggle), or on the patient's structured records
    (**Check with structured data**). **Only cohorts with open slots** (off by default) searches only the cohorts with
    slots available on Trial management, each matched and scored on its own criteria: a subcohort or an original
    cohort with slots is searched as itself, not as its merged cohort, so a subcohort limited to, say, KRAS G12C
    ranks for patients who fit it. A trial appears once per such cohort, and each result shows its own slots. With
    the option off, the results are the dashboards' merged cohorts, one per trial. The sidebar's **Match
    requirements** show only the trials that meet every requirement checked (see [Match requirements](#match-requirements)).
    **PDF** and **CSV** beside the Matched Clinical Trials heading download the trials shown (after the requirements and
    filters), in order (see [Downloads](#downloads)): the PDF has the search, the patient's summary, a results table
    and a section per trial (its facts, scores, the LLM's reasons in LLM mode, all key criteria); the CSV has one row
    per trial.
  - *Guidelines:* guideline spaces for the patient's summary in the chosen [guideline source](#guideline-sources)
    (TrialSpace's candidates ranked by the decision model or the LLM), their workup and treatment menus with sources,
    a workup review (full-note question answering, agentic note search, extraction queries, the SQL agent, the
    [decision model](../api/workup-decision-model.md) in the app with no LLM, or [note by
    note](#note-by-note-workup-checks) with the LLM or a decision model in the app), and a Markdown report.
  - *Structured data:* the clinical facts extracted from the notes, patient level or note by note, each with its
    quotes and its raw JSON (each item, each note's record, the patient record). Imaging, labs and counseling are
    extracted note by note; Patient level lists each study or test once, merged from the notes in code.
    **Disease course** (the first view, shown by default) puts every item type on one timeline in date order: each fact once (the patient-level
    record's, else merged from the notes) and each note's disease assessments and performance status. Each row has
    its type and a tag, the type's category: disease status, event type (such as progression or recurrence),
    treatment type, biomarker result, specimen result, modality, ECOG score. Type chips filter the rows (labs and
    counseling start hidden), and a patient with several cancers gets a cancer filter. A corpus patient the mode's
    extraction store holds shows its stored records; otherwise the notes are
    extracted on request with the guideline concordance connection. The Guidelines workup review (extraction
    queries or the SQL agent) and the criteria checks use the same records: the store's, else the session's
    extraction of the notes (one with patient level also serves a document-level review), and they extract only
    when neither exists. The store holds a sample of the patients (in synthetic mode, 1,000 of the corpus), so the
    patient search marks the patients it holds (**Structured records**) and, by default, lists only them.
- **Assistant:** a chat over the mode's own data (see [Assistant](#assistant) below).
- **Benchmarking:** distillation-fidelity runs (retrieval precision and teacher score per ranker, (a) to (d) when the
  run has (d), the app's composite ordering, and the full pipeline's over every query in a full-denominator run; the
  decision model's discrimination and calibration per question family, pooled and per ranker), LLM-as-judge runs
  (cost, agreement, results), and adjudication of the units the two judges disagree on. Compare and metrics can be
  rerun from the tab; the runs themselves start from the command line ([Evaluation](../evaluation/index.md)).
  - A fidelity run whose metrics have it (metrics v4, `decision.by_ranker`) also shows **Decision model by ranker
    denominator**: per question, the decision model against the teacher on each ranker's own top-20 lists (A:
    EmbeddingGemma 2 top 20; B: TrialSpace top 20; C: TrialSpace top K reranked by the decision model; D: TrialSpace
    top K reranked by the composite match score, as in the app), with n,
    prevalence, AUROC, AUPRC (yes), Brier, ECE and calibration intercept and slope with their 95% intervals, pooled or
    per workflow, and each ranker's boilerplate coverage (combinations with a teacher label of all its combinations).
    Older and synthetic runs without it show no such section.
  - **Export results** on a fidelity run draws its results as a PDF and downloads it: a title page (the eval, the
    models, the denominators), the page's retrieval and decision-model tables and charts (with the by-ranker tables
    when the run has them; in real mode a row with fewer than 11 pairs or clusters shows n<11), a methods note, counts
    and design, and the stages. A background job builds it into the run's `reports/fidelity_report.pdf` (owner-only);
    `GET /api/benchmarks/fidelity/{run_id}/report.pdf` downloads the last one.
  - In real mode the PDF also has **Table 1** of the eval's patients and treatment starts (age at treatment start,
    race, ethnicity, sex, cancer type) and the **headline metrics by demographic group** (the full pipeline's P@20 and
    mean teacher score, the decision model's reasonableness AUROC). They come from `evaluation.demographics`, which
    links the run's patients to the EHR extract at the site config's `paths.retro_source_root` and caches the
    aggregates in the run's `reports/demographics.json`. Small cells are suppressed: counts of 1 to 10 show as <11,
    a larger count hidden alongside them as *, and a group with fewer than 11 patients shows n<11.
  - Synthetic patients have no demographics, so a synthetic run's PDF says so instead; synthetic mode never reads
    the extract.
  - The grand retrospective's `fidelity_trials` and `fidelity_guidelines` stages
    (`evaluation.grand_retro.fidelity`) are fidelity runs too, found inside the run folder. Their pages name the
    rankers as the stages do (B: TrialSpace order; D: TrialSpace's top 30 candidates, or top 20 guideline spaces,
    reranked by MatchEval's composite match score, as in the app), show only the workflows a run has, the guideline
    run's retrieval at the top 1 beside its top 5, the per-criterion rows restricted to MatchEval-reasonable pairs,
    and the label and candidate folders' receipts. They have no Table 1 or PDF export (the grand retrospective's
    Table 1 is its `table1` stage).
  - **Guideline concordance** (real mode): a grand retrospective run folder whose `guidelines`, `workup` or
    `treatment` stage has written its `counts.json` (`evaluation.grand_retro.guidelines`). Its page
    (`GET /api/benchmarks/concordance/{run_id}`) shows aggregates only: the share of timepoints whose top NCCN space
    is a match and the matched timepoints by disease; workup completion before treatment decisions (by guideline,
    by item with at least 20 checks, and the distribution of completion per decision point); the treatment
    check's verdicts, concordance (listed, or listed with conditions the summary does not settle, among verdicts
    other than too vague) overall and by guideline, and the treatment options most often matched (catalog names);
    and **Workup LoRA distillation fidelity**, each `training.workup_notes evaluate` result in
    `workup/label_data/metrics_<tag>.json` (per question and per patient item: AUROC, average precision, agreement,
    precision and recall), or "not yet evaluated". The tables are read column by column, never the patient,
    timepoint or note IDs, the treatment given, the LLM's reasons or the notes, and the stages' `report.md` files
    are not served. Small cells are suppressed as in Table 1: counts of 1 to 10 show as <11, a larger count hidden
    alongside them as *, and a row with fewer than 11 decision points shows no metrics. When the `workup_decision_model`
    and `treatment_decision_model` stages have run, a toggle ("Workup and treatment checks by: LLM | MatchEval +
    adapter") shows the same workup and treatment views for MatchEval with its LoRA adapters (the same decision
    points, note units and treatments), with the model and adapter, and their agreement with the LLM (items both
    settled; verdicts, listed or not, concordant or not, and the verdict table), suppressed the same way.
- **How this works:** how the models are trained and fit together at run time, and the structured extraction data
  model (see [How this works](#how-this-works) below).
- **Data and models** (the last tab): the data sources, the TrialSpace round, the decision model, background jobs and
  the **model connections**, one per LLM task for this browser session: patient summarization,
  guideline concordance checks, query writing (workup and criteria queries, the SQL agent), the two backup reviews, the
  GoodOption check, the LLM decision checks, the chat assistant, criteria classification (edited cohort criteria)
  and the guideline treatment checks.
  Three connectors: an OpenAI-compatible server
  (**Detect served model** reads its `/v1/models`), Google Vertex / Agent Platform (Gemini 4 Hydrogen, Gemini 3.8
  Flash or Gemma 4 26B, with the server's Application Default Credentials), and the Databricks AI Gateway (the site's
  Claude endpoints). The tab also has the [local model server](#local-model-server).

## Downloads

Find patients and the Patient-centric Trials view download their results as a PDF or a CSV
(`POST /api/export/patients-for-cohort`, `POST /api/export/trials-for-patient`, `format` `pdf` or `csv`). A file holds
the rows the page shows, in the page's order: what the match requirements, the filters and "hide failing" leave. The
browser sends only the rows' IDs and similarities, the scorer, the requirements and filters checked, the counts and
the records screen's outcome (line numbers and counts); the server adds every text from its own data (summaries,
criteria, trial facts) and the scores from the decision model's cache or the session's LLM answers, without running
either. An entered summary's New treatment reasonable exists only in the browser, so it is sent with the request. The
PDF says what was left out: results not meeting the requirements, results not scored yet, and the filters in use.
The CSV is UTF-8 with a byte-order mark (Excel reads it as UTF-8) and every cell that could run as a formula starts
with `'`.

In real mode the files hold patient information: every PDF page carries the site's confidentiality notice, file
names begin with `phi-`, and a Trials file's name leaves out the patient's ID (`phi-trials-<date>-<time>`). As with
the population export, the app keeps no copy and logs no content.

## Guideline sources

The Patient-centric Guidelines sub-tab and Guideline concordance reporting read finalized guideline catalogs (the
latest complete, audited catalog of each disease under a root: `trials.latest_guideline_catalogs`). A site may offer
several sources of them, the site config's `dashboard.guideline_corpora`, a list of `id`, `label` and `path` whose
first entry is the default:

```yaml
dashboard:
  guideline_corpora:
    - {id: nccn, label: NCCN Guidelines, path: /srv/mmai/data/no_phi/space_paradigms_nccn}
    - {id: pdq, label: NCI PDQ, path: /srv/mmai/data/no_phi/pdq/catalogs}
    - {id: dfci_pathways, label: DFCI Pathways, path: /srv/mmai/data/no_phi/dfci_pathways}
```

Without it there is one source, `dashboard.guideline_catalogs` (else the data root's NCCN catalogs), named "NCI PDQ"
when its catalogs were built from PDQ summaries, else "Guidelines". The Hugging Face Space lists NCI PDQ only.
Synthetic mode refuses a source under a `phi` folder.

- **Choosing:** with more than one source, a **Guideline source** select comes before the guideline collection;
  changing it starts the collection choice over. Results name their source, and say so when another source is
  selected since. A search saved with the session keeps its source (one saved without it searched the default).
- **Sources without recommended workup:** a catalog whose `sources.json` records `"workup_available": false`, such
  as DFCI Pathways (clinical spaces with their regimens, on pathway or chosen off pathway, and no workup yet), is
  searched like the others. Its spaces open on their treatment options and say that the source has no recommended
  workup, in place of the workup review. Guideline concordance reporting reviews workup, so it offers only sources
  and catalogs with it (and the tab shows only when one exists).
- **Is a proposed treatment one of the options?** A retrieved space's Treatment tab (any source, DFCI Pathways
  included) has a box for a proposed treatment. **Check treatment** finds which of the space's options the proposal
  is, or partly is, and whether those options' own conditions hold for the patient, from the search's summary, with
  the session's [**Checks with**](#guideline-checks-matcheval-or-llm) engine:
  - **MatchEval + adapter** (the default): MatchEval-1226 with the treatment-check adapter
    MatchEval-TreatmentCheck-LoRA-1226, in the app on the decision model's device
    ([decision-model version](../api/treatment-check-decision-model.md)). Each matched option shows the
    probabilities behind it (same or partly, conditions hold, a condition does not hold); P(too vague), the cutoffs
    and the model and adapter open below. Nothing leaves the app. The cutoffs (0.5) are not calibrated.
  - **LLM**: the session's **Guideline treatment checks** connection (Claude Haiku 5.5 through the gateway by
    default; [Guideline Treatment Check](../api/treatment-check.md)). The result adds what differs and notes on the
    conditions; the model's answer and reasoning open below it. The space, the summary and the proposal go to that
    connection.

  The verdict comes from the same rules either way, and each result names the engine that produced it. A proposal
  listed only among DFCI Pathways' regimens chosen off pathway is reported as not a pathway regimen. Checks are
  background jobs of the session (`POST /api/guidelines/treatment-check` with `retrieval_job_id`, `space_index`,
  `proposal` and `method`: `decision_model` or `llm`, the default when omitted); they are kept in the browser tab,
  newest first, and are not part of the saved workspace. The site config's
  `dashboard.<mode>.treatment_check_decision_model` overrides the preset's
  [`treatment_check_decision_model`](../reference/configuration.md#treatment_check_decision_model) section (such
  as `device`, `adapter` with `adapter_revision`, or `cutoffs`), and `enabled: false` leaves the LLM as the only
  engine (`/api/meta`'s `treatment_check_decision_model`; the route refuses `decision_model`).
- **Assistant and MCP:** the Assistant searches the default source. The MCP server's `guideline_spaces` takes an
  optional `corpus`, one of `overview`'s `guideline_sources`.
- **API:** `GET /api/guidelines/catalogs?corpus=<id>` returns that source's catalogs (`catalogs`, `spaces`, `corpus`)
  and every source (`corpora`: `id`, `label`, `workup`, `catalogs`, `spaces`); `workup=true` lists only sources and
  catalogs with workup, defaulting to the first such source. `POST /api/guidelines/retrieve` takes `corpus` (default:
  the first) with `catalogs`, that source's catalog ids (empty: all of them); catalog ids differ across sources. The
  frontend names a source only to a server that lists them.

## Trial management

**Trial management** (Clinical trial management) tracks enrollment slots and the criteria the center actually enrolls
by. Its button opens a sidebar to the right of the center's groups (resizable; the browser remembers whether it is
open and how wide). The sidebar lists every trial the page's search and filters show, with a quick filter of its own;
each row shows the trial's protocol and NCT numbers, its title, and what is kept for it: slot totals (when they can be
added without counting a cohort twice; see Slots), subcohorts, edits and edits to review. The list reads only the
trial management file. A trial opens in place to its cohorts, each a card with its slots, criteria, group and actions,
under a diagram of where the cohorts come from (**Enlarge** shows it full size). The criteria editor and the
criteria comparisons open in dialogs. **Manage trial**, under a group row's **Trial details**, opens the sidebar on that
row's trial with its cohort (merged, original or subcohort) highlighted and in view; the page's address keeps both
(`manageTrial`, `manageCohort`), so a reload or a shared link opens the same place. Everything is saved as it is changed, to one file per mode shared by everyone
using that dashboard (`matchminer_ai.apps.dashboard.trial_management`).

**Units.** A trial's cohorts are shown at three levels, each with its own slots:

- *merged cohorts*: the dashboard cohorts, each standing for the extracted cohorts the merge step found to have
  the same criteria;
- *original cohorts*: those extracted cohorts, shown under a merged cohort that stands for two or more
  (`original_cohorts`: real mode reads the extraction's `extraction.json` or the listing run's `run_metadata.json` with
  `merge.json`; synthetic mode the run's unmerged and merged cohort tables). Their criteria take the merged cohort's
  labels where the criterion is the same (under the same heading, apart from its list number). When a trial is opened in
  the sidebar, its original cohorts' other criteria are classified automatically (the Criteria classification
  connection, below), once per version of their criteria, and the labels cached, so they are never asked again; criteria
  a failed run left unlabeled are retried with **Classify**. Without a working connection nothing is sent and the trial
  says so. Listing trials never sends a request;
- *subcohorts*: defined by a user under a merged or an original cohort, for a sponsor's requirements beyond the
  protocol's. A subcohort starts with its parent's current criteria, which are then edited.

A diagram shows where each comes from (original cohorts merged into a cohort, subcohorts defined from one).

**Slots.** Available, consented and enrolled counts per unit, entered by hand, with when they were last changed. A
unit's slots are its own: a parent's and its children's are never added up, and the trial says when a family (a
merged cohort, its original cohorts and their subcohorts) has slots at more than one level. The sidebar's list adds
up a trial's slots across its families only when no family has them at two levels, and otherwise says how many
cohorts have slots. The group rows show each cohort's slots.

**Criteria.** Any unit's criteria can be edited, added or removed. They keep the cohort pipeline's layout (one per line,
under "Inclusion criteria:" or "Exclusion criteria:"). An unchanged criterion keeps its labels; a changed or new
criterion is labeled inclusion or exclusion and key or common by the pipeline's own classification step
(`remove_boilerplate_criteria`, its prompt and one request per criterion with the whole cohort as context, the unchanged
criteria passed as known), as a job of the browser session on its **Criteria classification** connection (Data and
models; Claude Haiku 5.5 through the gateway at medium effort when the site names it, else the app's default). A
criterion's labels can also be set by hand. Without a working connection the criteria are saved with the new ones
unclassified: they count as key criteria and are skipped by per-criterion checks, as in the package. **Revert to the
AI-extracted criteria** restores a merged or original cohort's current AI version. Edits are an overlay; the extracted
criteria are never changed.

**Subcohorts follow their parent on request.** When a cohort with subcohorts is edited or reverted, the pane asks
whether the new criteria replace the subcohorts'. Yes: each subcohort's criteria are reset to them, and its previous
criteria are shown while its own requirements are re-entered. No: each keeps its own.

**What reads the current criteria.** Every cohort lookup goes through the overlay (`DashState.cohort`): Find patients
(TrialSpace retrieval from the cohort's current key criteria, embedded with the round's encoder when saved), the
decision model's match, common-exclusion and per-criterion questions, the LLM decision checks, structured-data screening
(its queries are cached by criterion, so an edited criterion is compiled anew), trial details, and the Assistant's tools
except `search_trials`, whose text search reads the AI-extracted criteria. Original cohorts and subcohorts can be
searched with Find patients; they are not added to the Patient-centric Trials results, whose index holds the dashboard
cohorts (with their edited criteria).

**Re-extraction.** Real mode re-reads its trial data as extraction runs finish, so a cohort's AI version can change
under an edit. Each edit is stored with the AI version it was based on (its name and criteria); when that changes, the
edit stays in effect and is flagged (**Base changed**, with a comparison) until the user keeps it or reverts. A
subcohort whose parent's criteria changed is flagged the same way (keep its criteria, or reset to the parent's). What
is kept for a cohort the trial no longer has is listed until deleted.

**Groups.** Dragging a cohort card (merged, original or subcohort) from the sidebar by its head, or a group row while
the sidebar is open, onto a group in the groups section puts it there instead of where the grouping rules
(`grouping.yaml`) place it; while a cohort is dragged every group is outlined and the one under it highlighted. The
card's **back to its rule group** (or **remove from the group**) undoes it. Original cohorts and subcohorts are in a
group only when put in one. **New group** above the groups adds a group of the center's own (listed first, and shown
while empty so cohorts can be dropped on it); its header renames or deletes it. The groups' **Slots** column (on by
default; **Columns** hides it) shows each cohort's slots available, consented and enrolled as entered in the sidebar.

**The file.** `dashboard.<mode>.trial_management` (`--trial-management`), by default
`dashboard_trial_management/trial_management.json` under the mode's folder of the data root (real: `phi/real_time/`;
synthetic: `no_phi/`), outside the store folder, which can be deleted to rebuild the store. It is versioned JSON
(`mmai-dash-trial-management-v1`), written atomically and owner-only (0600 in a 0700 folder) under a lock, re-read
when another process wrote it, with a log of what changed and when (never criteria text). A change based on an older
version of a unit than the file holds is refused, so one user's edit does not silently replace another's. **Export**
downloads the file; **Import** replaces it after confirming (a file from the other mode is refused, and the replaced
file is kept beside it as `trial_management.before-import.json`). Synthetic mode's file is never in a `phi` folder,
and real mode's never in a `no_phi` one. In synthetic mode, anyone who can reach the dashboard can change it.

**Clearing.** Two actions remove what users entered; each confirmation lists what goes, with counts, and offers
**Export first**. Before either writes, the file is kept beside itself, owner-only, as
`trial_management.before-clear-<UTC time>.json` or `trial_management.before-reset-<trial>-<UTC time>.json`, so
importing that copy undoes it; the newest 20 such copies are kept. Both are recorded in the log with their counts.

- **Clear all** (the sidebar's header) removes everything in the mode's file: slots, criteria edits, subcohorts,
  group placements and the centers' own groups, in every center. The button enables only once **clear** is typed.
  Cached classifier labels of extracted criteria are not user entries and stay.
- **Reset this trial** (an opened trial) removes that trial's slots, criteria edits (its cohorts go back to the AI
  extraction), subcohorts, entries kept for cohorts it no longer shows, and its cohorts' group placements. The
  centers' own groups stay, even when left empty. It is refused if anything kept for the trial changed since the
  trial was opened, so one user's reset does not remove another's newer change.

## Assistant

The Assistant tab answers questions about the mode's own data ("what trials are open for EGFR-mutant lung cancer?",
"find patients with metastatic colorectal cancer") in a chat. It is an agent loop inside the app
(`matchminer_ai.apps.dashboard.assistant`), not a separate agent runtime: each step is one request to the chosen
model whose answer is one JSON action, validated in code, so it works with every connector the app offers. The
action is a tool call, a clarifying question or the answer.

**Tools.** Read-only, over the running app's data, through the services the other tabs use; the model has no shell,
file or network access:

| Tool | What it does |
| --- | --- |
| `search_trials` | Regular-expression search over the dashboard cohorts (trial ID, titles, cohort names, key criteria, drug names), with the Clinical trial management filters: cancer type, center, phase, open status, GoodOption drugs and classes |
| `match_trials` | TrialSpace retrieval from a patient description (embedded as an entered summary is), one cohort per trial, optionally reranked by the decision model's match questions; only the cohorts meeting the session's [Match requirements](#match-requirements) while any is checked |
| `trial_details` | A trial's or cohort's status, phase, center, drugs and key (and, on request, boilerplate) criteria |
| `search_patients` | The patient list's search over the summaries |
| `match_patients` | Find patients: TrialSpace retrieval from a cohort, or from ad-hoc criteria text, optionally reranked; only the patients meeting the session's [Match requirements](#match-requirements) while any is checked |
| `patient_details` | A patient's summary sections and, when the extraction store holds the patient, the records' disease course |
| `screen_records` | Screen with structured data: criteria (a cohort's, or ad-hoc criteria) compiled into queries by the query-writing connection and run in code over the store's records, with per-criterion counts and the patients documented to meet every checkable inclusion criterion. Absence never fails a criterion, and criteria no item type can check are reported as not checkable |
| `score_pairs` | The match and boilerplate questions for given patient-cohort pairs, from the decision model or the LLM (the session's **Scores from**), each marked against the session's [Match requirements](#match-requirements) |
| `guideline_spaces` | The guideline catalog's spaces nearest a patient description |

A user message gets at most 8 tool calls; then the model must answer or ask. Results list at most 25 rows with their
totals, and a repeated call is not run again. Each tool step shows on the page as it runs, as a line that opens to
the step's purpose; steps are numbered through the conversation.

**Charts.** When asked for a chart, or when a few counts compare naturally, the answer asks for charts, and one more
request returns up to 3 of them as data, never diagram code: a pie or donut (2-6 parts of one whole, adding up to its
denominator), bars (vertical or horizontal, one to four series, grouped or stacked) or a line (an ordered x axis), each
with the steps its numbers came from. (In every step's schema, charts would make Claude's structured-output grammar
too large.) Code checks them like the actions (lengths, caps, signs, a pie's sum, and that the cited steps' tool
results succeeded), and the page draws them in SVG with every value and share printed, a table view and a CSV
download. "Not documented" parts are grey: absence in the records is not a negative finding.

**Trial status.** In real mode a trial's status is the institution's own accrual status (OnCore) from the OA trial
table the store was built from; in synthetic mode it is the ClinicalTrials.gov overall status of the run's export
(open: recruiting or not yet recruiting), not site-specific. Neither says which cohorts have open slots, and the
assistant says what the status means rather than implying more. Slots entered on [Trial management](#trial-management)
appear in `trial_details` as a cohort's `slots`; a cohort without them has none entered.

**Clarification.** The assistant asks before searching when a clinical concept has materially different readings:
metastatic (stage IV at diagnosis, recurrent metastatic disease, or either), first-line and line counting
(maintenance, adjuvant therapy followed by early recurrence), EGFR mutant (any alteration, sensitizing exon 19
deletion or L858R, exon 20 insertion, resistance mutations), lung cancer (NSCLC or SCLC), open, and time windows. It
asks one question at a time with 2-5 options, shown as buttons (an answer can also be typed), carries the answer
through the conversation, and states the interpretation it used under each answer. It does not ask when the reading
would not change the result.

**Answers** are Markdown. Every trial, cohort and patient ID a tool returned is a link: a trial opens its details
and a cohort its criteria in Clinical trial management, and a patient opens in Patient-centric search.

**Model.** The chat assistant is its own LLM task on Data and models (**Change model** on the tab edits the same
connection). Its default is Claude Opus 5.5 through the Databricks gateway (`databricks.endpoints.opus`), at medium
effort, with the conversation so far read from Claude's prompt cache on each step; without a gateway it uses the
app's default connection. The page shows the conversation's requests and tokens. **Stop** ends a running turn, and
**New conversation** starts over.

**Data handling.** A conversation lives in the server's memory for its browser session (it expires with the session) and
is never written to disk or logged; an ad-hoc criterion's compiled query is kept with the conversation only. Patient
summaries and structured records go to the selected model connection, so use one authorized for the mode's data.

## Connect your own LLM (MCP)

The dashboard can serve an MCP server (Model Context Protocol) so that people bring their own LLM harness, such as
Claude Code or ChatGPT, to MatchMiner-AI: like the [Assistant](#assistant), but the user's model drives the tools and
does every LLM step itself. It is part of the app (`matchminer_ai.apps.dashboard.mcp_server`): the same process and
port, Streamable HTTP at `/mcp`.

**Modes.** Synthetic mode serves it by default (the Space and a synthetic dashboard on `0.0.0.0:8034`), so a client can
reach it over the Space's https URL. Real mode serves it only on an explicit choice, and then still on loopback only
and behind the access token.

| Setting | Synthetic mode | Real mode |
| --- | --- | --- |
| Default | On | Off |
| Turn on | (default) | `--mcp`, `MMAI_DASH_MCP=true` or the site config's `dashboard.real.mcp: true` |
| Turn off | `--no-mcp`, `MMAI_DASH_MCP=false` or `dashboard.synthetic.mcp: false` | (default) |
| Reach | Any Host, like the app; a token only with `--require-token` | `127.0.0.1` only (`ssh -L` from another machine); `Authorization: Bearer <access token>` always |

The command line wins over `MMAI_DASH_MCP`, which wins over the site config. Data and models has a **Connect your own
LLM (MCP)** panel with the endpoint's URL, whether it is on, and copy-paste setup for Claude Code and ChatGPT.

**PHI.** In real mode the tool results that name a patient (summaries, records, notes in prompts) carry protected
health information to whatever model the client's harness uses. The startup log and the panel say so. Connect only a
model and harness approved for the data, as for any LLM connection the app makes. ChatGPT is not an option for real
mode: it reaches connectors over the internet, and real mode serves on this machine only.

**Tools.** Three kinds:

| Tool | What it does |
| --- | --- |
| `overview` | Start here: the mode and its data (counts, centers, cancer-type filter keys, the record store, guideline catalogs and `guideline_sources`), which tools are available, how to read the decision model's answers, the trial management file's state. Also the resource `matchminer://overview` |
| `search_trials`, `match_trials`, `trial_details`, `search_patients`, `match_patients`, `patient_details`, `score_pairs`, `guideline_spaces` | The [Assistant's tools](#assistant), run the same way on the server: TrialSpace retrieval, the decision model (the only scorer here; the LLM scorer is the client's own model, below) and lookups. `match_trials`, `match_patients` and `score_pairs` take `requirements`, the [Match requirements](#match-requirements) (default: reasonable consideration and no likely common exclusion; `[]` for none). `guideline_spaces` takes `corpus`, a [guideline source](#guideline-sources) id (default: the first) |
| `screen_records` | Screen with structured data for a cohort's own criteria, on queries already compiled and cached by the dashboard (writing a query needs an LLM, so this server writes none); lines without a cached query are listed under `not_compiled` |
| `llm_decision_prompt` | The LLM decision checks of one pair: the match-label request (five yes/no labels under their JSON schema, combined into the 0-6 score) and the common-exclusion request (an answer ending in Yes! or No!) |
| `criteria_check_prompt` | The per-criterion LLM checks of one pair: one request per tagged criteria line (up to 10 per call) and the answer's JSON schema |
| `extraction_prompt` | On-demand structured extraction of a patient's notes: the document-extraction request of up to 3 notes (default: the most recent) and the record's JSON schema |
| `criteria_labels_prompt` | The classification request of a cohort's lines (default: its unclassified lines, after an edit) |
| `trial_management` | One trial's units (merged cohorts, their original extracted cohorts, subcohorts) with slots, criteria lines and labels, edit and stale flags, revisions, the center's groups and recent changes |
| `set_slots`, `edit_criteria`, `revert_criteria`, `keep_criteria_edit`, `create_subcohort`, `rename_subcohort`, `reset_subcohort_to_parent`, `delete_unit`, `pin_cohort`, `manage_group` | [Trial management](#trial-management) changes |

**The prompt tools.** The tools named `*_prompt` cover what would call an LLM inside the app. Each returns the
inference package's own requests (the builders the app's LLM features send: `llm_match_quality_messages`,
`llm_exclusion_messages`, `criterion_teacher_messages`, `document_extraction_requests`,
`build_deboilerplate_messages`), filled with the patient's and cohort's text, with the JSON schema of the answer, for
the client's model to answer. The server never sends an LLM request (each tool runs under the package's
`refuse_llm_calls`, so a backend would refuse) and accepts no answers back: nothing a client's model answers is stored
or shown on the dashboard. Requests that share a long part give it once: a line's user message is `shared_prefix` +
its `middle` + `shared_suffix`, exactly.

**Answers.** Every result is a research screening signal for clinician review against the complete, current protocol,
not an eligibility determination; the tool descriptions and the server's instructions say so. The decision model's
yes/no polarity: reasonableness yes means potentially eligible (no: clearly ineligible); cancer type, burden,
treatment history and biomarker yes mean the cohort specifically requires that dimension and the patient documentedly
satisfies it; the common-exclusion question yes means potentially eligible; a per-criterion yes means the patient does
not clearly fail the line (no: an inclusion line clearly not met, or an exclusion line clearly met).

**Trial management** through MCP is the sidebar's, through the same service (`trial_management.TrialManager`): the
same validation and limits, the shared file written at once, edits stamped with the AI version they were based on,
revisions (pass a unit's `revision` and a change made by someone else since is refused), and the changed cohorts
embedded again with TrialSpace. It has the web page's permissions in the mode: in synthetic mode anyone using the
dashboard may change it. Two differences: lines an edit adds or changes are not classified by the app (that is an LLM
step); give their `criterion_type` and `common` in `edit_criteria` (from `criteria_labels_prompt`), and they are
recorded as labels the user gave (`manual`), or leave them unclassified. Resetting a trial, Clear all, Import and
Export stay on the page.

**Limits** are the Assistant's: at most 25 rows a result (with totals), 50 candidates a search, 20 pairs a scoring call.
Results are compact JSON text.

**Sessions and logs.** Each MCP session is its own owner (from its `Mcp-Session-Id`; no cookie), idle sessions end
after 30 minutes and at most 500 are open. The server log has one line per tool call: the tool, its outcome and its
time, never arguments or results.

**Claude Code.** A synthetic dashboard, on this machine:

```bash
claude mcp add --transport http matchminer-ai http://127.0.0.1:8034/mcp
```

The Hugging Face Space (open its page first if it is asleep):

```bash
claude mcp add --transport http matchminer-ai https://ksg-dfci-matchminer-ai-1226.hf.space/mcp
```

Real mode, started with `--mcp` (the shell reads the access token, which Claude Code then keeps in its configuration):

```bash
claude mcp add --transport http matchminer-ai http://127.0.0.1:8781/mcp \
  --header "Authorization: Bearer $(cat ~/.config/mmai-dashboard/access_token)"
```

Then ask, for example, "Which open trials fit patient X, and does she clearly fail any criterion?": Claude calls
`overview`, `match_trials` and `criteria_check_prompt`, and answers the prompts itself.

**ChatGPT** (synthetic mode only; it needs a public https URL, such as the Space's): in ChatGPT's settings, add a custom
connector in developer mode with the MCP server URL `https://ksg-dfci-matchminer-ai-1226.hf.space/mcp` and no
authentication.

## How this works

The How this works tab shows a curated set of the documentation's pages. It opens on an
[overview of the app](dashboard-overview.md), then how matching works at run time, training (TrialSpace, the
decision model, the teacher labels), patient summaries, cohort extraction, structured extraction, criteria
screening, the local model server and connecting your own LLM (MCP, this page's section above). The extraction data model page is generated from the schema's declarations (item types, fields,
vocabularies, versions), so it matches the code. From a source checkout the pages are read from `docs/`; the frontend
build copies them into the package (`static/docs/`) for an installed one. Only the pages listed in
`docs_pages.json` are served; an entry with a `section` serves that `##` section of its source as a page.

## Run

From a source checkout. Building the frontend needs Node.js 20.19+ or 22.12+ and pnpm, which Node's npm installs
(`npm install -g pnpm`; on macOS, `brew install node` installs Node.js and npm). The
[README](https://github.com/kenlkehl/matchminer-ai-kehl#on-your-own-machine-with-the-synthetic-data) shows the steps
for macOS and Linux. Build the frontend once, and again after frontend changes; add the `databricks` extra
(`".[apps,databricks]"`) for Claude in the SQL agent.

```bash
uv pip install -e ".[apps]"
pnpm --dir frontend/dashboard install
pnpm --dir frontend/dashboard build
mmai-dashboard --mode synthetic --site-config site.yaml --device cuda:0
```

`python -m matchminer_ai.apps.dashboard` is the same command. `mmai-dashboard --mode ... build` builds the trial
store once and exits; `mmai-dashboard --mode ... prepare` only builds the synthetic run from its published dataset
(below) and exits. `pnpm dev` serves the frontend on :5173 and proxies `/api` to a running server
(`MMAI_DASH_API_URL`, default `http://127.0.0.1:8781`).

**Framing.** No other site may show the app in a frame, except, in synthetic mode, the https origins of
`--frame-ancestors` (`MMAI_DASH_FRAME_ANCESTORS`, site config `dashboard.synthetic.frame_ancestors`), such as
`https://huggingface.co` for a Space page. The session cookie is then a partitioned third-party cookie, which browsers
keep in a frame.

**Access.** Real mode serves on loopback only, because it shows patient records and confidential protocol content;
forward the port with `ssh -L` to reach it from another machine. It accepts only loopback Host headers, refuses
cross-origin writes and requires the access token: `MMAI_DASH_ACCESS_TOKEN`, else a private
`~/.config/mmai-dashboard/access_token` created on first use. That keeps out other accounts on the same machine. On an
interactive terminal the server prints a one-click sign-in link; with redirected output it prints only where the token
is. Each browser gets a session: its jobs, model connections, patient workspace and population are its own and
expire after an hour unused.

## Inputs

Paths come from the command line, `MMAI_DASH_*` variables (for example `MMAI_DASH_STORE_DIR`), the site config
(`dashboard.<mode>.<key>` for a mode's own data, `dashboard.<key>` for shared values), or folders under the data root
(`--data-root`, `MMAI_DATA_ROOT` or `paths.data_root`):

| Setting | Mode | Default under the data root | Contents |
| --- | --- | --- | --- |
| `--trial-data` (`dashboard.real.trial_data`) | real | `phi/real_time/trial_data` | The trial extraction run (`inputs.csv`, `protocol/` and `ctgov/` with per-trial results); new results appear within a poll (`--rebuild-poll-seconds`, 30) |
| `--oa-db` (`dashboard.real.oa_db`) | real | `phi/real_time/oa_db_*.duckdb` | The DuckDB copy holding the trial table (the newest file of a glob) |
| `--store-dir` (`dashboard.<mode>.store_dir`) | both | `phi/real_time/dashboard`, `no_phi/dashboard_synthetic` | The trial store, cohort vectors and caches (owner only) |
| `--good-options-catalog` (`dashboard.<mode>.good_options_catalog`) | both | real: `phi/real_time/good_options_catalog/catalog`; synthetic: none | Trials' drugs and mechanism classes; missing: no drugs |
| `--grouping` (`dashboard.grouping`) | both | the bundled example rules | Trial-group rules per center |
| `--trial-management` (`dashboard.<mode>.trial_management`) | both | `phi/real_time/dashboard_trial_management/trial_management.json`, `no_phi/dashboard_trial_management/trial_management.json` | Slots, edited criteria, subcohorts and group placements ([Trial management](#trial-management)); outside the rebuildable store folder |
| `--synthetic-run` (`dashboard.synthetic_run`) | both | `no_phi/synthetic_run` | TrialSpace rounds, the decision model, synthetic mode's trials and patients; or a published run (below) |
| `dashboard.synthetic.trial_cohorts`, `dashboard.synthetic.trial_tables` | synthetic | the run's corpus cohorts and trial tables | Another trial set: a cohort table (or corpus JSON lines) and trial tables merged by `nct_id`; cohorts without the round's vectors are embedded at startup (`--embedding-device`) |
| `dashboard.synthetic.trial_vectors` | synthetic | none | Published TrialSpace vectors of that trial set's cohorts (the store's own `cohort_vectors_*.npz` format, `vectors.write_vectors`), taken at startup when the round's encoder made them; cohorts they lack are embedded |
| `dashboard.real.population_cache` | real | beside the population database | The real patients (see below) |
| `dashboard.guideline_corpora` | both | one source of `dashboard.guideline_catalogs` | The [guideline sources](#guideline-sources) (`id`, `label`, `path` each; the first is the default) |
| `dashboard.guideline_catalogs` | both | `no_phi/space_paradigms_nccn` | Without `guideline_corpora`: the finalized guideline catalogs; without any, the Guidelines sub-tab and Guideline concordance reporting are hidden |

**Published data.** A site config value may name a file or folder on the Hugging Face Hub at a pinned revision,
`hf://datasets/<org>/<name>@<revision>/<path>`; the app reads it from the Hugging Face cache, downloading it on first
use with `--allow-downloads` ([site configuration](../reference/site-config.md#hugging-face-hub-files)). Read-only
inputs only: the extraction store, the GoodOption catalog, the synthetic population and guideline catalogs.
`dashboard.synthetic_run` may name a whole published run, `hf://datasets/ksg-dfci/mmai-synthetic-1226@<revision>`:
before serving, the app builds the run folder it reads under the data root's `no_phi/synthetic_runs/` from the
dataset's corpus, trial tables, patient metadata and notes, and embeds the corpus with the published TrialSpace
(minutes on a GPU, once per data root and revision; `apps.dashboard.hub_run`). The decision model is then the
published MatchEval-1226. The [Hugging Face Space](hf-space.md) runs this way.

The decision model is the synthetic run's trained model (`--decision-model` overrides it, with fallbacks while the
run is still training; Data and models shows which one loaded). It scores in every tab unless a view's toggle chooses
the LLM (Benchmarking always uses it) and runs on `--device`, by default `cuda:0` when CUDA is available, else
Apple silicon (`mps`), an Intel GPU (`xpu`) or the CPU. Its dtype (`--dtype`, `MMAI_DASH_DTYPE`) is `auto` by default: bfloat16, the checkpoint's own, from Ampere on and on
the CPU, and float16 on an older GPU such as a T4, which gave the same answers (see the
[lite Space](hf-space.md#the-lite-space)).

The [decision-model workup check](../api/workup-decision-model.md) loads a second model, the base d1-2B, on first use:
about 4 GB of weights plus the activations of one `token_budget` (about 18 GB in all at the preset's 65,536 tokens).
The site config's `dashboard.<mode>.workup_decision_model` sets it per mode: any key of the preset's
[`workup_decision_model`](../reference/configuration.md#workup_decision_model) section (for example `device`, to
put it on another GPU or the CPU, and a smaller `token_budget`), and `enabled: false`, which hides the method in
both views (the routes refuse it). Without the key it is offered, on the decision model's device.

The default model connection (`--llm-backend`, `--llm-model`) is Claude Haiku 5.5 through a Databricks AI Gateway
when the site config names the gateway (`databricks.host`, `databricks.profile`) and a Haiku endpoint
(`databricks.endpoints.haiku`), else the Vertex profile Gemini 4 Hydrogen (in the site's `vertex.project`). Claude
serves every task: Haiku's default effort (medium) for all of them except the SQL agent (high). The other
endpoints the site names (`sonnet`, `opus`) can be chosen per task. An OpenAI-compatible endpoint is also offered
(`--llm-backend openai`, `--llm-endpoint`, default the site's `endpoints.teacher.url`), and in synthetic mode
[OpenRouter](#openrouter) with a user's own key. Each session can change the connection per task on Data and models.
Patient text and cohort criteria go to the selected endpoints, so use only endpoints authorized for the data.

### Note-by-note workup checks

Two more workup methods, in both the Patient-centric Guidelines sub-tab and Guideline concordance reporting, ask
about each workup item in each note on its own (a note longer than the section's `max_note_chars` in overlapping
parts) and combine the patient-level answer in code ([Note-by-note workup checks](../api/workup-note-by-note.md)).
Applicability is not assessed: every item is taken to apply. Both views choose between them with the session's
[**Checks with**](#guideline-checks-matcheval-or-llm) toggle, above the other methods (**Other methods**); with another
method chosen, neither side of the toggle is.

- **Note by note: LLM** (`note_llm`): one request per workup item per note to the guideline concordance connection
  (the full-note review's, without its backup), 16 in flight; the cost grows with notes × items, and the
  Guidelines sub-tab counts the requests before it runs (`POST /api/guidelines/workup/note-cost`, no model call).
  Each answer is an explanation and done yes/no. Findings show "Done in k of n notes (p%)", the notes that say yes
  (number, date, type) with their explanations, and how many notes could not be read.
- **Note by note: MatchEval + adapter (local, no LLM)** (`note_decision_model`): a decision model in the app reads each
  note as one state with a yes/no question per item; the result is the highest P(done) over the notes against the
  section's cutoffs. Findings show that note, how many notes are at or above the cutoff, the mean, median and 90th
  percentile, a 10-bin histogram and, in the Guidelines sub-tab, each note's P(done) (population reports keep the
  five highest notes). It is MatchEval-1226 with the published MatchEval-Guideline-LoRA-1226 adapter unless the site configures another; no patient
  text leaves the app. The site config's `dashboard.<mode>.workup_note_decision_model` sets it per mode as
  `workup_decision_model` does for the other check: any key of the preset's
  [`workup_note_decision_model`](../reference/configuration.md#workup_note_llm-and-workup_note_decision_model) section (such as
  `device`, `adapter` with `adapter_revision`, or `cutoffs`), and `enabled: false`, which disables the toggle's
  MatchEval side in both views, so the note-by-note check uses the LLM (`/api/meta`'s `workup_note_decision_model`;
  the routes refuse the method). Without the key it is offered, on the decision model's device.

## Guideline checks: MatchEval or LLM

A **Checks with: MatchEval + adapter | LLM** toggle chooses the engine of the guideline checks that have both: the
note-by-note workup check (Patient-centric Guidelines and Guideline concordance reporting) and the Treatment tab's
treatment check. Like **Scores from**, it is one choice per browser session: the same toggle appears in each of
those views, changing it in one changes it in all, and it lasts until the browser tab closes. The default is
**MatchEval + adapter**: MatchEval-1226 in the app with the check's own adapter (MatchEval-Guideline-LoRA-1226 for
workup, MatchEval-TreatmentCheck-LoRA-1226 for treatments), so no patient text leaves the app. **LLM** uses the
session's connection for the task (Guideline concordance checks, Guideline treatment checks), shown beside the
toggle. A side the site turns off (`enabled: false` above), or an LLM connection that cannot send (`/api/llm`'s
`guideline_checks`), is disabled with the reason; where MatchEval is off, the check uses the LLM. Real and synthetic
mode both offer it; the Hugging Face Space turns both MatchEval sides off. The workup review's default method is
the note-by-note check on the toggle's engine (user, 2026-12-26); the other methods are under **Other methods**.

## Decision model or LLM

Wherever the dashboard scores a patient-cohort pair, a **Scores from: Decision model | LLM** toggle chooses who
answers. The choice belongs to the browser session: the same toggle appears in every such view, changing it in one
changes it in all, and it lasts until the browser tab closes. Benchmarking always uses the decision model (an
evaluation must). The Assistant follows it too: each message carries the choice, and its reranks and `score_pairs`
then use the LLM decision checks connection (at most 10 pairs per call, ranked by the LLM's 0-6 score), name the
source and scale in their results, and list each LLM answer under the step, opening the same answer dialog.

| View | Decision model | LLM |
| --- | --- | --- |
| Clinical trial management, Find patients: the candidates' scores, ranking and **Match requirements** | match questions and the common-exclusion question | `score_match_quality_with_llm` and `exclusion_criteria_check_with_llm` |
| Its patient dialog (Criteria check tab) | the pair's answers and the per-criterion check | the same, from the LLM |
| Patient-centric search, Trials: the cohorts' scores, ranking and **Match requirements** | as Find patients | as Find patients |
| Its trial dialog | the pair's answers and the per-criterion check | the same, from the LLM |
| The per-criterion check (both dialogs) | `check_eligibility_criteria` | `check_eligibility_criteria_with_llm` (one request per criterion) |
| Patient-centric search, Guidelines: ranking TrialSpace's candidate spaces | the match score | the LLM's match score |
| Guideline concordance reporting: selecting and ranking a space's candidates | P(reasonable) at least the threshold | the LLM's reasonableness answer is yes |

### Match requirements

Find patients, the Patient-centric Trials view and the Assistant have **Match requirements** in their sidebar: a
result shows only when it meets every requirement checked, by the session's scorer. One choice serves all three for the
browser tab (**Clear All** in Trials restores the default).

| Requirement | Default | Decision model | LLM |
| --- | --- | --- | --- |
| Reasonable consideration | on | P(reasonable) at least `match_quality.reasonableness_cutoff` (0.5) | reasonable: yes |
| No likely common exclusion | on | the common-exclusion question passes | not "clearly excluded" |
| Cancer type, Disease extent, Treatment history, Biomarker | off | that question's P(yes) at least 0.5 | that answer is yes |

- *The four specific requirements* each mean the cohort specifically requires that dimension and the patient's summary
  documents that the patient meets it (the "Matches based on" chips). A cohort open on that dimension, such as a
  basket cohort for cancer type, is left out when it is required.
- *A cohort without common exclusion criteria* passes that requirement. An LLM answer that did not validate does not
  meet a requirement.
- *Results not scored yet* are left out while any requirement is checked, and the line above the list counts them and
  the results the requirements hide. With the decision model, the list keeps scoring the next ten until ten results
  show or every retrieved result is scored. With the LLM, only the first ten are scored as the view opens (its requests
  cost tokens), and **Score the next 10 ... with the LLM** scores more.
- *With nothing checked*, every retrieved result shows, scored or not, as before.
- *The Assistant:* each message carries the choice, and the assistant cannot change it. While any requirement is
  checked, `match_trials` and `match_patients` score their candidates (whatever their `rerank` says) in batches until
  the number asked for meet every requirement, from at most 50 candidates with the decision model or the first 10 with
  the LLM, and list only those, with counts of the candidates scored and those that missed. `score_pairs` marks each
  pair (`meets_requirements`, `misses`). Every scored result lists the specificity questions met (`meets`), so the
  assistant can narrow further when asked and says it did.
- *The Trials disclaimer* leaves out its sentence on biomarker-selected trials while Biomarker is checked, since every
  trial shown then requires a biomarker the patient's summary documents.

**Questions and scales.** The LLM answers the prompts the training teacher labeled with (the package's LLM
functions; the dashboard writes no prompt of its own), on their own scales, never mixed with the decision model's
probabilities:

- *Match:* five yes/no answers (reasonable candidate; cancer type, disease extent, treatment history and biomarker,
  each "required by the cohort and documentedly met"), each with an evidence status and a reason, combined into the
  package's 0-6 match score: 0 unless reasonable, else 1 plus 1 each for cancer type, extent and treatment history and
  2 for biomarker. The badge reads *Possible match (LLM)* or *Unlikely match (LLM)* from the reasonableness answer,
  with the score (for example 3/6).
- *Common exclusions:* "Is this patient clearly excluded from this cohort?" from the cohort's common criteria and the
  patient's other relevant history: yes or no.
- *Per criterion:* for each criterion, yes (does not clearly fail it) or no (clearly fails it), as the decision model's
  question 7.

Under the LLM, lists rank by the 0-6 score, then TrialSpace similarity; pairs the LLM has not scored follow by
similarity. A guideline search ranks every TrialSpace candidate the same way and keeps the top N; a population
search keeps the candidates the LLM finds reasonable, ranked the same way (the decision model's threshold does not
apply). Both searches still come from the package's retrieval, whose decision-model scores are removed from what the
view shows; the guideline report keeps the package's table, marked as the decision model's, below the LLM's ranking.
When both have answered a pair's criteria, the criteria list shows the other scorer's answers too, labeled, with the
criteria they disagree on.

**Cost and latency.** LLM scoring is one request per pair and question (per criterion for the criteria check):

- Lists score only what the view shows: the first ten results as the page opens, then **Score the next 10 ... with
  the LLM** (the LLM does not keep scoring for the [match requirements](#match-requirements)). A run asks only what
  the session has no answer to.
- Every run is a background job of the browser session (its progress shows beside the list), with at most ten
  requests in flight per question family.
- Before a run, the view shows its estimate: requests, the model, and approximate input tokens. A run of more than
  25 requests (a long criteria list, a guideline or population search over many candidates) waits for **confirm**;
  the server refuses it unconfirmed. A list run scores at most 50 pairs, and a search ranks at most 200 candidates.
- Answers are cached in the server's memory for the session, per pair texts, question, connection (backend, endpoint,
  model) and prompt version, and expire with the session.

**Reasoning.** Every LLM answer opens (click the badge, **reasoning**, or **raw output**) to its parsed answer, the
reasoning the backend returned, its raw output, and the whole record as JSON (Copy and Download). What reasoning
there is depends on the backend: an OpenAI-compatible server returns its reasoning text (vLLM's
`reasoning_content`, or what the package's reasoning parser splits off) when the model thinks; Claude through the
Databricks gateway returns summaries of its thinking, which the dashboard requests (the 5.5 models otherwise omit
them; the billing is the same); hosted Gemini on Vertex returns none through this connection. An answer without
reasoning says so.

**The model.** One LLM task on Data and models, **LLM decision checks**, serves the match, common-exclusion and
per-criterion questions. Its default is the app's default connection (Claude Haiku 5.5 through the gateway when the
site names it), and any connector can serve it: an OpenAI-compatible server (**Detect served model**), a Vertex
profile, or another of the gateway's Claude endpoints. It replaced the per-criterion task (`criteria_llm`); a
connection saved under the old name serves the new task.

**Data.** The patient's summary sections and the cohort's criteria go to the task's connection, so use an endpoint
authorized for the data, as for every LLM task. Answers and reasoning stay in the server's memory, visible only to the
session; nothing patient-derived is logged or written to disk.

## Local model server

Every dashboard, in both modes, can run its own model server: Data and models has a **Local model server** section
above Models. It starts one vLLM or llama.cpp (`llama-server`) server on the app's own machine. Both engines serve the
same OpenAI-compatible API on loopback (`127.0.0.1`, a free port), so every LLM task can use it. A machine that cannot
reach a hosted endpoint, such as a Hugging Face Space with a GPU, runs the app with `--local-server-only` (below).

- **Who:** anyone using the app may start, stop and configure the server, on any GPU it finds (user, 2026-11-24).
- **Nothing installed:** without a GPU the section says so (llama.cpp can still run a small model on the CPU); without
  vLLM or llama-server it says which is missing and why, and Start stays off. The README shows how to
  [install llama.cpp](https://github.com/kenlkehl/matchminer-ai-kehl#optional-medgemma-2-on-your-own-machine) on
  macOS and Linux.
- **Apple silicon:** no NVIDIA GPU is listed, but llama.cpp puts every layer on the Mac's GPU (Metal).
- **GPUs:** the GPUs are found automatically (NVML, else `nvidia-smi`, else PyTorch) and refreshed every 5 seconds.
  Each shows its compute capability and a memory bar split into this dashboard, the local server and other
  processes. In a container the driver may list no processes, so all used memory shows as other.
- **Form:** the engine (one that is not installed is disabled, with the reason), the model (a Hugging Face
  repository; default MedGemma 2 E4B), the GGUF file (llama.cpp), the GPUs (default: the one with the most free
  memory), the engine parameters with **Reset to recommended**, and under Advanced extra flags, environment variables
  and vLLM's speculative decoding config. Below the form are the command and the fit warnings: weights against free
  memory, vLLM's memory share against each GPU's free memory, the recipe's hardware limits and the cache's free disk.
- **Recipes:** a known model (`presets/local_servers.yaml`) brings its model card's settings for each engine, and the
  form proposes an engine for the chosen GPUs and says why. Other models get generic settings: vLLM's tensor
  parallelism is the number of GPUs and its memory share is the tightest GPU's (free - 1 GB) / total (vLLM counts the
  dashboard's own models against its share); llama.cpp puts every layer on the GPUs, with four slots sharing one
  unified KV cache.
- **Start:** the files the engine needs are downloaded into the Hugging Face cache first, after a free-space check;
  the status line shows "Downloading 12.3 of 22.0 GB", then the phase (loading weights, allocating the KV cache,
  capturing CUDA graphs) and "Ready" once `/v1/models` lists the served name, with the elapsed time. An engine that
  ends on its own shows "Exited" and its code. The log tail (the command line, then the engine's messages; request
  logging is off) is under **Log**. An app without `--allow-downloads` uses only what the cache already holds.
- **Use:** once ready, **Use for every task** points this browser session's tasks at the server, with its endpoint,
  model and tokenizer, and the **Reasoning** switch beside it. On a task's own form the OpenAI-compatible connector
  has **Use the local server**. With `--local-server-default`, the ready server also becomes the default connection
  of every task in sessions that chose none, until it stops.
- **Stop:** **Stop** ends the engine's whole process group (SIGTERM, then SIGKILL after 45 seconds), so no engine
  worker keeps a GPU. The app stops its server when it exits, on Ctrl-C or SIGTERM; on Linux the engine also gets
  SIGTERM if the app is killed or crashes.
- **A server you run yourself:** a llama-server, vLLM or other OpenAI-compatible server the app does not own can
  be the local model server instead (2026-12-10, user): `--local-server-url host:port` when the app starts, or the
  "Or use a llama.cpp (llama-server) or vLLM server you run yourself" box on Data and models, which is offered only
  where the app listens on loopback (a visitor of a public dashboard could otherwise point everyone's LLM tasks at a
  server of their own). The app reads `/v1/models` and llama.cpp's `/props`: the served model, the context per
  slot, the slots, the build and whether the template has a thinking switch (`llm.local_server.probe_server`). A
  known model (by its served name, or by its GGUF file, such as MedGemma 2's) gets its recipe's served name,
  tokenizer and request profile. For another model, the served name is its own tokenizer when it is a Hub
  repository, else the box's optional tokenizer field names one, else Qwen3's tokenizer estimates prompt lengths.
  A server that needs an API key (an Unsloth server, say) gets it from the box's API key field, or at startup from
  `MMAI_DASH_LOCAL_SERVER_API_KEY` (removed from the app's environment once read) or `--local-server-api-key-file`;
  never from the command line, where other accounts could read it. The key stays in the app's memory
  (`llm.endpoint_keys`), goes in the `Authorization` header of every request to that server (the probe, the checks
  and every LLM task, through each of the package's OpenAI-compatible clients) and to no other address, is never
  logged or sent back (the attach route reads its body by hand, so even a malformed request does not echo it), and
  is forgotten on **Disconnect**.
  It is then the local server in every respect (the default connection, `--local-server-only`'s accepted one,
  **Use for every task**), checked every 15 seconds: while it does not answer, the default connection goes back
  and returns once it does. **Disconnect** stops using it; the app never starts, stops or downloads for it.
  Data and models warns when its context is under 65,536 tokens, since patient summaries send up to 50,000 tokens
  of notes at a time.

**The default model, MedGemma 2 E4B (4-bit, about 5 GB).** Google's medical model on Gemma 4 E4B
(`google/medgemma-2-E4B-it`), under Google's
[Health AI Developer Foundations terms of use](https://developers.google.com/health-ai-developer-foundations/terms).
Its settings come from the model card (verified 2026-12-10), text only:

- **llama.cpp** (`unsloth/medgemma-2-E4B-it-GGUF`): Unsloth's `UD-Q4_K_XL` file (5.1 GB), every layer on the GPU (or
  the Mac's GPU), one slot, flash attention and a q8_0 KV cache. Only 4 of the model's 42 layers keep the whole
  context (18 share earlier layers' KV and 20 keep a 512-token window), so the card's validated 131,072-token context
  needs about 1 GB of KV cache. Two variants by the chosen GPU's free memory: 128K tokens with 9 GB free, else 64K.
  Beside the dashboard's own models (about 4.5 GB, more after scoring) it fits a 16 GB GPU such as a T4.
- **Tokenizer:** Google's repository is gated, so the app counts prompt budgets with Gemma 4 E4B's
  (`google/gemma-4-E4B-it`, not gated): the same chat template and nearly the same tokenizer.
- **Requests:** the card's sampling (Gemma 4's: temperature 1.0, top_p 0.95, top_k 64) in every task, in place of a
  task's own fixed sampling, as for the Nemotron models. Thinking (the template's `enable_thinking`) is off unless the
  **Reasoning** setting turns it on; the app always sends the switch, since llama-server thinks when a request does
  not say. Thinking multiplies each request's time on a small GPU.
- **Tested** with the pinned llama.cpp commit (33aeb17) and the app's own requests: summaries, JSON-schema answers
  with and without thinking.

**Nemotron 3.5 Bolt 74B-A9B (2-bit, about 22 GB),** for GPUs of 40 GB and more. Its settings are copied from NVIDIA's
model cards (verified 2026-11-24), text only:

- **vLLM** (`nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`): the card's recipe needs a vLLM nightly with the b12x
  kernels, which run on Blackwell (SM 12.0 and 12.1) only, so on other GPUs the form proposes llama.cpp. The card's
  flags are kept (fp8 KV cache, b12x and FlashInfer backends, the Mamba cache settings, the LiLiCorr DFlash drafter as
  `speculative_config`, `VLLM_USE_V2_MODEL_RUNNER=1`). The card registers its reasoning parser, `ultra_v3`, from a file
  in the model repository; the spec's `reasoning_parser_plugin` names it, and the download includes it. Left out:
  `--allowed-local-media-path /`, which would let a request read any file on the machine.
- **llama.cpp** (`nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF`): the card's GGUF, every layer on the GPU, one
  unified KV cache and its DFlash drafter (`nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr-GGUF`). The card's
  two recipes are variants chosen by the chosen GPUs' free memory: the 32GB recipe (the full 262,144-token context)
  when 32 GB are free, else the 28GB recipe (65,536 tokens, a q8_0 KV cache). The vision projector (`mmproj`) is left
  out. The app downloads the files itself and starts `llama-server --model <path>`, so the engine never downloads.
- **Requests:** the app sends Bolt NVIDIA's sampling (temperature 1.0, top_p 0.95) in every task, in place of a task's
  own fixed sampling, as for Nemotron 3.5 Super; its thinking switch follows the **Reasoning** setting.

On an L40S (48 GB) Bolt's GGUF, the decision model (about 5 GB) and TrialSpace (about 1 GB) fit on one GPU with
llama.cpp.
`Qwen/Qwen3-0.6B` is also known, as a small model for checking a setup.

**Only the local server.** With `--local-server-only` every LLM task uses the app's own local server, and the
server refuses every other model connection, wherever one is chosen or used:

- **Refused:** the Databricks gateway, Vertex, Azure and any OpenAI-compatible URL, including other loopback
  addresses. A session's or a task's connection, **Use for every task**, the connection check, the Assistant, the
  **Scores from: LLM** checks, criteria classification and trial management's labeling all accept only the ready
  local server (matched by endpoint and served name), and a refused one gets a 400 that says why. The package's
  connection builders apply the same rule (`llm.connections.set_connection_policy`), so no preset section the app
  builds can point anywhere else.
- **Defaults:** the ready server is every task's default (`--local-server-default` is implied). Before it is ready
  there is no default connection: LLM tasks fail with a message pointing to Data and models, and nothing falls back
  to a hosted endpoint the site config names. A connection saved for a server since stopped or restarted is
  dropped.
- **Site config:** no gateway, Vertex or Azure settings are needed (the `--llm-*` options and the site's hosted
  defaults are ignored).
- **Frontend:** Data and models' connection forms offer only the local server. Benchmarking reads stored answers
  and is unaffected.
- **OpenRouter:** with `--allow-openrouter` (synthetic mode), [OpenRouter](#openrouter) with a session's own key is
  accepted too, for example while the server loads or on a machine without a suitable GPU. The forms then offer the
  local server and OpenRouter; nothing else.
- **No local server:** `--no-local-server` (`MMAI_DASH_LOCAL_SERVER_ENABLED=false`, site config
  `local_server.enabled: false`) is for a machine that cannot host an LLM: Data and models says which of the three
  turned the server off (with the flag, how to run MedGemma 2 instead) in place of the server's controls, starting or
  using one is refused, and no autostart runs. With `--local-server-only` and
  `--allow-openrouter` too, OpenRouter is the only connection and every task's default (the presets' default model,
  reasoning off), served by each session's own key.
- **Other network use is unchanged:** Hugging Face model downloads (with `--allow-downloads`) and ClinicalTrials.gov
  fetches.

**Flags** (also `MMAI_DASH_LOCAL_SERVER_ONLY`, `MMAI_DASH_LOCAL_SERVER_AUTOSTART`, `MMAI_DASH_LOCAL_SERVER_URL`,
`MMAI_DASH_LOCAL_SERVER_DEFAULT`, `MMAI_DASH_LLAMA_SERVER`, `MMAI_DASH_ALLOW_OPENROUTER` and
`MMAI_DASH_LOCAL_SERVER_ENABLED`, or the site config's `dashboard.<mode>.local_server` with `only`, `autostart`,
`url`, `default`, `llama_server`, `allow_openrouter` and `enabled`):

| Flag | Effect |
| --- | --- |
| `--local-server-only` | Every LLM task uses the app's local model server; every other connection is refused (implies `--local-server-default`) |
| `--local-server-autostart MODEL\|JSON\|PATH` | Start a server once the decision model has loaded, so vLLM's memory profile sees it: a known model's ID (such as `google/medgemma-2-E4B-it`: its recipe's engine, on the GPU with the most free memory), or a spec (JSON, or a JSON or YAML file). The engine, model and GPUs are enough: the rest comes from the model's recipe, with the variant for the GPUs' free memory |
| `--local-server-api-key-file PATH` | A file holding the `--local-server-url` server's API key (or set `MMAI_DASH_LOCAL_SERVER_API_KEY`) |
| `--local-server-url HOST:PORT\|URL` | Use a llama-server, vLLM or other OpenAI-compatible server you run as the local model server, in place of an autostart: the app reads its model, context and tokenizer, makes it every task's default while it answers, and never starts or stops it |
| `--local-server-default` | Once ready, the server is the default connection of every task in sessions that chose none |
| `--llama-server PATH` | The `llama-server` binary (default: `$MMAI_LLAMA_SERVER`, else `llama-server` on `PATH`) |
| `--allow-openrouter` | Synthetic mode, with `--local-server-only`: also accept OpenRouter with a session's own key |
| `--no-local-server` | Offer no local model server (a machine that cannot host an LLM); with the two above, OpenRouter only |

For example, a Space (the [Hugging Face Space](hf-space.md) sets the same through its site config and `tier.py`):
MedGemma 2 with llama.cpp on the first GPU, the only model connection:

```bash
mmai-dashboard --mode synthetic --allow-downloads --local-server-only \
  --local-server-autostart '{"engine": "llama_cpp", "model": "google/medgemma-2-E4B-it", "gpus": [0]}'
```

The package API is described in [Local model server](../api/local-server.md).

## OpenRouter

In synthetic mode Data and models also offers **OpenRouter (your own API key)** for any task or **Use for every
task**: an OpenRouter model ID and the user's own OpenRouter API key, at the user's own risk. It needs no site
config and no GPU, so it also serves when no local model server can run.

- **Models:** any OpenRouter model ID may be typed; the form suggests some (`presets/openrouter.yaml`, IDs from
  OpenRouter's model list): Nemotron 3.5 Super (the model the synthetic training data was generated and labeled
  with; the default), Claude Haiku, Sonnet and Opus 5.5, and open models with JSON-schema output
  (Qwen3.8 Flash, DeepSeek V4.1 Flash, GLM 5.3, Kimi K3).
- **The key:** pasted once per browser session and kept only in the app's memory for that session: never written
  to disk, logged, put in an error or an export, or sent back to the browser (the form shows only "key set" and its
  last four characters). It is sent only to `https://openrouter.ai/api/v1`, and forgotten when the session expires
  or the user removes it. The key and the synthetic data the tasks send go to OpenRouter under the user's own
  account, which is billed for them.
- **Requests** (`matchminer_ai.llm.openrouter`): every task answers in its JSON schema (`response_format`), with
  `provider.require_parameters` so that only providers honouring every parameter serve it. Reasoning goes through
  OpenRouter's `reasoning` parameter: Claude gets the same efforts as through the gateway (medium, high for the query
  writers) as `reasoning.effort` and `verbosity`, and no temperature, top_p or top_k; other models get their model
  profile's sampling (Nemotron 3.5 Super: NVIDIA's) and the **Reasoning** switch as `reasoning.enabled`. Outputs are
  capped at 65,536 tokens. Prompt budgets count UTF-8 bytes, except for a model whose preset names its own
  tokenizer (Nemotron 3.5 Super): its summary prompts are budgeted in its tokens. A summary prompt over the budget
  fails with its size and the budget, and a model with a longer context is the remedy.
- **Errors:** fixed texts for a refused key (401), too few credits (402), a refused model or input (403), no
  provider for the parameters (404) and rate limits (429); response bodies are not kept.
- **Connection check:** reads the key's own record and the public model list, and checks that the model offers
  JSON-schema output; it sends no prompt.
- **Real mode never offers OpenRouter.** Its routes, the connection checks and the package's connection builders
  (`llm.connections.set_connection_policy`, the mechanism `--local-server-only` uses) refuse it, and
  `allow_openrouter` is an error there. OpenRouter cannot be the app's default connection (`--llm-backend`), since
  the key is per session.

## Real patients

Real mode's patients are a preprocessed population cache: summaries with precomputed TrialSpace vectors, and the
source notes, read on demand. It is built offline from a population DuckDB database (`dashboard.real.population_duckdb`)
with `patient_summary` (`mrn`, `patient_summary`, `patient_boilerplate`, `is_current`) and `patient_notes` (`id`,
`mrn`, `rpt_text`, `narrative_text`, `event_date`, `note_source`) tables:

- `python -m matchminer_ai.apps.dashboard.guidelines.preprocess_population` builds the cache (0700, with 0600 files)
  beside the database; `--limit N` builds it for a seeded sample of N patients. `--summaries` takes the summaries
  from a `summarize_patients` run's Parquet files instead of `patient_summary`; their New treatment reasonable section
  (`new_treatment_reasonable_text`, `new_treatment_reasonable_as_of`) is kept, when they have it, and shown with the
  patient.
- `python -m matchminer_ai.apps.dashboard.guidelines.preprocess_extractions` builds structured extraction records for
  the Structured data view, the extraction-based workup checks and criteria screening (`--phi` for a population
  cache; `--population-sample` for synthetic mode's default Population sample). Every note goes to the LLM endpoint
  given, so use one authorized for the notes:
  - an OpenAI-compatible server (`--endpoint`, `--server-registry`); the adaptive limit starts at `--concurrency`;
  - or Claude through the site's Databricks gateway (`--claude haiku`): the limit starts at 32 and grows to
    `--concurrency` while requests succeed, halving on rate limits or dropped connections. Each request's status and
    token counts (never content) go to `<output>.gateway_requests.jsonl`, totaled in the store's manifest;
    `python -m matchminer_ai.llm.gateway_usage <log> --rates <input>,<output> --long-rates <input>,<output>
    --discount <fraction>` reports tokens, cache reads, throughput, latency, the concurrency over time, when rate limits
    began, and the cost, each request priced in its own band (prompts over 100,000 tokens at the long rates).
  - Patient-level prompts through Claude stay under a budget (85,000 tokens for the notes and the record so far): each
    request takes only the notes that fit beside the record, so long histories need more, smaller requests rather than
    prompts in Haiku's long-prompt price band. Only a record too large to fit with any note goes over.

Both read `MMAI_SITE_CONFIG` and `MMAI_DATA_ROOT`. `examples/guidelines/` has workup spot checks and benchmarks on
synthetic notes.
