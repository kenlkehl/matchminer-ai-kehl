"""Grand retrospective analysis of the v23 pipeline on real patients (PHI), one summary per note timepoint.

User, 2026-12-15: every patient of the EHR extract with clinical text in the study window (2024-2025 until the
user moved it to 2025-01-01 through 2026-06-01 on 2026-12-23; ``definitions.WINDOW_*``), without regard to the
train/validation/test splits, processed as of EACH new clinical note:

- a serial patient summary (the package's ``summarize_patient_notes``, Nemotron on an OpenAI-compatible server)
  current at every timepoint, with its "New treatment reasonable" call;
- structured extraction records current at every timepoint: the patient-level record as of the timepoint
  (``extract_patient_records(..., segments=...)``) and note-level records of the study-window notes
  (``extract_document_records``);
- outcomes from the structured tables: a new antineoplastic agent or a therapeutic trial start within 30 days
  (MEDICATIONS_SUMMARY, PROTOCOL_ENROLLMENT), and trial enrollment within 30 days (90-day sensitivity);
- the DFCI trials open at each timepoint (a hybrid accrual window; ``trials.py``), the top 30 TrialSpace cohorts
  among them, MatchEval's reasonable-consideration answer, and the per-criterion decision-model screen
  (potentially eligible = reasonable and no criterion line clearly failed);
- a trial-centric view (user, 2026-12-15): per trial and calendar year, patients ever potentially eligible while
  it was open (MatchEval reasonable, with the package's trial-centric cutoff search), how many enrolled, and how
  many enrolled without being flagged;
- analyses (``analysis.py``): the summary's call against starting new treatment, with demographic interactions;
  trial enrollment in three denominators (all timepoints, treatment-ready ones, those followed by a new treatment)
  and demographic associations within each.

Definitions confirmed by the user on 2026-12-15 are recorded in ``definitions.py``.

Table 1 (``table1.py``; not a stage, run once the outcomes stage is complete): patient characteristics from the
structured data, including cancer type and the disease center with the most study-window clinical notes.

A timepoint is a patient-day with at least one clinical note in the window (notes of one day cannot be ordered).
Each timepoint's summary and patient-level record read every clinical note, imaging report and pathology report
dated on or before that day; nothing dated later.

Stages (resumable, each writes a path-free ``stage_receipt.json`` last; ``run.py`` orders them):

  cohort      patients, timepoints and their notes, in patient batches
  summaries   one summary per timepoint (LLM)
  extraction  patient-level records per timepoint and note-level records (LLM)
  outcomes    demographics, new-treatment and trial-enrollment outcomes per timepoint (structured tables)
  trials      the trial universe, each trial's open window, and its cohorts
  matching    TrialSpace retrieval among open trials, MatchEval, the per-criterion screen, trial-centric scoring (GPU)
  analysis    the analytic table, regression models, the trial-centric table and report.md
  enrolled_rerank  each enrolled trial's rank when TrialSpace's top 50 at its timepoints is re-ranked by
              the MatchEval composite (GPU; after matching), with its own report.md

Every output describes real patients: directories 700, files 600 (umask 077), outputs only under the site's PHI
roots, and logs carry counts only.
"""
