"""Study definitions of the grand retrospective (user decisions of 2026-12-15), in one place.

Changing any of these changes the stage identities that read them, so finished stages are not silently reused.
"""

from __future__ import annotations

#: Timepoints: patient-days with a clinical note in this window (inclusive). User, 2026-12-23: "sample the patients
#: from Jan 1 2025 through June 1 2026 so I have follow up data to assess treatment outcomes" (instead of 2024-2025,
#: given how the held-out trials were separated from training). The extract ends 2026-09-12 (``EXTRACT_END``), so
#: the last timepoints keep their 90-day outcome window.
WINDOW_START = "2025-01-01"
WINDOW_END = "2026-06-01"

#: Report sources (``retro_cohorts.notes.REPORT_FILES`` keys) read for summaries and patient-level records.
NOTE_SOURCES = ("clinical", "imaging", "path")
#: The source whose notes define timepoints.
TIMEPOINT_SOURCE = "clinical"

#: Outcome windows after a timepoint T: events dated in (T, T + days].
NEW_TREATMENT_DAYS = 30
ENROLLMENT_DAYS = 30
ENROLLMENT_SENSITIVITY_DAYS = 90

#: New treatment = first-ever administration of an antineoplastic agent (MEDICATIONS_SUMMARY), or a therapeutic
#: trial registration or research-plan start. Antineoplastic: the agent's NCIt concept is Antineoplastic Agent
#: (C274) or below it; these routes do not count (ophthalmic and skin-directed use).
ANTINEOPLASTIC_NCIT = "C274"
EXCLUDED_ROUTES = ("Intravitreal", "Topical", "Ophthalmic", "Intraocular", "Transdermal")

#: A masked therapeutic registration (STUDY_NBR '0000') takes the protocol of the patient's research chemo plan
#: starting this many days before to after it (retro_cohorts.research_plans' rule: 14 before, 90 after).
MASKED_PLAN_BEFORE_DAYS = 14
MASKED_PLAN_AFTER_DAYS = 90

#: Retrieval and the decision model.
TOP_K = 30
REASONABLE_CUTOFF = 0.5      # match_quality.reasonableness_cutoff
CRITERION_FAIL_CUTOFF = 0.5  # criteria_check.fail_cutoff

#: OnCore statuses (October 2026 dump) that mean a protocol was still accruing at the extract.
ACCRUING_STATUSES = ("OPEN TO ACCRUAL",)

#: The structured extract's last day (a still-open window ends here).
EXTRACT_END = "2026-09-12"


def as_identity() -> dict:
    """The definitions as a stage identity."""
    return {k: v for k, v in globals().items() if k.isupper()}
