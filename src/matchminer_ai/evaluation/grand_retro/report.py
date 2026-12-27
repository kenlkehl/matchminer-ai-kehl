"""The analysis stage's ``report.md``: the run's methods and results in one self-contained document (v8: with the
guideline sections of ``guideline_report`` when the guideline stages are complete; v9: section 8.5's re-ranked
orders from the ``enrolled_rerank`` stage when it is complete and built on this run's matching; v10: how the models
were trained (4.6, ``training_report``), the distillation-fidelity evaluations (4.7 and 8.11, ``fidelity_report``),
the guideline checks by MatchEval and its adapters (8.10, ``guideline_report``) and the run folder's
``run_notes.json`` among the points to keep in mind; v11: the companion MatchMiner-Genomics comparison (4.8, 8.12,
``genomics_report``) named in the run notes; v12: section 8.10 names the adapter of each check throughout;
v13: links to the figures the run notes name, the training trials' CONSORT-style diagram in 4.6 and section 10;
v14: four rankers (base EmbeddingGemma 2, TrialSpace, and TrialSpace re-ranked by MatchEval's P(reasonable) or composite)
with P@k and MAP@20 in 4.7 and 8.11 (stage ``fidelity_rankers``); every rate names its numerator and denominator;
v15: which build of the teacher (FP8 or NVFP4) served each fidelity match label, and the two labelings' agreement by
build, in 4.7, 8.11 and the caveats (stage ``label_builds``); v16: rewritten for a reader who knows oncology and AI
but not MatchMiner-AI: a summary of findings, a plain-language account of MatchMiner-AI and a glossary, the study design
and data, then each analysis with its question, its methods and its results together; the model training and the
run's files in appendices. Section numbers are given at render time (``number_sections``), so cross-references stay
right when a run leaves a section out; v17: per-patient columns count each patient once, in their category at their
first timepoint (study entry, or the first timepoint of the table's own set), and section 2.5 gives age at the first
timepoint).

User, 2026-12-25: "rewrite and regenerate report so it is more self-contained for a naive reader--including data
sources, denominators, explanations of model inputs and outputs. think like a document i can refer to in isolation
when i write the manuscript section with these results."

``gather`` collects what the report needs: the analysis outputs just written (``summary.json`` and the model, rate
and trial-centric tables) and the upstream stages' receipts (their settings and counts: cohort, summaries, outcomes,
trials, trial_cohorts, matching). ``render`` writes the markdown from that alone, so its text and its numbers come
from the same run. The definitions it states are those of the code that produced the numbers (``definitions``, the
stages' rules, ``analysis.recode_demographics``): change the text when the rules change.

Aggregate counts only, NOT small-cell suppressed: counts of 1-10 must be suppressed before numbers leave the PHI root
(Table 1's rule).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from datetime import date
from pathlib import Path

import pandas as pd

from . import definitions as d
from .common import (
    COHORT,
    ENROLLED_RERANK,
    FIDELITY_GUIDELINES,
    FIDELITY_RANKERS,
    FIDELITY_TRIALS,
    GUIDELINES,
    KIND,
    LABEL_BUILDS,
    MATCHING,
    OUTCOMES,
    SUMMARIES,
    TREATMENT,
    TREATMENT_DM,
    TRIAL_COHORTS,
    TRIALS,
    WORKUP,
    WORKUP_DM,
    completed_receipt,
    stage_dir,
)
from .fidelity_report import fidelity_receipts
from .matching import QUESTION_CUTOFF

#: The upstream stages whose receipts (settings and counts) the report reads; trial_cohorts, the guideline stages
#: (guidelines, workup, treatment and their decision-model versions), the fidelity stages (with label_builds) and
#: enrolled_rerank are optional.
RECEIPTS = (COHORT, SUMMARIES, OUTCOMES, TRIALS, TRIAL_COHORTS, MATCHING, GUIDELINES, WORKUP, TREATMENT, WORKUP_DM,
            TREATMENT_DM, FIDELITY_TRIALS, FIDELITY_GUIDELINES, FIDELITY_RANKERS, LABEL_BUILDS, ENROLLED_RERANK)
#: Run-specific notes (a JSON object with a "notes" list of sentences) in the run folder, printed among the points to
#: keep in mind: facts about this run that its receipts do not record (such as which model builds served it).
RUN_NOTES = "run_notes.json"
#: The figures the run notes may name under "figures" (key -> a PDF's path), each linked where its description says.
FIGURES = {"trial_selection": "Selection of the training trials (CONSORT-style flow diagram; \u27e6s:training\u27e7, "
                               "steps 1-2)"}
#: The stages enrolled_rerank is built on: its summary is used only when they are this run's current receipts.
RERANK_UPSTREAM = (MATCHING, OUTCOMES, SUMMARIES)

FACTOR_TEXT = {
    "age_group": ("Age group", "Age on the timepoint's date: <50, 50 to <65, 65 to <75, 75 or older (Unknown when "
                               "the birth date is missing)."),
    "sex": ("Sex", "Gender as recorded (Female, Male); where it is neither, sex at birth; otherwise Other/unknown."),
    "race": ("Race", "Derived race: White; Black (Black or African American); Asian; Other/multiple (another race, or "
                     "more than one); Unknown (unknown, declined or missing)."),
    "ethnicity": ("Ethnicity", "Hispanic indicator: Hispanic, Non-Hispanic, Unknown (missing)."),
    "language": ("Primary language", "English; Non-English/unknown (any other recorded language, or unknown, declined "
                                     "or missing). Unknown was merged into the non-English group on 2026-12-25: alone "
                                     "it was 0.2% of timepoints with no enrollments, which made the enrollment models "
                                     "inestimable (separation)."),
    "marital": ("Marital status", "Married/partnered (married, civil union or life partner); Not married/partnered "
                                  "(any other recorded status); Unknown (unavailable, declined or missing)."),
    "payer": ("Primary payer", "The tumor registry's primary payer at the patient's latest cancer diagnosis on or "
                               "before the timepoint: Private (private insurance, or insurance not otherwise "
                               "specified); Medicare; Medicaid (including Medicare with Medicaid eligibility); "
                               "Other/unknown (uninsured, unknown, TRICARE, VA, military, Indian Health Service, or no "
                               "registry diagnosis by the timepoint). Uninsured was merged into Other/unknown on "
                               "2026-12-25: alone it had no enrollments on most trial lists."),
    "distance": ("Distance", "Miles from the cancer center's main campus (demographics table): <10, 10 to <25, "
                             "25 to <50, 50 or more, Unknown."),
    "portal": ("Patient portal", "Patient-portal account status: Active (activated), Not active (any other recorded "
                                 "status), Unknown (missing)."),
}

DENOMINATOR_TEXT = {
    "all": ("All timepoints", "every timepoint"),
    "treatment_reasonable": ("Summary says new treatment reasonable",
                             "timepoints whose summary answered Yes to \"New treatment reasonable\""),
    "new_treatment_started": ("New treatment started within 30 days",
                              "timepoints followed by a new treatment start within "
                              f"{d.NEW_TREATMENT_DAYS} days (an outcome of \u27e6s:outcomes\u27e7)"),
}

LIST_TEXT = {
    "reasonable": ("Reasonable", f"MatchEval's P(reasonable consideration) >= {d.REASONABLE_CUTOFF}"),
    "eligible": ("Potentially eligible", "reasonable, and no criteria line clearly failed in the per-criterion check "
                                         f"(every line's P(not clearly failing) >= {d.CRITERION_FAIL_CUTOFF})"),
    **{key: (label, f"reasonable, and P(yes) >= {QUESTION_CUTOFF} that the cohort specifically requires {what} "
                    "that the patient documentedly has")
       for key, label, what in (("cancer_type", "Cancer type specific", "a cancer type"),
                                ("burden", "Burden specific", "a disease burden or extent"),
                                ("treatment_history", "Treatment history specific", "a treatment history"),
                                ("biomarker", "Biomarker specific", "a biomarker"))},
}

INPUT_TEXT = {
    "clinical": "clinical notes", "imaging": "imaging reports", "path": "pathology reports",
    "pt_info": "patient table (birth and death dates, gender, sex at birth)",
    "pt_demographics": "demographics table (race, ethnicity, primary language, marital status)",
    "prd_demographics": "second demographics table (distance from the main campus, patient-portal status)",
    "cancer_reg_dx": "tumor registry diagnoses (diagnosis dates, primary payer at diagnosis)",
    "medications_summary": "medication administrations (agents with their NCIt codes, start dates and routes)",
    "treatment_plan": "treatment plans (research chemotherapy plans on a protocol, their start dates)",
    "protocol_enrollment": "protocol enrollment (therapeutic registrations; the protocols' accrual open and close "
                           "dates)",
    "oncore_status": "clinical trial management system (OnCore) protocol list, October 2026 (status, NCT ID)",
    "dfci_trials": "the cancer center's therapeutic trial list (protocol numbers and NCT IDs)",
    "enrolled_cohorts": "cohorts previously extracted from the ClinicalTrials.gov listings of trials with enrollees",
    "oa_cohorts": "cohorts previously extracted from the ClinicalTrials.gov listings of other open trials",
    "training_trials": "the trials sampled to generate MatchEval's and TrialSpace's synthetic training data "
                       "(excluded)",
}

WINDOW_RULES = {
    "accrual_dates": "the protocol's accrual open date to its accrual close date",
    "accrual_open_still_accruing": "accrual open date, no close date, still accruing at the extract: through the "
                                   "extract's end",
    "accrual_open_last_activity": "accrual open date, no close date, no longer accruing: through its last registration "
                                  "or research-plan start",
    "first_plan_still_accruing": "no accrual dates (registrations masked or none), still accruing: from its first "
                                 "research-plan start through the extract's end",
    "ctgov_start_still_accruing": "no accrual dates or research plans, still accruing: from its ClinicalTrials.gov "
                                  "start date through the extract's end",
    "v22_plan_window": "no accrual dates, no longer accruing: its first to last research-plan start",
    "ctgov_window": "no accrual dates or research plans, no longer accruing: its ClinicalTrials.gov start to "
                    "completion date",
}

OUTPUT_FILES = {
    "report.md": "this report",
    "summary.json": "every number of the report's tables, by section",
    "analytic_table.parquet": "one row per timepoint: outcomes, the summary's call, list sizes, covariates",
    "treatment_models.parquet": "the new-treatment models (crude, adjusted, interactions, stratified): every term "
                                "with OR, 95% CI, p and the fit's stability",
    "enrollment_models.parquet": "the demographic model of every enrollment outcome in every denominator",
    "enrollment_rates.parquet": "enrollment rates by covariate level, for every outcome and denominator",
    "trial_centric.parquet": "the trial-centric counts per trial and year",
    "treatment_concordance_models.parquet": "the treatment-concordance multinomial models: every term's RRR per "
                                            "category with 95% CI, p and the fit's stability",
    "treatment_concordance_rates.parquet": "treatment-concordance categories by covariate level",
    "workup_models.parquet": "the workup item models: every term with OR, 95% CI, p and the fit's stability",
    "workup_rates.parquet": "workup items done and completion by covariate level",
    "treatment_concordance_dm_models.parquet": "the treatment-concordance models on the verdicts of MatchEval + its "
                                               "TreatmentCheck adapter (\u27e6s:adapters\u27e7)",
    "treatment_concordance_dm_rates.parquet": "treatment-concordance categories by covariate level, verdicts of "
                                              "MatchEval + its TreatmentCheck adapter",
    "workup_dm_models.parquet": "the workup item models on the item states of MatchEval + its Guideline adapter",
    "workup_dm_rates.parquet": "workup items done and completion by covariate level, item states of MatchEval + its "
                               "Guideline adapter",
}


# ------------------------------------------------------------------------------------------------- gather


def _receipt(root, name):
    try:
        return completed_receipt(stage_dir(root, name), KIND.format(name))
    except (ValueError, OSError):
        return None


def current_receipt(root, name, required=()):
    """Stage ``name``'s receipt when it is complete and every upstream receipt it was built on (its identity's
    ``upstream``) is this run's current one, with ``required`` among them; else None (absent, incomplete or stale)."""
    r = _receipt(root, name)
    if not r:
        return None
    built_on = (r.get("identity") or {}).get("upstream") or {}
    if any(s not in built_on for s in required):
        return None
    for stage_name, receipt in built_on.items():
        current = _receipt(root, stage_name)
        if not current or receipt != current.get("receipt_id"):
            return None
    return r


def rerank_receipt(root):
    """The enrolled_rerank stage's receipt when it is complete and built on this run's current matching, outcomes and
    summaries receipts; else None (absent, incomplete or stale)."""
    return current_receipt(root, ENROLLED_RERANK, RERANK_UPSTREAM)


def run_notes(root) -> list[str]:
    """The run folder's ``run_notes.json`` notes, or none."""
    path = Path(root) / RUN_NOTES
    if not path.exists():
        return []
    notes = json.loads(path.read_text()).get("notes") or []
    return [str(n) for n in notes if str(n).strip()]


def run_figures(root, out=None) -> dict[str, dict]:
    """The figures the run notes name (``"figures": {key: a PDF's path}``, keys of ``FIGURES``): key -> {"pdf",
    "pages" (its PNG pages, ``<stem>_page<N>.png`` in page order, else ``<stem>.png``), "sha256" (the PDF's)}, plus,
    given the report's folder ``out``, "links" (the same paths relative to it, for the report's links). A figure
    named but missing, or an unknown key, is an error rather than a silently missing link."""
    path = Path(root) / RUN_NOTES
    named = (json.loads(path.read_text()).get("figures") or {}) if path.exists() else {}
    found = {}
    for key, value in named.items():
        pdf = Path(value)
        if key not in FIGURES:
            raise ValueError(f"{RUN_NOTES}: unknown figure {key!r} (known: {', '.join(FIGURES)})")
        if not pdf.is_file() or pdf.suffix != ".pdf":
            raise ValueError(f"{RUN_NOTES}: figure {key!r} is not an existing PDF")
        numbered = {}
        for png in pdf.parent.glob(f"{pdf.stem}_page*.png"):
            m = re.fullmatch(rf"{re.escape(pdf.stem)}_page(\d+)\.png", png.name)
            if m:
                numbered[int(m.group(1))] = png
        pages = [numbered[k] for k in sorted(numbered)] or [p for p in [pdf.with_suffix(".png")] if p.is_file()]
        fig = {"pdf": str(pdf), "pages": [str(p) for p in pages],
               "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest()}
        if out is not None:
            def rel(p):
                return os.path.relpath(p, out).replace(" ", "%20")
            fig["links"] = {"pdf": rel(pdf), "pages": [rel(p) for p in pages]}
        found[key] = fig
    return found


def figure_links(ctx, key) -> str:
    """Markdown links to a run-notes figure (its PDF, then its PNG pages), or "" without it."""
    links = ((ctx.get("figures") or {}).get(key) or {}).get("links")
    if not links:
        return ""
    pages = links["pages"]
    png = (f"; PNG {', '.join(f'[page {i}]({p})' for i, p in enumerate(pages, 1))}" if len(pages) > 1
           else f"; [PNG]({pages[0]})" if pages else "")
    return f"[PDF]({links['pdf']}){png}"


def gather(root, out) -> dict:
    """Everything ``render`` reads, from the analysis folder ``out`` and the run's receipts."""
    import statsmodels

    out = Path(out)

    def table(name):
        path = out / name
        return pd.read_parquet(path) if path.exists() else pd.DataFrame()

    from . import fidelity_report, genomics_report
    from .guideline_analysis import decision_model_receipts

    receipts = {name: _receipt(root, name) for name in RECEIPTS}
    receipts[ENROLLED_RERANK] = rerank_receipt(root)
    dm = decision_model_receipts(root)
    receipts.update({name: dm.get(name) for name in (WORKUP_DM, TREATMENT_DM)})
    current = fidelity_receipts(root)
    receipts.update({name: current.get(name) for name in (FIDELITY_TRIALS, FIDELITY_GUIDELINES, FIDELITY_RANKERS,
                                                          LABEL_BUILDS)})
    rerank = None
    if receipts[ENROLLED_RERANK]:
        rerank = json.loads((stage_dir(root, ENROLLED_RERANK) / "summary.json").read_text())
    return {"run": Path(root).name, "generated": date.today().isoformat(),
            "receipts": receipts, "rerank": rerank, "fidelity": fidelity_report.load(root),
            "run_notes": run_notes(root), "figures": run_figures(root, out),
            "genomics": genomics_report.load(root),
            "summary": json.loads((out / "summary.json").read_text()),
            "treatment_models": table("treatment_models.parquet"),
            "enrollment_models": table("enrollment_models.parquet"),
            "enrollment_rates": table("enrollment_rates.parquet"),
            "trial_table": table("trial_centric.parquet"),
            "concordance_models": table("treatment_concordance_models.parquet"),
            "concordance_rates": table("treatment_concordance_rates.parquet"),
            "workup_models": table("workup_models.parquet"),
            "workup_rates": table("workup_rates.parquet"),
            "concordance_dm_models": table("treatment_concordance_dm_models.parquet"),
            "workup_dm_models": table("workup_dm_models.parquet"),
            "files": [name for name in OUTPUT_FILES if (out / name).exists() or name == "report.md"],
            "software": {"statsmodels": statsmodels.__version__, "pandas": pd.__version__}}


# ------------------------------------------------------------------------------------------------- formatting


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _n(v) -> str:
    return "-" if _missing(v) else f"{int(v):,}"


def _pct(v, digits=1) -> str:
    """A percentage; more digits when rounding would show 0% or 100% for a share that is neither."""
    if _missing(v):
        return "-"
    while digits < 4 and 0 < v < 1 and f"{100 * v:.{digits}f}" in (f"{0:.{digits}f}", f"{100:.{digits}f}"):
        digits += 1
    return f"{100 * v:.{digits}f}%"


def _of(a, b) -> str:
    """``a of b (a/b%)``."""
    return f"{_n(a)} of {_n(b)} ({_pct(a / b)})" if b and not _missing(a) else f"{_n(a)} of {_n(b)}"


def _rate(a, b) -> str:
    return f"{_n(a)} ({_pct(a / b)})" if b and not _missing(a) else _n(a)


def _num(v, digits=1) -> str:
    if _missing(v):
        return "-"
    return f"{v:,.0f}" if float(v).is_integer() else f"{v:,.{digits}f}"


def _or(v) -> str:
    if _missing(v):
        return "-"
    return ">1000" if v > 1000 else ("<0.001" if v < 0.001 else f"{v:.2f}")


def _p(v) -> str:
    if _missing(v):
        return "-"
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def _ci(r) -> str:
    return f"{_or(r.odds_ratio)} ({_or(r.ci_low)} to {_or(r.ci_high)})"


def _level_term(term: str) -> str:
    """``C(race, Treatment(reference='White'))[T.Black]`` -> ``Race: Black vs White``; ``ntr`` -> the call."""
    import re

    def one(t):
        if t == "ntr":
            return "Summary says new treatment reasonable (Yes vs No)"
        m = re.fullmatch(r"C\((\w+), Treatment\(reference='(.*)'\)\)\[T\.(.*)\]", t)
        if not m:
            return t
        label = FACTOR_TEXT.get(m.group(1), (m.group(1),))[0]
        return f"{label}: {m.group(3)} vs {m.group(2)}"
    return " x ".join(one(t) for t in term.split(":"))


def _order(factor) -> list[str]:
    """A covariate's categories in reading order (Table 1's), the reference first among them."""
    from .table1 import ORDER

    return list(ORDER.get(factor, []))


def _level_rank(factor, level) -> tuple:
    from .analysis import FACTORS

    order = _order(factor)
    return (FACTORS.index(factor) if factor in FACTORS else len(FACTORS),
            order.index(level) if level in order else len(order), str(level))


def _term_rank(term: str) -> tuple:
    """Sort key of a model term: the call first, then covariates in FACTORS order and their categories in order."""
    import re

    if term == "ntr":
        return (-1, 0, "")
    m = re.fullmatch(r"C\((\w+), Treatment\(reference='(.*)'\)\)\[T\.(.*)\]", term)
    return _level_rank(m.group(1), m.group(3)) if m else (99, 0, term)


def _sorted_terms(m: pd.DataFrame) -> pd.DataFrame:
    return m.iloc[sorted(range(len(m)), key=lambda i: _term_rank(m.term.iloc[i]))]


def _sorted_levels(m: pd.DataFrame) -> pd.DataFrame:
    return m.iloc[sorted(range(len(m)), key=lambda i: _level_rank(m.factor.iloc[i], m.level.iloc[i]))]


def _outcome_label(key: str) -> str:
    """``enrolled_on_burden_30d`` -> ``On a trial of the burden specific list, 30 days``."""
    import re

    m = re.fullmatch(r"enrolled_(any|on_(\w+?))_(\d+)d", key)
    if not m:
        return key
    what = "On any trial" if m.group(1) == "any" else \
        f"On a trial of the {LIST_TEXT.get(m.group(2), (m.group(2),))[0].lower()} list"
    return f"{what}, {m.group(3)} days"


def _table(header, rows) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *["| " + " | ".join(str(c) for c in row) + " |" for row in rows], ""]


def _content(ctx, name) -> dict:
    receipt = ctx["receipts"].get(name) or {}
    return receipt.get("content") or {}


def _identity(ctx, name) -> dict:
    receipt = ctx["receipts"].get(name) or {}
    return receipt.get("identity") or {}


def _model(identity, key):
    value = (identity.get("models") or {}).get(key)
    return f"{value[0]} (revision {value[1][:8]})" if isinstance(value, (list, tuple)) and len(value) == 2 else "-"


# ------------------------------------------------------------------------------------------------- numbering

#: Headings and cross-references are written as tokens and numbered once the whole report is assembled
#: (``number_sections``), so the numbers follow the sections a run has: an analysis whose stages have not run is
#: left out and the rest close up.
_HEAD = re.compile(r"^(#{2,4}) ⟦(h|a):(\w+)⟧ (.*)$")
_REF = re.compile(r"⟦(s|S|n):(\w+)⟧")


def H(level: int, key: str, title: str) -> str:
    """A numbered heading (markdown level 2 to 4); ``number_sections`` gives it its number."""
    return f"{'#' * level} ⟦h:{key}⟧ {title}"


def appendix(key: str, title: str) -> str:
    """A lettered appendix heading (level 2)."""
    return f"## ⟦a:{key}⟧ {title}"


def sec(key: str) -> str:
    """``section 4.2`` (or ``Appendix A``) for section ``key``."""
    return f"⟦s:{key}⟧"


def Sec(key: str) -> str:
    """``Section 4.2``, to begin a sentence."""
    return f"⟦S:{key}⟧"


def num(key: str) -> str:
    """The bare number of section ``key`` (``4.2``, or ``A``)."""
    return f"⟦n:{key}⟧"


def number_sections(text: str) -> str:
    """Number the heading tokens in order (level 2: 1, 2, ...; level 3: 1.1, ...; appendices A, B, ...) and resolve
    the cross-references; a reference to a section the run does not have reads "an omitted section"."""
    numbers, counters, letter, lines = {}, [0, 0, 0], 0, []
    for line in text.split("\n"):
        m = _HEAD.match(line)
        if not m:
            lines.append(line)
            continue
        hashes, kind, key, title = m.groups()
        if kind == "a":
            letter += 1
            numbers[key] = ("Appendix", chr(64 + letter))
            lines.append(f"## Appendix {chr(64 + letter)}. {title}")
            continue
        level = len(hashes) - 2
        counters[level] += 1
        counters[level + 1:] = [0] * (2 - level)
        label = ".".join(str(c) for c in counters[:level + 1])
        numbers[key] = ("section", label)
        lines.append(f"{hashes} {label}{'.' if level == 0 else ''} {title}")

    def ref(m):
        kind, key = m.groups()
        if key not in numbers:
            return "-" if kind == "n" else ("An omitted section" if kind == "S" else "an omitted section")
        what, label = numbers[key]
        if kind == "n":
            return label
        word = what if what == "Appendix" else (what.capitalize() if kind == "S" else what)
        return f"{word} {label}"

    return _REF.sub(ref, "\n".join(lines))


def analysis_section(level: int, key: str, title: str, question: str, methods: list[str],
                     results: list[str]) -> list[str]:
    """One analysis: its numbered heading, the question it answers, then its methods and its results."""
    sub = "#" * (level + 1)
    return [H(level, key, title), "", f"**Question.** {question}", "", f"{sub} Methods", "", *methods,
            f"{sub} Results", "", *results]


# ------------------------------------------------------------------------------------------------- front matter


def _title(ctx) -> list[str]:
    c = ctx["summary"].get("cohort", {})
    return [f"# MatchMiner-AI on real patients: a retrospective evaluation ({_n(c.get('patients'))} patients, "
            f"{d.WINDOW_START} to {d.WINDOW_END})", "",
            "This report describes one run of a retrospective evaluation of MatchMiner-AI, an AI pipeline that "
            "suggests cancer clinical trials for patients, on the records of patients seen at the cancer center. It is "
            "written to be read on its own by someone who knows oncology and machine learning but not MatchMiner-AI. "
            f"{Sec('background')} explains what the system does and defines the terms used throughout; "
            f"{sec('design')} and {sec('pipeline')} describe the data and what the pipeline did for each patient; "
            "each later section takes one question and gives its methods, then its results. The limitations are in "
            f"{sec('limitations')}, how the models were trained in {sec('training')}, and the files behind the numbers "
            f"in {sec('provenance')}.", "",
            "Every number is an aggregate count or rate computed from this run's outputs when the report was generated. "
            "The pipeline's outputs were produced for research and were not used in anyone's care.", ""]


def _lead(claim: bool, stated: str, neutral: str) -> str:
    """A finding's bold lead: its plain-language reading when this run's numbers bear it out, else a neutral title."""
    return stated if claim else neutral


def _key_results(ctx) -> list[str]:
    s = ctx["summary"]
    c = s.get("cohort", {})
    o = s["treatment"]["overall"]
    tm = ctx["treatment_models"]
    call_lead = _lead(_call_informative(o), "Yes calls were followed by a new treatment start far more often than No "
                      "calls", "The summary's \"new treatment reasonable\" call against new treatment starts")
    lines = ["## Summary of findings", "",
             "Each finding names its denominator; the section given has the definitions and full tables.", "",
             f"- **Who was studied** ({sec('cohort')}): {_n(c.get('patients'))} randomly sampled patients and their "
             f"{_n(c.get('timepoints'))} *timepoints* (days with a clinical note, {d.WINDOW_START} to {d.WINDOW_END}); "
             "at each timepoint the pipeline saw only the record up to that day.",
             f"- **{call_lead}** ({sec('call')}; "
             f"all {_n(o.get('n'))} timepoints, outcome a new treatment start within {d.NEW_TREATMENT_DAYS} days): "
             + _call_accuracy(o) + "."]
    for label in ("crude", "adjusted"):
        row = tm[tm.model.eq(label) & tm.term.eq("ntr")] if len(tm) else tm
        if len(row):
            r = row.iloc[0]
            what = "the call alone" if label == "crude" else "adjusted for the patient characteristics"
            lines.append(f"  - {label.capitalize()} odds ratio ({what}) {_ci(r)}"
                         + ("" if r.stable else " (unstable fit)") + ".")
    e = s["enrollment"].get("all", {})
    lists = e.get("lists", {})
    if "reasonable" in lists:
        r, el = lists["reasonable"], lists.get("eligible", {})
        share = r.get("with_any") / e["timepoints"] if r.get("with_any") is not None and e.get("timepoints") else 0
        lines.append(f"- **{_lead(share >= 0.95, 'Nearly every timepoint had trials to suggest', 'Timepoints with trials to suggest')}** ({sec('lists')}; all "
                     f"{_n(e.get('timepoints'))} timepoints): {_of(r.get('with_any'), e.get('timepoints'))} had at "
                     f"least one trial MatchEval called a reasonable consideration among the top {d.TOP_K} open "
                     f"cohorts; per timepoint, a median of {_num(r.get('median'))} such trials (IQR "
                     f"{_num(r.get('q1'))}-{_num(r.get('q3'))}), and {_num(el.get('median'))} still potentially "
                     f"eligible after the line-by-line criteria check (IQR {_num(el.get('q1'))}-{_num(el.get('q3'))}).")
    primary = f"enrolled_any_{d.ENROLLMENT_DAYS}d"
    parts, rare = [], False
    for name, (_, text) in DENOMINATOR_TEXT.items():
        v = s["enrollment"].get(name, {})
        if primary in v:
            parts.append(f"{text}: {_of(v[primary]['events'], v['timepoints'])}")
            if name == "all" and v.get("timepoints"):
                rare = v[primary]["events"] / v["timepoints"] < 0.05
    if parts:
        lead = _lead(rare, "Trial enrollment was rare after a timepoint", "Trial enrollment after a timepoint")
        lines.append(f"- **{lead}** ({sec('lists')}; timepoints followed by an "
                     f"enrollment on any trial within {d.ENROLLMENT_DAYS} days, out of each denominator): "
                     + "; ".join(parts) + ".")
    ranks = e.get("enrolled_trial_ranks", {}).get(f"{d.ENROLLMENT_DAYS}d")
    if ranks and ranks.get("ranked"):
        lines.append(f"- **Where the trial a patient enrolled on ranked** ({sec('ranks')}): "
                     f"{_n(ranks.get('pairs'))} timepoint-trial pairs were followed by an enrollment on a known trial "
                     f"(NCT ID) within {d.ENROLLMENT_DAYS} days; {_n(ranks.get('not_in_pool'))} of these trials had no "
                     f"cohorts the pipeline could match and {_n(ranks.get('not_open'))} none open that day, leaving "
                     f"{_n(ranks['ranked'])} ranked pairs. TrialSpace ranked the enrolled trial among the top "
                     f"{d.TOP_K} open cohorts in {_of(ranks[f'top_{d.TOP_K}'], ranks['ranked'])}.")
        lines += _rerank_key_result(ctx)
    tt = ctx["trial_table"]
    if len(tt):
        flagged = int(tt.enrolled_and_flagged.sum())
        qualifying = int(tt.enrolled_with_qualifying_timepoint.sum())
        none = int(tt.enrolled_no_qualifying_timepoint.sum())
        lead = _lead(qualifying and flagged / qualifying > 0.5, "Seen from the trial's side, most enrollees had been "
                     "flagged beforehand", "Seen from the trial's side: enrollees flagged before enrolling")
        lines.append(f"- **{lead}** "
                     f"({sec('trial_centric')}; units are patient-trial pairs, so a patient who enrolled on two trials "
                     f"counts twice): {_n(flagged)} of the {_n(qualifying)} enrollments with a timepoint in the "
                     f"{_lookback(ctx)} days before enrolling "
                     f"({_pct(flagged / qualifying if qualifying else None)}) had been flagged as a reasonable match "
                     f"for that trial before enrolling; another {_n(none)} enrollments had no timepoint in those days "
                     "(the pipeline never saw the patient then) and are not in this denominator.")
    from . import fidelity_report, genomics_report, guideline_report

    return (lines + guideline_report.key_results(ctx) + fidelity_report.key_results(ctx)
            + genomics_report.key_results(ctx) + [""])


def _call_informative(o) -> bool:
    """Whether Yes calls were followed by a new treatment start at least twice as often as No calls (PPV >= 2 x
    (1 - NPV))."""
    tp, fp, fn, tn = (o.get(k) for k in ("tp", "fp", "fn", "tn"))
    if any(_missing(v) for v in (tp, fp, fn, tn)) or not (tp + fp and fn + tn):
        return False
    return tp / (tp + fp) >= 2 * fn / (fn + tn)


def _call_accuracy(o) -> str:
    """Sensitivity, specificity, PPV and NPV of the "new treatment reasonable" call, each with its counts."""
    tp, fp, fn, tn = (o.get(k) for k in ("tp", "fp", "fn", "tn"))
    if any(_missing(v) for v in (tp, fp, fn, tn)):
        return (f"sensitivity {_pct(o.get('sensitivity'))}, specificity {_pct(o.get('specificity'))}, "
                f"PPV {_pct(o.get('ppv'))}, NPV {_pct(o.get('npv'))}")
    return (f"sensitivity {_pct(tp / (tp + fn))} (Yes at {_n(tp)} of the {_n(tp + fn)} timepoints followed by a "
            f"new treatment start), specificity {_pct(tn / (tn + fp))} (No at {_n(tn)} of the {_n(tn + fp)} not "
            f"followed by one), PPV {_pct(tp / (tp + fp))} ({_n(tp)} of the {_n(tp + fp)} Yes calls followed by a "
            f"new treatment start), NPV {_pct(tn / (tn + fn))} ({_n(tn)} of the {_n(tn + fn)} No calls not "
            "followed by one)") if tp + fn and tn + fp and tp + fp and tn + fn else "-"


def _pool_gap(tc, pool_trials) -> str:
    """`` (of the N trials of the universe; M are not in the pool)``, when the counts are known."""
    universe = tc.get("universe_trials")
    if _missing(universe) or _missing(pool_trials) or not universe:
        return ""
    return f" (of the universe's {_n(universe)}; the other {_n(universe - pool_trials)} have no cohorts)"


def _lookback(ctx) -> int:
    return int(_identity(ctx, MATCHING).get("lookback_days", 90))


# ------------------------------------------------------------------------------------------------- background


def _background(ctx) -> list[str]:
    from . import guideline_report
    from .training_report import adapters_used

    mi = _identity(ctx, MATCHING)
    llm = ((_identity(ctx, SUMMARIES).get("llm") or {}).get("model")) or "-"
    guides = guideline_report.present(ctx)
    adapters = bool(adapters_used(ctx)) if ctx.get("receipts") else False
    fidelity = bool(ctx.get("fidelity"))
    lines = [H(2, "background", "MatchMiner-AI in brief"), "",
             "MatchMiner-AI is an open-source pipeline that suggests cancer clinical trials for a patient (the "
             "*patient-centric* direction) and patients for a trial (the *trial-centric* direction). It reads the "
             "free-text medical record and the trials' eligibility criteria and ranks patient-trial pairs for a person "
             "to review. It is a screening and prioritization aid, not an eligibility engine: a highly ranked pair "
             "still has to be checked against the full protocol and record by the clinical team.", "",
             H(3, "how_it_works", "How it works"), "",
             "Four steps, all run on the cancer center's own servers:", "",
             f"1. **Patient summary.** A large language model ({llm}, an open-weight model used as released, without "
             "fine-tuning) reads the patient's clinical notes, imaging reports and pathology reports in date order and "
             "writes a summary in three parts: *Cancer history* (cancer type, histology, stage and extent, biomarkers, "
             "treatments, current status), *Other relevant history* (performance status, laboratory values, other "
             "conditions), and a Yes/No call on whether starting a new anti-cancer treatment is reasonable now "
             f"({sec('summary')}).",
             "2. **Trial cohorts.** A language model reads each trial's ClinicalTrials.gov listing and splits it into "
             "*cohorts*: the distinct groups of patients a trial enrolls, each with its own eligibility criteria (such "
             "as the arms or parts of a multi-cohort trial). Each cohort's criteria are copied line by line and tagged "
             "inclusion or exclusion, and *key* (disease-defining: cancer type, histology, extent, prior treatment, "
             f"biomarkers) or *boilerplate* (organ function and general exclusions) ({sec('trials')}).",
             "3. **Retrieval (TrialSpace).** An embedding model, TrialSpace, maps the summary's Cancer history and each "
             "cohort's key criteria into one vector space, where a patient and a cohort that match lie close together. "
             f"For each patient and day, the {d.TOP_K} most similar cohorts among the trials open that day are the "
             "*candidates*.",
             "4. **Scoring (MatchEval).** A small language model, MatchEval (2 billion parameters), reads each "
             "candidate pair and answers five yes/no questions, each as a probability of yes: is the trial a "
             "*reasonable consideration* for this patient; and does the cohort specifically require the patient's "
             "cancer type, disease burden, treatment history or biomarker, with the patient documented to meet it? A "
             "*per-criterion check* then asks, for every criteria line of a reasonable candidate, whether the patient "
             "clearly fails it. The five answers are combined into a *composite match score*, which orders the trials "
             f"the app shows ({sec('matching')}).", ""]
    if guides:
        lines += ["This study also applies steps 3 and 4 to clinical practice guidelines. Each NCCN guideline "
                  "population (a *guideline space*: a disease, setting and line of therapy, with key criteria written "
                  "like a cohort's) is matched to the patient in the same way, and a language model checks the record "
                  f"against the matched space's recommended workup and treatment options ({sec('guidelines')}).", ""]
    lines += [H(3, "how_trained", "How its models were trained"), "",
              "TrialSpace and MatchEval were trained on synthetic data only. A large language model, the *teacher* (the "
              "same model that writes the summaries), wrote full synthetic protocols and synthetic patient records for "
              "5,000 cancer treatment trials from ClinicalTrials.gov, then answered MatchEval's questions for millions "
              "of synthetic patient-cohort pairs. TrialSpace (fine-tuned from Google's EmbeddingGemma 2) and MatchEval "
              "(fine-tuned from LiquidAI's d1-2B) were trained to reproduce the teacher's answers, a technique called "
              "knowledge distillation: the small models are fast enough to score every patient against every open "
              "trial, which the teacher is not. No real patient's record was used in training, so every patient here "
              "is unseen, and the trials used to make the training data were removed from this study's trial set."
              + (" Two small add-on modules (LoRA adapters) were trained the same way so that MatchEval can answer "
                 f"the guideline checks without the large model ({sec('adapters')})." if adapters else "")
              + (f" {Sec('fidelity')} measures how closely the small models reproduce the teacher on this study's "
                 "patients." if fidelity else "") + f" {Sec('training')} gives every training step.", "",
              H(3, "outputs_mean", "What the outputs mean"), "",
              "A *reasonable consideration* is a judgment that the trial is worth a clinician's look given the summary, "
              "not a finding of eligibility, which needs the full protocol and record. MatchEval's probabilities are "
              f"used with fixed cutoffs ({d.REASONABLE_CUTOFF}) that were not tuned on this study's patients. The "
              "teacher's answers are themselves one model's reading of the record, so agreement with the teacher is "
              "fidelity to the teacher, not accuracy against clinicians.", "",
              H(3, "terms", "Terms used in this report"), ""]
    rows = [("Timepoint", "A patient-day with at least one clinical note in the study window; the unit of most "
                          "analyses. At each timepoint the pipeline used only documents dated that day or earlier "
                          f"({sec('cohort')})."),
            ("Summary", "The language model's summary of the record as of a timepoint: Cancer history, Other relevant "
                        "history, and the \"new treatment reasonable\" call."),
            ("\"New treatment reasonable\" call", "The summary's Yes/No judgment that starting a new anti-cancer "
                                                  f"treatment is reasonable as of the latest note ({sec('summary')})."),
            ("Cohort", "A group of patients a trial enrolls under its own eligibility criteria. Matching works on "
                       "cohorts; a trial is matched when any of its cohorts is."),
            ("Open cohort", f"A cohort of a trial open to accrual at the cancer center on that day ({sec('trials')})."),
            ("Candidates", f"A timepoint's {d.TOP_K} open cohorts most similar to its summary by TrialSpace."),
            ("P(yes), P(reasonable)", "MatchEval's probability that the answer to one of its questions is yes."),
            ("Reasonable", f"A candidate pair with P(reasonable consideration) >= {d.REASONABLE_CUTOFF}."),
            ("Potentially eligible", "A reasonable pair with no criteria line clearly failed in the per-criterion "
                                     f"check (every line's P(not clearly failing) >= {d.CRITERION_FAIL_CUTOFF})."),
            ("Composite match score", "P(reasonable) x (1 + P(cancer type) + P(burden) + P(treatment history) + "
                                      "2 P(biomarker)) / 6, between 0 and 1; the order in which the app lists trials."),
            ("Trial list", "The trials with at least one candidate cohort meeting a rule: *Reasonable*, *Potentially "
                           "eligible*, or one of four *specific* lists (the cohort specifically requires the patient's "
                           f"cancer type, burden, treatment history or biomarker) ({sec('matching')})."),
            ("New treatment start; enrollment", "The outcomes, taken from structured records dated after the "
                                                f"timepoint, which the pipeline never read ({sec('outcomes')})."),
            ("Denominator", "The set of timepoints (or other units) a rate is out of; every rate names its own.")]
    if fidelity or adapters:
        rows.append(("Teacher; distillation fidelity", "The large language model whose answers the small models were "
                                                       "trained to reproduce; fidelity is how closely they do."))
    if guides:
        rows += [("Guideline space", "One NCCN guideline population with its key criteria, recommended workup and "
                                     f"treatment options ({sec('guidelines')})."),
                 ("Decision point", "The last timepoint before a new treatment start within "
                                    f"{d.NEW_TREATMENT_DAYS} days of it; the unit of the workup analysis.")]
    if adapters:
        rows.append(("Adapter (LoRA)", "A small set of extra weights trained on top of MatchEval for one task, "
                                       "leaving MatchEval's own weights unchanged."))
    lines += _table(["Term", "Meaning"], rows)
    return lines


# ------------------------------------------------------------------------------------------------- design and data


def _design(ctx) -> list[str]:
    return [H(2, "design", "Study design and data"), "",
            H(3, "design_overview", "Design"), "",
            "A retrospective replay of the pipeline on real patients. For a random sample of patients, every day on "
            "which a patient had a clinical note in the study window is a *timepoint*. At each timepoint the pipeline "
            "used only the patient's documents dated on or before that day: the language model wrote a summary, and "
            "the summary was matched to the therapeutic trials open at the cancer center that day. What happened next "
            "(a new treatment start, a trial enrollment) was taken from structured records dated after the timepoint, "
            "which the pipeline never read. Each analysis compares the pipeline's outputs at a timepoint with what "
            "happened after it.", "",
            "No real patient's data was used to train any of the models (the summary model is used as released, and "
            f"TrialSpace and MatchEval were trained on synthetic data; {sec('training')}), so the whole sample is an "
            f"evaluation set. The trials used to generate the synthetic training data were removed from the trial set "
            f"({sec('trials')}).", ""] + _sources(ctx) + _cohort(ctx) + _outcomes(ctx) + _covariates(ctx) \
        + _statistics(ctx)


def _sources(ctx) -> list[str]:
    inputs = {**(_identity(ctx, "cohort").get("inputs") or {}), **(_identity(ctx, OUTCOMES).get("inputs") or {}),
              **(_identity(ctx, "trials").get("inputs") or {})}
    rows = [(INPUT_TEXT.get(k, k), f"`{k}`") for k in inputs]
    lines = [H(3, "sources", "Data sources"), "",
             "All patient data come from the cancer center's research extract of its electronic health record (EHR) "
             f"and clinical trial management system, which ends on {d.EXTRACT_END}. Trial eligibility criteria come "
             f"from the trials' ClinicalTrials.gov listings ({sec('trials')}). The tables this run read (their sizes "
             f"and dates are recorded with the run's files, {sec('provenance')}):", ""]
    lines += _table(["Table", "Name in the run's records"], rows) if rows else []
    return lines


def _cohort(ctx) -> list[str]:
    ci, cc = _identity(ctx, "cohort"), _content(ctx, "cohort")
    c = ctx["summary"].get("cohort", {})
    per = c.get("timepoints_per_patient", {})
    by_source = cc.get("notes_by_source", {})
    pw, tw = c.get("patients_with", {}), c.get("timepoints_with", {})
    lines = [H(3, "cohort", "Patients and timepoints"), "",
             f"- **Population:** every patient with at least one non-empty clinical note dated {d.WINDOW_START} "
             f"through {d.WINDOW_END} ({_n(cc.get('patients_in_window'))} patients).",
             f"- **Sample:** a seeded random sample of {_n(cc.get('patients_selected', ci.get('sample')))} of them "
             f"(seed {ci.get('seed', '-')}).",
             "- **Timepoint:** each distinct day with at least one clinical note in the window (notes of one day "
             f"cannot be ordered, so a day is one timepoint): {_n(c.get('timepoints'))} timepoints, a median of "
             f"{_num(per.get('median'))} per patient (IQR {_num(per.get('q1'))}-{_num(per.get('q3'))}, range "
             f"{_num(per.get('min'))}-{_num(per.get('max'))}).",
             "- **Timepoints by year:** " + ", ".join(f"{y}: {_n(v)}" for y, v in (c.get("timepoints_by_year") or
                                                                                    {}).items()) + ".",
             f"- **Documents read:** every clinical note, imaging report and pathology report of the sampled patients "
             f"dated on or before their last timepoint ({_n(cc.get('notes'))} documents: "
             + ", ".join(f"{_n(v)} {INPUT_TEXT.get(k, k)}" for k, v in by_source.items()) + "). Imaging and "
             "pathology reports are read but do not create timepoints.",
             f"- **Follow-up:** the window ends {d.WINDOW_END} and the extract {d.EXTRACT_END}, so every timepoint has "
             f"the full {d.ENROLLMENT_SENSITIVITY_DAYS}-day outcome window.", "",
             "The cohort and its outcomes (each row: timepoints with the event, and their share of all timepoints; "
             "patients with at least one such timepoint):", ""]
    lines += _table(["", "Timepoints", "Patients with at least one"], [
        ("All", _n(c.get("timepoints")), _n(c.get("patients"))),
        ("Summary says new treatment reasonable", _rate(tw.get("ntr"), c.get("timepoints")), _n(pw.get("ntr"))),
        (f"New treatment start within {d.NEW_TREATMENT_DAYS} days", _rate(tw.get("new_tx_30d"), c.get("timepoints")),
         _n(pw.get("new_tx_30d"))),
        *[(f"Trial enrollment within {days} days", _rate(tw.get(f"enrolled_any_{days}d"), c.get("timepoints")),
           _n(pw.get(f"enrolled_any_{days}d"))) for days in (d.ENROLLMENT_DAYS, d.ENROLLMENT_SENSITIVITY_DAYS)]])
    return lines


def _outcomes(ctx) -> list[str]:
    oc = _content(ctx, OUTCOMES)
    by_source = oc.get("enrollment_events_by_source") or {}
    source_text = {"registration": "registrations to a named protocol",
                   "masked_registration_plan": "masked registrations given a protocol through a research plan",
                   "masked_registration": "masked registrations with no protocol found (unknown trial)",
                   "research_plan": "research-plan starts without a registration"}
    total = oc.get("timepoints")
    lines = [H(3, "outcomes", "Outcomes"), "",
             "Both outcomes come from structured records only. Each counts events dated in the days after the "
             "timepoint, from the day after it through the end of the window, so an event on the timepoint's own day "
             "does not count. Outcomes are per timepoint: one enrollment makes every timepoint of the patient in the "
             "window before it positive.", "",
             f"**New treatment start within {d.NEW_TREATMENT_DAYS} days.** Any of:", "",
             f"- the first administration ever to the patient of an antineoplastic agent (an agent whose NCIt concept "
             f"is Antineoplastic Agent, {d.ANTINEOPLASTIC_NCIT}, or below it), in the medication administrations; "
             f"administrations by the {', '.join(r.lower() for r in d.EXCLUDED_ROUTES)} routes do not count;",
             "- a therapeutic trial registration or a protocol treatment start (protocol enrollment), or the first "
             "start of a research chemotherapy plan on a protocol (treatment plans).", "",
             f"{_rate(oc.get('new_tx_30d'), total)} timepoints were followed by a new treatment start: "
             f"{_n(oc.get('new_agent_30d'))} by a new agent and {_n(oc.get('trial_start_30d'))} by a trial start "
             "(a timepoint can have both). Surgery and radiation are not captured, although the summary's call counts "
             "them as treatment.", "",
             f"**Trial enrollment within {d.ENROLLMENT_DAYS} days** (primary) **and {d.ENROLLMENT_SENSITIVITY_DAYS} "
             "days** (sensitivity analysis):", "",
             "- **Enrollment:** a registration to a therapeutic protocol, dated at the earliest of its registration, "
             "on-study and treatment-start dates; each patient and protocol counts once, at its earliest date.",
             "- **Masked registrations:** registrations to protocols still active at the extract carry no protocol "
             "number. Such a registration takes the protocol of the patient's research chemotherapy plan starting "
             f"{d.MASKED_PLAN_BEFORE_DAYS} days before to {d.MASKED_PLAN_AFTER_DAYS} days after it; otherwise its "
             "trial is unknown. It still counts as an enrollment on any trial.",
             "- **Research plans:** a research chemotherapy plan's first start on a protocol, with no registration of "
             f"the patient from {d.MASKED_PLAN_AFTER_DAYS} days before to {d.MASKED_PLAN_BEFORE_DAYS} days after it, "
             "counts as an enrollment too.",
             "- **Trial:** protocols map to NCT IDs through the trial management system.", ""]
    if by_source:
        lines += _table(["Enrollment events of the sample (all dates)", "Events"],
                        [(source_text.get(k, k), _n(v)) for k, v in by_source.items()])
    lines += [f"{_rate(oc.get('enrolled_any_30d'), total)} timepoints were followed by an enrollment within "
              f"{d.ENROLLMENT_DAYS} days ({_n(oc.get('enrolled_unknown_protocol_30d'))} of them on an unknown trial); "
              f"{_rate(oc.get('enrolled_any_90d'), total)} within {d.ENROLLMENT_SENSITIVITY_DAYS} days "
              f"({_n(oc.get('enrolled_unknown_protocol_90d'))} on an unknown trial).", "",
              "**Enrolled on a listed trial:** enrolled within the window on a trial (NCT ID) that was on the "
              f"timepoint's list ({sec('matching')}). Enrollments on an unknown trial count only toward enrollment on "
              "any trial.", "",
              "**Every enrollment is also a new treatment start.** Each enrollment event (a registration or a "
              "research-plan start) is also a new-treatment event, so every timepoint followed by an enrollment within "
              f"{d.ENROLLMENT_DAYS} days is followed by a new treatment start within {d.NEW_TREATMENT_DAYS} days. That "
              f"does not hold for the {d.ENROLLMENT_SENSITIVITY_DAYS}-day window: an enrollment "
              f"{d.NEW_TREATMENT_DAYS + 1} to {d.ENROLLMENT_SENSITIVITY_DAYS} days after a timepoint need not follow a "
              f"new treatment start within {d.NEW_TREATMENT_DAYS} days.", ""]
    return lines


def _covariates(ctx) -> list[str]:
    from .analysis import FACTORS, REFERENCE

    lines = [H(3, "covariates", "Patient characteristics (covariates)"), "",
             "Used to describe the sample and to adjust and stratify the models. Age and payer are as of each "
             "timepoint (in the models and in every count of timepoints); the other characteristics are the extract's "
             "single current value per patient. Every count of patients counts each patient once, in their category "
             "at their first timepoint (the study entry; for a table of a subset of timepoints, the patient's first "
             "timepoint in that subset). Each model's reference category is in bold.", ""]
    rows = [(FACTOR_TEXT[f][0], f"**{REFERENCE[f]}**", FACTOR_TEXT[f][1]) for f in FACTORS]
    lines += _table(["Characteristic", "Reference", "Categories"], rows)
    rates = ctx["enrollment_rates"]
    primary = f"enrolled_any_{d.ENROLLMENT_DAYS}d"
    if len(rates):
        r = rates[rates.denominator.eq("all") & rates.outcome.eq(primary)]
        if len(r):
            lines += [f"The sample by characteristic, with the share of timepoints followed by an enrollment on any "
                      f"trial within {d.ENROLLMENT_DAYS} days. *Timepoints* places each timepoint in its own category. "
                      "*Patients* counts each patient once, in their category at their first timepoint, so each "
                      "characteristic's patients sum to the sample; a patient whose age group or payer changed later "
                      "has later timepoints counted in a category where the patient is not. *Enrolled* is of the row's "
                      "timepoints.", ""]
            rows = [(FACTOR_TEXT.get(x.factor, (x.factor,))[0], x.level, _n(x.timepoints), _n(x.patients),
                     _rate(x.events, x.timepoints)) for x in _sorted_levels(r).itertuples()]
            lines += _table(["Characteristic", "Category", "Timepoints", "Patients (at first timepoint)",
                             f"Enrolled within {d.ENROLLMENT_DAYS} days"], rows)
    return lines + _age_lines(ctx)


def _age_lines(ctx) -> list[str]:
    """Age at the first timepoint (each patient once) and at every timepoint, median (IQR)."""
    age = (ctx["summary"].get("cohort") or {}).get("age") or {}
    first, every = age.get("first_timepoint") or {}, age.get("timepoints") or {}
    if first.get("median") is None:
        return []

    def text(v, unit):
        unknown = f"; {_n(v['unknown'])} {unit} without a birth date" if v.get("unknown") else ""
        return (f"median {v['median']:.1f} years (IQR {v['q1']:.1f} to {v['q3']:.1f}; {_n(v['n'])} {unit}"
                f"{unknown})")

    lines = [f"**Age at the first timepoint** (the study entry, each patient once): {text(first, 'patients')}."]
    if every.get("median") is not None:
        lines[-1] += f" At every timepoint (each timepoint once): {text(every, 'timepoints')}."
    return lines + [""]


def _statistics(ctx=None) -> list[str]:
    from .analysis import MIN_EVENTS_PER_PARAMETER

    return [H(3, "statistics", "Statistical methods used throughout"), "",
            "Each analysis's own methods are given with it; these hold for all of them.", "",
            "- **Repeated timepoints:** a patient contributes many timepoints, so every model of a timepoint outcome is "
            "a logistic regression (binomial GLM, logit link) with cluster-robust (sandwich) standard errors clustered "
            "by patient. Patients with many notes contribute many timepoints: the clustering accounts for this in the "
            "standard errors, not in the weights.",
            "- **Estimates:** odds ratios (OR) with 95% Wald confidence intervals and two-sided Wald p-values. A "
            "characteristic with only one category present in a denominator is left out of that model. No adjustment "
            "for multiple comparisons.",
            "- **Fit stability:** a model's inference is reported as unstable, and should not be interpreted, when it "
            f"has fewer than {MIN_EVENTS_PER_PARAMETER} of the rarer outcome per parameter, no more patients than "
            "parameters, a singular covariance matrix, or (quasi-)separation (a fitted probability below 1e-6 or above "
            "1 - 1e-6, or a coefficient beyond +/-15).",
            "- **Shares:** every rate is given with its count and names its denominator; percentages are not rounded "
            "to 0% or 100% unless exact.", ""]


# ------------------------------------------------------------------------------------------------- the pipeline


def _pipeline(ctx) -> list[str]:
    si, sc = _identity(ctx, SUMMARIES), _content(ctx, SUMMARIES)
    summary = si.get("summary") or {}
    llm = (si.get("llm") or {}).get("model", summary.get("model", "-"))
    carried = sum(int(b.get("carried_forward", 0)) for b in sc.get("batches", []))
    chunks = sum(int(b.get("chunks", 0)) for b in sc.get("batches", []))
    tc, cc = _content(ctx, "trials"), _content(ctx, "trial_cohorts")
    mi, mc = _identity(ctx, MATCHING), _content(ctx, MATCHING)
    pool_trials = int(tc.get("universe_trials_with_cohorts", 0)) + int(cc.get("trials_with_cohorts", 0))
    lines = [H(2, "pipeline", "What the pipeline did at each timepoint"), "",
             "The steps of " + sec("how_it_works") + ", as this run applied them.", "",
             H(3, "summary", "Patient summary"), "",
             f"- **Model:** {llm}, an open-weight model used as released (not fine-tuned), with reasoning effort "
             f"{summary.get('reasoning_effort', '-')}, on self-hosted inference servers (no third-party service).",
             "- **Input:** the patient's clinical notes, imaging reports and pathology reports dated on or before the "
             "timepoint, in date order. Sentences repeated from earlier documents are removed first. The text is "
             f"read serially in chunks of up to {_n(summary.get('chunk_size'))} tokens, each request carrying the "
             "summary written so far; every timepoint ends a chunk, and the summary written after it is the "
             f"timepoint's summary ({_n(chunks)} requests in all).",
             f"- **Carried forward:** when a day's new notes were all repeats, the timepoint keeps the previous "
             f"summary ({_n(carried)} timepoints).",
             "- **Output:** a free-text summary in three sections:",
             "  - *Cancer history* (cancer type, histology, stage and extent, biomarkers, treatment history, current "
             "status): the text TrialSpace and MatchEval read;",
             "  - *Other relevant history* (performance status, laboratory values, other conditions): read by the "
             "per-criterion check;",
             f"  - *New treatment reasonable*: \"Yes\" or \"No\" with a one-sentence reason, analysed in {sec('call')}. "
             "No model reads it.", "",
             "**The \"New treatment reasonable\" call.** The prompt asks whether considering a new anti-cancer "
             "treatment is reasonable as of the most recent note. **Yes** when any of the following holds:", "",
             "1. a new cancer diagnosis not yet treated, even if treatment is planned (a suspected cancer not yet "
             "diagnosed does not count);",
             "2. progression, relapse or recurrence, including suspected progression, with no other anti-cancer "
             "treatment started since (continuing the treatment on which it progressed is not starting another; local "
             "treatment given after the progression is);",
             "3. toxicity that ended the current treatment, with no other treatment started since (a hold or dose "
             "reduction does not end it);",
             "4. after surgery or other definitive local treatment, adjuvant therapy planned, recommended or standard "
             "for the cancer and stage, and not yet started;",
             "5. after a completed phase of treatment, the next phase planned or recommended and not yet started.", "",
             "**No** when none holds, and also when the patient is in hospice, has a documented decision not to pursue "
             "further anti-cancer therapy, or has a documented plan to observe or defer treatment. A treatment counts "
             "as started only once the record shows it was received (a documented dose, or the patient taking it); "
             "planned, ordered, prescribed or consented treatment has not started. Supportive and bridging treatments "
             "do not count. Anti-cancer treatment here includes surgery and radiation as well as systemic therapy.",
             "",
             H(3, "trials", "Trial set and cohorts"), "",
             f"- **Universe:** every therapeutic protocol in the trial management system with an NCT ID "
             f"({_n(tc.get('protocols'))} protocols, {_n(tc.get('trials'))} trials) whose open window at the cancer "
             f"center overlaps the study window: {_n(tc.get('trials_open_in_study_window'))} trials. Of these, "
             f"{_n(tc.get('training_sample_trials_open_dropped'))} were among the trials used to generate the "
             f"synthetic training data and were removed, leaving {_n(tc.get('universe_trials'))}.",
             "- **Open window:** a trial is open on a day when any of its protocols is. Each protocol's window came "
             "from the first rule that applied (counts of all "
             f"{_n(sum((tc.get('protocol_window_sources') or {}).values()))} protocols with an NCT ID, before the "
             "overlap with the study window):", ""]
    sources = tc.get("protocol_window_sources") or {}
    lines += _table(["Rule", "Protocols"], [(WINDOW_RULES.get(k, k), _n(v)) for k, v in sources.items()])
    lines += [f"- **Cohorts:** each trial's cohorts and their eligibility criteria, one line per criterion, extracted "
              "by a language model from the trial's ClinicalTrials.gov listing; each line is tagged inclusion or "
              "exclusion, and key or boilerplate. "
              f"{_n(tc.get('universe_trials_with_cohorts'))} trials had cohorts from earlier extractions of the same "
              f"kind; for the other {_n(tc.get('universe_trials_without_cohorts'))}, {_n(cc.get('with_listing'))} had "
              f"a listing, this run's language model (the summary model) judged "
              f"{_n((cc.get('outcomes') or {}).get('cancer_treatment'))} of those to be cancer treatment trials, and "
              f"{_n(cc.get('trials_with_cohorts'))} got cohorts. The matching pool: {_n(mc.get('cohorts'))} cohorts of "
              f"{_n(pool_trials)} trials{_pool_gap(tc, pool_trials)}. Trials without cohorts (screened out as not "
              "cancer treatment, or without a listing) can never be matched.", "",
              H(3, "matching", "Trial matching"), "",
              "Two models, both trained on synthetic data only and run on self-hosted GPUs:", "",
              f"- **TrialSpace** ({_model(mi, 'trialspace')}; fine-tuned from EmbeddingGemma 2): an embedding "
              "model that maps patient summaries and trial cohorts into one vector space, so that patients and "
              "cohorts that match are close.",
              f"- **MatchEval** ({_model(mi, 'matcheval')}; fine-tuned from LiquidAI d1-2B, 2 billion "
              "parameters): answers yes/no questions about a patient and a cohort in one pass, giving P(yes) for "
              "each.", "",
              "At each timepoint:", ""]
    lines += _table(["Step", "Model", "Input", "Output", "Rule"], [
        ("1. Open cohorts", "-", "the timepoint's date; the cohorts' open windows", "the cohorts open that day", ""),
        ("2. Retrieval", "TrialSpace", "the summary's Cancer history section; each open cohort's key criteria",
         "cosine similarity of their vectors", f"the top {d.TOP_K} open cohorts are the candidates"),
        ("3. Match questions", "MatchEval", "the same texts, for each candidate",
         "P(yes) for five questions: reasonable consideration; and whether the cohort specifically requires the "
         "patient's cancer type, burden, treatment history or biomarker and the patient documentedly meets it",
         f"reasonable when P(reasonable consideration) >= {d.REASONABLE_CUTOFF}"),
        ("4. Per-criterion check", "MatchEval",
         "each criteria line (key and boilerplate, inclusion and exclusion) of a "
         "reasonable candidate; the summary's Cancer history and Other relevant history sections",
         "P(the patient does not clearly fail the line), where failing means an inclusion line clearly not met or an "
         "exclusion line clearly met", f"a line is clearly failed when P < {d.CRITERION_FAIL_CUTOFF}")])
    lines += ["**Trial lists.** A trial is on a timepoint's list when at least one of its cohorts among the top "
              f"{d.TOP_K} candidates meets the list's rule:", ""]
    lines += _table(["List", "A cohort qualifies when it is"], [(label, rule) for label, rule in LIST_TEXT.values()])
    lines += [f"In all, {_n(mc.get('patient_centric_pairs'))} timepoint-cohort candidate pairs were scored, of which "
              f"{_n(mc.get('reasonable_pairs'))} were reasonable and {_n(mc.get('eligible_pairs'))} potentially "
              "eligible. Identical summaries (carried forward) were scored once.", ""]
    return lines


# ------------------------------------------------------------------------------------------------- analyses


def _call_analysis(ctx) -> list[str]:
    s = ctx["summary"]["treatment"]
    o = s["overall"]
    question = ("Each summary ends with the language model's judgment of whether starting a new anti-cancer treatment "
                "is reasonable now. If that judgment is informative, Yes calls should be followed by a new treatment "
                "start more often than No calls. It matters for trial matching because screening is most useful "
                "when a treatment decision is coming up.")
    methods = [f"- **Comparison:** the summary's call (Yes/No; {sec('summary')}) against a new treatment start within "
               f"{d.NEW_TREATMENT_DAYS} days ({sec('outcomes')}), over every timepoint. *Sensitivity* is the share of "
               "the timepoints followed by a new treatment start at which the call was Yes; *specificity* the share "
               "of the others at which it was No; *PPV* the share of Yes calls followed by a new treatment start; "
               "*NPV* the share of No calls that were not. Overall, by calendar year, and without the "
               "carried-forward summaries.",
               "- **Models of the outcome:** the call alone (crude); the call and all patient characteristics "
               f"({sec('covariates')}; adjusted); the call interacting with every characteristic, with a joint Wald "
               "test of each characteristic's interaction terms (does the call's association differ across its "
               "categories?); and the call alone within each category of each characteristic (stratified). All "
               f"patient-clustered ({sec('statistics')}).",
               "- **Caveat:** the call counts surgery and radiation as treatment, but the outcome captures neither, so "
               "some Yes calls that were acted on count as false positives.", ""]
    results = [f"{_n(o['n'])} timepoints of {_n(o['patients'])} patients.", ""]
    results += _table(["Summary's call", "New treatment started", "No new treatment", "Total", "Share started"], [
        ("Yes", _n(o["tp"]), _n(o["fp"]), _n(o["tp"] + o["fp"]), _pct(o["outcome_rate_if_yes"])),
        ("No", _n(o["fn"]), _n(o["tn"]), _n(o["fn"] + o["tn"]), _pct(o["outcome_rate_if_no"])),
        ("Total", _n(o["tp"] + o["fn"]), _n(o["fp"] + o["tn"]), _n(o["n"]), _pct((o["tp"] + o["fn"]) / o["n"])
         if o["n"] else "-")])
    results += ["*Share started*: of the timepoints with that call, the share followed by a new treatment start (the "
                "PPV for Yes; 1 - NPV for No). The same measures overall, by calendar year and without the "
                "carried-forward summaries:", ""]
    rows = [("All timepoints", o)] + [(f"{y} timepoints", v) for y, v in s.get("by_year", {}).items()]
    if s.get("excluding_carried_forward"):
        rows.append(("Excluding carried-forward summaries", s["excluding_carried_forward"]))
    results += _table(["Timepoints", "n", "Sensitivity", "Specificity", "PPV", "NPV"],
                      [(label, _n(v["n"]), _pct(v["sensitivity"]), _pct(v["specificity"]), _pct(v["ppv"]),
                        _pct(v["npv"])) for label, v in rows])
    tm = ctx["treatment_models"]
    if len(tm):
        for label, title in (("crude", "Crude model (the call alone)"),
                             ("adjusted", "Adjusted model (the call and all patient characteristics)")):
            m = tm[tm.model.eq(label) & tm.term.notna() & tm.term.ne("Intercept")]
            if not len(m):
                continue
            r0 = m.iloc[0]
            note = "" if r0.stable else f" **Unstable fit ({r0.unstable_because}): not interpretable.**"
            results += [f"**{title}.** n = {_n(r0.n)} timepoints, {_n(r0.patients)} patients.{note}", ""]
            results += _table(["Term", "OR (95% CI)", "p"],
                              [(_level_term(r.term), _ci(r), _p(r.p)) for r in _sorted_terms(m).itertuples()])
    tests = ctx["summary"].get("interaction_tests") or []
    if tests:
        inter = tm[tm.model.eq("interactions")] if len(tm) else tm
        note = ""
        if len(inter) and not bool(inter.stable.iloc[0]):
            note = f" **The interaction model is unstable ({inter.unstable_because.iloc[0]}): not interpretable.**"
        results += [f"**Does the call's association with a new treatment differ by characteristic?** Joint Wald test "
                    f"of each characteristic's interaction terms with the call, in the model with all "
                    f"interactions.{note}", ""]
        results += _table(["Characteristic", "Interaction terms", "Chi-square", "p"],
                          [(FACTOR_TEXT.get(t["factor"], (t["factor"],))[0], t.get("terms", "-"),
                            _num(t.get("chi2"), 1), _p(t.get("p"))) for t in tests])
        strat = tm[tm.model.eq("stratified") & tm.term.eq("ntr")] if len(tm) else tm
        if len(strat):
            results += ["**The call's crude odds ratio within each category** (stratified models):", ""]
            results += _table(["Characteristic", "Category", "Timepoints", "OR (95% CI)", "p"],
                              [(FACTOR_TEXT.get(r.factor, (r.factor,))[0], r.level, _n(r.n),
                                _ci(r) + ("" if r.stable else " (unstable)"), _p(r.p))
                               for r in _sorted_levels(strat).itertuples()])
    return analysis_section(2, "call", "Does the \"new treatment reasonable\" call anticipate a new treatment start?",
                            question, methods, results)


def _denominators_table() -> list[str]:
    return _table(["Denominator", "Timepoints"], [(label, text) for label, text in DENOMINATOR_TEXT.values()])


def _lists_analysis(ctx) -> list[str]:
    s = ctx["summary"]["enrollment"]
    names = [n for n in DENOMINATOR_TEXT if n in s]
    heads = [DENOMINATOR_TEXT[n][0] for n in names]
    question = ("How many trials did the pipeline put forward at each timepoint, and how often did the patient then "
                f"enroll on a trial, and on one of the trials put forward, within {d.ENROLLMENT_DAYS} days "
                f"({d.ENROLLMENT_SENSITIVITY_DAYS} days as a sensitivity analysis)? Enrollment is what a matching tool "
                "ultimately aims to support, but it is a demanding yardstick: few patients enroll on any trial, and "
                "for many reasons besides fit.")
    methods = ["- **Denominators:** every rate is computed in three sets of timepoints. The second and third are the "
               "timepoints at which a trial is most likely to be relevant: by the summary's own call, or by what "
               "happened next.", ""]
    methods += _denominators_table()
    methods += [f"- **Trial lists:** the six lists of {sec('matching')}. For each denominator, the timepoints with at "
                "least one trial on each list, and the number of trials on it per timepoint (median and IQR, a "
                "timepoint with none counting as 0).",
                f"- **Enrollment outcomes** ({sec('outcomes')}): enrollment on any trial, and on a trial that was on "
                "each list at the timepoint, within each window.",
                "- **Having a listed trial and enrolling:** in each denominator, the enrollment rate among the "
                "timepoints with at least one reasonable (or potentially eligible) trial and among those without one.",
                ""]
    results = ["#### Trial lists at each timepoint", "",
               "Each cell: the denominator's timepoints with at least one trial on the list (share of the "
               "denominator's timepoints), then the number of trials on the list per timepoint, median (IQR), over "
               f"all of the denominator's timepoints. Every list is drawn from the top {d.TOP_K} open cohorts, so it "
               f"holds at most {d.TOP_K} trials.", ""]
    results += _table(["Denominator", "Timepoints", "Patients"],
                      [(DENOMINATOR_TEXT[n][0], _n(s[n]["timepoints"]), _n(s[n]["patients"])) for n in names])
    rows = []
    for k, (label, _) in LIST_TEXT.items():
        cells = []
        for n in names:
            v = s[n].get("lists", {}).get(k)
            cells.append("-" if v is None else f"{_rate(v['with_any'], s[n]['timepoints'])}; {_num(v['median'])} "
                                               f"({_num(v['q1'])}-{_num(v['q3'])})")
        rows.append((label, *cells))
    results += _table(["List", *heads], rows)
    sized = [f"{DENOMINATOR_TEXT[n][0]} (n = {_n(s[n]['timepoints'])})" for n in names]
    for days in (d.ENROLLMENT_DAYS, d.ENROLLMENT_SENSITIVITY_DAYS):
        results += [f"#### Enrollment within {days} days"
                    + (" (sensitivity analysis)" if days != d.ENROLLMENT_DAYS else ""), "",
                    "Each cell: the denominator's timepoints followed by the enrollment within "
                    f"{days} days, and their share of the denominator's n timepoints (column head)." + (
                        "" if days == d.ENROLLMENT_DAYS else _late_enrollment_note(s, days)), ""]
        rows = []
        for kind, label in (("any", "On any trial"),
                            *[(f"on_{k}", f"On a trial of the {lab.lower()} list") for k, (lab, _) in
                              LIST_TEXT.items()]):
            col = f"enrolled_{kind}_{days}d"
            rows.append((label, *[(_rate(s[n][col]["events"], s[n]["timepoints"]) if col in s[n] else "-")
                                  for n in names]))
        results += _table(["Outcome", *sized], rows)
    primary = f"enrolled_any_{d.ENROLLMENT_DAYS}d"
    rows = []
    for n in names:
        for flag, label in (("any_reasonable_trial", "reasonable"), ("any_eligible_trial", "potentially eligible")):
            t = s[n].get(f"{primary}_by_{flag}")
            if t:
                rows.append((DENOMINATOR_TEXT[n][0], f"at least one {label} trial", _of(t["tp"], t["tp"] + t["fp"]),
                             _of(t["fn"], t["fn"] + t["tn"])))
    if rows:
        results += [f"#### Having a listed trial and enrolling within {d.ENROLLMENT_DAYS} days", "",
                    "Each row splits one denominator's timepoints into those with at least one trial on the list and "
                    f"those without; *Enrolled, with* is the timepoints with one followed by an enrollment within "
                    f"{d.ENROLLMENT_DAYS} days, of all the timepoints with one, and *Enrolled, without* the same "
                    "among the timepoints without one. Nearly every timepoint has a reasonable trial, so the "
                    "comparison rests on few timepoints without one.", ""]
        results += _table(["Denominator", "Timepoints with", "Enrolled, with", "Enrolled, without"], rows)
    return analysis_section(2, "lists", "Trials suggested at each timepoint, and enrollment afterwards", question,
                            methods, results)


def _late_enrollment_note(s, days) -> str:
    """Why the new-treatment column of the longer window holds fewer enrollments than the all-timepoints one."""
    key = f"enrolled_any_{days}d"
    first, third = (s.get(n, {}).get(key, {}).get("events") for n in ("all", "new_treatment_started"))
    if _missing(first) or _missing(third):
        return ""
    return (" The third denominator is still the timepoints followed by a new treatment start within "
            f"{d.NEW_TREATMENT_DAYS} days. An enrollment {d.NEW_TREATMENT_DAYS + 1} to {days} days after a timepoint "
            f"need not follow a new treatment start within {d.NEW_TREATMENT_DAYS} days of it, so that column's "
            f"first row holds {_n(third)} of the {_n(first)} timepoints followed by an enrollment within {days} days.")


def _ranks_analysis(ctx) -> list[str]:
    from .analysis import RANK_THRESHOLDS

    s = ctx["summary"]["enrollment"]
    names = [n for n in DENOMINATOR_TEXT if n in s]
    rows = []
    for n in names:
        for window, v in (s[n].get("enrolled_trial_ranks") or {}).items():
            ranked = v["ranked"]
            rank = "-" if v["median_cohort_rank"] is None else \
                f"{_num(v['median_cohort_rank'])} ({_num(v['q1_cohort_rank'])}-{_num(v['q3_cohort_rank'])})"
            rows.append((DENOMINATOR_TEXT[n][0], window,
                         f"{_n(v['pairs'])} ({_n(v.get('timepoints'))}, {_n(v['patients'])}, {_n(v['trials'])})",
                         _n(v["not_in_pool"]), _n(v["not_open"]), _n(ranked),
                         *[_rate(v[f"top_{t}"], ranked) for t in RANK_THRESHOLDS], rank,
                         _num(v["median_trial_rank"]),
                         "-" if v["median_open_cohorts"] is None else
                         f"{v['median_open_cohorts']:,.0f} ({v['median_open_trials']:,.0f})"))
    if not rows:
        return []
    question = ("When a patient did enroll on a trial, where did that trial stand in the pipeline's ranking at the "
                "timepoint before? This measures retrieval directly, without the cutoff of "
                f"{d.TOP_K} cohorts the lists use, and shows how far MatchEval's re-ranking moves the enrolled trial.")
    methods = ["- **Pairs:** each timepoint followed by an enrollment on a known trial (NCT ID) within the window, "
               "with that trial; a timepoint followed by enrollments on two trials gives two pairs. Enrollments on "
               f"an unknown trial ({sec('outcomes')}) have no pair.",
               "- **Rank:** among all cohorts open that day, ordered by TrialSpace similarity to the timepoint's "
               "summary, the rank of the enrolled trial's best-ranked cohort (and the trial's rank among open "
               f"trials). The lists use the top {d.TOP_K}. A trial with no cohorts in the matching pool, or none open "
               "that day, cannot be ranked and is counted separately."]
    if _rerank_main(ctx):
        methods.append("- **Re-ranked by MatchEval:** a separate evaluation scored, for each such timepoint, a wider "
                       "set of open cohorts with MatchEval and ordered them by the composite match score (the orders "
                       "are described with their table below).")
    methods += ["- **Reading the ranks:** the enrolled trial is the one the patient and clinician chose among what "
                "may have been several reasonable options, so a trial ranked above it is not necessarily a worse "
                "match.", ""]
    results = ["One row per denominator and enrollment window. *Pairs* gives the timepoints, patients and trials "
               "behind them; within 90 days a timepoint can be followed by enrollments on more than one trial, so "
               f"pairs can outnumber timepoints. *Not in pool*: the trial has no cohorts in the matching pool "
               f"({sec('trials')}). *Not open*: it has cohorts, none open on the timepoint's date. *Ranked*: the rest. "
               "*Top k*: ranked pairs with the trial's best cohort within the top k, and their share of *Ranked*. "
               "*Cohort rank*: that cohort's rank among open cohorts; *trial rank*: the trial's rank among open "
               "trials. The last column is the median number of cohorts (trials) open on those days.", ""]
    results += _table(["Denominator", "Window", "Pairs (timepoints, patients, trials)", "Not in pool", "Not open",
                       "Ranked", *[f"Top {t}" for t in RANK_THRESHOLDS], "Median (IQR) cohort rank",
                       "Median trial rank", "Open cohorts (trials)"], rows)
    results += _rerank_section(ctx)
    return analysis_section(2, "ranks", "Where did the trial a patient enrolled on rank?", question, methods, results)


def _rerank_main(ctx):
    """The re-rank summary and its every-pair stats (all timepoints, primary window), or None."""
    s = ctx.get("rerank")
    try:
        main = s["denominators"]["all"][f"{d.ENROLLMENT_DAYS}d"]["pairs"]
    except (TypeError, KeyError):
        return None
    return (s, main) if main.get("ranked") else None


def _rerank_key_result(ctx) -> list[str]:
    got = _rerank_main(ctx)
    if not got:
        return []
    s, main = got
    n, k, ranked = s["top_n"], s["top_k"], main["ranked"]
    up = main["composite"]["top_10"] > main["trialspace"]["top_10"]
    lead = _lead(up, "Re-ranking by MatchEval moved the enrolled trial up", "Re-ranking by MatchEval and the enrolled "
                 "trial's rank")
    return [f"- **{lead}** ({sec('ranks')}; the same {_n(ranked)} ranked "
            f"pairs): TrialSpace's top {n} ordered by MatchEval's composite match score puts the enrolled trial in the "
            f"top {k} for {_of(main['composite'][f'top_{k}'], ranked)} and in the top 10 for "
            f"{_of(main['composite']['top_10'], ranked)} (TrialSpace alone: "
            f"{_of(main['trialspace']['top_10'], ranked)} in the top 10)."]


def _rerank_section(ctx) -> list[str]:
    """The enrolled trial's rank in MatchEval's re-ranked orders, from the enrolled_rerank stage's summary."""
    from .enrolled_rerank import AGNOSTIC_GROUPS, ORDERS, RANK_CUTS, order_text

    got = _rerank_main(ctx)
    if not got:
        return []
    s, main = got
    n, k, ranked = s["top_n"], s["top_k"], main["ranked"]
    text = order_text(n, k)
    lines = ["**Re-ranked by MatchEval.** The ranks above order every open cohort by TrialSpace similarity alone. "
             "Here, for each timepoint followed by an enrollment on a known trial, MatchEval scored TrialSpace's top "
             f"{n} open cohorts, every open disease-agnostic cohort ({_n(s['agnostic_cohorts'])} of the pool's "
             f"{_n(s['cohorts'])} cohorts: key criteria open to any solid tumor, histology or malignancy that name no "
             "specific cancer, by a text heuristic) and every open cohort of the enrolled trial, and each order below "
             "ranks its list by the composite match score, ties broken by similarity. A trial sits at its best cohort "
             "in each order; shares are of the ranked pairs, and a trial missing from an order's list is a miss. All "
             f"timepoints, {d.ENROLLMENT_DAYS}-day window, {_n(ranked)} ranked pairs. The TrialSpace row's top {k} is "
             "the table above's; its median, like every order's, is over the pairs whose trial is in that order's "
             "list.", ""]
    rows = [(text[o][0], text[o][1], _of(main[o]["found"], ranked),
             *[_rate(main[o][f"top_{c}"], ranked) for c in RANK_CUTS], _num(main[o]["median_rank"])) for o in ORDERS]
    lines += _table(["Order", "List and ranking", "Enrolled trial in the list", *[f"Top {c}" for c in RANK_CUTS],
                     "Median cohort rank (in the list)"], rows)
    lines.append(f"- *Top {k} re-ranked* holds the same {k} cohorts as TrialSpace's top {k}, so its top {k} cannot "
                 "differ; it moves trials within them (top 10: "
                 f"{_n(main['trialspace']['top_10'])} by TrialSpace, {_n(main['composite_k']['top_10'])} re-ranked).")
    groups = s.get("by_agnostic_biomarker") or {}
    g1, g2 = groups.get(AGNOSTIC_GROUPS[0]), groups.get(AGNOSTIC_GROUPS[1])
    if g1 and g2:
        lines.append(
            "- A cohort open to any solid tumor requires no cancer type, so it cannot gain from that question: its "
            "composite is at most 5/6 when MatchEval credits a biomarker it requires and 1/2 otherwise. Closest "
            f"timepoint before each enrollment, {d.ENROLLMENT_SENSITIVITY_DAYS}-day window: of "
            f"{_n(g1['ranked'])} enrollments on trials whose cohorts all name no disease and whose biomarker "
            f"MatchEval credited, {_n(g1['trialspace_top_k'])} were in TrialSpace's top {k} and "
            f"{_n(g1['agnostic_k_top_k'])} in the top {k} with the disease-agnostic cohorts added; of "
            f"{_n(g2['ranked'])} such enrollments without biomarker credit, TrialSpace's top {k} held "
            f"{_n(g2['trialspace_top_k'])} and the top {k} with the disease-agnostic cohorts added held "
            f"{_n(g2['agnostic_k_top_k'])}.")
    lines += [f"- The two bounds add only the enrolled trial to TrialSpace's list, so they are optimistic. Added to "
              f"TrialSpace's top {k}, the enrolled trial competes with only {k} cohorts, so its top-{k} share is nearly "
              "automatic; its top 10 and top 1 are the informative counts.", ""]
    return lines


def _enrollment_covariates_analysis(ctx) -> list[str]:
    em = ctx["enrollment_models"]
    if not len(em) or "term" not in em:
        return []
    s = ctx["summary"]["enrollment"]
    names = [n for n in DENOMINATOR_TEXT if n in s]
    primary = f"enrolled_any_{d.ENROLLMENT_DAYS}d"
    question = (f"Did enrollment on a trial within {d.ENROLLMENT_DAYS} days differ by patient characteristics? This "
                "describes who enrolled in the sample, a backdrop for the pipeline's results; no pipeline output is in "
                "these models.")
    methods = [f"- **Model:** a logistic regression of enrollment on any trial within {d.ENROLLMENT_DAYS} days on all "
               f"the characteristics of {sec('covariates')}, patient-clustered, in each of the three denominators of "
               f"{sec('lists')}. The same model was fit for every enrollment outcome; those fits are summarized "
               "below and their terms are in the analysis files.",
               f"- **Rates by characteristic:** in {sec('covariates')}.", ""]
    results = []
    for n in names:
        m = em[em.denominator.eq(n) & em.outcome.eq(primary) & em.term.notna() & em.term.ne("Intercept")]
        if not len(m):
            continue
        r0 = m.iloc[0]
        note = "" if r0.stable else f" **Unstable fit ({r0.unstable_because}): not interpretable.**"
        events = s.get(n, {}).get(primary, {}).get("events")
        results += [f"**{DENOMINATOR_TEXT[n][0]}** (n = {_n(r0.n)} timepoints, {_n(r0.patients)} patients, "
                    f"{_n(events)} of the timepoints followed by an enrollment within {d.ENROLLMENT_DAYS} days; "
                    f"{_num(r0.events_per_parameter)} events per parameter).{note}", ""]
        results += _table(["Term", "OR (95% CI)", "p"],
                          [(_level_term(r.term), _ci(r), _p(r.p)) for r in _sorted_terms(m).itertuples()])
    fits = em[em.term.notna()].groupby(["denominator", "outcome"], sort=False).agg(
        stable=("stable", "first"), epp=("events_per_parameter", "first"), why=("unstable_because", "first"))
    unstable = fits[~fits.stable.astype(bool)]
    dens, outs = (fits.index.get_level_values(i).nunique() for i in (0, 1))
    text = (f"**Every enrollment outcome's model** (each of the {_n(outs)} enrollment outcomes of {sec('lists')} in "
            f"each of the {_n(dens)} denominators, {_n(len(fits))} fits; their terms are in "
            f"`enrollment_models.parquet`): {_n(len(fits) - len(unstable))} of the {_n(len(fits))} fits are stable.")
    if len(unstable):
        results += [text + " The unstable ones, which should not be interpreted:", ""]
        results += _table(["Denominator", "Outcome", "Events per parameter", "Why"],
                          [(DENOMINATOR_TEXT.get(dn, (dn,))[0], _outcome_label(out), _num(r.epp), r.why)
                           for (dn, out), r in unstable.iterrows()])
    else:
        results += [text, ""]
    return analysis_section(2, "enrollment_covariates", "Patient characteristics and enrollment", question, methods,
                            results)


def _trial_centric_analysis(ctx) -> list[str]:
    tt = ctx["trial_table"]
    if not len(tt):
        return []
    lookback = _lookback(ctx)
    question = ("Seen from a trial's side: among the patients who enrolled on a trial, had the pipeline flagged them "
                "as a reasonable match for that trial before they enrolled? And how many patients of the sample would "
                "it have flagged for each trial while the trial was open?")
    methods = [f"The same models, read from the trial's side, for each cohort and calendar year "
               f"({d.WINDOW_START[:4]}-{d.WINDOW_END[:4]}; {d.WINDOW_END[:4]} only through {d.WINDOW_END}):", "",
               "- **Qualifying timepoints:** a patient's timepoints in that year while the trial was open. For a "
               f"patient who first enrolled on the trial that year, the timepoints in the {lookback} days before "
               "the enrollment instead (was the patient flagged before enrolling?); a patient who enrolled on it in an "
               "earlier year is left out.",
               "- **Ranking:** each patient is represented by their qualifying timepoint most similar to the cohort "
               "(TrialSpace), and the patients are ranked by that similarity.",
               "- **Scoring:** MatchEval scores patients from the top of the ranking down to a cutoff found by an "
               "adaptive search (it probes 10 patients on each side of a proposed cutoff and bisects toward the "
               "boundary between mostly reasonable and mostly not); patients below the cutoff are not scored. Every "
               "qualifying timepoint of a patient who enrolled is scored as well.",
               "- **Flagged:** a patient is flagged for a trial and year when MatchEval called any cohort of the trial "
               "reasonable at any of the patient's qualifying timepoints (in this scoring or among the timepoint's own "
               f"candidates, {sec('matching')}). *Flagged after criteria* adds that no criteria line was clearly "
               "failed; the per-criterion check ran only on the timepoints' own candidates, so this count is a lower "
               "bound.",
               "- **Units:** patient-trial pairs per year, so a patient ranked for two trials counts twice.", ""]
    results = ["One row per calendar year, summed over the trials ranked that year (a trial open in both years is in "
               "both rows). *Trials*: trials of the matching pool with a ranking that year; *Trials with an enrollee*: "
               "those with at least one enrollment that year. *Patients ranked*: patients with a qualifying "
               "timepoint, ranked for the trial. *Patients scored*: of those, the ones MatchEval scored (above the "
               "adaptive cutoff, and every enrollee). *Flagged* and *Flagged after criteria* are counts among the "
               "patients ranked; a patient below the cutoff can still be flagged through their own timepoint's "
               "candidates. *Enrolled*: sample patients whose first enrollment on the trial fell in that year. *With a "
               f"qualifying timepoint*: of those, the ones with a timepoint in the {lookback} days before enrolling; "
               "the rest are *No qualifying timepoint* (no clinical note in those days, so the pipeline never saw "
               "them). *Flagged before enrolling*, *Flagged after criteria before enrolling* and *Not flagged* split "
               "the enrollees with a qualifying timepoint, and their shares are of that column.", ""]
    rows = []
    for year, g in tt.groupby("year"):
        t = g.drop(columns=["trial_id", "year"]).sum()
        q = int(t.enrolled_with_qualifying_timepoint)
        rows.append((int(year), _n(len(g)), _n(int((g.enrolled > 0).sum())), _n(t.patients_ranked),
                     _n(t.get("patients_scored")), _n(t.potentially_eligible),
                     _n(t.potentially_eligible_after_criteria), _n(t.enrolled), _n(q),
                     _of(t.enrolled_and_flagged, q), _of(t.enrolled_and_flagged_after_criteria, q),
                     _n(t.enrolled_not_flagged), _n(t.enrolled_no_qualifying_timepoint)))
    results += _table(["Year", "Trials", "Trials with an enrollee", "Patients ranked", "Patients scored", "Flagged",
                       "Flagged after criteria", "Enrolled", "With a qualifying timepoint", "Flagged before enrolling",
                       "Flagged after criteria before enrolling", "Not flagged", "No qualifying timepoint"], rows)
    return analysis_section(2, "trial_centric", "The trial-centric view: were enrollees flagged before enrolling?",
                            question, methods, results)


# ------------------------------------------------------------------------------------------------- back matter


def _limitations(ctx) -> list[str]:
    from . import fidelity_report, genomics_report, guideline_report, training_report

    return [H(2, "limitations", "Limitations and points to keep in mind"), "",
            "- Outcomes come from structured records only. New treatment does not include surgery or radiation, which "
            "the summary's call counts; trial enrollment relies on registrations and research plans, and an "
            "enrollment on a masked protocol without a matching research plan has no known trial.",
            "- Enrollment depends on much besides a trial's fit (slots, the patient's wishes, logistics, the treating "
            "clinician's practice), so it understates how many suggested trials were reasonable to consider.",
            "- The unit changes between analyses, and each table names its own: timepoints in sections "
            f"{num('call')}, {num('lists')} and {num('enrollment_covariates')}; timepoint-trial pairs in "
            f"{sec('ranks')}; patient-trial pairs per year in {sec('trial_centric')}"
            + ("; timepoints followed by a new treatment start, and decision points, in the guideline checks "
               f"({sec('guidelines')})" if guideline_report.present(ctx) else "")
            + (f"; queries and patient-cohort pairs in {sec('fidelity')}" if ctx.get("fidelity") else "")
            + (f"; patients and trial suggestions in {sec('genomics')}" if ctx.get("genomics") else "") + ".",
            "- Every enrollment is also a new treatment start, so in the \"new treatment started within "
            f"{d.NEW_TREATMENT_DAYS} days\" denominator the {d.ENROLLMENT_DAYS}-day enrollment rate is the share of "
            f"timepoints whose new treatment within {d.NEW_TREATMENT_DAYS} days included a trial enrollment. The "
            f"{d.ENROLLMENT_SENSITIVITY_DAYS}-day rate in that denominator leaves out the enrollments that followed "
            f"no new treatment start within {d.NEW_TREATMENT_DAYS} days ({sec('lists')}).",
            "- A trial's open window is reconstructed from accrual dates, registrations, research plans and "
            f"ClinicalTrials.gov dates ({sec('trials')}), not from a day-by-day record of slot availability.",
            f"- Trials without extracted cohorts cannot be matched; they appear as \"not in pool\" in {sec('ranks')}.",
            f"- *Flagged after criteria* in the trial-centric view is a lower bound ({sec('trial_centric')}).",
            "- The characteristics other than age and payer are the extract's current values, not values as of the "
            "timepoint.",
            *guideline_report.caveats(ctx),
            *fidelity_report.caveats(ctx), *training_report.caveats(ctx), *genomics_report.caveats(ctx),
            *[f"- {note}" for note in ctx.get("run_notes") or []],
            "- The counts are not small-cell suppressed: suppress counts of 1-10 (and the cells that would reveal "
            "them) before publication.", ""]


#: Which stage produced each part of the report (for the provenance appendix).
STAGE_TEXT = {
    COHORT: "the sample, its timepoints and documents", SUMMARIES: "the patient summaries",
    OUTCOMES: "the outcomes", TRIALS: "the trial universe and open windows", TRIAL_COHORTS: "the newly extracted cohorts",
    MATCHING: "TrialSpace retrieval, MatchEval scores and the trial lists", GUIDELINES: "the matched guideline spaces",
    WORKUP: "the language model's workup check", TREATMENT: "the language model's treatment check",
    WORKUP_DM: "the workup check by MatchEval + adapter", TREATMENT_DM: "the treatment check by MatchEval + adapter",
    FIDELITY_TRIALS: "trial-matching fidelity", FIDELITY_GUIDELINES: "guideline-space fidelity",
    FIDELITY_RANKERS: "the four-ranker comparison", LABEL_BUILDS: "the teacher build of each fidelity label",
    ENROLLED_RERANK: "the enrolled trial's rank after MatchEval re-ranking",
}


def _provenance(ctx) -> list[str]:
    lines = [appendix("provenance", "Files and provenance"), "",
             f"Run folder `{ctx['run']}`; report generated {ctx['generated']}. Files of the analysis folder:", ""]
    files = ctx.get("files") or list(OUTPUT_FILES)
    lines += _table(["File", "Contents"], [(f"`{k}`", v) for k, v in OUTPUT_FILES.items() if k in files])
    rows = []
    for name in RECEIPTS:
        r = ctx["receipts"].get(name)
        if r:
            rows.append((name, STAGE_TEXT.get(name, "-"), f"`{str(r.get('receipt_id', '-'))[:16]}`",
                         str((r.get("provenance") or {}).get("finished_at", "-"))[:10],
                         (r.get("provenance") or {}).get("package_version", "-")))
    if rows:
        lines += ["The run's stages, each a step of the pipeline or of an evaluation (receipt identifiers name their "
                  "exact settings and inputs):", ""]
        lines += _table(["Stage", "Produced", "Receipt", "Finished", "Package version"], rows)
    figures = ctx.get("figures") or {}
    if figures:
        lines += ["Figures linked from this report (named in the run folder's `run_notes.json`):", ""]
        lines += _table(["Figure", "Files", "SHA-256 of the PDF"],
                        [(FIGURES[k], f"`{Path(f['pdf']).name}`: {figure_links(ctx, k)}", f"`{f['sha256'][:16]}`")
                         for k, f in figures.items()])
    sw = ctx.get("software") or {}
    lines += [f"Statistics: statsmodels {sw.get('statsmodels', '-')}, pandas {sw.get('pandas', '-')}.", ""]
    from . import genomics_report

    return lines + genomics_report.provenance(ctx)


def render(ctx) -> str:
    """The report's markdown from ``gather``'s dict."""
    from . import fidelity_report as f
    from . import genomics_report as gx
    from . import guideline_report as g
    from . import training_report as tr

    lines = []
    for part in (_title, _key_results, _background, _design, _pipeline, _call_analysis, _lists_analysis,
                 _ranks_analysis, _enrollment_covariates_analysis, _trial_centric_analysis, g.analysis, f.analysis,
                 gx.analysis, _limitations, tr.methods, _provenance):
        lines += part(ctx)
    return number_sections("\n".join(lines).rstrip() + "\n")


def write_report(root, out) -> Path:
    path = Path(out) / "report.md"
    path.write_text(render(gather(root, out)))
    return path
