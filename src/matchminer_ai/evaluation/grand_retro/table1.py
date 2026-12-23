"""Table 1 of a grand retrospective run: its patients' characteristics from the structured data.

User, 2026-12-22: "for the retrospective distillation fidel evals, enrollments and soc cohorts, we made a table 1
using structured data (basic patient characteristics). can we do that for this OA cohort sample"; then "add a
section of table 1 that represents the disease center in which the patient had the most clinical notes (should be a
department associated with those) during the time period", and "lump the two general onc categories together; and
make surg onc, psychosocial, cardio-onc, and peds all part of an 'other' category".

Two columns, as the fidelity runs' Table 1 (``evaluation.demographics``): patients (characteristics at each patient's
first timepoint, the study entry) and timepoints (every patient-day with a clinical note in the window).

- Demographics, payer, distance and portal come from the run's outcomes stage (``outcomes/timepoint_outcomes.parquet``),
  recoded with the analysis stage's own categories (``analysis.recode_demographics``), so the table matches the
  regressions.
- Cancer type: the tumor registry (CANCER_REG_DX; behavior 2 or 3; the latest diagnosis on or before the patient's
  first timepoint, else the first after it), by ICD-O-3 histology for hematologic, melanoma and neuroendocrine
  tumors and by site otherwise, into ``evaluation.demographics``' groups. Without a registry diagnosis: the treatment
  plans' ICD-10 codes (``demographics.cancer_type``, the fidelity Table 1's rule; the latest plan on or before the
  first timepoint, else the first after). Otherwise none.
- Disease center: each study-window clinical note's department (the derived clinical notes' ``department``) is
  mapped to a center (``CENTER_RULES``, first match wins). The patient's center is the one with the most notes, ties
  going to the center of the latest note. The department-to-center mapping is written out for review
  (``department_centers.csv``).
- Events after a timepoint: new treatment, research treatment start and enrollment within 30 days, enrollment within
  90 days, and death within 30 days (the outcomes stage's flags).

Small cells are suppressed with ``demographics.suppress`` (counts 1-10 as <11, plus complementary cells).

Outputs, in ``<run>/table1/`` unless ``--out`` names another folder under a PHI root:
- table1.md and table1.csv (suppressed);
- table1_counts.json (unsuppressed, with the inputs' stamps and the outcomes receipt);
- department_centers.csv (department, center, notes, patients).

All are 600, and nothing is logged but counts.

  export MMAI_SITE_CONFIG=<site config>
  python -m matchminer_ai.evaluation.grand_retro.table1 --root <data root>/phi/grand_retro_<date>/<run>
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from matchminer_ai.evaluation import demographics as D

from . import definitions as d
from .common import (
    OUTCOMES,
    log,
    private,
    receipt_id,
    run_root,
    source_paths,
    stage_dir,
    write_json,
)

VERSION = "grand-retro-table1-v1"
TABLE1 = "table1"

NO_DX = "No registry or treatment-plan cancer diagnosis"
OTHER_DX = "Other or benign/borderline only"
REGISTRY, PLAN, NO_SOURCE = "Tumor registry", "Treatment plan ICD-10", "None"


# --------------------------------------------------------------------------- cancer type


def registry_group(site, histology) -> str | None:
    """ICD-O-3 site (C509) and histology (81403: 4-digit morphology then behavior) -> a demographics cancer type."""
    try:
        morph = int(str(histology)[:4])
    except ValueError:
        morph = None
    if morph is not None:
        if 9590 <= morph <= 9729 or 9760 <= morph <= 9769 or morph in (9970, 9971):
            return "Lymphoma"
        if 9731 <= morph <= 9734:
            return "Myeloma and plasma cell"
        if 9800 <= morph <= 9948:
            return "Leukemia"
        if 9740 <= morph <= 9759 or 9950 <= morph <= 9993:
            return "MDS, MPN and other hematologic"
        if 8720 <= morph <= 8790 and str(site).upper().startswith("C44"):
            return "Melanoma and other skin"
        if 8240 <= morph <= 8249:
            return "Neuroendocrine"
    return D.code_group(str(site).strip().upper()[:3])


def pick(rows: pd.DataFrame, date_col: str, entry: pd.Series, prefer=()) -> pd.DataFrame:
    """Per patient (``dfci_mrn``): the latest row on or before the patient's entry date, else the earliest after.

    Rows on the same day: the first in ``prefer`` order (columns, each ascending: the smallest value wins), so the
    choice does not depend on the input's row order. With no ``prefer`` (or ties in all of it) the input order
    decides."""
    rows = rows.merge(entry.rename("entry"), left_on="dfci_mrn", right_index=True)
    rows = rows[rows[date_col].notna()]
    keys = [date_col, *prefer]
    early = rows[rows[date_col] <= rows.entry]
    # ascending date, then preference reversed: a day's preferred row is the last of that day, so tail(1) takes it
    before = early.sort_values(keys, ascending=[True] + [False] * len(prefer), kind="stable").groupby("dfci_mrn").tail(1)
    late = rows[~rows.dfci_mrn.isin(before.dfci_mrn)]
    after = late.sort_values(keys, kind="stable").groupby("dfci_mrn").head(1)
    return pd.concat([before, after])


def assign_cancer_types(patients, entry: pd.Series, registry: pd.DataFrame, plans: pd.DataFrame) -> pd.DataFrame:
    """Per patient: ``cancer_type``, ``cancer_type_source`` and ``registry_primaries`` (malignant registry primaries).

    ``registry``: dfci_mrn, DIAGNOSIS_DT, SITE_CD, HISTOLOGY_CD, BEHAVIOR_CD (CANCER_REG_DX); ``plans``: dfci_mrn,
    TPLAN_START_DT, TPLAN_ICD_DX_CODES (TREATMENT_PLAN); ``entry``: each patient's first timepoint date."""
    reg = registry.copy()
    reg["dx_dt"] = pd.to_datetime(reg.DIAGNOSIS_DT.astype("string").str[:10], errors="coerce")
    behavior = pd.to_numeric(reg.BEHAVIOR_CD, errors="coerce")
    malignant = reg[behavior.isin([2, 3])].copy()
    malignant["group"] = [registry_group(s, h) for s, h in zip(malignant.SITE_CD, malignant.HISTOLOGY_CD)]
    # same-day primaries: invasive before in situ, a typed one before an untyped one, then by site and histology code
    malignant["_in_situ"] = behavior[malignant.index].ne(3).astype(int)
    malignant["_untyped"] = malignant.group.isna().astype(int)
    for c in ("SITE_CD", "HISTOLOGY_CD"):
        malignant[f"_{c}"] = malignant[c].fillna("").astype(str)
    chosen = pick(malignant, "dx_dt", entry, prefer=["_in_situ", "_untyped", "_SITE_CD", "_HISTOLOGY_CD"])
    chosen = chosen.set_index("dfci_mrn")
    n_primaries = malignant[behavior[malignant.index].eq(3)].groupby("dfci_mrn").size()
    plans = plans.copy()
    plans["start"] = pd.to_datetime(plans.TPLAN_START_DT.astype("string").str[:10], errors="coerce")
    plans = plans[plans.TPLAN_ICD_DX_CODES.fillna("").astype(str).str.strip().ne("")]
    # same-day plans count as one: their codes together (each plan's in order, plans by their codes' text), so
    # ``cancer_type`` takes a primary cancer code of any of them before in situ, secondary or other codes
    plans["TPLAN_ICD_DX_CODES"] = plans.TPLAN_ICD_DX_CODES.astype(str).str.strip()
    plans = (plans[plans.start.notna()].groupby(["dfci_mrn", "start"]).TPLAN_ICD_DX_CODES
             .agg(lambda v: ", ".join(sorted(set(v)))).reset_index())
    plan = pick(plans, "start", entry).set_index("dfci_mrn")
    benign_only = set(reg.dfci_mrn) - set(malignant.dfci_mrn)
    out = []
    for p in patients:
        if p in chosen.index and chosen.loc[p, "group"]:
            out.append((p, chosen.loc[p, "group"], REGISTRY))
        elif p in plan.index:
            group = D.cancer_type(D.split_codes(plan.loc[p, "TPLAN_ICD_DX_CODES"]))
            out.append((p, OTHER_DX if group in (D.OTHER_CODE, D.UNKNOWN) else group, PLAN))
        elif p in chosen.index or p in benign_only:
            out.append((p, OTHER_DX, REGISTRY))
        else:
            out.append((p, NO_DX, NO_SOURCE))
    frame = pd.DataFrame(out, columns=["dfci_mrn", "cancer_type", "cancer_type_source"]).set_index("dfci_mrn")
    frame["registry_primaries"] = n_primaries.reindex(frame.index).fillna(0).astype(int)
    return frame


def cancer_types(patients, entry: pd.Series) -> pd.DataFrame:
    from .sources import _read, reference_paths

    paths = reference_paths()
    registry = _read(paths["cancer_reg_dx"], ["DFCI_MRN", "DIAGNOSIS_DT", "SITE_CD", "HISTOLOGY_CD", "BEHAVIOR_CD"],
                     patients)
    plans = _read(paths["treatment_plan"], ["DFCI_MRN", "TPLAN_START_DT", "TPLAN_ICD_DX_CODES"], patients)
    return assign_cancer_types(patients, entry, registry, plans)


# --------------------------------------------------------------------------- disease center

GENERAL = "General oncology (DFCI regional campus or other MGB/affiliate site)"
OTHER_CENTER = "Other (psychosocial, cardio-oncology, pediatric, surgical oncology)"
CCTI = "Early drug development (CCTI)"

#: (pattern over the department name, center), first match wins. Supportive and pediatric services come first, so
#: that "DF PSYCH ONC BREAST"-style names are not read as a disease center; surgical oncology without a disease in
#: the name, and every department naming no disease (general medical or hematology-oncology, at the DFCI regional
#: campuses or other MGB and affiliate sites), come last.
CENTER_RULES = [
    (r"PSYCH", OTHER_CENTER),
    (r"\bPEDI?\b", OTHER_CENTER),
    (r"CARDIAC", OTHER_CENTER),
    (r"CTR CANC THERP INNV", CCTI),
    (r"BREAST", "Breast"),
    (r"THORACIC", "Thoracic"),
    (r"\bGI\b", "Gastrointestinal"),
    (r"\bGU\b", "Genitourinary"),
    (r"\bGYN\b", "Gynecologic"),
    (r"HEAD AND NECK", "Head and neck"),
    (r"MELANOMA|CUTANEOUS", "Melanoma and cutaneous"),
    (r"SARCOMA|ORTHO ONC", "Sarcoma"),
    (r"NEURO ONC", "Neuro-oncology"),
    (r"LYMPHOMA", "Lymphoma"),
    (r"MYELOMA", "Myeloma"),
    (r"LEUKEMIA", "Leukemia"),
    (r"SURG(?:ICAL|I)? ONC", OTHER_CENTER),
]
#: Table order.
CENTERS = ["Breast", "Thoracic", "Gastrointestinal", "Genitourinary", "Gynecologic", "Head and neck",
           "Melanoma and cutaneous", "Sarcoma", "Neuro-oncology", "Lymphoma", "Myeloma", "Leukemia", CCTI, GENERAL,
           OTHER_CENTER]
NO_NOTES = "No study-window clinical note"


def center_of(department) -> str:
    """A department name's disease center (``CENTER_RULES``; no match: general oncology)."""
    name = "" if department is None or pd.isna(department) else str(department).strip().upper()
    for pattern, center in CENTER_RULES:
        if re.search(pattern, name):
            return center
    return GENERAL


def assign_centers(notes: pd.DataFrame, patients) -> tuple[pd.Series, pd.DataFrame]:
    """``notes`` (dfci_mrn, department, note_date; already the study window) -> each patient's center (the most notes;
    ties: the center of the latest note; no note: ``NO_NOTES``), and the department mapping with note and patient
    counts."""
    notes = notes.assign(department=notes.department.fillna("").astype(str).str.strip())
    mapping = (notes.groupby("department").agg(notes=("dfci_mrn", "size"), patients=("dfci_mrn", "nunique"))
               .reset_index())
    mapping.insert(1, "center", mapping.department.map(center_of))
    mapping = mapping.sort_values(["center", "notes", "department"], ascending=[True, False, True])
    centers = notes.department.map(dict(zip(mapping.department, mapping.center)))
    per = (notes.assign(center=centers).groupby(["dfci_mrn", "center"])
           .agg(n=("note_date", "size"), last=("note_date", "max")).reset_index())
    per = per.sort_values(["dfci_mrn", "n", "last", "center"], ascending=[True, False, False, True])
    best = per.drop_duplicates("dfci_mrn").set_index("dfci_mrn").center
    return best.reindex(list(patients)).fillna(NO_NOTES), mapping.reset_index(drop=True)


def window_notes(patients) -> pd.DataFrame:
    """The patients' clinical notes in the study window: dfci_mrn, department, note_date (the derived notes table)."""
    import duckdb

    from matchminer_ai.evaluation.retro_cohorts.notes import REPORT_FILES

    path = source_paths()["derived"] / REPORT_FILES["clinical"]
    con = duckdb.connect()
    try:
        con.register("pts", pd.DataFrame({"dfci_mrn": np.asarray(list(patients), dtype=np.int64)}))
        return con.execute(f"""
            SELECT n.dfci_mrn, coalesce(trim(n.department), '') AS department, CAST(n.date AS DATE) AS note_date
            FROM read_parquet(?) n JOIN pts p ON n.dfci_mrn = p.dfci_mrn
            WHERE CAST(n.date AS DATE) BETWEEN DATE '{d.WINDOW_START}' AND DATE '{d.WINDOW_END}'""",
                           [str(path)]).df()
    finally:
        con.close()


# --------------------------------------------------------------------------- the table

ORDER = {
    "age_group": ["<50", "50-64", "65-74", "75+", "Unknown"],
    "sex": ["Female", "Male", "Other/unknown"],
    "race": ["White", "Black", "Asian", "Other/multiple", "Unknown"],
    "ethnicity": ["Hispanic", "Non-Hispanic", "Unknown"],
    "language": ["English", "Non-English", "Unknown"],
    "marital": ["Married/partnered", "Not married/partnered", "Unknown"],
    "payer": ["Private", "Medicare", "Medicaid", "Uninsured", "Other/unknown"],
    "distance": ["<10 mi", "10-24 mi", "25-49 mi", "50+ mi", "Unknown"],
    "portal": ["Active", "Not active", "Unknown"],
    "cancer_type": [*(label for label, _ in D.CANCER_TYPES), OTHER_DX, NO_DX],
    "cancer_type_source": [REGISTRY, PLAN, NO_SOURCE],
    "disease_center": [*CENTERS, NO_NOTES],
    "multiple_primaries": ["1 or none", "2 or more"],
    "prior_antineoplastic": ["Yes", "No"],
}
LABELS = {
    "age_group": "Age", "sex": "Sex", "race": "Race", "ethnicity": "Ethnicity", "language": "Primary language",
    "marital": "Marital status", "payer": "Primary payer at diagnosis (registry)", "distance": "Distance from Longwood",
    "portal": "Patient portal", "cancer_type": "Cancer type", "cancer_type_source": "Cancer type source",
    "disease_center": f"Disease center with the most clinical notes, {d.WINDOW_START[:4]}-{d.WINDOW_END[:4]}",
    "multiple_primaries": "Malignant primaries in the registry", "prior_antineoplastic": "Prior antineoplastic therapy",
}
#: Sections that describe a patient once (no timepoints column).
PATIENT_ONLY = ("cancer_type_source", "multiple_primaries")
EVENTS = [("new_tx_30d", "New treatment start within 30 days"),
          ("trial_start_30d", "Research treatment start within 30 days"),
          ("enrolled_any_30d", "Trial enrollment within 30 days (any source)"),
          ("enrolled_any_90d", "Trial enrollment within 90 days (any source)"),
          ("died_within_30d", "Died within 30 days")]


def timepoint_frame(outcomes: pd.DataFrame) -> pd.DataFrame:
    """The outcomes stage's timepoints, ordered, with ``dfci_mrn``, the analysis stage's demographic categories and
    ``prior_antineoplastic`` as Yes/No."""
    from .analysis import recode_demographics

    tp = outcomes.copy()
    tp["dfci_mrn"] = tp.patient_id.astype(int)
    tp = tp.sort_values(["dfci_mrn", "timepoint_index"]).reset_index(drop=True)
    tp = pd.concat([tp, recode_demographics(tp)], axis=1)
    tp["prior_antineoplastic"] = np.where(tp.prior_antineoplastic.astype("boolean").fillna(False), "Yes", "No")
    return tp


def table1_counts(tp: pd.DataFrame, patient_rows: pd.DataFrame) -> dict:
    """Unsuppressed counts. ``tp``: ``timepoint_frame``; ``patient_rows``: per dfci_mrn (index) ``cancer_type``,
    ``cancer_type_source``, ``registry_primaries`` and ``disease_center``."""
    patient_rows = patient_rows.assign(
        multiple_primaries=np.where(patient_rows.registry_primaries >= 2, "2 or more", "1 or none"))
    tp = tp.merge(patient_rows, left_on="dfci_mrn", right_index=True, how="left")
    entry = pd.to_datetime(tp.groupby("dfci_mrn").timepoint_date.min())
    last = pd.to_datetime(tp.groupby("dfci_mrn").timepoint_date.max())
    first = tp.groupby("dfci_mrn").head(1)
    columns = {"patients": first, "timepoints": tp}
    counts = {"columns": {k: len(v) for k, v in columns.items()},
              "age": {k: D.age_summary(v.age_at_timepoint) for k, v in columns.items()},
              "timepoints_per_patient": D.age_summary(tp.groupby("dfci_mrn").size()),
              "followup_days": D.age_summary((last - entry).dt.days),
              "sections": {}, "events": {}}
    for key, rows in ORDER.items():
        for part in columns.values():
            extra = set(part[key].dropna()) - set(rows)
            if extra or part[key].isna().any():
                raise ValueError(f"{key}: {len(extra)} uncategorized values")
        counts["sections"][key] = {c: [int((part[key] == r).sum()) for r in rows] for c, part in columns.items()}
    for key, _ in EVENTS:
        flag = tp[key].astype("boolean").fillna(False)
        counts["events"][key] = {"patients": int(flag.groupby(tp.dfci_mrn).any().sum()), "timepoints": int(flag.sum())}
    return counts


def _cell(cell) -> str:
    if cell["text"]:
        return cell["text"]
    return f"{cell['n']:,}" if cell["pct"] is None else f"{cell['n']:,} ({cell['pct']:.1f}%)"


def _single(n: int, total: int) -> str:
    """One count on its own (an event row): 1-10 hidden; nothing can be worked out from a total."""
    return f"<{D.SMALL}" if 0 < n < D.SMALL else _cell(D.suppress([n], total)[0])


def _iqr(s) -> str:
    return f"{s['median']:.0f} ({s['q1']:.0f}-{s['q3']:.0f})" if s["median"] is not None else "-"


def render(counts: dict) -> tuple[str, pd.DataFrame]:
    """The suppressed table: markdown, and the same rows as a frame (section, category, patients, timepoints)."""
    n = counts["columns"]
    lines = [f"| Characteristic | Patients (N={n['patients']:,}) | Timepoints (N={n['timepoints']:,}) |",
             "|---|---|---|",
             (f"| Age, median (IQR), at first timepoint / at timepoint | {_iqr(counts['age']['patients'])} | "
              f"{_iqr(counts['age']['timepoints'])} |"),
             f"| Timepoints per patient, median (IQR) | {_iqr(counts['timepoints_per_patient'])} | |",
             f"| Days from first to last timepoint, median (IQR) | {_iqr(counts['followup_days'])} | |"]
    rows = [("Age, median (IQR)", "", _iqr(counts["age"]["patients"]), _iqr(counts["age"]["timepoints"])),
            ("Timepoints per patient, median (IQR)", "", _iqr(counts["timepoints_per_patient"]), ""),
            ("Days from first to last timepoint, median (IQR)", "", _iqr(counts["followup_days"]), "")]
    for key, cats in ORDER.items():
        cells = {c: D.suppress(counts["sections"][key][c], n[c]) for c in ("patients", "timepoints")}
        lines.append(f"| **{LABELS[key]}** | | |")
        for i, cat in enumerate(cats):
            p = _cell(cells["patients"][i])
            t = "" if key in PATIENT_ONLY else _cell(cells["timepoints"][i])
            lines.append(f"| &nbsp;&nbsp;{cat} | {p} | {t} |")
            rows.append((LABELS[key], cat, p, t))
    lines.append("| **Events after a timepoint** (patients: at least one) | | |")
    for key, label in EVENTS:
        e = counts["events"][key]
        p, t = _single(e["patients"], n["patients"]), _single(e["timepoints"], n["timepoints"])
        lines.append(f"| &nbsp;&nbsp;{label} | {p} | {t} |")
        rows.append(("Events after a timepoint", label, p, t))
    lines += ["", D.RULE]
    return "\n".join(lines) + "\n", pd.DataFrame(rows, columns=["section", "category", "patients", "timepoints"])


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.chmod(tmp, 0o600)
    tmp.replace(path)


def build_table1(root, out=None) -> dict:
    """Table 1 of the run at ``root`` (its outcomes stage complete), written to ``out`` (default ``<root>/table1``)."""
    from matchminer_ai.evaluation.retro_cohorts.notes import REPORT_FILES
    from matchminer_ai.labeling.files import file_stamp

    from .sources import reference_paths

    root = Path(root)
    outcomes_receipt = receipt_id(root, OUTCOMES)
    out = run_root(out if out is not None else root / TABLE1)
    tp = timepoint_frame(pd.read_parquet(stage_dir(root, OUTCOMES) / "timepoint_outcomes.parquet"))
    entry = pd.to_datetime(tp.groupby("dfci_mrn").timepoint_date.min())
    patients = sorted(entry.index)
    log(f"Table 1: {len(patients)} patients, {len(tp)} timepoints")
    patient_rows = cancer_types(patients, entry)
    centers, mapping = assign_centers(window_notes(patients), patients)
    patient_rows["disease_center"] = centers
    log(f"Table 1: {len(mapping)} departments in the window")
    counts = table1_counts(tp, patient_rows)
    paths = reference_paths()
    counts["provenance"] = {
        "version": VERSION, "outcomes_receipt": outcomes_receipt, "window": [d.WINDOW_START, d.WINDOW_END],
        "inputs": {"cancer_reg_dx": file_stamp(paths["cancer_reg_dx"]),
                   "treatment_plan": file_stamp(paths["treatment_plan"]),
                   "clinical_notes": file_stamp(source_paths()["derived"] / REPORT_FILES["clinical"])}}
    markdown, rows = render(counts)
    write_json(counts, out / "table1_counts.json")
    _write(out / "table1.md", markdown)
    _write(out / "table1.csv", rows.to_csv(index=False))
    _write(out / "department_centers.csv", mapping.to_csv(index=False))
    return {"patients": len(patients), "timepoints": len(tp), "departments": len(mapping),
            "files": ["table1.md", "table1.csv", "table1_counts.json", "department_centers.csv"]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", required=True, help="the run folder (its outcomes stage complete)")
    p.add_argument("--out", help="output folder under a PHI root (default: <root>/table1)")
    args = p.parse_args(argv)
    private()
    result = build_table1(run_root(args.root), args.out)
    log(f"Table 1 written: {result['patients']} patients, {result['timepoints']} timepoints")
    return 0


def _masked_main() -> int:
    """``main``, with a failure's traceback printed with digit runs masked (no record numbers in logs)."""
    import traceback

    from .common import mask

    try:
        return main()
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001 - masked, then reported as a failure
        print(mask(traceback.format_exc()), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(_masked_main())
