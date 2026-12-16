"""Structured reference tables of the EHR extract and OnCore, read once per stage (duckdb over the CSVs).

All dates are floored to the day. Nothing is printed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from matchminer_ai.evaluation.retro_cohorts.io_utils import (
    protocol_number_to_int,
    to_day,
)
from matchminer_ai.evaluation.retro_cohorts.trials import (
    load_dfci_trial_dates,
    load_oncore_treatment_protocols,
)

from . import definitions as d
from .common import source_paths

ONCORE_STATUS_CSV = "oncore_nct_status_10-17-26.csv"
DFCI_TRIALS_CSV = "dfci_trials_summary_10-18-26.csv"
RESEARCH_CATEGORY = "ONCOLOGY RESEARCH CHEMO PLAN"


def reference_paths() -> dict:
    from matchminer_ai.site import data_root

    structured = source_paths()["structured"]
    no_phi = data_root() / "no_phi"
    return {
        "protocol_enrollment": structured / "PROTOCOL_ENROLLMENT.csv",
        "treatment_plan": structured / "TREATMENT_PLAN.csv",
        "medications_summary": structured / "MEDICATIONS_SUMMARY.csv",
        "pt_info": structured / "PT_INFO.csv",
        "pt_demographics": structured / "PT_DEMOGRAPHICS.csv",
        "prd_demographics": structured / "PRD_DEMOGRAPHICS.csv",
        "cancer_reg_dx": structured / "CANCER_REG_DX.csv",
        "oncore_status": no_phi / ONCORE_STATUS_CSV,
        "dfci_trials": no_phi / DFCI_TRIALS_CSV,
    }


def stamps() -> dict:
    from matchminer_ai.labeling.files import file_stamp

    return {k: file_stamp(p) for k, p in reference_paths().items()}


def _read(path: Path, columns: list[str], patients=None) -> pd.DataFrame:
    """Selected columns of a CSV as text, optionally only these DFCI_MRNs."""
    import duckdb

    con = duckdb.connect()
    cols = ", ".join(f'"{c}"' for c in columns)
    # Quoting stated, not sniffed: a sample without quoted fields makes DuckDB read quotes as text.
    query = f"SELECT {cols} FROM read_csv('{path}', all_varchar=true, header=true, delim=',', quote='\"', escape='\"')"
    if patients is not None:
        con.register("wanted", pd.DataFrame({"m": [str(int(p)) for p in patients]}))
        query += ' WHERE trim("DFCI_MRN") IN (SELECT m FROM wanted)'
    frame = con.execute(query).df()
    con.close()
    if "DFCI_MRN" in frame:
        frame["dfci_mrn"] = pd.to_numeric(frame.DFCI_MRN, errors="coerce").astype("Int64")
        frame = frame[frame.dfci_mrn.notna()].copy()
        frame["dfci_mrn"] = frame.dfci_mrn.astype("int64")
    return frame


def oncore_protocols() -> pd.DataFrame:
    """OnCore therapeutic protocols with an NCT ID (one row per protocol), with their October 2026 status."""
    paths = reference_paths()
    protocols, _ = load_oncore_treatment_protocols(paths["oncore_status"], paths["dfci_trials"])
    return protocols


def trial_dates() -> pd.DataFrame:
    return load_dfci_trial_dates(reference_paths()["dfci_trials"])


def registrations(patients=None) -> pd.DataFrame:
    """Therapeutic (TREATMENT_TYPE_CD 'Tre') registrations: registration day (earliest of REG_DT, PROTOCOL_ON_DT,
    TREATMENT_START_DT), treatment start, whether the protocol is masked ('0000'), its numeric protocol key, and the
    DFCI accrual dates the row carries."""
    pe = _read(reference_paths()["protocol_enrollment"],
               ["DFCI_MRN", "STUDY_NBR", "TREATMENT_TYPE_CD", "REG_DT", "PROTOCOL_ON_DT", "TREATMENT_START_DT",
                "STUDY_ACCRUAL_OPEN_DT", "STUDY_ACCRUAL_CLOSE_DT"], patients)
    pe = pe[pe.TREATMENT_TYPE_CD.eq("Tre")].copy()
    pe["registration_dt"] = pd.concat([to_day(pe.REG_DT), to_day(pe.PROTOCOL_ON_DT), to_day(pe.TREATMENT_START_DT)],
                                      axis=1).min(axis=1)
    pe["treatment_start_dt"] = to_day(pe.TREATMENT_START_DT)
    pe["masked"] = pe.STUDY_NBR.astype("string").str.strip().eq("0000").fillna(False).astype(bool)
    pe["protocol_nbr"] = protocol_number_to_int(pe.STUDY_NBR.where(~pe.masked))
    pe["accrual_open_dt"] = to_day(pe.STUDY_ACCRUAL_OPEN_DT)
    pe["accrual_close_dt"] = to_day(pe.STUDY_ACCRUAL_CLOSE_DT)
    keep = ["dfci_mrn", "registration_dt", "treatment_start_dt", "masked", "protocol_nbr", "accrual_open_dt",
            "accrual_close_dt"]
    return pe[pe.registration_dt.notna()][keep].reset_index(drop=True)


def research_plans(patients=None) -> pd.DataFrame:
    """Research chemo plans (TREATMENT_PLAN): patient, numeric protocol key and plan start day."""
    tp = _read(reference_paths()["treatment_plan"],
               ["DFCI_MRN", "TREATMENT_PLAN_CATEGORY", "RESEARCH_CHEMO_PLAN_NBR", "TPLAN_START_DT"], patients)
    tp = tp[tp.TREATMENT_PLAN_CATEGORY.eq(RESEARCH_CATEGORY)].copy()
    tp["protocol_nbr"] = protocol_number_to_int(tp.RESEARCH_CHEMO_PLAN_NBR)
    tp["plan_start_dt"] = to_day(tp.TPLAN_START_DT)
    tp = tp[tp.protocol_nbr.notna() & tp.plan_start_dt.notna()]
    return tp[["dfci_mrn", "protocol_nbr", "plan_start_dt"]].drop_duplicates().reset_index(drop=True)


def medication_agents(patients=None) -> pd.DataFrame:
    """MEDICATIONS_SUMMARY's agents, one row per (plan, agent slot): patient, NCIt code, name, start day, route,
    investigational flag, antineoplastic category, plan type and protocol number."""
    slots = range(1, 8)
    cols = ["DFCI_MRN", "EPIC_TPLAN_ID", "TPLAN_TYPE", "PROTOCOL_NBR"]
    for k in slots:
        cols += [f"MED_NCI_ID_{k}", f"MED_NCI_PREFERRED_NM_{k}", f"MED_START_DT_{k}", f"MED_ROUTE_NM_{k}",
                 f"MED_INVESTIGATIONAL_IND_{k}", f"MED_ANTINEO_DRUG_CATEG_{k}"]
    ms = _read(reference_paths()["medications_summary"], cols, patients)
    parts = []
    for k in slots:
        part = ms[["dfci_mrn", "EPIC_TPLAN_ID", "TPLAN_TYPE", "PROTOCOL_NBR"]].copy()
        part["nci_id"] = ms[f"MED_NCI_ID_{k}"]
        part["agent"] = ms[f"MED_NCI_PREFERRED_NM_{k}"]
        part["start_dt"] = to_day(ms[f"MED_START_DT_{k}"])
        part["route"] = ms[f"MED_ROUTE_NM_{k}"]
        part["investigational"] = ms[f"MED_INVESTIGATIONAL_IND_{k}"].eq("Y")
        part["category"] = ms[f"MED_ANTINEO_DRUG_CATEG_{k}"]
        parts.append(part[part.nci_id.notna() & part.start_dt.notna()])
    out = pd.concat(parts, ignore_index=True).rename(columns={
        "EPIC_TPLAN_ID": "epic_tplan_id", "TPLAN_TYPE": "tplan_type", "PROTOCOL_NBR": "plan_protocol"})
    out["plan_protocol_nbr"] = protocol_number_to_int(out.plan_protocol)
    return out


def antineoplastic_codes(codes) -> dict[str, bool]:
    """Whether each NCIt code is Antineoplastic Agent (C274) or below it in the package's bundled NCIt."""
    from matchminer_ai.patients.ontology import NCIThesaurusDrugIndex

    resource = "Thesaurus_26.07d.FLAT.zip"
    hierarchy = NCIThesaurusDrugIndex.from_flat_zip(resource).classes
    if hierarchy is None:
        raise ValueError(f"{resource} has no drug-class hierarchy")
    # classes_above skips the umbrella classes, and Antineoplastic Agent is one, so the parent links are walked here.
    parents = hierarchy._parents
    out = {}
    for code in codes:
        code = str(code).strip()
        seen, level, hit = {code}, list(parents.get(code, ())), code == d.ANTINEOPLASTIC_NCIT
        while level and not hit:
            following = []
            for value in level:
                if value == d.ANTINEOPLASTIC_NCIT:
                    hit = True
                    break
                if value not in seen:
                    seen.add(value)
                    following.extend(parents.get(value, ()))
            level = following
        out[code] = hit
    return out


def demographics(patients) -> pd.DataFrame:
    """One row per patient: birth and death days, sex and gender, race, ethnicity, language, interpreter, marital
    status, education, employment, veteran status, distance from Longwood, portal status."""
    paths = reference_paths()
    info = _read(paths["pt_info"], ["DFCI_MRN", "BIRTH_DT", "CLIN_DEATH_DT", "GENDER_NM", "SEX_AT_BIRTH_NM"],
                 patients).drop_duplicates("dfci_mrn")
    demo = _read(paths["pt_demographics"],
                 ["DFCI_MRN", "MARITAL_STATUS_NM", "EDUCATION_LEVEL_NM", "PRIM_LANG_NM", "HISPANIC_IND",
                  "DERIVED_RACE_NM", "INTERPRETER_REQUIRED_IND", "EMPLOYMENT_STATUS_NM", "VETERAN_STATUS_NM",
                  "HOME_STATE_PROVINCE_NM"], patients).drop_duplicates("dfci_mrn")
    prd = _read(paths["prd_demographics"], ["DFCI_MRN", "MILES_FROM_LONGWOOD", "PATIENT_MYCHART_STATUS"],
                patients).drop_duplicates("dfci_mrn")
    frame = pd.DataFrame({"dfci_mrn": np.asarray(sorted({int(p) for p in patients}), dtype=np.int64)})
    frame = frame.merge(info.drop(columns="DFCI_MRN"), on="dfci_mrn", how="left")
    frame = frame.merge(demo.drop(columns="DFCI_MRN"), on="dfci_mrn", how="left")
    frame = frame.merge(prd.drop(columns="DFCI_MRN"), on="dfci_mrn", how="left")
    frame["birth_dt"] = to_day(frame.pop("BIRTH_DT"))
    frame["death_dt"] = to_day(frame.pop("CLIN_DEATH_DT"))
    frame["miles_from_longwood"] = pd.to_numeric(frame.pop("MILES_FROM_LONGWOOD"), errors="coerce")
    return frame.rename(columns={c: c.lower() for c in frame.columns if c.isupper()})


def registry_payer(patients) -> pd.DataFrame:
    """Each patient's tumor-registry diagnoses: diagnosis day and primary payer at diagnosis."""
    reg = _read(reference_paths()["cancer_reg_dx"], ["DFCI_MRN", "DIAGNOSIS_DT", "PRIMARY_PAYER_AT_DX_DSC"], patients)
    reg["diagnosis_dt"] = to_day(reg.DIAGNOSIS_DT)
    return reg[["dfci_mrn", "diagnosis_dt", "PRIMARY_PAYER_AT_DX_DSC"]].rename(
        columns={"PRIMARY_PAYER_AT_DX_DSC": "payer_at_dx"})
