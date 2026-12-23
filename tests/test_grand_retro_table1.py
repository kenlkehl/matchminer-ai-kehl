"""The grand retrospective's Table 1, on small fabricated tables (no clinical data)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from matchminer_ai.evaluation import demographics as D
from matchminer_ai.evaluation.grand_retro import table1 as T


def test_registry_group_histology_then_site():
    assert T.registry_group("C779", "96803") == "Lymphoma"
    assert T.registry_group("C421", "97323") == "Myeloma and plasma cell"
    assert T.registry_group("C421", "98613") == "Leukemia"
    assert T.registry_group("C421", "99893") == "MDS, MPN and other hematologic"
    assert T.registry_group("C445", "87203") == "Melanoma and other skin"
    assert T.registry_group("C509", "85003") == D.code_group("C50") == "Breast"
    assert T.registry_group("C349", "") == D.code_group("C34")


@pytest.mark.parametrize("department, center", [
    ("DF BREAST ONC MIL", "Breast"),
    ("DF PSYCH ONC BREAST", T.OTHER_CENTER),
    ("DF PEDI ONC", T.OTHER_CENTER),
    ("DF CARDIAC ONC", T.OTHER_CENTER),
    ("MGH SURGICAL ONC", T.OTHER_CENTER),
    ("DF CTR CANC THERP INNV", T.CCTI),
    ("MGP GI ONC MULT", "Gastrointestinal"),
    ("MGH GU ONC GEN", "Genitourinary"),
    ("MGH ORTHO ONC", "Sarcoma"),
    ("DF MEDICAL ONC SS", T.GENERAL),
    ("MGH MED ONC WAL", T.GENERAL),
    ("", T.GENERAL),
    (None, T.GENERAL),
])
def test_center_of(department, center):
    assert T.center_of(department) == center


def test_every_rule_center_is_in_the_table():
    assert {c for _, c in T.CENTER_RULES} | {T.GENERAL} == set(T.CENTERS)
    assert len(T.CENTERS) == len(set(T.CENTERS))


def test_assign_centers_most_notes_ties_to_latest_and_lumped_general():
    notes = pd.DataFrame([
        # 1: two breast notes beat one GU note
        (1, "DF BREAST ONC", "2024-01-02"), (1, "DF BREAST ONC MIL", "2024-02-02"), (1, "MGH GU ONC", "2024-03-02"),
        # 2: one each; the latest (GU) wins the tie
        (2, "DF BREAST ONC", "2024-01-02"), (2, "MGH GU ONC", "2024-05-02"),
        # 3: two general-oncology departments count together, so they beat one thoracic note
        (3, "DF MEDICAL ONC SS", "2024-01-02"), (3, "MGH MED ONC WAL", "2024-01-03"), (3, "DF THORACIC ONC", "2024-06-01"),
    ], columns=["dfci_mrn", "department", "note_date"])
    notes["note_date"] = pd.to_datetime(notes.note_date)
    centers, mapping = T.assign_centers(notes, [1, 2, 3, 4])
    assert list(centers) == ["Breast", "Genitourinary", T.GENERAL, T.NO_NOTES]
    row = mapping.set_index("department").loc["DF BREAST ONC"]
    assert row.center == "Breast" and row.notes == 2 and row.patients == 2
    assert set(mapping.center) <= set(T.CENTERS)


def test_assign_cancer_types_sources_and_timing():
    entry = pd.Series(pd.to_datetime(["2024-06-01"] * 5), index=[1, 2, 3, 4, 5])
    registry = pd.DataFrame([
        (1, "2020-01-01", "C509", "85003", "3"),    # before entry: chosen
        (1, "2024-09-01", "C349", "81403", "3"),    # after entry
        (2, "2025-01-01", "C619", "81403", "3"),    # only after entry
        (4, "2019-01-01", "D329", "95300", "0"),    # benign only
    ], columns=["dfci_mrn", "DIAGNOSIS_DT", "SITE_CD", "HISTOLOGY_CD", "BEHAVIOR_CD"])
    plans = pd.DataFrame([(3, "2024-05-01", "C50.911"), (5, "2024-05-01", " ")],
                         columns=["dfci_mrn", "TPLAN_START_DT", "TPLAN_ICD_DX_CODES"])
    out = T.assign_cancer_types([1, 2, 3, 4, 5], entry, registry, plans)
    assert out.loc[1, "cancer_type"] == "Breast" and out.loc[1, "registry_primaries"] == 2
    assert out.loc[2, "cancer_type"] == D.code_group("C61")
    assert (out.loc[3, "cancer_type"], out.loc[3, "cancer_type_source"]) == ("Breast", T.PLAN)
    assert (out.loc[4, "cancer_type"], out.loc[4, "cancer_type_source"]) == (T.OTHER_DX, T.REGISTRY)
    assert (out.loc[5, "cancer_type"], out.loc[5, "cancer_type_source"]) == (T.NO_DX, T.NO_SOURCE)
    assert out.loc[4, "registry_primaries"] == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_same_day_primaries_do_not_depend_on_row_order(reverse):
    entry = pd.Series(pd.to_datetime(["2024-06-01", "2024-06-01"]), index=[1, 2])
    registry = pd.DataFrame([
        (1, "2020-01-01", "C509", "85002", "2"),    # in situ breast
        (1, "2020-01-01", "C349", "81403", "3"),    # invasive lung, same day: preferred
        (2, "2025-01-01", "C619", "81403", "3"),    # after entry, same day: by site code (C189 < C619)
        (2, "2025-01-01", "C189", "81403", "3"),
    ], columns=["dfci_mrn", "DIAGNOSIS_DT", "SITE_CD", "HISTOLOGY_CD", "BEHAVIOR_CD"])
    plans = pd.DataFrame(columns=["dfci_mrn", "TPLAN_START_DT", "TPLAN_ICD_DX_CODES"])
    if reverse:
        registry = registry.iloc[::-1].reset_index(drop=True)
    out = T.assign_cancer_types([1, 2], entry, registry, plans)
    assert out.loc[1, "cancer_type"] == D.code_group("C34")
    assert out.loc[2, "cancer_type"] == D.code_group("C18")


def test_same_day_plans_are_read_together():
    entry = pd.Series(pd.to_datetime(["2024-06-01"]), index=[1])
    registry = pd.DataFrame(columns=["dfci_mrn", "DIAGNOSIS_DT", "SITE_CD", "HISTOLOGY_CD", "BEHAVIOR_CD"])
    plans = pd.DataFrame([(1, "2024-05-01", "C79.51"), (1, "2024-05-01", "C61"), (1, "2024-01-01", "C50.911")],
                         columns=["dfci_mrn", "TPLAN_START_DT", "TPLAN_ICD_DX_CODES"])
    for frame in (plans, plans.iloc[::-1]):
        out = T.assign_cancer_types([1], entry, registry, frame)
        assert out.loc[1, "cancer_type"] == D.code_group("C61")     # the primary of the latest day, not its secondary


def _outcomes(n_patients=30, per_patient=2):
    rows = []
    for p in range(1, n_patients + 1):
        for k in range(1, per_patient + 1):
            rows.append({
                "patient_id": str(p), "timepoint_index": k,
                "timepoint_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=30 * k),
                "age_at_timepoint": 40 + p, "gender_nm": "FEMALE" if p % 2 else "MALE", "sex_at_birth_nm": None,
                "derived_race_nm": "White", "hispanic_ind": "N", "prim_lang_nm": "ENGLISH",
                "marital_status_nm": "MARRIED", "payer_at_dx": "Medicare", "miles_from_longwood": 5,
                "patient_mychart_status": "Activated", "prior_antineoplastic": bool(p % 3 == 0),
                "new_tx_30d": p <= 12 and k == 1, "trial_start_30d": p == 1, "enrolled_any_30d": False,
                "enrolled_any_90d": p <= 3, "died_within_30d": False})
    return pd.DataFrame(rows)


def test_table1_counts_and_render_suppress_small_cells():
    tp = T.timepoint_frame(_outcomes())
    patients = sorted(tp.dfci_mrn.unique())
    rows = pd.DataFrame({"cancer_type": ["Breast"] * 20 + [T.NO_DX] * 10,
                         "cancer_type_source": [T.REGISTRY] * 20 + [T.NO_SOURCE] * 10,
                         "registry_primaries": [1] * 30,
                         "disease_center": ["Breast"] * 18 + [T.GENERAL] * 12}, index=patients)
    counts = T.table1_counts(tp, rows)
    assert counts["columns"] == {"patients": 30, "timepoints": 60}
    sex = dict(zip(T.ORDER["sex"], counts["sections"]["sex"]["patients"]))
    assert sex == {"Female": 15, "Male": 15, "Other/unknown": 0}
    centers = dict(zip(T.ORDER["disease_center"], counts["sections"]["disease_center"]["timepoints"]))
    assert centers["Breast"] == 36 and centers[T.GENERAL] == 24 and centers[T.NO_NOTES] == 0
    assert counts["events"]["new_tx_30d"] == {"patients": 12, "timepoints": 12}
    assert counts["events"]["trial_start_30d"] == {"patients": 1, "timepoints": 2}
    markdown, frame = T.render(counts)
    assert "| Characteristic | Patients (N=30) | Timepoints (N=60) |" in markdown
    events = frame[frame.section == "Events after a timepoint"].set_index("category")
    assert events.loc["New treatment start within 30 days", "patients"] == "12 (40.0%)"
    assert events.loc["Research treatment start within 30 days", "patients"] == f"<{D.SMALL}"
    assert events.loc["Died within 30 days", "patients"] == "0 (0.0%)"
    source = frame[frame.section == T.LABELS["cancer_type_source"]]
    assert set(source.timepoints) == {""}    # patient-only section
    assert D.RULE in markdown


def test_table1_counts_refuses_uncategorized_values():
    tp = T.timepoint_frame(_outcomes(n_patients=2, per_patient=1))
    rows = pd.DataFrame({"cancer_type": ["Breast", "Breast"], "cancer_type_source": [T.REGISTRY] * 2,
                         "registry_primaries": [1, 1], "disease_center": ["Breast", "Somewhere else"]}, index=[1, 2])
    with pytest.raises(ValueError, match="disease_center"):
        T.table1_counts(tp, rows)


def test_build_table1_writes_private_outputs(tmp_path, monkeypatch):
    root = tmp_path / "phi" / "run"
    (root / "outcomes").mkdir(parents=True)
    _outcomes(n_patients=12).to_parquet(root / "outcomes" / "timepoint_outcomes.parquet")
    for f in ("cancer_reg_dx", "treatment_plan"):
        (tmp_path / f"{f}.csv").write_text("x\n")
    (tmp_path / "notes.parquet").write_text("x")
    monkeypatch.setattr(T, "receipt_id", lambda r, name: "receipt-1")
    def run_root(path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    monkeypatch.setattr(T, "run_root", run_root)
    monkeypatch.setattr(T, "cancer_types", lambda patients, entry: pd.DataFrame(
        {"cancer_type": "Breast", "cancer_type_source": T.REGISTRY, "registry_primaries": 1}, index=patients))
    notes = pd.DataFrame({"dfci_mrn": list(range(1, 13)), "department": "DF BREAST ONC",
                          "note_date": pd.Timestamp("2024-03-01")})
    monkeypatch.setattr(T, "window_notes", lambda patients: notes)
    import matchminer_ai.evaluation.grand_retro.sources as S
    monkeypatch.setattr(S, "reference_paths", lambda: {"cancer_reg_dx": tmp_path / "cancer_reg_dx.csv",
                                                        "treatment_plan": tmp_path / "treatment_plan.csv"})
    monkeypatch.setattr(T, "source_paths", lambda: {"derived": tmp_path})
    import matchminer_ai.evaluation.retro_cohorts.notes as N
    monkeypatch.setitem(N.REPORT_FILES, "clinical", "notes.parquet")
    old = os.umask(0o077)
    try:
        result = T.build_table1(root)
    finally:
        os.umask(old)
    out = root / T.TABLE1
    assert result["patients"] == 12 and result["departments"] == 1
    for name in result["files"]:
        assert (out / name).stat().st_mode & 0o077 == 0
    counts = pd.read_json(out / "table1_counts.json", typ="series")
    assert counts["provenance"]["outcomes_receipt"] == "receipt-1"
    assert "Breast | 12 (100.0%)" in (out / "table1.md").read_text()
    assert np.array_equal(pd.read_csv(out / "department_centers.csv").columns,
                          ["department", "center", "notes", "patients"])
