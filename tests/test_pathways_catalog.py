"""DFCI Pathways navigations as a guideline catalog: grouping, regimen order and the catalog shape (no LLM)."""

import json

import pandas as pd

from matchminer_ai.trials import pathways_catalog as pc
from matchminer_ai.trials.guideline_catalog import latest_guideline_catalogs, load_guideline_catalog

NAV = "Lung: Example,Metastatic,First Line,Local/Regional Recurrence,\nUnresectable\nOR\nMetastatic,PS = 0 - 1"


def test_navigations_group_and_order_regimens(tmp_path):
    rows = [  # fabricated; the identifier column must be ignored
        ("Lung: Example", NAV, "Drug A", "On-Pathway", "id-1"),
        ("Lung: Example", NAV, "Drug B", "On-Pathway", "id-2"),
        ("Lung: Example", NAV, "Drug B", "On-Pathway", "id-3"),
        ("Lung: Example", NAV, "Drug C", "Off-Pathway", "id-4"),
        ("Lung: Example", NAV, "Drug A", "Off-Pathway", "id-5"),  # also chosen on pathway: listed once, on pathway
        ("Lung: Example", NAV, None, "Off-Pathway", "id-6"),
        ("ATTN: Non-Pathway Diagnosis", "ATTN: Non-Pathway Diagnosis,Other", "Drug D", "Off-Pathway", "id-7"),
    ]
    source = tmp_path / "navigations.csv"
    pd.DataFrame(rows, columns=[pc.PATHWAY, pc.NAVIGATION, pc.REGIMEN, pc.OFF_PATHWAY, "MRN"]).to_csv(source,
                                                                                                    index=False)
    frame = pc.read_navigations([source])
    assert "MRN" not in frame.columns
    (entry,) = pc.pathway_spaces(frame)
    assert entry["pathway"] == "Lung: Example"
    assert entry["regimens"] == [{"name": "Drug B", "off_pathway": False}, {"name": "Drug A", "off_pathway": False},
                                 {"name": "Drug C", "off_pathway": True}]
    assert "OR" in pc.navigation_lines(NAV) and "PS = 0 - 1" in pc.navigation_lines(NAV)
    assert pc.clean_text("NHL: Burkitt\u00e2\u20ac\u2122s Disease ") == "NHL: Burkitt's Disease"


def test_records_load_as_a_catalog(tmp_path):
    entry = {"navigation_id": "0123456789abcdef", "pathway": "Lung: Example", "navigation": NAV,
             "regimens": [{"name": "Drug B", "off_pathway": False}, {"name": "Drug C", "off_pathway": True}]}
    space = {key: "NA" for key in pc.FIELDS}
    space.update(cancer_type_allowed="Lung cancer", cancer_burden_allowed="Metastatic disease",
                 prior_treatment_excluded="Prior systemic therapy for metastatic disease")
    value = pc.validate_space({"name": "Metastatic lung cancer, first line", "space": space,
                               "navigation_conditions": ["PS = 0 - 1"], "uncertainties": []})
    source = {"disease": "dfci-pathways-lung-example", "title": "Lung: Example (DFCI Pathways)",
              "version": "test", "source_kind": pc.SOURCE_KIND, "workup_available": False,
              "source_sha256": "a" * 64, "source_fingerprint": "b" * 64}
    record = pc.make_record(entry, value, source)
    criteria = {"criteria": [
        {"type": "inclusion", "text": "The participant has lung cancer.", "fields": ["cancer_type_allowed"]},
        {"type": "inclusion", "text": "The participant has metastatic disease.", "fields": ["cancer_burden_allowed"]},
        {"type": "exclusion", "text": "The participant has received systemic therapy for metastatic disease.",
         "fields": ["prior_treatment_excluded"]}]}
    record = pc.with_cohort_criteria(record, pc.validate_criteria(space, criteria))
    record["clinical_space_number"] = 1
    assert [o["category"] for o in record["treatment_options"]] == [pc.ON_CATEGORY, pc.OFF_CATEGORY]
    assert "PS = 0 - 1" in record["treatment_options"][0]["conditions"]
    folder = tmp_path / "root" / "lung-example"
    folder.mkdir(parents=True)
    pc.export(folder, [record])
    (folder / "sources.json").write_text(json.dumps(source))
    (folder / "validation.json").write_text(json.dumps(pc.audit_catalog(folder, "test-model")))
    (folder / "status.json").write_text(json.dumps({"status": "complete", "updated_utc": "2026-12-18"}))
    (row,) = latest_guideline_catalogs(tmp_path / "root")
    assert row["source_kind"] == pc.SOURCE_KIND
    frame = load_guideline_catalog(folder, refresh=True)
    assert frame.loc[0, "diagnostic_workup"] == []
    assert frame.loc[0, "cohort_key_criteria"].startswith("Inclusion criteria:")
