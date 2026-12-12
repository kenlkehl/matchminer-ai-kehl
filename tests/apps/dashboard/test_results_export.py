"""PDF and CSV downloads of the matching results (results_export), over test_dash.py's dashboard: the miniature
synthetic run's patients, the fabricated trials and the fake decision model (fabricated text only)."""
from __future__ import annotations

import csv
import io
import re

import pytest
from reportlab import rl_config

from .conftest import wait_job
from .test_dash import dash, dash_client, dash_settings, fake_ncit, trial_data  # noqa: F401 (fixtures)

COHORT = "NCT90000001-cohort-0"


@pytest.fixture(autouse=True)
def plain_pdf(monkeypatch):
    """Uncompressed PDF streams, so a test can look for the text drawn."""
    monkeypatch.setattr(rl_config, "pageCompression", 0)


def read_csv(response) -> list[dict]:
    text = response.content.decode("utf-8")
    assert text.startswith("\ufeff")  # Excel reads it as UTF-8
    return list(csv.DictReader(io.StringIO(text[1:])))


def test_find_patients_downloads_hold_the_rows_shown_in_order(dash_client, dash):  # noqa: F811
    shown = ["patient_b", "patient_a", "patient_e"]  # the page's order
    job = dash_client.post("/api/score", json={"direction": "patients_for_cohort", "query_id": COHORT,
                                               "target_ids": shown[:2]}).json()["job"]
    wait_job(dash_client, job["id"])
    dash.corpus.patient("patient_b")["boilerplate"] = '=HYPERLINK("https://example.org")'  # a formula in a summary
    body = {"cohort_id": COHORT, "rows": [{"id": pid, "cosine": 0.5} for pid in shown],
            "counts": {"retrieved": 5, "searched": 5, "unscored": 1}, "filters": ["Patients retrieved: 5"],
            "records": {"engine": "Compiled queries", "store": "fabricated",
                        "patients": {"patient_b": {"checked": 2, "lines": 3, "failed": [3]}}}}
    pdf = dash_client.post("/api/export/patients-for-cohort", json={**body, "format": "pdf"})
    assert pdf.status_code == 200 and pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF")
    # The test dashboard runs in real mode: the file name says the file holds patient information.
    assert re.fullmatch(r'attachment; filename="phi-patients-25-001-cohort0-\d{8}-\d{4}\.pdf"',
                        pdf.headers["content-disposition"])
    rows = read_csv(dash_client.post("/api/export/patients-for-cohort", json={**body, "format": "csv"}))
    assert [r["patient_id"] for r in rows] == shown and [r["rank"] for r in rows] == ["1", "2", "3"]
    assert [r["verdict"] for r in rows] == ["Possible match", "Possible match", "Not scored"]
    assert rows[0]["other_relevant_history"] == '\'=HYPERLINK("https://example.org")'  # the formula guard
    assert rows[0]["records_failed_lines"] == "3. Prior osimertinib." and rows[1]["records_failed_lines"] == "no records"
    assert rows[1]["cancer_history_summary"].startswith("Age: 62")


def test_trials_downloads_for_a_corpus_patient_and_an_entered_summary(dash_client):  # noqa: F811
    entered = {"summary": "Age: 60\nCancer type: Lung cancer", "boilerplate": "ECOG 1."}
    for search in ({"patient_id": "patient_a"}, entered):
        found = dash_client.post("/api/match/trials-for-patient", json={**search, "k": 10}).json()
        cohorts = [r["cohort"]["cohort_id"] for r in found["results"]][::-1]
        body = {"patient_id": found["patient"]["id"], "rows": [{"id": c, "cosine": 0.4} for c in cohorts],
                "filters": ["Phase: II"], "new_treatment": {"answer": True, "text": "Yes: fabricated progression.",
                                                            "as_of": None}}
        pdf = dash_client.post("/api/export/trials-for-patient", json={**body, "format": "pdf"})
        assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
        # Real mode: no patient ID (an MRN) in the name.
        assert re.fullmatch(r'attachment; filename="phi-trials-\d{8}-\d{4}\.pdf"', pdf.headers["content-disposition"])
        # The entered summary's New treatment reasonable comes from the browser; a corpus patient's from the corpus.
        assert (b"fabricated progression" in pdf.content) == ("summary" in search)
        rows = read_csv(dash_client.post("/api/export/trials-for-patient", json={**body, "format": "csv"}))
        assert [r["cohort_id"] for r in rows] == cohorts and rows[0]["verdict"] == "Not scored"
        assert rows[0]["trial_id"] in ("NCT90000001", "NCT90000002") and rows[0]["key_inclusion"]


def test_an_unknown_id_is_refused(dash_client):  # noqa: F811
    refused = dash_client.post("/api/export/patients-for-cohort", json={"cohort_id": COHORT, "rows": [{"id": "nobody"}]})
    assert refused.status_code == 404
    refused = dash_client.post("/api/export/trials-for-patient", json={"patient_id": "patient_a", "rows": [{"id": "x"}]})
    assert refused.status_code == 404


def test_pdf_text_maps_what_helvetica_cannot_draw():
    from matchminer_ai.apps.dashboard.pdf_style import pdf_text

    assert pdf_text("PSA ≥ 4 & ECOG ≤ 1; β-blocker, Δ") == "PSA &gt;= 4 &amp; ECOG &lt;= 1; beta-blocker, Delta"


def test_real_mode_pdf_carries_the_banner_and_a_phi_name():
    from matchminer_ai.apps.dashboard import results_export

    answers = {key: {"answer": "yes", "evidence_status": "supported", "reason": f"Fabricated {key} reason."}
               for key in ("reasonableness", "cancer_type", "burden", "treatment_history", "biomarker")}
    cohort = {"cohort_id": "NCT1-cohort-0", "name": "All participants", "unit": {"kind": "merged"},
              "trial": {"id": "NCT1", "nct_id": "NCT1", "protocol_no": "25-001", "short_title": "A fabricated trial"},
              "key_inclusion": ["Fabricated inclusion."], "key_exclusion": []}
    context = {"real": True, "banner": "Fabricated confidentiality notice.", "generated_at": 1_800_000_000.0,
               "scorer": "llm", "scorer_label": "LLM: fabricated model", "requirements": {"reasonableness": True},
               "filters": [], "counts": {"retrieved": 1, "searched": 1}, "noun": "cohorts",
               "patient": {"id": "MRN0001", "custom": False, "key": "Age: 50", "boilerplate": ""},
               "rows": [{"cohort": cohort, "similarity": 0.5, "open_slots": [],
                         "llm": {"match": {"score": 6, "max": 6, "reasonable": True, "answers": answers}}}]}
    pdf = results_export.trials_pdf(context)
    assert b"Fabricated confidentiality notice." in pdf and b"Fabricated biomarker reason." in pdf
    name = results_export.file_name("trials", context, "pdf")
    assert name.startswith("phi-trials-") and "MRN0001" not in name
    assert results_export.file_name("trials", {**context, "real": False}, "csv").startswith("trials-MRN0001-")
