"""The Treatment tab's check of a proposed treatment: a job of the session's LLM jobs on the treatment_check
connection, with the retrieved space and the search's summary; it never replaces the session's guideline job."""
from .conftest import FakeInference, catalog, job, selection, settings_for, wait

OPTIONS = [{"name": "FOLFOX", "category": "On-pathway regimen", "conditions": "Chosen on pathway"}]


class TreatmentInference(FakeInference):
    def retrieve(self, summary, paths, top_n, candidate_k, progress):
        return {"summary": summary, "spaces": [
            {"name": "Synthetic space", "diagnostic_workup": [], "treatment_options": OPTIONS},
            {"name": "Synthetic space without options", "diagnostic_workup": [], "treatment_options": []}]}


def test_a_proposed_treatment_is_checked_against_the_retrieved_space(tmp_path, make_client, monkeypatch):
    from matchminer_ai.apps.dashboard import treatment_check

    calls = []

    def run_check(connection, space, proposal, summary, metadata_dir):
        calls.append((connection.endpoint, space["name"], proposal, summary))
        return {"verdict": "listed", "headline": "One of this space's treatment options", "matches": []}

    monkeypatch.setattr(treatment_check, "run_check", run_check)
    catalog(tmp_path)
    client = make_client(settings_for(tmp_path), TreatmentInference())
    body = {"retrieval_job_id": "missing", "space_index": 0, "proposal": "mFOLFOX6"}
    response = client.post("/api/guidelines/treatment-check", json=body)
    assert response.status_code == 400 and "Find guideline spaces" in response.json()["error"]
    search = job(client, "/api/guidelines/retrieve", {"summary": "Synthetic summary"})
    assert client.post("/api/models", json=selection("treatment_check")).status_code == 200
    response = client.post("/api/guidelines/treatment-check", json={**body, "retrieval_job_id": search["id"],
                                                                     "space_index": 1})
    assert response.status_code == 400 and "no treatment options" in response.json()["error"]
    started = client.post("/api/guidelines/treatment-check", json={**body, "retrieval_job_id": search["id"]})
    assert started.status_code == 202, started.text
    done = wait(client, started.json()["job"]["id"])
    assert done["status"] == "done" and done["result"]["check"]["verdict"] == "listed"
    assert calls == [("http://treatment_check.invalid/v1", "Synthetic space", "mFOLFOX6", "Synthetic summary")]
    # The session's guideline workspace still restores the search.
    assert client.get("/api/patient/session").json()["job"]["id"] == search["id"]
