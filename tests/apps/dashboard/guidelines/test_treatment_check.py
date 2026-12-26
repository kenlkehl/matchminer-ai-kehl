"""The Treatment tab's check of a proposed treatment: a job of the session's LLM jobs on the treatment_check
connection, with the retrieved space and the search's summary, or (method decision_model) MatchEval with its
treatment-check adapter in this app; it never replaces the session's guideline job."""
import pytest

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


def test_the_decision_model_checks_in_this_app_without_a_connection(tmp_path, make_client, monkeypatch):
    """method decision_model: MatchEval with its treatment-check adapter (a stand-in here) reads the space, the
    summary and the proposal on the app's decision-model device, in the guideline checks' jobs; no model connection
    is needed, the result names the engine, the model and the probabilities, and the workspace still restores the
    search."""
    import matchminer_ai.matching.treatment_check_decision as package

    calls = []

    def stand_in(requests, *, config=None, progress_callback=None):
        calls.append((requests, config.raw[package.SECTION]))
        option = requests[0]["space"]["treatment_options"][0]
        return ([{"verdict": "listed", "headline": "One of this space's treatment options",
                  "proposal": requests[0]["proposal"], "proposal_too_vague": False, "p_too_vague": 0.02,
                  "matches": [{"index": 1, "fit": "same", "conditions": "met", "option": option, "p_same": 0.91,
                               "p_partial": 0.1, "p_conditions_met": 0.8, "p_conditions_not_met": 0.05}],
                  "scores": {"vague": 0.02}}],
                {"model_name": "ksg-dfci/MatchEval-1226", "revision": "abc", "adapter": "synthetic-adapter",
                 "adapter_fingerprint": "def", "cutoffs": {"same": 0.5}, "requests": 1, "input_tokens": 10})

    monkeypatch.setattr(package, "check_proposed_treatments_with_decision_model", stand_in)
    catalog(tmp_path)
    client = make_client(settings_for(tmp_path, endpoint="", treatment_check_decision_model={"cutoffs": {"same": 0.6}}),
                         TreatmentInference())
    assert client.get("/api/meta").json()["treatment_check_decision_model"] is True
    search = job(client, "/api/guidelines/retrieve", {"summary": "Synthetic summary"})
    body = {"retrieval_job_id": search["id"], "space_index": 0, "proposal": "mFOLFOX6", "method": "decision_model"}
    started = client.post("/api/guidelines/treatment-check", json=body)
    assert started.status_code == 202, started.text
    assert started.json()["job"]["device"] == "cpu"
    done = wait(client, started.json()["job"]["id"])
    assert done["status"] == "done", done
    check = done["result"]["check"]
    assert check["engine"] == "decision_model" and check["label"] == "MatchEval + adapter"
    assert check["verdict"] == "listed" and check["matches"][0]["p_same"] == 0.91
    assert check["model"] == {"model_name": "ksg-dfci/MatchEval-1226", "revision": "abc", "adapter": "synthetic-adapter",
                              "adapter_fingerprint": "def", "cutoffs": {"same": 0.5}}
    assert check["summary_used"] is True and "connection" not in check
    requests, section = calls[0]
    assert requests == [{"space": requests[0]["space"], "proposal": "mFOLFOX6", "patient_summary": "Synthetic summary"}]
    assert requests[0]["space"]["name"] == "Synthetic space"
    assert section["device"] == "cpu" and section["cutoffs"] == {"same": 0.6} and "enabled" not in section
    assert client.get("/api/patient/session").json()["job"]["id"] == search["id"]
    # Without a connection the LLM is refused, and an unknown method is not accepted.
    refused = client.post("/api/guidelines/treatment-check", json={**body, "method": "llm"})
    assert refused.status_code == 400 and "connection" in refused.json()["error"]
    assert client.post("/api/guidelines/treatment-check", json={**body, "method": "other"}).status_code == 422
    checks = client.get("/api/llm").json()["guideline_checks"]
    assert checks["treatment_check"]["available"] is False and "treatment check" in checks["treatment_check"]["reason"]
    assert checks["workup"]["available"] is False and "concordance" in checks["workup"]["reason"]


def test_the_decision_model_check_can_be_turned_off(tmp_path, make_client, monkeypatch):
    """dashboard.<mode>.treatment_check_decision_model.enabled false: /api/meta says so and the route refuses the
    decision model; the LLM check (the default method) stays."""
    from matchminer_ai.apps.dashboard import treatment_check

    monkeypatch.setattr(treatment_check, "run_check", lambda *a: {"verdict": "not_listed", "matches": []})
    monkeypatch.setattr(treatment_check, "run_decision_check", lambda *a: pytest.fail("the decision model ran"))
    catalog(tmp_path)
    client = make_client(settings_for(tmp_path, treatment_check_decision_model={"enabled": False}),
                         TreatmentInference())
    meta = client.get("/api/meta").json()
    assert meta["treatment_check_decision_model"] is False and meta["workup_note_decision_model"] is True
    search = job(client, "/api/guidelines/retrieve", {"summary": "Synthetic summary"})
    body = {"retrieval_job_id": search["id"], "space_index": 0, "proposal": "mFOLFOX6"}
    refused = client.post("/api/guidelines/treatment-check", json={**body, "method": "decision_model"})
    assert refused.status_code == 400 and "turned off" in refused.json()["error"]
    assert client.get("/api/llm").json()["guideline_checks"]["treatment_check"]["available"] is True
    done = job(client, "/api/guidelines/treatment-check", body)
    assert done["result"]["check"]["verdict"] == "not_listed"
