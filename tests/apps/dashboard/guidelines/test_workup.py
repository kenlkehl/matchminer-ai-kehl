"""Workup reviews for one patient: the session's own guideline search and raw notes, synthetic example notes and the
inference adapters."""
import pytest

from matchminer_ai.apps.dashboard.guidelines.services import Inference
from matchminer_ai.apps.dashboard.guidelines.settings import Settings

from .conftest import SESSION_COOKIE, FakeInference, WorkupInference, catalog, settings_for, wait


@pytest.mark.parametrize("phi", [False, True], ids=["synthetic", "real"])
@pytest.mark.parametrize("method", [None, "full_notes", "agentic", "decision_model", "note_llm",
                                    "note_decision_model"])
def test_workup_uses_owned_retrieval_and_raw_notes(tmp_path, make_client, method, phi):
    catalog(tmp_path)
    inference = WorkupInference()
    client = make_client(Settings(phi=phi, catalog_root=tmp_path, device="cpu"), inference)
    key = client.post("/api/guidelines/retrieve", json={"summary": "Synthetic summary"}).json()["job"]["id"]
    wait(client, key)
    body = dict(text="Raw synthetic notes", notes=[dict(note_text="Imaging planned", note_date="2026-01-01")],
                retrieval_job_id=key, space_index=0)
    if method:
        body["method"] = method
    response = client.post("/api/guidelines/workup", json=body)
    assert response.status_code == 202
    done = wait(client, response.json()["job"]["id"])
    assert done["status"] == "done"
    assert inference.calls[0][0] == body["text"]
    assert inference.calls[0][1] == body["notes"]
    assert inference.calls[0][2]["diagnostic_workup"][0]["name"] == "Imaging"
    assert inference.calls[0][3] == (method or "full_notes")
    assert done["result"]["method"] == (method or "full_notes")
    assert client.get("/api/patient/session").json()["job"]["result"]["method"] == (method or "full_notes")
    for invalid in ("invalid", "colbert"):  # ColBERT retrieval was removed
        assert client.post("/api/guidelines/workup", json={**body, "method": invalid}).status_code == 422
    assert done["result"]["notes_input"] == {"text": body["text"], "notes": body["notes"]}
    assert client.post("/api/guidelines/workup", json={**body, "space_index": 1}).status_code == 400
    # Another browser session cannot use this session's search.
    cookie = client.cookies.get(SESSION_COOKIE)
    assert cookie
    client.cookies.clear()
    assert client.post("/api/guidelines/workup", json=body).status_code == 400
    client.cookies.clear()
    client.cookies.set(SESSION_COOKIE, cookie)
    assert client.get(f"/api/jobs/{key}").status_code == 200
    client.delete("/api/patient/session")
    assert client.get(f"/api/jobs/{key}").status_code == 404


def test_synthetic_notes_route_supports_gradio_csv_and_dates(tmp_path, make_client):
    sample = tmp_path / "synthetic.csv"
    sample.write_text("pseudo_mrn,date,text\na,2026-02-01,Later synthetic note\na,2026-01-01,Earlier synthetic note\n")
    client = make_client(Settings(catalog_root=tmp_path, device="cpu", synthetic_notes=str(sample)), FakeInference())
    result = client.get("/api/patient/synthetic-notes")
    assert result.status_code == 200
    notes = result.json()["notes"]
    assert notes[0]["note_text"] == "Earlier synthetic note"
    assert notes[0]["note_date"].startswith("2026-01-01")
    assert "Synthetic patient" in result.json()["notice"]


def test_biliary_sample_keeps_raw_notes_and_dates_separate_from_demo(tmp_path, make_client):
    import csv

    sample = tmp_path / "biliary.csv"
    raw = 'Synthetic biopsy report.\nResult: "adenocarcinoma", liver specimen.'
    with sample.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["patient_id", "note_date", "note_text"])
        writer.writerow(["biliary", "2026-02-01", raw])
        writer.writerow(["biliary", "2026-01-01", "Synthetic imaging report."])
    demo = tmp_path / "demo.csv"
    demo.write_text("patient_id,note_text\ndemo,Separate synthetic demo\n")
    settings = Settings(catalog_root=tmp_path, device="cpu", synthetic_notes=str(demo), biliary_synthetic_notes=sample)
    client = make_client(settings, FakeInference())
    sources = client.get("/api/models").json()["synthetic_note_sources"]
    assert [item["id"] for item in sources] == ["biliary", "demo"]
    assert all(set(item) == {"id", "label"} for item in sources)
    response = client.get("/api/patient/synthetic-notes", params={"source": "biliary"})
    assert response.status_code == 200
    result = response.json()
    assert result["source"] == "biliary"
    assert "cholangiocarcinoma" in result["notice"]
    assert result["notes"] == [
        {"note_text": "Synthetic imaging report.", "note_date": "2026-01-01T00:00:00"},
        {"note_text": raw, "note_date": "2026-02-01T00:00:00"},
    ]
    assert raw in result["text"]
    assert client.get("/api/patient/synthetic-notes").json()["notes"] == [
        {"note_text": "Separate synthetic demo", "note_date": None},
    ]


def test_unavailable_or_unknown_synthetic_source_is_rejected(tmp_path, make_client):
    settings = Settings(catalog_root=tmp_path, device="cpu", biliary_synthetic_notes=tmp_path / "missing.csv")
    client = make_client(settings, FakeInference())
    sources = client.get("/api/models").json()["synthetic_note_sources"]
    assert [item["id"] for item in sources] == ["demo"]
    for source in ["biliary", "unknown", "../../notes.csv"]:
        response = client.get("/api/patient/synthetic-notes", params={"source": source})
        assert response.status_code == 400
        assert "unavailable" in response.json()["error"]


def test_workup_adapter_sends_no_summary(monkeypatch):
    import matchminer_ai.patients

    captured = []
    monkeypatch.setattr(matchminer_ai.patients, "review_patient_workup",
                        lambda notes, recommendations, **kw: captured.append((notes, recommendations)))
    settings = Settings(device="cpu")
    monkeypatch.setattr(settings, "inference_config", lambda: None)
    Inference(settings).review_workup("Raw notes only", None,
                                      {"diagnostic_workup": [{"name": "Scan"}], "summary": "MUST NOT ENTER"},
                                      lambda _: None)
    assert captured == [("Raw notes only", [{"name": "Scan"}])]


def test_agentic_adapter_uses_selected_config_and_dated_notes(monkeypatch):
    import matchminer_ai.patients

    captured = []
    monkeypatch.setattr(matchminer_ai.patients, "review_patient_workup_with_note_search",
                        lambda notes, recommendations, **kw: captured.append((notes, recommendations, kw)))
    settings = Settings(llm_backend="local", endpoint="http://selected.invalid/v1", model="Qwen/Qwen3.8-27B-FP8",
                        device="cpu")
    notes = [{"note_text": "Fabricated imaging completed", "note_date": "2026-01-01"}]
    items = [{"name": f"Scan {i}"} for i in range(6)]
    Inference(settings).review_workup(
        "Not the dated source", notes,
        {"diagnostic_workup": items, "clinical_space_summary": "One-line population",
         "cohort_key_criteria": "Population", "summary": "MUST NOT ENTER"}, lambda _: None, method="agentic")
    frame, recommendations, options = captured[0]
    assert frame.to_dict(orient="records") == notes
    assert recommendations == items
    assert options["population_context"] == "Population"
    assert options["config"].remote["server_urls"] == ["http://selected.invalid/v1"]
    assert options["config"].remote["max_concurrent_requests"] == 6
    assert settings.inference_config().remote["max_concurrent_requests"] == 1


def test_the_note_by_note_decision_model_can_be_turned_off_alone(tmp_path, make_client):
    """dashboard.<mode>.workup_note_decision_model.enabled false: /api/meta says so and the route refuses the
    method; the note-by-note LLM check and the other decision-model check stay."""
    catalog(tmp_path)
    inference = WorkupInference()
    client = make_client(settings_for(tmp_path, workup_note_decision_model={"enabled": False}), inference)
    meta = client.get("/api/meta").json()
    assert meta["workup_note_decision_model"] is False and meta["workup_decision_model"] is True
    key = client.post("/api/guidelines/retrieve", json={"summary": "Synthetic summary"}).json()["job"]["id"]
    wait(client, key)
    body = dict(text="Raw synthetic notes", retrieval_job_id=key, space_index=0)
    refused = client.post("/api/guidelines/workup", json={**body, "method": "note_decision_model"})
    assert refused.status_code == 400 and "turned off" in refused.json()["error"]
    assert not inference.calls
    accepted = client.post("/api/guidelines/workup", json={**body, "method": "note_llm"})
    assert accepted.status_code == 202
    assert wait(client, accepted.json()["job"]["id"])["status"] == "done"
    assert inference.calls[0][3] == "note_llm"


@pytest.mark.parametrize("method, engine", [("note_llm", "llm"), ("note_decision_model", "decision_model")])
def test_note_by_note_adapter_sends_the_notes_without_summary(monkeypatch, method, engine):
    """Both note-by-note methods call the package with the dated notes and the items only; the LLM on the guideline
    concordance connection's workup_note_llm section (16 requests in flight), the decision model on the app's
    device."""
    import matchminer_ai.patients

    captured = []
    monkeypatch.setattr(matchminer_ai.patients, "review_patient_workup_note_by_note",
                        lambda notes, items, **kw: captured.append((notes, items, kw)) or {"assessments": []})
    settings = Settings(llm_backend="local", endpoint="http://concordance.invalid/v1", model="Qwen/Qwen3.5-4B",
                        device="cpu")
    notes = [{"note_text": "Fabricated imaging completed", "note_date": "2026-01-01"}]
    items = [{"name": "Scan"}]
    Inference(settings).review_workup(
        "Not the dated source", notes, {"diagnostic_workup": items, "cohort_key_criteria": "MUST NOT ENTER"},
        lambda _: None, method=method)
    frame, recommendations, options = captured[0]
    assert frame.to_dict(orient="records") == notes and recommendations == items
    assert options["engine"] == engine and set(options) == {"engine", "config", "progress_callback"}
    config = options["config"]
    if engine == "llm":
        assert config.remote["server_urls"] == ["http://concordance.invalid/v1"]
        assert config.raw["workup_note_llm"]["remote"]["model_name"] == "Qwen/Qwen3.5-4B"
        assert config.raw["workup_note_llm"]["max_concurrent_requests"] == 16
    else:
        assert config.raw["workup_note_decision_model"]["device"] == "cpu"
    Inference(settings).review_workup("Raw notes only", None, {"diagnostic_workup": items}, lambda _: None,
                                      method=method)
    assert captured[1][0] == "Raw notes only"


def test_note_llm_needs_a_connection_but_the_note_decision_model_does_not(monkeypatch):
    import matchminer_ai.patients
    from matchminer_ai.apps.dashboard.core.errors import InputError

    monkeypatch.setattr(matchminer_ai.patients, "review_patient_workup_note_by_note", lambda *a, **kw: {"ok": True})
    worker = Inference(Settings(llm_backend="local", endpoint="", device="cpu"))
    space = {"diagnostic_workup": [{"name": "Scan"}]}
    with pytest.raises(InputError):
        worker.review_workup("Raw notes", None, space, lambda _: None, method="note_llm")
    assert worker.review_workup("Raw notes", None, space, lambda _: None, method="note_decision_model") == {"ok": True}


def test_note_cost_counts_items_times_note_parts(tmp_path, make_client):
    """The request count of a note-by-note LLM review: workup items × notes, a long note in parts (the package's own
    splitting), with no model call; the route serves it for the session's own search."""
    settings = settings_for(tmp_path)
    space = {"diagnostic_workup": [{"name": "Scan"}, {"name": "Biopsy"}]}
    notes = [{"note_text": "Short fabricated note.", "note_date": "2026-01-01"},
             {"note_text": "word " * 12_000, "note_date": "2026-02-01"}]  # 60,000 characters: 3 parts of 24,000
    cost = Inference(settings).note_cost("unused", notes, space)
    assert (cost["notes"], cost["note_units"], cost["split_notes"]) == (2, 4, 1)
    assert cost["requests"] == 8 and cost["workup_items"] == 2 and cost["model"] == "default-model"
    assert cost["max_concurrent_requests"] == 16
    assert Inference(settings).note_cost("One raw note", None, space)["requests"] == 2

    class CostInference(WorkupInference):
        def note_cost(self, text, notes, space):
            return Inference(settings).note_cost(text, notes, space)

    catalog(tmp_path)
    client = make_client(settings, CostInference())
    key = client.post("/api/guidelines/retrieve", json={"summary": "Synthetic summary"}).json()["job"]["id"]
    wait(client, key)
    response = client.post("/api/guidelines/workup/note-cost",
                           json={"text": "Raw synthetic notes", "notes": notes[:1], "retrieval_job_id": key,
                                 "space_index": 0})
    assert response.status_code == 200 and response.json()["requests"] == 1  # one item × one note
    assert client.post("/api/guidelines/workup/note-cost",
                       json={"text": "Raw", "retrieval_job_id": key, "space_index": 1}).status_code == 400
