"""Population workflows: tables, samples and archives, guideline-space retrieval and review, per-task connections, and real mode's DuckDB sampling and browsing (synthetic mode never opens DuckDB)."""
import pandas as pd
import pytest

from matchminer_ai.apps.dashboard.guidelines.population import adapt_tables, load_population_sample
from matchminer_ai.apps.dashboard.guidelines.services import InputError
from matchminer_ai.apps.dashboard.guidelines.settings import Settings

from .conftest import catalog, job, peer, wait

SPACE = {
    "space_trial_id": "s",
    "name": "Fabricated guideline",
    "clinical_space_summary": "Cancer type allowed: Fabricated cancer.",
    "cohort_key_criteria": "Inclusion criteria:\nCancer type allowed: Fabricated cancer.",
    "diagnostic_workup": [
        {
            "name": "Chest CT",
            "conditions": "If indicated",
            "evidence": [{"quote": "Fabricated source"}],
        }
    ],
}
SUMMARY_CSV = "patient_id,cancer_history_summary\na,Fabricated cancer A\nb,Fabricated cancer B\n"
NOTE_CSV = "patient_id,note_text,note_date,note_type\na,CT completed.,2026-01-01,Imaging\nb,CT planned.,,Visit\n"


def tables(client):
    response = client.post(
        "/api/population/tables",
        files={"summaries": ("summaries.csv", SUMMARY_CSV), "notes": ("notes.csv", NOTE_CSV)},
    )
    assert response.status_code == 202
    loaded = wait(client, response.json()["job"]["id"])
    assert loaded["status"] == "done", loaded
    return loaded["result"]


@pytest.fixture
def harness(tmp_path, monkeypatch, make_client):
    catalog(tmp_path)
    calls = {"retrieval": [], "review": [], "embedded": []}

    def embed(summaries, *, config=None, progress_callback=None, **kwargs):
        calls["embedded"].append(len(summaries))
        return "fabricated vectors"

    def retrieve(summaries, paths, **kwargs):
        calls["retrieval"].append(kwargs)
        frame = summaries.copy()
        frame["space_trial_id"] = "s"
        frame["match_quality_score"] = [0.9, 0.3]
        frame["match_quality_pass"] = True
        frame["similarity_score"] = [0.8, 0.7]
        frame["retrieval_rank"] = [1, 2]
        frame["rank"] = [1, 2]
        return frame, {
            "space": SPACE,
            "scored_count": 2,
            "population_count": 2,
            "min_reasonableness": kwargs["min_reasonableness"],
        }

    def review(notes, recommendations, **kwargs):
        # One patient's complete selected notes per call (review_population_workup).
        text = notes.note_text.iloc[0]
        calls["review"].append((text, kwargs))
        return {
            "assessments": [
                dict(
                    name=r["name"],
                    recommendation=r,
                    recommendation_index=i,
                    status="completed" if text.startswith("CT completed") else "not_documented",
                    applicability="applies",
                    bottom_line="Fabricated finding",
                    limitations=[],
                    evidence=[
                        {"note_number": 1, "note_date": notes.note_date.iloc[0], "quote": text}
                    ],
                )
                for i, r in enumerate(recommendations)
            ],
            "metadata": {"method": "full_notes"},
            "notice": "Synthetic review",
        }

    monkeypatch.setattr("matchminer_ai.matching.embed_guideline_patients", embed)
    monkeypatch.setattr("matchminer_ai.matching.retrieve_guideline_patients", retrieve)
    monkeypatch.setattr("matchminer_ai.patients.review_patient_workup", review)
    monkeypatch.setattr(
        "matchminer_ai.trials.load_guideline_catalog", lambda *a, **kw: pd.DataFrame([SPACE])
    )
    settings = Settings(catalog_root=tmp_path, device="cpu", llm_backend="local")
    return make_client(settings), calls


def selected(client):
    loaded = tables(client)
    catalog_id = client.get("/api/guidelines/catalogs").json()["catalogs"][0]["id"]
    return job(
        client,
        "/api/population/retrieve",
        dict(
            version=loaded["version"],
            catalog_id=catalog_id,
            space_trial_id="s",
            candidate_k=7,
            min_reasonableness=0.75,
        ),
    )["result"]


def test_full_workflow_restore_drilldown_download_and_isolation(harness):
    client, calls = harness
    other = peer(client)
    loaded = selected(client)
    assert loaded["active"]["patient_count"] == 2
    # The population is embedded once, when it loads, and the search reuses those vectors.
    assert calls["embedded"] == [2] and loaded["embedded"]
    assert calls["retrieval"][-1]["patient_embeddings"] == "fabricated vectors"

    def v():
        return {"version": client.get("/api/population").json()["population"]["version"]}

    assert client.get("/api/patient/session").json()["job"] is None
    assert other.get("/api/population").json()["population"] is None
    assert (
        other.get("/api/population/patient", params={**v(), "patient_id": "a"}).status_code
        == 400
    )
    job(client, "/api/population/review", {**v(), "max_concurrent_patients": 3})
    assert sorted(text for text, _ in calls["review"]) == ["CT completed.", "CT planned."]
    assert all(
        kw["population_context"] == SPACE["cohort_key_criteria"]
        and kw["backup_config"] is None
        for _, kw in calls["review"]
    )
    current = client.get("/api/population").json()["population"]
    assert current["active"]["report"]["max_concurrent_patients"] == 3
    assert current["active"]["report"]["method"] == "full_notes"
    row = current["active"]["report"]["aggregate"][0]
    assert row["statuses"]["completed"] == 1 and row["statuses"]["not_documented"] == 1
    assert row["documented_completion_fraction"] == 0.5
    item = client.get("/api/population/items/0", params=v()).json()
    assert len(item["patients"]) == 2 and "evidence" not in item["patients"][0]
    patient = client.get("/api/population/patient", params={**v(), "patient_id": "a"}).json()
    assert patient["notes"][0]["note_text"] == "CT completed."
    assert patient["review"]["assessments"][0]["evidence"][0]["quote"] == "CT completed."
    for format in ["json", "csv"]:
        response = client.get("/api/population/results", params={**v(), "format": format})
        assert (
            response.status_code == 200
            and "attachment" in response.headers["content-disposition"]
        )
    archive = client.get("/api/population/export", params=v())
    assert archive.status_code == 200
    response = other.post(
        "/api/population/import", files={"file": ("cohort.zip", archive.content)}
    )
    assert response.status_code == 202, response.text  # a job: read the archive, then embed its patients
    restored = wait(other, response.json()["job"]["id"])["result"]
    assert restored["active"]["space"]["cohort_key_criteria"] == SPACE["cohort_key_criteria"]
    assert restored["active"]["report"]["aggregate"] == current["active"]["report"]["aggregate"]
    job(other, "/api/population/review", {"version": restored["version"]})
    assert sorted(text for text, _ in calls["review"][2:]) == ["CT completed.", "CT planned."]
    assert client.delete("/api/population").status_code == 204
    assert client.get("/api/population").json()["population"] is None
    assert other.get("/api/population").json()["population"] is not None


def fake_note_by_note(calls):
    """Stands in for ``patients.workup_notes.review_workups_note_by_note``: one result per patient in the package's
    shape (no model or LLM), done when the patient's first note says the CT was completed."""

    def review(patients, recommendations, *, engine, config=None, keep_per_note=None, progress_callback=None):
        calls.append({"engine": engine, "config": config, "keep_per_note": keep_per_note,
                      "patients": [p["patient_id"] for p in patients]})
        progress_callback("Fabricated note-by-note review")
        results = []
        for patient in patients:
            done = patient["notes"].note_text.iloc[0].startswith("CT completed")
            note = {"note_number": 1, "note_id": None, "note_date": "2026-01-01", "note_type": "Imaging"}
            if engine == "llm":
                block = {"engine": "llm", "answer": "yes" if done else "no", "notes": 1, "notes_answered": 1,
                         "notes_yes": int(done), "notes_failed": 0, "proportion_yes": float(done),
                         "min_yes_notes": 1, "yes_notes": [{**note, "explanation": "CT completed."}] if done else [],
                         "per_note": [{"note_number": 1, "done": "yes" if done else "no"}]}
                evidence = [{**note, "explanation": "CT completed.", "quote": ""}] if done else []
            else:
                p_done = 0.9 if done else 0.2
                block = {"engine": "decision_model", "answer": "yes" if done else "no", "notes": 1,
                         "max_p_done": p_done, "max_note": {**note, "p_done": p_done}, "mean_p_done": p_done,
                         "median_p_done": p_done, "p90_p_done": p_done, "notes_at_or_above_cutoff": int(done),
                         "cutoffs": {"done": 0.5, "not_done": 0.5},
                         "histogram": {"bins": 10, "counts": [0, 0, int(not done), 0, 0, 0, 0, 0, 0, int(done)]},
                         "top_notes": [{**note, "p_done": p_done}]}
                evidence = [{**note, "p_done": p_done, "quote": ""}] if done else []
            results.append({"patient_id": patient["patient_id"], "review": {
                "assessments": [{"recommendation_index": i, "recommendation": r, "name": r["name"],
                                 "status": "met" if done else "not_met", "applicability": "applies",
                                 "reason": "documented" if done else "not_documented",
                                 "bottom_line": "Fabricated finding", "evidence": evidence, "limitations": [],
                                 "recommends_against": False, "probabilities": None, "note_by_note": block}
                                for i, r in enumerate(recommendations)],
                "notice": "Synthetic review",
                "metadata": {"method": "note_llm" if engine == "llm" else "note_decision_model", "note_count": 1}}})
        return results, {"engine": engine, "patients": len(patients), "units": len(patients),
                         **({"model_metadata": {"requests": len(patients)}} if engine == "llm" else
                            {"model_name": "LiquidAI/d1-2B", "revision": "abc", "input_tokens": 10})}

    return review


@pytest.mark.parametrize("method, engine", [("note_llm", "llm"), ("note_decision_model", "decision_model")])
def test_note_by_note_review_of_the_cohort(harness, monkeypatch, method, engine):
    """Both note-by-note methods review every patient's original notes through the package (the LLM on the
    concordance connection, the decision model keeping only its top notes), with the extraction checks' aggregate;
    the item view drops the per-note lists and the patient view keeps them."""
    client, _ = harness
    calls = []
    monkeypatch.setattr("matchminer_ai.patients.workup_notes.review_workups_note_by_note", fake_note_by_note(calls))
    loaded = selected(client)
    job(client, "/api/population/review", {"version": loaded["version"], "method": method})
    call = calls[0]
    assert call["engine"] == engine and call["patients"] == ["a", "b"]
    assert call["keep_per_note"] is False  # population reports keep no per-note lists
    if engine == "llm":
        assert call["config"].raw["workup_note_llm"]["max_concurrent_requests"] == 16
        assert call["config"].remote["server_urls"] == ["http://localhost:8000/v1"]
    else:
        assert call["config"].raw["workup_note_decision_model"]["device"] == "cpu"
    population = client.get("/api/population").json()["population"]
    report = population["active"]["report"]
    assert report["method"] == method and report["note_by_note"]["engine"] == engine
    assert report["connection"]["provider"] == ("local" if engine == "llm" else "decision_model")
    row = report["aggregate"][0]
    assert row["statuses"]["met"] == 1 and row["statuses"]["not_met"] == 1
    assert row["documented_completion_fraction"] == 0.5
    version = {"version": population["version"]}
    item = client.get("/api/population/items/0", params=version).json()["patients"]
    block = item[0]["note_by_note"]
    assert block["engine"] == engine and "evidence" not in item[0]
    assert not {"yes_notes", "per_note", "top_notes"} & set(block)
    patient = client.get("/api/population/patient", params={**version, "patient_id": "a"}).json()
    full = patient["review"]["assessments"][0]["note_by_note"]
    assert (full["yes_notes"] if engine == "llm" else full["top_notes"])[0]["note_number"] == 1
    assert client.get("/api/population/results", params={**version, "format": "csv"}).status_code == 200


def test_the_note_by_note_decision_model_is_refused_when_turned_off(harness, monkeypatch):
    client, _ = harness
    calls = []
    monkeypatch.setattr("matchminer_ai.patients.workup_notes.review_workups_note_by_note", fake_note_by_note(calls))
    loaded = selected(client)
    client.app.state.mmai.guidelines.settings.workup_note_decision_model["enabled"] = False
    response = client.post("/api/population/review", json={"version": loaded["version"],
                                                           "method": "note_decision_model"})
    assert response.status_code == 400 and "turned off" in response.json()["error"]
    job(client, "/api/population/review", {"version": loaded["version"], "method": "note_llm"})
    assert [c["engine"] for c in calls] == ["llm"]


def test_stale_version_and_invalid_review_options_rejected(harness):
    client, calls = harness
    loaded = selected(client)
    old = {"version": loaded["version"]}
    job(client, "/api/population/review", old)  # a finished stage saves a new version
    reviewed = len(calls["review"])
    assert client.post("/api/population/review", json=old).status_code == 400
    assert len(calls["review"]) == reviewed
    # ColBERT encoding and its retrieval controls were removed with ColBERT.
    assert client.post("/api/population/encode", json=old).status_code in {404, 405}
    for route, change in [
        ("review", {"top_n": 20}),
        ("review", {"chunk_size": 64}),
        ("review", {"max_concurrent_patients": 0}),
        ("review", {"max_concurrent_patients": 33}),
        ("review", {"max_concurrent_patients": True}),
        ("sample", {"size": 0}),
    ]:
        body = change if route == "sample" else {**old, **change}
        assert client.post("/api/population/" + route, json=body).status_code == 422


def test_clear_workspace_also_clears_population(harness):
    client = harness[0]
    selected(client)
    assert client.delete("/api/patient/session").status_code == 204
    assert client.get("/api/population").json()["population"] is None


def test_population_catalog_uses_readable_names_and_rejects_unknown_catalog(harness):
    client = harness[0]
    catalog_id = client.get("/api/guidelines/catalogs").json()["catalogs"][0]["id"]
    response = client.get("/api/population/spaces", params={"catalog_id": catalog_id})
    assert response.status_code == 200
    assert response.json()["spaces"][0]["name"] == SPACE["name"]
    assert response.json()["spaces"][0]["cohort_key_criteria"] == SPACE["cohort_key_criteria"]
    assert (
        client.get("/api/population/spaces", params={"catalog_id": "unknown"}).status_code
        == 400
    )


def test_training_ids_join_on_pseudo_mrn_and_sample_is_reproducible(tmp_path):
    summary = pd.DataFrame(
        {
            "pseudo_mrn": ["1", "2", "3"],
            "patient_summary": ["Fabricated A", "Fabricated B", "Fabricated C"],
        }
    )
    notes = pd.DataFrame(
        {
            "pseudo_mrn": [1, 2, 3],
            "patient_id": ["prompt-a", "prompt-b", "prompt-c"],
            "synthetic_note": ["Original A", "Original B", "Original C"],
            "date": ["2026-01-01"] * 3,
            "event_type": ["Visit"] * 3,
        }
    )
    a, b = adapt_tables(summary, notes)
    assert b.patient_id.tolist() == [1, 2, 3]
    summary.to_parquet(tmp_path / "summaries.parquet")
    notes.to_parquet(tmp_path / "notes.parquet")
    settings = Settings(
        device="cpu",
        population_summaries=tmp_path / "summaries.parquet",
        population_notes=tmp_path / "notes.parquet",
    )
    c = load_population_sample(settings, 2, 23, lambda _: None)
    d = load_population_sample(settings, 2, 23, lambda _: None)
    assert c.summaries.patient_id.tolist() == d.summaries.patient_id.tolist()
    assert len(c.summaries) == 2 and set(c.notes.patient_id) == set(c.summaries.patient_id)


def test_synthetic_sample_draws_from_the_split_unless_training_patients_are_included(tmp_path):
    ids = [f"p{i}" for i in range(6)]
    # Keyed like the v23 run's tables: the patient's own patient_id beside pseudo_mrn.
    pd.DataFrame({"patient_id": ids, "pseudo_mrn": range(6), "patient_summary": [f"Fabricated {i}" for i in ids],
                  "split": ["test", "test", "train", "train", "train", "validation"]}
                 ).to_parquet(tmp_path / "summaries.parquet")
    pd.DataFrame({"patient_id": ids, "pseudo_mrn": range(6), "synthetic_note": [f"Note {i}" for i in ids],
                  "date": ["2026-01-01"] * 6, "event_type": ["Visit"] * 6}).to_parquet(tmp_path / "notes.parquet")
    settings = Settings(device="cpu", population_summaries=tmp_path / "summaries.parquet",
                        population_notes=tmp_path / "notes.parquet", population_split="test",
                        population_key="patient_id")
    default = load_population_sample(settings, 2, 23, lambda _: None)
    assert set(default.summaries.patient_id) == {"p0", "p1"}
    with pytest.raises(InputError, match="Only 2 patients in the test split.*Include training patients"):
        load_population_sample(settings, 3, 23, lambda _: None)
    every = load_population_sample(settings, 6, 23, lambda _: None, include_training=True)
    assert set(every.summaries.patient_id) == set(ids)


def fabricated_database(path):
    """A tiny fabricated copy of the real-time MatchMiner-AI schema; no real records."""
    import duckdb

    con = duckdb.connect(str(path))
    con.execute(
        "CREATE TABLE patient_summary (mrn BIGINT, patient_summary VARCHAR, "
        "patient_boilerplate VARCHAR, model_name VARCHAR, is_current BOOLEAN)"
    )
    con.execute(
        "INSERT INTO patient_summary VALUES "
        "(101, 'Old fabricated summary', 'Old', 'm', false),"
        "(101, '  Fabricated lung cancer  ', 'No exclusions', 'm', true),"
        "(102, 'Fabricated colon cancer', NULL, 'm', true),"
        "(103, 'Fabricated breast cancer', '', 'm', true),"
        "(104, 'Fabricated noncurrent only', '', 'm', false),"
        "(105, 'Fabricated without notes', '', 'm', true),"
        "(106, chr(10) || chr(9) || chr(10), '', 'm', true)"
    )
    con.execute(
        "CREATE TABLE patient_notes (id BIGINT, mrn BIGINT, rpt_text VARCHAR, "
        "narrative_text VARCHAR, note_source VARCHAR, event_date TIMESTAMP)"
    )
    con.execute(
        "INSERT INTO patient_notes VALUES "
        "(1, 101, 'CT chest completed.', 'CT', 'imaging_report', '2026-02-01 09:00'),"
        "(2, 101, '   ', 'Narrative only visit.', 'clinical_note', '2026-01-01 08:00'),"
        "(3, 101, 'CT chest completed.', 'CT', 'imaging_report', '2026-02-01 09:00'),"
        "(5, 101, 'Same-time pathology B.', '', 'pathology_report', '2026-03-01'),"
        "(4, 101, 'Same-time pathology A.', '', 'pathology_report', '2026-03-01'),"
        "(6, 102, 'Colonoscopy completed.', '', 'clinical_note', NULL),"
        "(7, 103, chr(10) || chr(9), chr(13) || chr(10) || ' ', 'clinical_note', '2026-01-05'),"
        "(8, 104, 'Noncurrent patient note.', '', 'clinical_note', '2026-01-05'),"
        "(9, 101, chr(10) || chr(10), chr(10) || 'Newline fallback.' || chr(10), "
        "'clinical_note', '2026-01-02'),"
        "(10, 106, 'Visit for a blank summary.', '', 'clinical_note', '2026-01-03')"
    )
    con.close()
    return path


@pytest.fixture
def database(tmp_path):
    return fabricated_database(tmp_path / "oa_fabricated.duckdb")


def database_settings(tmp_path, database, **values):
    return Settings(phi=True, device="cpu", population_duckdb=database, duckdb_roots=[tmp_path], **values)


def test_duckdb_sample_reads_current_summaries_and_original_notes(tmp_path, database):
    settings = database_settings(tmp_path, database)
    before = database.stat().st_mtime_ns
    messages = []
    cohort = load_population_sample(settings, 4, 23, messages.append)
    again = load_population_sample(settings, 4, 23, lambda _: None)
    assert cohort.summaries.patient_id.tolist() == again.summaries.patient_id.tolist()
    # Blank by Python's strip (tabs/newlines too): 103's notes and 106's summary.
    assert set(cohort.summaries.patient_id) == {"101", "102"}
    summary = cohort.summaries.set_index("patient_id")
    assert summary.loc["101", "cancer_history_summary"] == "Fabricated lung cancer"
    assert summary.loc["101", "general_exclusion_criteria_evidence"] == "No exclusions"
    assert summary.loc["102", "general_exclusion_criteria_evidence"] == ""
    notes = cohort.notes.loc[cohort.notes.patient_id == "101"]
    assert notes.note_text.tolist() == [
        "Narrative only visit.", "Newline fallback.", "CT chest completed.",
        "Same-time pathology A.", "Same-time pathology B.",
    ]
    assert notes.note_type.tolist() == [
        "clinical_note", "clinical_note", "imaging_report", "pathology_report",
        "pathology_report",
    ]
    assert notes.note_date.iloc[0].startswith("2026-01-01T08:00:00")
    assert cohort.notes.loc[cohort.notes.patient_id == "102", "note_date"].tolist() == [None]
    provenance = cohort.provenance
    assert provenance["source"] == "duckdb_population"
    assert provenance["database"]["path"] == str(database.resolve())
    assert provenance["eligible_population_count"] == 4
    assert provenance["excluded_without_text_count"] == 2
    assert provenance["duplicate_notes_removed"] == 1
    assert database.stat().st_mtime_ns == before
    assert messages[-1] == "Loaded 2 patients and 6 notes"


def test_duckdb_selection_is_validated(tmp_path, database):
    import duckdb

    settings = database_settings(tmp_path, database)
    with pytest.raises(InputError, match="Only 4 patients"):
        load_population_sample(settings, 5, 23, lambda _: None)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.duckdb"
    fabricated_database(outside)
    try:
        with pytest.raises(InputError, match="configured database folders"):
            load_population_sample(settings, 1, 23, lambda _: None, database=str(outside))
    finally:
        outside.unlink()
    with pytest.raises(InputError, match="absolute path"):
        load_population_sample(settings, 1, 23, lambda _: None, database="oa.duckdb")
    (tmp_path / "notes.csv").write_text("not a database")
    with pytest.raises(InputError, match="existing .duckdb"):
        load_population_sample(settings, 1, 23, lambda _: None, database=str(tmp_path / "notes.csv"))
    (tmp_path / "corrupt.duckdb").write_text("not a database")
    with pytest.raises(InputError, match="read-only DuckDB"):
        load_population_sample(settings, 1, 23, lambda _: None, database=str(tmp_path / "corrupt.duckdb"))
    other = tmp_path / "other.duckdb"
    con = duckdb.connect(str(other))
    con.execute("CREATE TABLE patient_summary (mrn BIGINT, patient_summary VARCHAR)")
    con.close()
    with pytest.raises(InputError, match="patient_notes.mrn"):
        load_population_sample(settings, 1, 23, lambda _: None, database=str(other))


def test_database_browse_lists_only_folders_and_duckdb_files(tmp_path, database):
    from matchminer_ai.apps.dashboard.guidelines.population import browse_databases

    (tmp_path / "nested").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "notes.parquet").write_text("x")
    settings = database_settings(tmp_path, database)
    listing = browse_databases(settings)
    assert listing["path"] == str(tmp_path.resolve())
    assert listing["parent"] is None
    assert listing["directories"] == ["nested"]
    assert [f["name"] for f in listing["files"]] == ["oa_fabricated.duckdb"]
    nested = browse_databases(settings, str(tmp_path / "nested"))
    assert nested["parent"] == str(tmp_path.resolve()) and nested["files"] == []
    assert browse_databases(settings, str(database))["path"] == str(tmp_path.resolve())
    for path in (str(tmp_path.parent), str(tmp_path / "nested" / ".." / "..")):
        with pytest.raises(InputError, match="configured database folders"):
            browse_databases(settings, path)
    # A default inside a broader root can still browse up to that root.
    (tmp_path / "nested" / "copy.duckdb").write_text("x")
    inner = database_settings(tmp_path, tmp_path / "nested" / "copy.duckdb")
    assert browse_databases(inner)["parent"] == str(tmp_path.resolve())
    # A default outside the roots stays selectable.
    outer = Settings(phi=True, device="cpu", population_duckdb=database, duckdb_roots=[tmp_path / "nested"])
    assert browse_databases(outer)["path"] == str(tmp_path.resolve())


def test_population_database_routes(tmp_path, make_client):
    catalog(tmp_path / "catalogs")
    root = tmp_path / "databases"  # apart from the app's own fixture files
    root.mkdir()
    database = fabricated_database(root / "oa_fabricated.duckdb")
    client = make_client(database_settings(root, database, catalog_root=tmp_path / "catalogs", llm_backend="local"))
    state = client.get("/api/population").json()
    assert state["defaults"]["database"] == str(database)
    listing = client.get("/api/population/databases").json()
    assert [f["path"] for f in listing["files"]] == [str(database.resolve())]
    checked = client.get("/api/population/database", params={"path": str(database)})
    assert checked.json()["name"] == "oa_fabricated.duckdb"
    assert client.get("/api/population/database",
                      params={"path": "/etc/passwd"}).status_code == 400
    rejected = client.post("/api/population/sample",
                           json={"size": 1, "seed": 1, "database": "/etc/hosts"})
    assert rejected.status_code == 400
    loaded = job(client, "/api/population/sample",
                 {"size": 4, "seed": 7, "database": str(database)})["result"]
    assert loaded["source_count"] == 2
    assert loaded["provenance"]["database"]["name"] == "oa_fabricated.duckdb"
    assert client.get("/api/population").json()["population"]["version"] == loaded["version"]


def test_synthetic_mode_never_opens_a_duckdb_database(tmp_path, database, monkeypatch):
    import duckdb

    from matchminer_ai.apps.dashboard.guidelines.population import browse_databases, inspect_database
    from matchminer_ai.apps.dashboard.guidelines.population_cache import inspect_cache

    def refuse(*args, **kwargs):
        raise AssertionError("The non-PHI app opened a DuckDB database")

    monkeypatch.setattr(duckdb, "connect", refuse)
    settings = Settings(device="cpu", population_duckdb=database, duckdb_roots=[tmp_path],
                        population_cache=tmp_path)
    for call in (
        lambda: load_population_sample(settings, 1, 23, lambda _: None, database=str(database)),
        lambda: inspect_database(settings, str(database)),
        lambda: browse_databases(settings),
        lambda: inspect_cache(settings, str(tmp_path)),
    ):
        with pytest.raises(InputError, match="real mode"):
            call()


def test_task_specific_model_connections(harness):
    client, calls = harness
    for task in ["workup", "workup_full_backup"]:
        response = client.post(
            "/api/models",
            json={
                "task": task,
                "llm_backend": "local",
                "endpoint": f'http://{task.replace("_","-")}:8000/v1',
                "model": "Qwen/Qwen3.5-4B",
                "tokenizer": "Qwen/Qwen3.5-4B",
                "backup_enabled": task.endswith("backup"),
                "failure_threshold": 4,
            },
        )
        assert response.status_code == 200
    selected(client)

    def v():
        return {"version": client.get("/api/population").json()["population"]["version"]}

    job(client, "/api/population/review", v())
    options = calls["review"][0][1]
    assert options["config"].remote["server_urls"] == ["http://workup:8000/v1"]
    assert options["backup_config"].remote["server_urls"] == [
        "http://workup-full-backup:8000/v1"
    ]
    assert options["max_consecutive_failures"] == 4


def test_stop_interrupts_a_long_database_query():
    import threading
    import time

    import duckdb

    from matchminer_ai.cancellation import (
        CancellationToken, InferenceCancelled, cancellation_scope,
    )
    from matchminer_ai.apps.dashboard.guidelines.population import _interruptible

    con = duckdb.connect()
    token, messages = CancellationToken(), []
    threading.Timer(1.5, token.cancel).start()
    started = time.monotonic()
    with cancellation_scope(token), pytest.raises(InferenceCancelled):
        _interruptible(con, lambda: con.execute(
            "SELECT count(DISTINCT md5(range::VARCHAR)) FROM range(CAST(2e9 AS BIGINT))"
        ).fetchall(), lambda m: (token.check(), messages.append(m)), "Reading")
    assert time.monotonic() - started < 15
    assert messages and messages[0].startswith("Reading")
    assert con.execute("SELECT 42").fetchone() == (42,)
