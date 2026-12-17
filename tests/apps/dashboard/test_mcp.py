"""The dashboard's MCP endpoint (``mcp_server``): modes and sign-in, the tool list, read tools on the fabricated
dashboard, prompt tools that return the package's prompts without an LLM call, and trial management through the
shared service. No model or endpoint is called (conftest's fakes)."""
from __future__ import annotations

import json

import pytest

from . import test_dash

# The fabricated dashboard's fixtures (test_dash.py): real mode's trial data with the synthetic run's patients.
dash, dash_settings, fake_ncit, trial_data = test_dash.dash, test_dash.dash_settings, test_dash.fake_ncit, test_dash.trial_data

TOKEN = "fabricated-dashboard-access-token-abcdef0123456789"
EXPECTED_TOOLS = {
    "overview", "search_trials", "match_trials", "trial_details", "search_patients", "match_patients",
    "patient_details", "score_pairs", "screen_records", "guideline_spaces", "llm_decision_prompt",
    "criteria_check_prompt", "extraction_prompt", "criteria_labels_prompt", "trial_management", "set_slots",
    "edit_criteria", "revert_criteria", "keep_criteria_edit", "create_subcohort", "rename_subcohort",
    "reset_subcohort_to_parent", "delete_unit", "pin_cohort", "manage_group",
}


class Mcp:
    """A minimal MCP client over the test client (JSON responses)."""

    def __init__(self, client, token=None):
        self.client, self.id, self.session = client, 0, None
        self.headers = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
        if token:
            self.headers["authorization"] = f"Bearer {token}"

    def post(self, body, **headers):
        extra = {"mcp-session-id": self.session, "mcp-protocol-version": "2025-06-18"} if self.session else {}
        return self.client.post("/mcp", json=body, headers={**self.headers, **extra, **headers})

    def initialize(self):
        response = self.post({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}})
        assert response.status_code == 200, response.text
        self.session = response.headers["mcp-session-id"]
        assert self.post({"jsonrpc": "2.0", "method": "notifications/initialized"}).status_code == 202
        return response.json()["result"]

    def rpc(self, method, params=None):
        self.id += 1
        response = self.post({"jsonrpc": "2.0", "id": self.id, "method": method, "params": params or {}})
        assert response.status_code == 200, response.text
        body = response.json()
        assert "error" not in body, body
        return body["result"]

    def call(self, tool, /, **arguments):
        """The tool's JSON result; an error result raises ToolFailed with its text."""
        result = self.rpc("tools/call", {"name": tool, "arguments": arguments})
        text = result["content"][0]["text"]
        if result.get("isError"):
            raise ToolFailed(text)
        return json.loads(text)


class ToolFailed(Exception):
    pass


def app_client(state, token=None):
    from fastapi.testclient import TestClient

    from matchminer_ai.apps.dashboard.server import create_app

    return TestClient(create_app(state, access_token=token), base_url="http://127.0.0.1")


@pytest.fixture
def mcp_dash(dash):
    dash.settings.mcp = True  # as --mcp
    return dash


@pytest.fixture
def mcp(mcp_dash):
    with app_client(mcp_dash) as client:
        session = Mcp(client)
        session.initialize()
        yield session


@pytest.fixture
def no_llm(monkeypatch):
    """Every LLM backend of the package fails the test if asked."""
    from matchminer_ai.llm import backends

    def refuse(*args, **kwargs):
        raise AssertionError("an LLM was asked")

    monkeypatch.setattr(backends.RemoteBackend, "generate_llm_outputs", refuse)
    monkeypatch.setattr(backends.LocalBackend, "generate_llm_outputs", refuse)


def test_modes_flags_environment_and_site_config_choose_mcp(tmp_path, monkeypatch, site_config):
    from matchminer_ai.apps.dashboard.settings import DashSettings, parse_settings

    assert DashSettings(mode="synthetic", store_dir=tmp_path / "s", device="cpu").mcp is True
    assert DashSettings(mode="real", store_dir=tmp_path / "r", device="cpu").mcp is False
    base = ["--store-dir", str(tmp_path / "store"), "--device", "cpu"]
    real = parse_settings(["--mode", "real", "--mcp", *base])
    assert (real.mcp, real.mcp_choice, real.require_token, real.host) == (True, "flag", True, "127.0.0.1")
    assert parse_settings(["--mode", "synthetic", "--no-mcp", *base]).mcp is False
    with pytest.raises(SystemExit):
        parse_settings(["--mode", "synthetic", "--mcp", "--no-mcp", *base])
    monkeypatch.setenv("MMAI_DASH_MCP", "false")
    assert parse_settings(["--mode", "synthetic", *base]).mcp_choice == "environment"
    assert parse_settings(["--mode", "synthetic", "--mcp", *base]).mcp is True  # the flag wins
    monkeypatch.delenv("MMAI_DASH_MCP")
    assert parse_settings(["--mode", "real", *base]).mcp is False
    site_config.write_text(site_config.read_text().replace("dashboard:\n", "dashboard:\n  real:\n    mcp: true\n", 1))
    assert parse_settings(["--mode", "real", *base]).mcp_choice == "site config"

    from matchminer_ai.apps.dashboard.__main__ import mcp_notice

    assert "PHI" in mcp_notice(real) and "Bearer" in mcp_notice(real)


def test_real_mode_without_mcp_has_no_mcp_route(dash):
    assert dash.settings.real and not dash.settings.mcp
    with app_client(dash) as client:
        assert client.app.state.mcp is None
        response = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert response.status_code == 404 and "--mcp" in response.json()["error"]
        assert client.get("/api/mcp").json()["enabled"] is False


def test_real_mode_with_mcp_needs_the_bearer_token(mcp_dash):
    with app_client(mcp_dash, token=TOKEN) as client:
        refused = Mcp(client).post({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
        assert refused.status_code == 401 and refused.headers["www-authenticate"].startswith("Bearer")
        assert "Bearer" in refused.json()["error"]  # a JSON answer, never the sign-in page
        assert Mcp(client, token="wrong-" + TOKEN).post({"jsonrpc": "2.0", "id": 0, "method": "ping"}).status_code == 401
        session = Mcp(client, token=TOKEN)
        result = session.initialize()
        assert "protected health information" in result["instructions"]
        listed = session.post({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert listed.status_code == 200 and "set-cookie" not in listed.headers  # no browser session
        info = client.get("/api/mcp", headers={"authorization": f"Bearer {TOKEN}"}).json()
        assert info["enabled"] and info["token_required"] and info["phi"] and info["path"] == "/mcp"


def test_tools_are_listed_and_read_tools_run_on_the_dashboard(mcp, mcp_dash, fake_model):
    tools = {t["name"]: t for t in mcp.rpc("tools/list")["tools"]}
    assert set(tools) == EXPECTED_TOOLS
    assert tools["search_trials"]["annotations"]["readOnlyHint"] is True
    assert tools["delete_unit"]["annotations"]["destructiveHint"] is True
    overview = mcp.call("overview")
    assert overview["mode"] == "real" and overview["trials"]["with_dashboard_cohorts"] >= 2
    assert "reasonableness" in overview["answer_polarity"] and "screen_records" in overview["unavailable_tools"]
    found = mcp.call("search_trials", text="EGFR")
    assert found["trials_total"] >= 1 and found["trials"][0]["trial_id"] == "NCT90000001"
    details = mcp.call("trial_details", ids=["NCT90000001-cohort-0"])
    assert details["trials"][0]["cohorts"][0]["key_inclusion"]
    scored = mcp.call("score_pairs", pairs=[{"patient_id": "patient_a", "cohort_id": "NCT90000001-cohort-0"}])
    pair = scored["pairs"][0]
    assert pair["match"]["reasonable"] is True and pair["meets_requirements"] is True
    assert fake_model["match"] >= 1
    trials = mcp.call("match_trials", description=mcp_dash.patient_entity("patient_a")["key"], k=2, requirements=[])
    assert trials["shown"] == 2 and trials["results"][0]["match"]["p_reasonable"] is not None  # reranked
    matched = mcp.call("match_patients", cohort_id="NCT90000001-cohort-0", k=3, requirements=[])
    assert matched["shown"] == 3 and all("cosine" in r for r in matched["results"])
    patient = mcp.call("patient_details", patient_id="patient_a")
    assert "EGFR" in patient["cancer_history_summary"]
    with pytest.raises(ToolFailed, match="unavailable"):
        mcp.call("screen_records", cohort_id="NCT90000001-cohort-0")  # no record store in this fixture
    with pytest.raises(ToolFailed, match="unknown ID"):
        mcp.call("patient_details", patient_id="no-such-patient")


def test_prompt_tools_return_the_packages_prompts_without_an_llm(mcp, mcp_dash, no_llm):
    from matchminer_ai.matching.decision_model import CRITERION_LABEL_JSON_SCHEMA, criterion_teacher_messages
    from matchminer_ai.matching.match_labels import MATCH_LABELS_JSON_SCHEMA, match_labels_prompt

    decision = mcp.call("llm_decision_prompt", patient_id="patient_a", cohort_id="NCT90000001-cohort-0")
    match, common = decision["requests"]
    assert match["response_schema"] == MATCH_LABELS_JSON_SCHEMA
    assert match["messages"][0] == {"role": "system", "content": match_labels_prompt()}
    assert "EGFR L858R" in match["messages"][1]["content"] and "exon 19" in match["messages"][1]["content"]
    assert common["family"] == "boilerplate" and "ECOG 1" in common["messages"][-1]["content"]
    assert all(m["role"] != "system" or m["content"] for m in common["messages"])

    criteria = mcp.call("criteria_check_prompt", patient_id="patient_a", cohort_id="NCT90000001-cohort-0")
    assert criteria["response_schema"] == CRITERION_LABEL_JSON_SCHEMA and len(criteria["lines"]) == 3
    pair = mcp_dash.pair("patient_a", "NCT90000001-cohort-0")
    from matchminer_ai.patients.postprocess import normalize_patient_summary

    summary = normalize_patient_summary(pair.patient_key, pair.patient_boilerplate or None)
    for line in criteria["lines"]:  # shared prefix + middle + suffix is the package's request, exactly
        expected = criterion_teacher_messages(summary, pair.items, line["number"])[0]["content"]
        assert criteria["shared_prefix"] + line["middle"] + criteria["shared_suffix"] == expected
    with pytest.raises(ToolFailed, match="not checkable"):
        mcp.call("criteria_check_prompt", patient_id="patient_a", cohort_id="NCT90000001-cohort-0", line_numbers=[9])

    extraction = mcp.call("extraction_prompt", patient_id="patient_a")
    assert extraction["notes_total"] == 2 and len(extraction["requests"]) == 1
    request = extraction["requests"][0]
    assert request["note_number"] == 2 and "Second visit note." in request["content"]  # the most recent note
    assert "field" in extraction["instructions"].lower() and extraction["response_schema"]["type"] == "object"

    labels = mcp.call("criteria_labels_prompt", unit_id="NCT90000001-cohort-0", line_numbers=[1, 3])
    assert [line["number"] for line in labels["lines"]] == [1, 3]
    assert set(labels["response_schema"]["required"]) == {"criterion_type", "boilerplate"}


def test_a_tool_that_would_ask_an_llm_is_refused(mcp, monkeypatch):
    from matchminer_ai import load_default_preset
    from matchminer_ai.apps.dashboard.mcp_server import prompts
    from matchminer_ai.llm.backends import get_llm_backend

    monkeypatch.setattr(prompts, "decision_prompts", lambda *args: get_llm_backend(load_default_preset()))
    with pytest.raises(ToolFailed, match="never asks"):
        mcp.call("llm_decision_prompt", patient_id="patient_a", cohort_id="NCT90000001-cohort-0")


def test_screening_compiles_nothing_from_the_cache_alone(no_llm):
    from matchminer_ai import load_default_preset
    from matchminer_ai.matching.structured_criteria import compile_criteria_queries
    from matchminer_ai.patients.workup_queries.compile import NOT_CACHED

    lines = [{"number": 1, "text": "ECOG 0-1.", "criterion_type": "inclusion", "boilerplate": True}]
    entries, metadata = compile_criteria_queries(lines, config=load_default_preset(), cache={}, cache_only=True,
                                                 return_metadata=True)
    assert entries[0]["status"] == "failed" and entries[0]["error"] == NOT_CACHED and metadata["requests"] == 0


def test_trial_management_changes_go_through_the_shared_service(mcp, mcp_dash):
    view = mcp.call("trial_management", trial_id="NCT90000001")
    unit = next(u for u in view["units"] if u["id"] == "NCT90000001-cohort-0")
    assert unit["kind"] == "merged" and [line["type"] for line in unit["lines"]] == ["inclusion", "inclusion",
                                                                                      "exclusion"]
    slots = mcp.call("set_slots", unit_id="NCT90000001-cohort-0", available=3, revision=unit["revision"])
    assert slots["slots"]["available"] == 3
    again = mcp.call("set_slots", unit_id="NCT90000001-cohort-0", enrolled=1)
    assert (again["slots"]["available"], again["slots"]["enrolled"]) == (3, 1)  # omitted numbers stay
    with pytest.raises(ToolFailed, match="changed by someone else"):
        mcp.call("set_slots", unit_id="NCT90000001-cohort-0", consented=2, revision=unit["revision"])

    lines = [{"section": line["section"], "text": line["text"]} for line in unit["lines"]]
    lines.append({"section": "exclusion", "text": "Active brain metastases.", "criterion_type": "exclusion",
                  "common": True})
    lines.append({"section": "inclusion", "text": "Age 18 or older."})  # left unclassified
    edited = mcp.call("edit_criteria", unit_id="NCT90000001-cohort-0", lines=lines)
    assert edited["changed"] == ["NCT90000001-cohort-0"] and edited["units"][0]["unclassified"] == 1
    saved = json.loads(mcp_dash.settings.trial_management.read_text())["units"]["NCT90000001-cohort-0"]
    by_text = {i["text"]: i for i in saved["items"]}
    assert by_text["Active brain metastases."]["labeled_by"] == "manual"
    assert by_text["Prior osimertinib."]["labeled_by"] == "ai"  # unchanged lines keep the AI's labels
    assert by_text["Age 18 or older."]["criterion_type"] is None
    assert saved["base"]["fingerprint"]  # stamped with the AI version it was based on
    assert "Active brain metastases." in mcp_dash.cohort("NCT90000001-cohort-0")["boilerplate"]

    sub = mcp.call("create_subcohort", parent_id="NCT90000001-cohort-0", name="Sponsor subset")
    assert sub["id"].startswith("NCT90000001-sub-")
    reverted = mcp.call("revert_criteria", unit_id="NCT90000001-cohort-0", propagate=False)
    assert reverted["changed"] == ["NCT90000001-cohort-0"]
    assert "Active brain metastases." not in mcp_dash.cohort("NCT90000001-cohort-0")["boilerplate"]
    group = mcp.call("manage_group", action="create", center_id=view["center_id"], name="Phase I slots")
    mcp.call("pin_cohort", unit_id="NCT90000001-cohort-0", group_id=group["created"])
    after = mcp.call("trial_management", trial_id="NCT90000001", include_lines=False)
    pinned = next(u for u in after["units"] if u["id"] == "NCT90000001-cohort-0")
    assert pinned["group"]["id"] == group["created"] and "lines" not in pinned
    assert mcp.call("delete_unit", unit_id=sub["id"]) == {"deleted": sub["id"]}


def test_how_this_works_serves_the_mcp_section_as_a_page():
    from matchminer_ai.apps.dashboard.docs import page

    markdown = page("mcp")["markdown"]
    assert markdown.startswith("# Connect your own LLM (MCP)\n") and "claude mcp add --transport http" in markdown
    assert "## How this works" not in markdown and "PHI" in markdown  # only its own section
    assert "(page:mcp)" in page("overview")["markdown"]  # a link to the section opens the page


def test_screen_records_uses_cached_queries_only(mcp, mcp_dash, monkeypatch, no_llm):
    """With a record store and no compiled query in the cache, every line is reported not compiled; no query is
    written (that would ask the query-writing model)."""
    from .guidelines.test_extraction_workup import document_rows, fabricated_notes
    from matchminer_ai.apps.dashboard.guidelines.extraction_workup import write_store

    monkeypatch.setattr("matchminer_ai.llm.connections.vertex_credentials_error", lambda max_age=60.0: None)
    g = mcp_dash.guidelines
    write_store(g.settings, g.settings.extraction_records, document_rows(fabricated_notes()),
                source={"kind": "fabricated", "name": "fabricated"},
                extraction={"schema_version": "mmai-clinical-extraction-v1", "model": "fabricated"})
    result = mcp.call("screen_records", cohort_id="NCT90000001-cohort-0")
    assert result["patients_with_records"] == 2 and not any(line["checkable"] for line in result["lines"])
    assert result["not_compiled"]["lines"] == [1, 2, 3]
    assert result["documented_to_meet_every_checkable_inclusion_line"]["total"] == 0
