"""Data and models' local model server, in every dashboard: its routes, a session's use of it, the default switch
and ``--local-server-only``, with a fake engine (no GPU, model download or network)."""
from __future__ import annotations

import sys
import time

import pytest

from types import SimpleNamespace

from matchminer_ai.apps.dashboard.llm import Connection
from matchminer_ai.llm import connections

from .conftest import SESSION_COOKIE, peer

FAKE_ENGINE = r'''
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
name, port = args[args.index("--alias") + 1], int(args[args.index("--port") + 1])
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": name}]}).encode())
    def log_message(self, *a):
        pass
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''
SPEC = {"engine": "llama_cpp", "model": "example/fake-GGUF", "served_name": "example/fake", "gpus": []}
HAIKU = "example_gateway.team_project.team_project-claude-haiku-5-5"
GATEWAY = {"llm_backend": "claude_databricks", "endpoint": "https://gateway.invalid", "model": HAIKU}


@pytest.fixture
def gateway(site_config):
    """The site config names a gateway endpoint for Haiku, so Claude would otherwise be every task's default."""
    site_config.write_text(site_config.read_text() + f"  endpoints:\n    haiku: {HAIKU}\n")


@pytest.fixture
def fake_engine(tmp_path, monkeypatch):
    """llama.cpp is "installed" as the fake engine; vLLM is not."""
    script = tmp_path / "fake_engine.py"
    script.write_text(FAKE_ENGINE)
    found = {"vllm": {"label": "vLLM", "available": False, "version": None, "command": None, "reason": "not here"},
             "llama_cpp": {"label": "llama.cpp", "available": True, "version": "test",
                           "command": [sys.executable, str(script)], "reason": None}}
    monkeypatch.setattr("matchminer_ai.llm.local_server.engines", lambda llama_server=None: found)


def server_client(make_client, **settings):
    client = make_client(**settings)
    control = client.app.state.mmai.local_server
    control.download, control.discover = False, lambda: []
    return client


def started(client):
    response = client.post("/api/local-server/start", json={"spec": SPEC})
    assert response.status_code == 200, response.text
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        server = client.get("/api/local-server").json()["server"]
        if server["state"] != "starting":
            assert server["state"] == "ready", server
            return server
        time.sleep(0.05)
    pytest.fail("the fake server did not become ready")


def test_every_dashboard_has_the_local_server(make_client):
    client = make_client()  # no flag
    assert client.get("/api/local-server").json()["only"] is False
    assert client.get("/api/local-server/engines").status_code == 200
    assert client.get("/api/local-server/gpus").status_code == 200
    assert client.get("/api/models").json()["local_server"]["only"] is False


def test_start_refuses_a_second_server_and_a_session_uses_it(make_client, fake_engine):
    client = server_client(make_client)
    server = started(client)
    assert server["endpoint"].startswith("http://127.0.0.1:")
    assert client.post("/api/local-server/start", json={"spec": SPEC}).status_code == 409
    view = client.post("/api/local-server/use", json={"apply_to_all": True}).json()
    assert {(t["llm_backend"], t["endpoint"], t["model"]) for t in view["tasks"].values()} == {
        ("local", server["endpoint"], "example/fake")}
    assert view["local_server"]["state"] == "ready"
    # Another session keeps the app's default until it chooses the server too.
    assert peer(client).get("/api/models").json()["endpoint"] != server["endpoint"]
    stopped = client.post("/api/local-server/stop").json()["server"]
    assert stopped["state"] == "stopped"
    assert client.post("/api/local-server/use", json={"apply_to_all": True}).status_code == 400


def test_the_default_switch_rebinds_the_worker_and_is_undone_on_stop(make_client, fake_engine):
    client = server_client(make_client, local_server_default=True)
    g = client.app.state.mmai.guidelines
    before = g.settings.endpoint
    server = started(client)
    # Sessions that chose nothing get the server for every task, through the default worker bound to it.
    assert g.settings.endpoint == server["endpoint"] and g.settings.task_connections == {}
    assert g.inference.settings is g.settings
    assert g.patient_inference("someone", "summarize") is g.inference
    assert peer(client).get("/api/models").json()["tasks"]["workup_sql"]["endpoint"] == server["endpoint"]
    client.post("/api/local-server/stop")
    assert g.settings.endpoint == before and g.inference.settings is g.settings


def test_only_mode_has_no_hosted_default_before_the_server_is_ready(make_client, gateway):
    assert make_client().get("/api/models").json()["llm_backend"] == "claude_databricks"  # the site's default
    client = make_client(local_server_only=True)
    view = client.get("/api/models").json()
    assert {(t["llm_backend"], t["endpoint"]) for t in view["tasks"].values()} == {("local", "")}
    assert view["claude_profiles"] == {} and view["vertex_profiles"] == {} and view["local_server"]["only"]
    response = client.post("/api/patient/summarize", json={"text": "Fabricated note."})
    assert response.status_code == 400 and "local model server" in response.json()["error"]
    assert not client.app.state.mmai.llm.connection.configured


def test_only_mode_refuses_other_connections_on_update_and_on_use(make_client, fake_engine, gateway):
    client = server_client(make_client, local_server_only=True)
    refused = client.post("/api/models", json={**GATEWAY, "task": "summarize"})
    assert refused.status_code == 400 and "--local-server-only" in refused.json()["error"]
    server = started(client)
    other_loopback = {"llm_backend": "local", "endpoint": "http://127.0.0.1:9/v1", "model": "example/fake"}
    for body in (GATEWAY, other_loopback):
        assert client.post("/api/models", json={**body, "task": "summarize", "apply_to_all": True}).status_code == 400
        assert client.post("/api/models/check", json=body).status_code == 400
    # The server itself is accepted, and is every task's default.
    mine = {"llm_backend": "local", "endpoint": server["endpoint"], "model": "example/fake", "task": "assistant"}
    assert client.post("/api/models", json=mine).status_code == 200
    assert client.post("/api/local-server/use", json={"apply_to_all": True}).status_code == 200
    # On use: a connection saved past the checks (or for a server since restarted elsewhere) is not used.
    g, owner = client.app.state.mmai.guidelines, client.cookies.get(SESSION_COOKIE)
    g.workspace_settings[owner]["values"]["task_connections"]["llm_decisions"] = dict(GATEWAY)
    assert Connection.for_task(g.task_settings(owner, "llm_decisions")).endpoint == server["endpoint"]
    # The package's builders refuse every other destination too, wherever the app reaches them.
    with pytest.raises(connections.ConnectionRefused):
        connections.connect_remote(SimpleNamespace(remote={}), connections.Connection("claude_databricks", HAIKU))
    with pytest.raises(connections.ConnectionRefused):
        connections.claude_connection("haiku")
    connections.connect_remote(SimpleNamespace(remote={}), g.settings.llm_connection)  # the server itself


def test_without_a_local_server_data_and_models_says_what_turned_it_off(make_client, monkeypatch):
    """--no-local-server on someone's own machine is not a small GPU: the text says it was the flag and how to run
    MedGemma instead; a Space's tier (the environment variable) keeps the GPU explanation."""
    from matchminer_ai.apps.dashboard.settings import local_server_settings

    flag = make_client(local_server_enabled=False, local_server_off="flag").get("/api/local-server").json()
    args = SimpleNamespace(local_server_autostart=None, local_server_only=False, local_server_default=False,
                           llama_server=None, allow_openrouter=False, no_local_server=True)
    found = local_server_settings(args, "synthetic")
    assert (found["local_server_enabled"], found["local_server_off"]) == (False, "flag")
    assert "--no-local-server" in flag["disabled_reason"] and "MedGemma" in flag["disabled_reason"]
    assert "too small" not in flag["disabled_reason"]
    monkeypatch.setenv("MMAI_DASH_LOCAL_SERVER_ENABLED", "false")
    args.no_local_server = False
    assert local_server_settings(args, "synthetic")["local_server_off"] == "environment"
    tier = make_client(local_server_enabled=False, local_server_off="environment").get("/api/local-server").json()
    assert "too small" in tier["disabled_reason"] and "OpenRouter" in tier["disabled_reason"]
    assert "metal" in make_client().get("/api/local-server/gpus").json()


def test_autostart_fits_a_mac_and_explains_a_spec_this_machine_cannot_run(make_client, monkeypatch):
    """No NVIDIA GPU (a Mac): a llama.cpp spec's GPU indices are dropped on Apple silicon (Metal); the site config's
    vLLM spec for GPU 0 fails with what to start instead, not just "GPU 0 is not visible"."""
    from matchminer_ai.apps.dashboard.core.errors import InputError
    from matchminer_ai.llm import local_server as ls

    control = server_client(make_client).app.state.mmai.local_server
    medgemma = {"engine": "llama_cpp", "model": "google/medgemma-2-E4B-it", "gpus": [0]}
    super_ = {"engine": "vllm", "model": "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4", "gpus": [0]}
    monkeypatch.setattr(ls, "metal", lambda: True)
    assert control.for_this_machine(medgemma) == {"engine": "llama_cpp", "model": "google/medgemma-2-E4B-it"}
    assert control.for_this_machine({"model": "google/medgemma-2-E4B-it"}) == {"model": "google/medgemma-2-E4B-it"}
    with pytest.raises(InputError, match="no NVIDIA GPU.*--local-server-autostart google/medgemma-2-E4B-it"):
        control.for_this_machine(super_)
    monkeypatch.setattr(ls, "metal", lambda: False)
    with pytest.raises(InputError, match="--no-local-server"):
        control.for_this_machine(medgemma)


FAKE_LLAMA_SERVER = r'''
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
path = "/models/medgemma-2-E4B-it-UD-Q4_K_XL.gguf"
answers = {"/v1/models": {"data": [{"id": path}]},
           "/props": {"build_info": "b1-test", "model_path": path, "total_slots": 1,
                      "default_generation_settings": {"n_ctx": 65536}, "chat_template": "{% if enable_thinking %}"}}
key = sys.argv[2] if len(sys.argv) > 2 else ""  # a server that wants an API key
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if key and self.headers.get("Authorization") != "Bearer " + key:
            self.send_response(401); self.end_headers(); return
        body = answers.get(self.path)
        self.send_response(200 if body else 404); self.send_header("Content-Type", "application/json")
        self.end_headers(); self.wfile.write(json.dumps(body or {}).encode())
    def log_message(self, *a):
        pass
HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
'''


def run_fake_llama_server(tmp_path, key=""):
    import subprocess

    from matchminer_ai.llm import local_server as ls

    script, port = tmp_path / "fake_llama_server.py", ls.free_port()
    script.write_text(FAKE_LLAMA_SERVER)
    process = subprocess.Popen([sys.executable, str(script), str(port), *([key] if key else [])])
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        try:
            ls.socket.create_connection(("127.0.0.1", port), timeout=1).close()
            break
        except OSError:
            time.sleep(0.05)
    return process, f"127.0.0.1:{port}"


@pytest.fixture
def llama_server(tmp_path):
    """A llama-server the user runs, as far as the app can tell: its /v1/models and /props for MedGemma's GGUF."""
    process, address = run_fake_llama_server(tmp_path)
    yield address
    process.terminate()
    process.wait(10)


@pytest.fixture
def keyed_server(tmp_path):
    """The same, but it answers only requests with its API key (as an Unsloth server does)."""
    key = "sk-local-" + "7" * 24  # fabricated
    process, address = run_fake_llama_server(tmp_path, key)
    yield address, key
    process.terminate()
    process.wait(10)


def test_a_server_the_user_runs_is_probed_for_its_model_context_and_tokenizer(llama_server, monkeypatch):
    from matchminer_ai.llm import local_server as ls

    probe = ls.probe_server(llama_server)
    assert probe["endpoint"] == f"http://{llama_server}/v1" and probe["engine"] == "llama_cpp"
    # The GGUF file names the known model: its served name and tokenizer, so its request profile applies.
    assert probe["name"] == "google/medgemma-2-E4B-it" and probe["tokenizer"] == "google/gemma-4-E4B-it"
    assert (probe["context"], probe["slots"], probe["thinking_switch"]) == (65536, 1, True)
    assert not probe["tokenizer_estimated"]
    # A model the app does not know: the file's stem, and prompt lengths estimated unless a tokenizer is named.
    monkeypatch.setattr(ls, "find_recipe", lambda model: (None, None))
    monkeypatch.setattr(ls, "_recipe_for_file", lambda path: (None, None))
    unknown = ls.probe_server(llama_server)
    assert unknown["name"] == "medgemma-2-E4B-it-UD-Q4_K_XL" and unknown["tokenizer_estimated"]
    assert unknown["tokenizer"] == ls.ESTIMATING_TOKENIZER
    named = ls.probe_server(llama_server, tokenizer="example/tokenizer")
    assert named["tokenizer"] == "example/tokenizer" and not named["tokenizer_estimated"]
    with pytest.raises(ValueError, match="Hugging Face repository"):
        ls.probe_server(llama_server, tokenizer="not a repo")
    with pytest.raises(ValueError, match="No OpenAI-compatible server"):
        ls.probe_server(f"127.0.0.1:{ls.free_port()}")


def test_a_server_the_user_runs_is_the_local_server_until_disconnected(make_client, llama_server, fake_engine):
    """Data and models connects to it (on a loopback dashboard only): every task's default and, with
    --local-server-only, an accepted connection; disconnecting gives the defaults back and leaves it running."""
    client = server_client(make_client, host="127.0.0.1", local_server_only=True)
    view = client.post("/api/local-server/attach", json={"url": llama_server}).json()
    server = view["server"]
    assert server["external"] and server["state"] == "ready" and server["probe"]["context"] == 65536
    endpoint = f"http://{llama_server}/v1"

    def defaults():
        return {(t["llm_backend"], t["endpoint"], t["model"])
                for t in peer(client).get("/api/models").json()["tasks"].values()}

    assert defaults() == {("local", endpoint, "google/medgemma-2-E4B-it")}
    mine = {"llm_backend": "local", "endpoint": endpoint, "model": "google/medgemma-2-E4B-it", "task": "assistant"}
    assert client.post("/api/models", json=mine).status_code == 200
    assert client.post("/api/local-server/start", json={"spec": SPEC}).status_code == 409
    assert client.post("/api/local-server/stop").json()["server"]["state"] == "stopped"
    assert defaults() == {("local", "", "")}
    # A public dashboard (synthetic mode on 0.0.0.0) does not let a visitor point everyone's tasks elsewhere.
    public = server_client(make_client, host="0.0.0.0")
    refused = public.post("/api/local-server/attach", json={"url": llama_server})
    assert refused.status_code == 400 and "--local-server-url" in refused.json()["error"]


def test_the_server_to_use_can_be_named_at_startup(make_client, llama_server):
    from matchminer_ai.apps.dashboard.settings import DashSettings

    client = server_client(make_client, host="0.0.0.0", local_server_url=llama_server)
    control = client.app.state.mmai.local_server
    control.attach(llama_server, from_page=False)  # what __main__ does with --local-server-url
    assert control.server.wait(timeout=30) == "ready" and control.make_default
    with pytest.raises(ValueError, match="cannot be turned off"):
        DashSettings(mode="synthetic", local_server_url=llama_server, local_server_enabled=False)


def test_a_server_that_wants_an_api_key_gets_it_and_no_one_else_does(make_client, keyed_server):
    """Data and models' API key field: the probe, the checks and every LLM request to that server carry the key
    (llm.endpoint_keys), no response shows it, a validation error does not echo it, and disconnecting forgets it."""
    from matchminer_ai.llm import endpoint_keys
    from matchminer_ai.llm import local_server as ls
    from matchminer_ai.llm.remote_inference import connect_to_remote_servers

    address, key = keyed_server
    with pytest.raises(ValueError, match="enter its API key"):
        ls.probe_server(address)
    client = server_client(make_client, host="127.0.0.1", local_server_only=True)
    refused = client.post("/api/local-server/attach", json={"url": address})
    assert refused.status_code == 400 and "API key" in refused.json()["error"]
    bad = client.post("/api/local-server/attach", json={"url": address, "api_key": key, "extra": 1})
    assert bad.status_code == 400 and key not in bad.text
    attached = client.post("/api/local-server/attach", json={"url": address, "api_key": key})
    assert attached.status_code == 200 and key not in attached.text
    server = attached.json()["server"]
    assert server["state"] == "ready" and server["probe"]["api_key"] is True
    endpoint = f"http://{address}/v1"
    assert endpoint_keys.key_for(endpoint) == key and endpoint_keys.key_for(endpoint + "/chat/completions") == key
    assert endpoint_keys.key_for("http://127.0.0.1:9/v1") is None  # to that server alone
    [(openai_client, _)] = connect_to_remote_servers([endpoint])
    assert openai_client.api_key == key
    for view in (client.get("/api/local-server"), client.get("/api/models")):
        assert key not in view.text
    client.post("/api/local-server/stop")
    assert endpoint_keys.key_for(endpoint) is None
