"""The guideline settings' defaults and mode sides, and the app's mode reaching them."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from matchminer_ai.apps.dashboard.guidelines.settings import Settings


@pytest.mark.parametrize("available, expected", [(True, "cuda"), (False, "cpu")])
def test_automatic_device_reaches_both_local_models(monkeypatch, available, expected):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available)))
    config = SimpleNamespace(embedding={}, raw={"decision_model": {}}, remote={}, patient={"remote": {}})
    monkeypatch.setitem(sys.modules, "matchminer_ai", SimpleNamespace(load_default_preset=lambda: config))
    settings = Settings(llm_backend="local")
    resolved = settings.inference_config()
    assert settings.device == expected
    assert resolved.embedding["device"] == expected
    assert resolved.raw["decision_model"]["device"] == expected
    assert resolved.raw["workup_decision_model"]["device"] == expected
    assert resolved.raw["workup_note_decision_model"]["device"] == expected
    assert resolved.raw["treatment_check_decision_model"]["device"] == expected


def test_site_config_moves_or_turns_off_the_workup_decision_model(monkeypatch):
    def resolved(settings):
        config = SimpleNamespace(embedding={}, raw={"decision_model": {}}, remote={}, patient={"remote": {}})
        monkeypatch.setitem(sys.modules, "matchminer_ai", SimpleNamespace(load_default_preset=lambda: config))
        return settings.inference_config().raw["workup_decision_model"]

    moved = Settings(llm_backend="local", device="cuda:2",
                     workup_decision_model={"device": "cuda:3", "token_budget": 16384})
    assert moved.workup_decision_enabled
    assert resolved(moved) == {"device": "cuda:3", "token_budget": 16384}
    off = Settings(llm_backend="local", device="cpu", workup_decision_model={"enabled": False})
    assert not off.workup_decision_enabled
    assert resolved(off) == {"device": "cpu"}


def test_site_config_turns_off_or_adapts_the_note_by_note_decision_model(tmp_path, site_config):
    """dashboard.<mode>.workup_note_decision_model: read by parse_settings and carried to the guideline settings,
    where its keys override the preset's section (on the decision model's device unless named) and ``enabled:
    false`` turns the method off, independently of the other decision-model check."""
    from matchminer_ai.apps.dashboard.settings import guideline_settings, parse_settings

    base = ["--mode", "synthetic", "--store-dir", str(tmp_path / "store"), "--device", "cpu"]
    assert guideline_settings(parse_settings(base)).workup_note_decision_enabled  # on without the key
    original = site_config.read_text()
    site_config.write_text(original.replace("dashboard:\n", "dashboard:\n  synthetic:\n    workup_note_decision_model:\n"
                                            "      enabled: false\n      cutoffs: {done: 0.7, not_done: 0.3}\n", 1))
    dash = parse_settings(base)
    assert dash.workup_note_decision_model == {"enabled": False, "cutoffs": {"done": 0.7, "not_done": 0.3}}
    settings = guideline_settings(dash)
    assert not settings.workup_note_decision_enabled and settings.workup_decision_enabled
    section = settings.inference_config().raw["workup_note_decision_model"]
    assert section["device"] == "cpu" and section["cutoffs"] == {"done": 0.7, "not_done": 0.3}
    assert "enabled" not in section
    moved = Settings(llm_backend="local", device="cpu", workup_note_decision_model={"device": "cuda:3"})
    assert moved.inference_config().raw["workup_note_decision_model"]["device"] == "cuda:3"
    site_config.write_text(original.replace("dashboard:\n", "dashboard:\n  synthetic:\n    workup_note_decision_model: "
                                            "true\n", 1))
    with pytest.raises(SystemExit, match="must be a mapping"):
        parse_settings(base)


def test_site_config_turns_off_or_adapts_the_treatment_check_decision_model(tmp_path, site_config):
    """dashboard.<mode>.treatment_check_decision_model: carried to the guideline settings like the workup decision
    models' keys (on the decision model's device unless named; ``enabled: false`` turns it off alone)."""
    from matchminer_ai.apps.dashboard.settings import guideline_settings, parse_settings

    base = ["--mode", "synthetic", "--store-dir", str(tmp_path / "store"), "--device", "cpu"]
    assert guideline_settings(parse_settings(base)).treatment_check_decision_enabled  # on without the key
    site_config.write_text(site_config.read_text().replace(
        "dashboard:\n", "dashboard:\n  synthetic:\n    treatment_check_decision_model:\n      enabled: false\n"
        "      cutoffs: {same: 0.6}\n", 1))
    settings = guideline_settings(parse_settings(base))
    assert not settings.treatment_check_decision_enabled and settings.workup_note_decision_enabled
    section = settings.inference_config().raw["treatment_check_decision_model"]
    assert section["device"] == "cpu" and section["cutoffs"] == {"same": 0.6} and "enabled" not in section
    assert section["adapter"] == "ksg-dfci/MatchEval-TreatmentCheck-LoRA-1226"  # the preset's, kept
    moved = Settings(llm_backend="local", device="cpu", treatment_check_decision_model={"device": "cuda:3"})
    assert moved.inference_config().raw["treatment_check_decision_model"]["device"] == "cuda:3"


def test_note_llm_config_uses_the_concordance_connection_with_more_requests_in_flight():
    """The note-by-note LLM check's section on the settings' own connection, 16 requests in flight (its requests are
    many and small); the other LLM tasks keep their one."""
    from matchminer_ai.apps.dashboard.core.errors import InputError

    settings = Settings(llm_backend="local", endpoint="http://concordance.invalid/v1", model="Qwen/Qwen3.5-4B",
                        tokenizer="Qwen/Qwen3.5-4B", device="cpu")
    config = settings.workup_note_llm_config()
    section = config.raw["workup_note_llm"]
    assert config.remote["server_urls"] == ["http://concordance.invalid/v1"]
    assert section["remote"]["model_name"] == "Qwen/Qwen3.5-4B"
    assert section["max_concurrent_requests"] == config.remote["max_concurrent_requests"] == 16
    assert settings.inference_config().remote["max_concurrent_requests"] == 1
    with pytest.raises(InputError):  # no endpoint (--local-server-only before its server is ready)
        Settings(llm_backend="local", endpoint="", device="cpu").workup_note_llm_config()


@pytest.mark.parametrize("requested", ["cpu", "cuda:1"])
def test_explicit_device_does_not_probe_or_override_choice(monkeypatch, requested):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert Settings(device=requested).device == requested


def test_each_mode_keeps_its_own_cache_and_extraction_records(tmp_path):
    from matchminer_ai.apps.dashboard.guidelines import settings

    no_phi_cache, phi_cache = settings.data_path(settings.NO_PHI_CACHE), settings.data_path(settings.PHI_CACHE)
    synthetic, real = Settings(device="cpu"), Settings(phi=True, device="cpu")
    assert synthetic.mode == "synthetic" and real.mode == "real"
    assert synthetic.cache == no_phi_cache and "no_phi" in no_phi_cache.parts
    assert real.cache == phi_cache and "phi" in phi_cache.parts
    assert real.inference_config().model_metadata_cache_dir == str(phi_cache)
    assert "no_phi" in synthetic.extraction_records.parts and "phi" in real.extraction_records.parts
    assert Settings(cache=tmp_path / "data/no_phi/cache").cache == tmp_path / "data/no_phi/cache"
    with pytest.raises(ValueError, match="no_phi"):
        Settings(phi=True, cache=tmp_path / "data/no_phi/cache")
    assert Settings(phi=True, cache=tmp_path / "data/phi/cache").cache == tmp_path / "data/phi/cache"
    with pytest.raises(ValueError, match="phi folder"):
        Settings(cache=tmp_path / "data/phi/cache")
    records = tmp_path / "data/no_phi/records"
    assert Settings(extraction_records=records).extraction_records == records
    with pytest.raises(ValueError, match="no_phi"):
        Settings(phi=True, cache=tmp_path / "phi/cache", extraction_records=records)
    with pytest.raises(ValueError, match="phi folder"):
        Settings(extraction_records=tmp_path / "data/phi/records")


@pytest.mark.parametrize("mode", ["synthetic", "real"])
def test_the_apps_mode_sets_the_guideline_side(make_client, mode):
    client = make_client(mode=mode)
    guidelines = client.app.state.mmai.guidelines
    assert guidelines.settings.mode == mode and guidelines.settings.device == "cpu"
    config = client.get("/api/models").json()
    # Synthetic example notes are offered in synthetic mode only.
    assert bool(config["synthetic_note_sources"]) is (mode == "synthetic")
    if mode == "real":
        assert client.get("/api/patient/synthetic-notes").status_code == 400
    # Real patient databases and population caches exist in real mode only.
    defaults = client.get("/api/population").json()["defaults"]
    assert set(defaults) == {"size", "seed", "extraction_records",
                             *(("database", "cache") if mode == "real" else ("split",))}
    for path in ("/api/population/databases", "/api/population/database", "/api/population/cache"):
        assert (client.get(path).status_code == 404) is (mode == "synthetic"), path
    if mode == "synthetic":
        assert "phi" not in Path(defaults["extraction_records"]).parts
        rejected = client.post("/api/population/sample", json={"size": 1, "seed": 1, "database": "/fabricated.duckdb"})
        assert rejected.status_code == 422
