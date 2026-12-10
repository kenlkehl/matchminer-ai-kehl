"""The Hugging Face Space's site config (deploy/hf_space/space/site.yaml) loads: its Hub references parse, and its
local model server spec is a valid vLLM spec that serves Nemotron 3.5 Super with the package's Super profile."""
from __future__ import annotations

from pathlib import Path

import yaml

SITE = Path(__file__).resolve().parents[3] / "deploy" / "hf_space" / "space" / "site.yaml"


def test_the_space_site_config_and_its_vllm_server(monkeypatch):
    from matchminer_ai.llm import local_server as ls
    from matchminer_ai.site import expand_env, is_hub_ref, parse_hub_ref

    monkeypatch.delenv("MMAI_DATASET_REVISION", raising=False)
    values = expand_env(yaml.safe_load(SITE.read_text()))
    references = []

    def walk(value):
        if isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)
        elif is_hub_ref(value):
            references.append(parse_hub_ref(value))

    walk(values)
    assert references and {r.revision for r in references} == {"main"}  # MMAI_DATASET_REVISION unset: main
    spec = ls.ServerSpec.from_dict(values["dashboard"]["synthetic"]["local_server"]["autostart"])
    argv, _ = ls.build_command(spec, 8000, engine_command=["vllm", "serve"], parent_visible="0")
    joined = " ".join(argv)
    for flag in ("--reasoning-parser nemotron_v3", "--tool-call-parser qwen3_coder", "--language-model-only",
                 "--trust-remote-code", "--enable-prefix-caching", '"method":"mtp"'):
        assert flag in joined
    assert spec.engine == "vllm" and spec.gpu_memory_utilization <= 0.85 and spec.max_model_len >= 200_000
    # The hosted OpenRouter key's block (used only where the Space has the secret): valid, under the free limits.
    from matchminer_ai.apps.dashboard.hosted_openrouter import normalize

    hosted = normalize(values["dashboard"]["synthetic"]["hosted_openrouter"])
    assert hosted["model"].endswith(":free") and hosted["requests_per_minute"] < 20


def test_the_spaces_tier_by_gpu_memory():
    """tier.py: Super with vLLM from 90 GB (site.yaml's autostart; the full image only), Bolt with llama.cpp from
    40 GB, MedGemma 2 E4B with llama.cpp from 14 GB (a T4), else no local server (OpenRouter only)."""
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location("space_tier", SITE.parent / "tier.py")
    tier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tier)

    def started(name_env):
        name, env = name_env
        return name, json.loads(env["MMAI_DASH_LOCAL_SERVER_AUTOSTART"])

    assert tier.tier(97_887) == ("super", {})  # an RTX PRO 6000
    name, bolt = started(tier.tier(46_068))  # an L40S
    assert name == "bolt" and bolt["engine"] == "llama_cpp"
    for memory, variant in ((15_360, "full"), (14_930, "lite"), (23_034, "lite")):  # T4s (torch: ~14,930), an L4
        name, medgemma = started(tier.tier(memory, variant))
        assert name == "medgemma" and medgemma == {"engine": "llama_cpp", "model": "google/medgemma-2-E4B-it",
                                                   "gpus": [0]}
    # The lite image has llama.cpp but no vLLM: Bolt on the largest GPUs.
    assert tier.tier(97_887, "lite")[0] == "bolt"
    for memory in (12_000, 0):
        assert tier.tier(memory) == ("openrouter", {"MMAI_DASH_LOCAL_SERVER_ENABLED": "false"})


def test_publish_gives_the_lite_space_its_card_and_the_lite_image(tmp_path):
    """publish.py stages the same files for every Space; the lite Space's Dockerfile builds MMAI_VARIANT=lite (its
    own llama.cpp stage, on torch's CUDA libraries; no vLLM or FlashInfer) and its README is its own card."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("space_publish", SITE.parents[1] / "publish.py")
    publish = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publish)
    commit = "0" * 40
    for space in publish.SPACES:
        folder = tmp_path / space.replace("/", "--")
        folder.mkdir()
        names = publish.stage(commit, folder, publish.SPACE_CARDS.get(space), publish.SPACE_VARIANTS.get(space, "full"))
        assert {"Dockerfile", "tier.py", "MMAI_COMMIT", "README.md"} <= set(names)
        dockerfile = (folder / "Dockerfile").read_text()
        variant = publish.SPACE_VARIANTS.get(space, "full")
        assert dockerfile.count("ARG MMAI_VARIANT=") == 1 and f"ARG MMAI_VARIANT={variant}\n" in dockerfile
        for stage in ("base-full", "base-lite", "engines-full", "engines-lite", "llama", "llama-lite"):
            assert f" AS {stage}\n" in dockerfile
        lite_stage = dockerfile[dockerfile.index("AS engines-lite"):dockerfile.index("AS engines-full")]
        assert "--from=llama-lite" in lite_stage and "MMAI_LLAMA_SERVER" in lite_stage
        assert "FROM engines-${MMAI_VARIANT} AS runtime" in dockerfile
    lite = (tmp_path / "ksg-dfci--matchminer-ai-1226" / "README.md").read_text()
    assert "OpenRouter with your own API key" in lite
