"""The Space's tier, by its GPU's memory: which local model server it runs, if any. entrypoint.sh evaluates the shell
exports this prints (one image serves every Space, whatever its hardware).

- ``super``, 90 GB or more (an RTX PRO 6000): site.yaml's vLLM server with Nemotron 3.5 Super NVFP4 (the full image
  only; the lite image has no vLLM).
- ``bolt``, 40 GB or more (an L40S): Nemotron 3.5 Bolt's GGUF with llama.cpp (its 24 GB file and KV cache, beside
  the decision model and TrialSpace).
- ``medgemma``, 14 GB or more (a T4, an L4): MedGemma 2 E4B's 4-bit GGUF (5 GB) with llama.cpp, beside the decision
  model and TrialSpace (the recipe's context: 128K tokens with about 9 GB free, else 64K).
- ``openrouter``, less or no GPU: no local model server.

Where a local server runs, it is every task's default once ready (site.yaml's ``default``). With site.yaml's ``only``
and ``allow_openrouter`` the one other connection is OpenRouter: with each visitor's own API key, or, where the Space
has the secret ``MMAI_OPENROUTER_HOSTED_KEY`` (site.yaml's ``hosted_openrouter``), the Space's own key for one model.
"""
from __future__ import annotations

import json
import os
import shlex
import sys

SUPER_MIB = 90_000
BOLT_MIB = 40_000
MEDGEMMA_MIB = 14_000  # a T4: 15,360 MiB (torch sees about 14,900)
BOLT = {"engine": "llama_cpp", "model": "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB", "gpus": [0]}
MEDGEMMA = {"engine": "llama_cpp", "model": "google/medgemma-2-E4B-it", "gpus": [0]}


NO_SERVER = {"MMAI_DASH_LOCAL_SERVER_ENABLED": "false"}


def autostart(spec: dict) -> dict[str, str]:
    return {"MMAI_DASH_LOCAL_SERVER_AUTOSTART": json.dumps(spec, separators=(",", ":"))}


def tier(gpu_mib: int, variant: str = "full") -> tuple[str, dict[str, str]]:
    """``(name, environment)`` for a GPU of ``gpu_mib`` MiB (0: none) in the image ``variant``."""
    if gpu_mib >= SUPER_MIB and variant != "lite":
        return "super", {}
    if gpu_mib >= BOLT_MIB:
        return "bolt", autostart(BOLT)
    if gpu_mib >= MEDGEMMA_MIB:
        return "medgemma", autostart(MEDGEMMA)
    return "openrouter", dict(NO_SERVER)


def gpu_mib() -> int:
    """The first GPU's memory in MiB as torch sees it (0 without one). Torch 2.14 is a CUDA 13 build: host driver 580
    or later."""
    try:
        import torch

        available = torch.cuda.is_available()
        print("torch", torch.__version__, "CUDA", torch.version.cuda, "available:", available,
              torch.cuda.get_device_name(0) if available else "", file=sys.stderr)
        return int(torch.cuda.get_device_properties(0).total_memory // 2**20) if available else 0
    except Exception as exc:  # no usable GPU: the smallest tier
        print(f"tier: no GPU ({type(exc).__name__})", file=sys.stderr)
        return 0


def main() -> int:
    memory, variant = gpu_mib(), os.environ.get("MMAI_VARIANT", "full")
    name, environment = tier(memory, variant)
    print(f"tier: {name} (GPU memory {memory} MiB, {variant} image)", file=sys.stderr)
    for key, value in {"MMAI_SPACE_TIER": name, **environment}.items():
        print(f"export {key}={shlex.quote(value)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
