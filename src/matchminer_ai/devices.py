"""Which torch device the local models (TrialSpace and the decision model) run on.

A ``device`` setting is a torch device string (``cuda``, ``cuda:1``, ``mps``, ``xpu``, ``cpu``) or ``auto``. ``auto``
picks the best accelerator PyTorch can reach: ``cuda`` (NVIDIA, or AMD through ROCm, which PyTorch also calls
``cuda``), else ``mps`` (Apple silicon), else ``xpu`` (Intel GPUs), else ``cpu``. ``auto`` resolves to plain ``cuda``,
the string the presets used before, so resolved settings and the identities built from them are unchanged on CUDA
machines.
"""

from __future__ import annotations

AUTO = "auto"


def resolve_device(device: str | None = AUTO) -> str:
    """``device`` as torch reads it: an explicit device unchanged (stripped), ``auto`` (or empty) the best one here."""
    text = str(device if device is not None else "").strip()
    if text and text.lower() != AUTO:
        return text
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    return "cpu"


def computes_bfloat16(device: str) -> bool:
    """Whether ``device`` computes in bfloat16 natively: CUDA from Ampere on (compute capability 8.0), the CPU, Intel
    GPUs, and Apple silicon from macOS 14 on (earlier macOS versions refuse bfloat16 tensors on ``mps``)."""
    import torch

    target = torch.device(resolve_device(device))
    if target.type == "cuda":
        if not torch.cuda.is_available():
            return True  # loading fails there anyway, with CUDA's own message
        return torch.cuda.get_device_capability(target)[0] >= 8
    if target.type == "mps":
        try:
            torch.zeros(1, dtype=torch.bfloat16, device=target)
        except (RuntimeError, TypeError):
            return False
    return True


def empty_cache() -> None:
    """Return cached accelerator memory to the system (CUDA, Apple silicon or Intel GPUs), where there is any."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    backend = getattr(getattr(torch, "backends", None), "mps", None)
    if backend is not None and backend.is_available() and getattr(torch, "mps", None) is not None:
        torch.mps.empty_cache()
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        xpu.empty_cache()


__all__ = ["AUTO", "computes_bfloat16", "empty_cache", "resolve_device"]
