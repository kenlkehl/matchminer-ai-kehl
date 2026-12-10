"""API keys for OpenAI-compatible servers the user runs, held in this process's memory only, per endpoint.

A server the dashboard uses but does not own (``llm.local_server.AttachedServer``: llama-server, vLLM, Unsloth or
another OpenAI-compatible server) may need a key. ``register(endpoint, key)`` keeps it for that endpoint's API base
(``http://host:port/v1``); every OpenAI-compatible request path (``remote_inference``'s per-server clients, the
endpoint pool, the structured client, model discovery and the local server's probe) asks ``key_for(url)`` and sends
the key only to a URL under that base, in the ``Authorization`` header. The key is never written to disk, logged,
put in a configuration, an error or a response; ``forget(endpoint)`` drops it.
"""
from __future__ import annotations

import threading

_keys: dict[str, str] = {}
_lock = threading.Lock()


def _base(url: str) -> str:
    from .remote_inference import normalize_openai_base_url

    return normalize_openai_base_url(str(url or "")).rstrip("/")


def register(endpoint: str, key: str) -> None:
    """Keep ``key`` for ``endpoint`` (``ValueError`` with a fixed text when it is empty or not one line)."""
    key = (key or "").strip()
    if not key or len(key) > 4096 or any(ord(c) < 33 or ord(c) == 127 for c in key):
        raise ValueError("Enter the server's API key as one line of text, without spaces.")
    with _lock:
        _keys[_base(endpoint)] = key


def forget(endpoint: str) -> None:
    with _lock:
        _keys.pop(_base(endpoint), None)


def has_key(endpoint: str) -> bool:
    with _lock:
        return _base(endpoint) in _keys


def key_for(url: str) -> str | None:
    """The key registered for the API base ``url`` is under (the base itself, or a path below it), else None."""
    if not url:
        return None
    target = str(url).rstrip("/")
    with _lock:
        items = list(_keys.items())
    for base, key in items:
        if target == base or target.startswith(base + "/"):
            return key
    return None


__all__ = ["forget", "has_key", "key_for", "register"]
