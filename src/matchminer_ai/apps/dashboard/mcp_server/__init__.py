"""Connect your own LLM: the dashboard's MCP server (Model Context Protocol, Streamable HTTP at ``/mcp``).

Clients such as Claude Code or ChatGPT bring their own model and use the app's tools, as the Assistant tab does with
the app's model:

- **Server-side tools** (``service``): the Assistant's read-only tools (TrialSpace retrieval, the decision model,
  structured-record screening on cached queries, lookups) and Clinical trial management's changes through the same
  service as its routes.
- **Prompt tools** (``prompts``): what the app would ask an LLM (LLM decision checks, per-criterion LLM checks,
  structured extraction of a patient's notes, criteria classification), returned as the package's own prompt messages
  and JSON schema for the client's model to answer. The server never sends an LLM request, and nothing is posted back.

**Modes** (``settings.DashSettings.mcp``): served by default in synthetic mode (``--no-mcp`` turns it off); in real
mode only on an explicit choice (``--mcp``, ``MMAI_DASH_MCP=true`` or the site config's ``dashboard.real.mcp``), still
on loopback only and behind the access token (``Authorization: Bearer``). Real-mode tool results carry patient data
(PHI) to whatever model the client uses.

``endpoint`` imports the MCP SDK; this package's router (``/api/mcp``, for Data and models) does not.
"""
from __future__ import annotations

from fastapi import APIRouter

PATH = "/mcp"


def router(state, endpoint=None) -> APIRouter:
    """``GET /api/mcp``: whether this dashboard serves MCP, where, and what a client needs."""
    api = APIRouter()

    @api.get("/api/mcp")
    def describe():
        settings = state.settings
        enabled = endpoint is not None
        off = None if enabled else (
            f"turned off ({settings.mcp_choice})" if getattr(settings, "mcp_choice", None) else
            "off by default in real mode (start the dashboard with --mcp)" if settings.real else "turned off")
        return {"enabled": enabled, "path": PATH, "mode": settings.mode, "token_required": bool(settings.require_token),
                "off_reason": off, "tools": endpoint.tool_names() if enabled else [],
                "phi": bool(settings.real)}

    return api


__all__ = ["PATH", "router"]
