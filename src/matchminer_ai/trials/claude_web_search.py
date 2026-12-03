"""General-web search for the GoodOption catalog through Claude's web search tool on the Databricks gateway.

Anonymous search through ddgs was the catalog's only general-web provider. From camus (2026-11 and 12) only Yahoo
answered, mostly with pages unrelated to a multi-word query, and under a full build's load it refused 96% of
searches. This provider sends each research query to Claude (Haiku 5.5 by default) with the server-side web search
tool. Claude turns the query, which is written for a literature database, into a web search, and the result pages'
URLs and titles come back. :class:`~matchminer_ai.trials.drug_research.GeneralWebEvidenceSource` then downloads each
page itself, as it does for any provider.

- **Data sent:** the query only: drug or class names, a facet's topic words, and sometimes a disease. The catalog is
  built patient-free.
- **Tool:** ``web_search_20250305``. The gateway's HIPAA configuration refuses the dynamic-filtering version (it
  needs code execution) and web fetch (tested 2026-12-03). The result pages' text reaches the client only encrypted,
  which is why the pages are downloaded here.
- **Cost:** every search is billed, and the result pages Claude reads count as input tokens (about 23,000 per search
  on Haiku 5.5). ``max_searches`` caps a provider's searches; ``usage`` counts requests, searches and tokens.
- **Log:** with ``MMAI_GATEWAY_REQUEST_LOG`` set, each request appends a line of counts and times, never text.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any

WEB_SEARCH_TOOL = "web_search_20250305"

INSTRUCTIONS = (
    "You find web pages for an evidence catalog of cancer drugs. The user message is a research query written for "
    "a literature database: names joined with OR, sometimes a disease in quotes, then topic words. Search the web "
    "for that subject and topic with a short natural query: the main drug or class name, the disease if the query "
    "gives one, and the topic. Aim for pages with substantive content, such as prescribing information, regulatory "
    "and cancer-agency pages, guidelines, trial publications and reviews. Use at most {searches} search(es), then "
    "reply with the single word: done."
)


class WebSearchBudgetExhausted(RuntimeError):
    """The provider has used its ``max_searches``."""


class ClaudeWebSearchProvider:
    """A ``GeneralWebProvider`` that searches with Claude's web search tool through the Databricks gateway.

    ``model`` is a model the site config's ``databricks.endpoints`` names (haiku, sonnet, opus) or a full endpoint
    name. ``searches_per_query`` is the tool's ``max_uses`` for each query. ``client`` replaces the gateway client
    (for tests). Thread-safe: the catalog calls ``search`` from worker threads.
    """

    name = "claude"

    def __init__(
        self,
        model: str = "haiku",
        *,
        searches_per_query: int = 1,
        max_searches: int | None = None,
        timeout: float = 180.0,
        client: Any = None,
    ) -> None:
        if searches_per_query < 1:
            raise ValueError("searches_per_query must be at least 1.")
        if client is None:
            from matchminer_ai.llm.anthropic_messages import gateway_client
            from matchminer_ai.llm.connections import claude_connection, databricks_profile

            connection = claude_connection(model)
            self.model = connection.model
            client = gateway_client(connection.endpoint, databricks_profile()).with_options(timeout=timeout)
        else:
            self.model = model
        self._client = client
        self.searches_per_query = searches_per_query
        self.max_searches = max_searches
        self._lock = threading.Lock()
        self._reserved = 0
        self.usage = {"requests": 0, "failed_requests": 0, "searches": 0, "input_tokens": 0, "output_tokens": 0}

    def _reserve(self) -> None:
        with self._lock:
            if self.max_searches is not None and self._reserved + self.searches_per_query > self.max_searches:
                raise WebSearchBudgetExhausted(f"The web search budget of {self.max_searches} searches is used up.")
            self._reserved += self.searches_per_query

    def search(self, query: str, *, max_results: int) -> Sequence[Mapping[str, Any]]:
        """Title/href mappings of the result pages of the searches Claude runs for ``query``."""
        import anthropic

        from matchminer_ai.llm.anthropic_messages import log_event

        self._reserve()
        started = time.monotonic()
        try:
            message = self._client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=INSTRUCTIONS.format(searches=self.searches_per_query),
                messages=[{"role": "user", "content": f"Research query: {query}"}],
                tools=[{"type": WEB_SEARCH_TOOL, "name": "web_search", "max_uses": self.searches_per_query}],
                thinking={"type": "disabled"},
                output_config={"effort": "low"},
            )
        except anthropic.APIStatusError as exc:
            # Provider bodies are dropped, as elsewhere in the package.
            self._count(failed=True)
            log_event("claude_web_search", status=exc.status_code, seconds=round(time.monotonic() - started, 2))
            raise RuntimeError(f"Gateway HTTP {exc.status_code}") from None
        except anthropic.APIConnectionError as exc:
            self._count(failed=True)
            raise RuntimeError(f"Gateway request failed: {type(exc).__name__}") from None
        except Exception:
            # Such as an expired Databricks login, whose message is a fixed login hint.
            self._count(failed=True)
            raise
        hits, searches, error = read_search_results(message)
        usage = getattr(message, "usage", None)
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        # A tool error after a search that returned pages (such as max_uses_exceeded, when Claude tries one search
        # too many) still answered the query.
        self._count(searches=searches, input_tokens=input_tokens, output_tokens=output_tokens,
                    failed=bool(error) and not hits)
        log_event(
            "claude_web_search", status=200, stop_reason=getattr(message, "stop_reason", None), searches=searches,
            results=len(hits), input_tokens=input_tokens, output_tokens=output_tokens,
            seconds=round(time.monotonic() - started, 2), error=error or None,
        )
        if error and not hits:
            raise RuntimeError(f"Web search error: {error}")
        return hits[: max(0, max_results)]

    def _count(self, *, searches: int = 0, input_tokens: int = 0, output_tokens: int = 0, failed: bool = False) -> None:
        with self._lock:
            self.usage["requests"] += 1
            self.usage["failed_requests"] += failed
            self.usage["searches"] += searches
            self.usage["input_tokens"] += input_tokens
            self.usage["output_tokens"] += output_tokens
            # Release what the reservation held beyond the searches actually run.
            self._reserved -= self.searches_per_query - min(searches, self.searches_per_query)


def read_search_results(message: Any) -> tuple[list[dict[str, Any]], int, str]:
    """``(hits, searches, error)`` of one response: each result page once, in order, with the query that found it.

    ``searches`` counts the searches billed (``usage.server_tool_use``, else the result blocks); ``error`` is the
    tool's error code when a search failed.
    """
    hits: list[dict[str, Any]] = []
    seen: set[str] = set()
    queries: dict[str, str] = {}
    error = ""
    blocks = 0
    for block in getattr(message, "content", None) or []:
        kind = getattr(block, "type", None)
        if kind == "server_tool_use":
            queries[str(getattr(block, "id", ""))] = str((getattr(block, "input", None) or {}).get("query") or "")
        elif kind == "web_search_tool_result":
            blocks += 1
            content = getattr(block, "content", None)
            if not isinstance(content, list):
                error = str(getattr(content, "error_code", None) or "unknown")
                continue
            search_query = queries.get(str(getattr(block, "tool_use_id", "")), "")
            for result in content:
                url = str(getattr(result, "url", "") or "").strip()
                if not url or url in seen:
                    continue
                seen.add(url)
                hits.append({
                    "href": url,
                    "title": str(getattr(result, "title", "") or ""),
                    "page_age": getattr(result, "page_age", None),
                    "search_query": search_query,
                })
    server_use = getattr(getattr(message, "usage", None), "server_tool_use", None)
    searches = int(getattr(server_use, "web_search_requests", 0) or 0) or blocks
    return hits, searches, error


__all__ = ["ClaudeWebSearchProvider", "WEB_SEARCH_TOOL", "WebSearchBudgetExhausted", "read_search_results"]
