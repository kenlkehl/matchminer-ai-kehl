"""General-web search for the GoodOption catalog over a curated list of sites, with Vertex AI Search.

Vertex AI Search (Discovery Engine; Google now calls it Agent Search) searches the public websites a data store lists
(basic website search: Google's own index, no domain verification) and answers with plain results: link, title and
snippet. :class:`~matchminer_ai.trials.drug_research.GeneralWebEvidenceSource` then downloads each page itself, as for
any provider. Unlike a model-run search, the result list can be stored and published like any search result, and a
query costs a flat fee (website search needs the Enterprise edition: about $4 per 1,000 after a monthly free
allowance; 2026-12 figures).

- **Sites:** :data:`DEFAULT_SITES`, chosen from the domains Claude's web search returned for 20 catalog drugs on
  2026-12-03 (regulatory labels, drug monographs, NCI and NLM pages, journals, oncology news) plus their peers. Pages
  elsewhere are never found, so a drug documented only on, say, its sponsor's site gets no general-web evidence.
- **Queries:** written here (:meth:`VertexSiteSearchProvider.build_query`) in plain words: the drug's name, the
  disease when the query has one, and a short phrase for the facet. The literature-style boolean queries the other
  sources get suit a web index poorly.
- **Setup:** :func:`setup_site_search` (or ``python -m matchminer_ai.trials.vertex_site_search setup --project P``)
  creates the data store, its sites and the search app once, with the caller's Google credentials (ADC).
- **Data sent:** the query only (drug or class names, a disease, topic words); the catalog is built patient-free.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

API = "https://discoveryengine.googleapis.com/v1"
DEFAULT_DATA_STORE = "mmai-drug-sites"
DEFAULT_ENGINE = "mmai-drug-sites"
DEFAULT_LOCATION = "global"

#: Sites searched, as Vertex AI Search URL patterns.
DEFAULT_SITES: tuple[str, ...] = (
    # Regulators and labels
    "*.fda.gov/*", "dailymed.nlm.nih.gov/*", "www.ema.europa.eu/*",
    # NCI, NLM and trial records (protocol and results documents live on cdn.clinicaltrials.gov)
    "*.cancer.gov/*", "pmc.ncbi.nlm.nih.gov/*", "www.ncbi.nlm.nih.gov/*", "medlineplus.gov/*", "*.clinicaltrials.gov/*",
    # Drug monographs and references
    "www.bccancer.bc.ca/*", "www.cancercareontario.ca/*", "www.eviq.org.au/*", "www.drugs.com/*", "*.medscape.com/*",
    "chemocare.com/*", "www.oncolink.org/*", "go.drugbank.com/*", "synapse.patsnap.com/*", "www.mycancergenome.org/*",
    # Societies and their journals
    "*.asco.org/*", "ascopubs.org/*", "www.ascopost.com/*", "www.esmo.org/*", "www.annalsofoncology.org/*",
    "www.aacr.org/*", "aacrjournals.org/*", "ashpublications.org/*",
    # Journals and publishers
    "www.nejm.org/*", "www.thelancet.com/*", "jamanetwork.com/*", "www.nature.com/*", "link.springer.com/*",
    "www.sciencedirect.com/*", "onlinelibrary.wiley.com/*", "www.frontiersin.org/*", "www.mdpi.com/*",
    "academic.oup.com/*", "*.bmj.com/*", "www.cell.com/*", "*.biomedcentral.com/*", "www.tandfonline.com/*",
    "karger.com/*", "journals.lww.com/*", "www.oncotarget.com/*",
    # Oncology news, patient organizations and company announcements of trial results
    "www.onclive.com/*", "www.targetedonc.com/*", "www.cancernetwork.com/*", "www.urotoday.com/*", "www.cancer.org/*",
    "www.prnewswire.com/*", "www.globenewswire.com/*",
)

#: A few plain words per facet for a web index (the literature sources get the long boolean form).
FACET_WORDS = {
    "mechanism_targets": "mechanism of action target",
    "efficacy_by_tumor": "clinical trial efficacy",
    "biomarker_prevalence": "biomarker expression prevalence",
    "biomarker_directed_efficacy": "biomarker selected response",
    "safety": "adverse events prescribing information",
}
ROUND_WORDS = ("", "review", "phase 2 phase 3 results")


class WebSearchBudgetExhausted(RuntimeError):
    """The provider has used its ``max_searches``."""


def _session(project: str):
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    session = AuthorizedSession(credentials)
    # User credentials bill API quota to a project only when one is named.
    session.headers["x-goog-user-project"] = project
    return session


def _collection(project: str, location: str) -> str:
    return f"{API}/projects/{project}/locations/{location}/collections/default_collection"


def _wait(session, operation: Mapping[str, Any], *, timeout: float = 900.0) -> Mapping[str, Any]:
    """Follow a long-running operation until it is done; raise on its error."""
    started = time.monotonic()
    while not operation.get("done"):
        if time.monotonic() - started > timeout:
            raise TimeoutError(f"Operation {operation.get('name')} did not finish in {timeout:.0f} s.")
        time.sleep(5)
        response = session.get(f"{API}/{operation['name']}", timeout=60)
        response.raise_for_status()
        operation = response.json()
    if operation.get("error"):
        raise RuntimeError(f"Operation {operation.get('name')} failed: {operation['error']}")
    return operation


def setup_site_search(
    project: str,
    *,
    data_store: str = DEFAULT_DATA_STORE,
    engine: str = DEFAULT_ENGINE,
    sites: Iterable[str] = DEFAULT_SITES,
    location: str = DEFAULT_LOCATION,
    tier: str = "SEARCH_TIER_ENTERPRISE",
    session: Any = None,
) -> dict[str, Any]:
    """Create (or complete) a public-website data store with ``sites`` and a search app over it; idempotent.

    Returns ``{"data_store", "engine", "sites_added", "tier"}``. Sites already present are left alone, and none
    are removed. Website search needs the Enterprise tier (a Standard app refuses it), so an existing app is moved to
    ``tier``.
    """
    session = session or _session(project)
    base = _collection(project, location)
    store_name = f"{base}/dataStores/{data_store}"
    if session.get(store_name, timeout=60).status_code == 404:
        response = session.post(
            f"{base}/dataStores", params={"dataStoreId": data_store}, timeout=60,
            json={"displayName": "MatchMiner-AI drug evidence sites", "industryVertical": "GENERIC",
                  "solutionTypes": ["SOLUTION_TYPE_SEARCH"], "contentConfig": "PUBLIC_WEBSITE"})
        response.raise_for_status()
        _wait(session, response.json())
    targets = f"{store_name}/siteSearchEngine/targetSites"
    present: set[str] = set()
    page_token = ""
    while True:
        response = session.get(targets, params={"pageSize": 1000, "pageToken": page_token}, timeout=60)
        response.raise_for_status()
        listing = response.json()
        present |= {item.get("providedUriPattern", "") for item in listing.get("targetSites", [])}
        page_token = listing.get("nextPageToken", "")
        if not page_token:
            break
    wanted = [site for site in dict.fromkeys(sites) if site not in present]
    added = 0
    for site in wanted:
        response = session.post(targets, timeout=60, json={"providedUriPattern": site, "type": "INCLUDE"})
        if response.status_code == 409:  # listed a moment ago by another call, or not yet in the listing
            continue
        if response.status_code != 200:
            raise RuntimeError(f"Adding the site {site!r} failed: HTTP {response.status_code} {response.text[:300]}")
        _wait(session, response.json())
        added += 1
    engine_name = f"{base}/engines/{engine}"
    existing = session.get(engine_name, timeout=60)
    if existing.ok and (existing.json().get("searchEngineConfig") or {}).get("searchTier") != tier:
        response = session.patch(engine_name, params={"updateMask": "searchEngineConfig.searchTier"}, timeout=60,
                                 json={"searchEngineConfig": {"searchTier": tier}})
        response.raise_for_status()
    if existing.status_code == 404:
        response = session.post(
            f"{base}/engines", params={"engineId": engine}, timeout=60,
            json={"displayName": "MatchMiner-AI drug evidence search", "solutionType": "SOLUTION_TYPE_SEARCH",
                  "industryVertical": "GENERIC", "dataStoreIds": [data_store],
                  "searchEngineConfig": {"searchTier": tier}})
        response.raise_for_status()
        _wait(session, response.json())
    return {"data_store": store_name.removeprefix(f"{API}/"), "engine": engine_name.removeprefix(f"{API}/"),
            "sites_added": added, "tier": tier}


def check_site_search(
    project: str, *, engine: str = DEFAULT_ENGINE, location: str = DEFAULT_LOCATION, session: Any = None
) -> str:
    """Why the search app cannot serve website search ("" when it can): missing, or not on the Enterprise tier."""
    try:
        session = session or _session(project)
        response = session.get(f"{_collection(project, location)}/engines/{engine}", timeout=60)
    except Exception as exc:  # noqa: BLE001 - reported to the caller as a reason.
        return f"Google credentials or network failed ({type(exc).__name__})."
    if response.status_code == 404:
        return f"No search app {engine!r} in {project}; run python -m matchminer_ai.trials.vertex_site_search setup."
    if response.status_code != 200:
        return f"Reading the search app failed (HTTP {response.status_code})."
    tier = (response.json().get("searchEngineConfig") or {}).get("searchTier")
    if tier != "SEARCH_TIER_ENTERPRISE":
        return f"The search app is on {tier}; website search needs SEARCH_TIER_ENTERPRISE (rerun setup)."
    return ""


class VertexSiteSearchProvider:
    """A ``GeneralWebProvider`` over a Vertex AI Search app (see :func:`setup_site_search`).

    ``max_searches`` caps the provider's searches; ``usage`` counts them. Thread-safe: the catalog calls ``search``
    from worker threads. ``session`` replaces the Google session (for tests).
    """

    name = "vertex_search"

    def __init__(
        self,
        project: str,
        *,
        engine: str = DEFAULT_ENGINE,
        location: str = DEFAULT_LOCATION,
        max_searches: int | None = None,
        timeout: float = 60.0,
        session: Any = None,
    ) -> None:
        self.url = f"{_collection(project, location)}/engines/{engine}/servingConfigs/default_search:search"
        self.project = project
        self._shared_session = session
        # requests sessions are not thread-safe: each worker thread gets its own.
        self._local = threading.local()
        self.max_searches = max_searches
        self.timeout = timeout
        self._lock = threading.Lock()
        self.usage = {"searches": 0, "failed": 0, "results": 0}

    def build_query(self, subject: Any, facet: str, *, round_index: int) -> str:
        """Plain words for the web index: the subject's name, its disease if any, and the facet."""
        name = next((value for value in subject.names if value), "")
        words = [name, getattr(subject, "indication", "") or "", FACET_WORDS.get(facet, ""),
                 ROUND_WORDS[min(max(round_index, 0), len(ROUND_WORDS) - 1)]]
        return " ".join(word for word in words if word).strip()

    def search(self, query: str, *, max_results: int) -> Sequence[Mapping[str, Any]]:
        """Title/href/body mappings of the top results for ``query``."""
        with self._lock:
            if self.max_searches is not None and self.usage["searches"] >= self.max_searches:
                raise WebSearchBudgetExhausted(f"The web search budget of {self.max_searches} searches is used up.")
            self.usage["searches"] += 1
        session = self._shared_session
        if session is None:
            session = getattr(self._local, "session", None)
            if session is None:
                session = self._local.session = _session(self.project)
        response = session.post(self.url, timeout=self.timeout, json={
            "query": query,
            "pageSize": max(1, min(int(max_results), 25)),
            "queryExpansionSpec": {"condition": "AUTO"},
            "spellCorrectionSpec": {"mode": "AUTO"},
            "contentSearchSpec": {"snippetSpec": {"returnSnippet": True}},
        })
        if response.status_code != 200:
            with self._lock:
                self.usage["failed"] += 1
            # Google's error messages can quote the request; keep the HTTP status and Google's status code only.
            try:
                code = str((response.json().get("error") or {}).get("status") or "")
            except ValueError:
                code = ""
            raise RuntimeError(f"Vertex AI Search HTTP {response.status_code} {code}".strip())
        hits = read_search_results(response.json())
        with self._lock:
            self.usage["results"] += len(hits)
        return hits[: max(0, max_results)]


def read_search_results(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each result's link, title and first snippet, once per link, in rank order."""
    hits: list[dict[str, Any]] = []
    seen: set[str] = set()
    for result in payload.get("results", []) or []:
        data = ((result.get("document") or {}).get("derivedStructData")) or {}
        url = str(data.get("link") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        snippets = [str(item.get("snippet") or "") for item in data.get("snippets", []) or [] if isinstance(item, dict)]
        hits.append({"href": url, "title": str(data.get("title") or ""), "body": next(iter(snippets), "")})
    return hits


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Set up the GoodOption catalog's Vertex AI Search app.")
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("setup", help="Create the data store, its sites and the search app (idempotent).")
    setup.add_argument("--project", required=True)
    setup.add_argument("--data-store", default=DEFAULT_DATA_STORE)
    setup.add_argument("--engine", default=DEFAULT_ENGINE)
    setup.add_argument("--location", default=DEFAULT_LOCATION)
    setup.add_argument("--sites-file", default="", help="One URL pattern per line; default: DEFAULT_SITES.")
    setup.add_argument("--tier", default="SEARCH_TIER_ENTERPRISE")
    args = parser.parse_args(argv)
    sites = DEFAULT_SITES
    if args.sites_file:
        with open(args.sites_file, encoding="utf-8") as handle:
            sites = tuple(line.split("#", 1)[0].strip() for line in handle if line.split("#", 1)[0].strip())
    print(json.dumps(setup_site_search(args.project, data_store=args.data_store, engine=args.engine, sites=sites,
                                       location=args.location, tier=args.tier), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_SITES", "FACET_WORDS", "VertexSiteSearchProvider", "WebSearchBudgetExhausted", "check_site_search",
    "read_search_results", "setup_site_search",
]
