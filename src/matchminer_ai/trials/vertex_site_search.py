"""General-web search for the GoodOption catalog over curated sites, with Vertex AI Search.

Vertex AI Search (Discovery Engine; Google now calls it Agent Search) searches the public websites a data store lists
(basic website search: Google's own index, no domain verification) and answers with plain results: link, title and
snippet. :class:`~matchminer_ai.trials.drug_research.GeneralWebEvidenceSource` then downloads each page itself, as for
any provider. Unlike a model-run search, the result list can be stored and published like any search result, and a
query costs a flat fee (website search needs the Enterprise edition: about $4 per 1,000 after a monthly free
allowance; 2026-12 figures).

- **Sites and apps:** :data:`DEFAULT_APPS`, the package's ``presets/vertex_drug_sites.yaml``. A basic website data store
  holds at most 50 sites, and one app cannot blend several, so the sites are split into apps (one data store and one
  search app each) that back each other up (:attr:`SiteSearchApp.after`): the core app (labels, NCI and NLM,
  monographs, societies, journals) answers every query; the news app (meeting abstracts, oncology and biotech news,
  newswires, filings) is searched too when fewer than two of the core app's pages name the drug, and the sponsor app
  (oncology companies' sites) when core and news together still have fewer. Pages elsewhere are never found.
- **Reproducible:** a build checks that each app holds exactly its sites (:meth:`VertexSiteSearchProvider.check`) and
  records them in its checkpoint fingerprint (:meth:`VertexSiteSearchProvider.fingerprint`).
- **Queries:** written here (:meth:`VertexSiteSearchProvider.build_query`) in plain words: the drug's name, the
  disease when the query has one, and a short phrase for the facet. The literature-style boolean queries the other
  sources get suit a web index poorly.
- **Setup:** ``python -m matchminer_ai.trials.vertex_site_search setup --project P --prune`` (:func:`setup_site_search`
  per app) creates each app's data store, sites and search app, or brings them up to date, with the caller's Google
  credentials (ADC); ``... check --project P`` compares the apps' sites with the list.
- **Pacing:** the providers of one project share one request rate (default 240 a minute; Google's quota is 300 search
  requests a minute per project and location) and one search budget (``max_searches``).
- **Data sent:** the query only (drug or class names, a disease, topic words); the catalog is built patient-free.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

API = "https://discoveryengine.googleapis.com/v1"
DEFAULT_ENGINE = "mmai-drug-sites"
DEFAULT_LOCATION = "global"
#: Google's limit on the sites of one basic website data store (``REACH_MAX_DOMAIN_NUMBER_LIMIT``).
MAX_SITES_PER_APP = 50
DEFAULT_REQUESTS_PER_MINUTE = 240


@dataclass(frozen=True)
class SiteSearchApp:
    """One Vertex AI Search app: a website data store and a search app, both with ID ``engine``.

    ``after`` names the app it backs up: it is searched for a query only when fewer than ``below`` of the pages found
    so far (by that app and the ones it backs up) name the subject. ``None`` searches every query.
    """

    name: str
    engine: str
    sites: tuple[str, ...]
    after: str | None = None
    below: int = 2


def load_site_apps(path: str | Path | None = None) -> tuple[SiteSearchApp, ...]:
    """The apps of a sites file; ``None`` reads the packaged ``presets/vertex_drug_sites.yaml``.

    The file is YAML ``apps`` (each with ``engine``, ``groups`` of site lists or ``sites``, and optionally ``after``
    and ``below``), as the packaged one, or a plain list of sites (YAML or one per line), which is one app,
    ``DEFAULT_ENGINE``. Duplicate sites are dropped, keeping the first.
    """
    if path is None:
        text = resources.files("matchminer_ai.presets").joinpath("vertex_drug_sites.yaml").read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError:
        data = None

    def clean(items: Iterable[Any]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(str(item).strip() for item in items if str(item).strip()))

    if isinstance(data, Mapping) and isinstance(data.get("apps"), Mapping):
        apps = []
        for name, entry in data["apps"].items():
            entry = entry or {}
            groups = entry.get("groups") or {}
            sites = clean([*(entry.get("sites") or []), *(site for group in groups.values() for site in group or [])])
            after = entry.get("after")
            apps.append(SiteSearchApp(str(name), str(entry.get("engine") or name), sites,
                                      None if after is None else str(after), int(entry.get("below", 2))))
    else:
        items = data if isinstance(data, list) else [line.split("#", 1)[0] for line in text.splitlines()]
        apps = [SiteSearchApp("sites", DEFAULT_ENGINE, clean(items))]
    for app in apps:
        if not app.sites:
            raise ValueError(f"The app {app.name!r} in {path or 'the packaged site list'} has no sites.")
        if len(app.sites) > MAX_SITES_PER_APP:
            raise ValueError(f"The app {app.name!r} has {len(app.sites)} sites; a website data store holds at most "
                             f"{MAX_SITES_PER_APP}, so split it into apps.")
    if len({app.engine for app in apps}) != len(apps) or len({app.name for app in apps}) != len(apps):
        raise ValueError("Each app needs its own name and engine ID.")
    names = {app.name for app in apps}
    for app in apps:
        if app.after is not None and (app.after not in names or app.after == app.name):
            raise ValueError(f"The app {app.name!r} backs up {app.after!r}, which is not another app in the file.")
    if len({app.after for app in apps if app.after is not None}) != sum(app.after is not None for app in apps):
        raise ValueError("Two apps back up the same app; chain them instead.")
    return tuple(apps)


def site_key(pattern: str) -> str:
    """A pattern as Google compares it: it stores a bare domain's ``example.com/*`` as ``*.example.com/*``."""
    return str(pattern).strip().removeprefix("*.")


#: The packaged apps and their sites (``presets/vertex_drug_sites.yaml``).
DEFAULT_APPS: tuple[SiteSearchApp, ...] = load_site_apps()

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
    """The providers have used their ``max_searches``."""


class SearchBudget:
    """A thread-safe search count shared by providers, with an optional cap."""

    def __init__(self, max_searches: int | None = None) -> None:
        self.max_searches = max_searches
        self.used = 0
        self._lock = threading.Lock()

    def take(self) -> None:
        with self._lock:
            if self.max_searches is not None and self.used >= self.max_searches:
                raise WebSearchBudgetExhausted(f"The web search budget of {self.max_searches} searches is used up.")
            self.used += 1


class _Pacer:
    """Spaces requests at most ``per_minute`` a minute across threads."""

    def __init__(self, per_minute: float) -> None:
        self.interval = 60.0 / per_minute if per_minute > 0 else 0.0
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            time.sleep(start - now)


_PACERS: dict[tuple[str, str, float], _Pacer] = {}
_PACERS_LOCK = threading.Lock()


def _pacer(project: str, location: str, per_minute: float) -> _Pacer:
    # Google's search quota is per project and location, so every provider on them shares one pacer.
    with _PACERS_LOCK:
        return _PACERS.setdefault((project, location, per_minute), _Pacer(per_minute))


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
    delay = 0.5
    while not operation.get("done"):
        if time.monotonic() - started > timeout:
            raise TimeoutError(f"Operation {operation.get('name')} did not finish in {timeout:.0f} s.")
        time.sleep(delay)
        delay = min(5.0, delay * 2)
        response = session.get(f"{API}/{operation['name']}", timeout=60)
        response.raise_for_status()
        operation = response.json()
    if operation.get("error"):
        raise RuntimeError(f"Operation {operation.get('name')} failed: {operation['error']}")
    return operation


def _target_sites(session, store_name: str) -> list[dict[str, str]]:
    """The data store's target sites: ``{"name", "pattern", "type"}`` each (Google lists its generated pattern)."""
    found: list[dict[str, str]] = []
    page_token = ""
    while True:
        response = session.get(f"{store_name}/siteSearchEngine/targetSites", timeout=60,
                               params={"pageSize": 1000, **({"pageToken": page_token} if page_token else {})})
        response.raise_for_status()
        listing = response.json()
        for item in listing.get("targetSites", []) or []:
            pattern = item.get("generatedUriPattern") or item.get("providedUriPattern") or ""
            found.append({"name": str(item.get("name") or ""), "pattern": str(pattern),
                          "type": str(item.get("type") or "INCLUDE")})
        page_token = listing.get("nextPageToken", "")
        if not page_token:
            return found


def setup_site_search(
    project: str,
    app: SiteSearchApp,
    *,
    location: str = DEFAULT_LOCATION,
    tier: str = "SEARCH_TIER_ENTERPRISE",
    prune: bool = False,
    session: Any = None,
) -> dict[str, Any]:
    """Create or update ``app``'s public-website data store, its sites and its search app; idempotent.

    Returns ``{"app", "engine", "sites", "sites_added", "sites_removed", "tier"}``. Sites already present are left
    alone; ``prune`` also removes the data store's sites that are not the app's, so it searches exactly its list
    (removals go first, so a list at the 50-site limit can swap sites). Website search needs the Enterprise tier (a
    Standard app refuses it), so an existing app is moved to ``tier``.
    """
    session = session or _session(project)
    base = _collection(project, location)
    store_name = f"{base}/dataStores/{app.engine}"
    if session.get(store_name, timeout=60).status_code == 404:
        response = session.post(
            f"{base}/dataStores", params={"dataStoreId": app.engine}, timeout=60,
            json={"displayName": f"MatchMiner-AI drug evidence sites ({app.name})", "industryVertical": "GENERIC",
                  "solutionTypes": ["SOLUTION_TYPE_SEARCH"], "contentConfig": "PUBLIC_WEBSITE"})
        response.raise_for_status()
        _wait(session, response.json())
    wanted_keys = {site_key(site) for site in app.sites}
    present = [site for site in _target_sites(session, store_name) if site["type"] == "INCLUDE"]
    present_keys = {site_key(site["pattern"]) for site in present}
    added = removed = 0
    if prune:
        for site in present:
            if site_key(site["pattern"]) in wanted_keys:
                continue
            response = session.delete(f"{API}/{site['name']}", timeout=60)
            if response.status_code not in (200, 404):
                raise RuntimeError(
                    f"Removing the site {site['pattern']!r} failed: HTTP {response.status_code} {response.text[:300]}")
            if response.status_code == 200:
                _wait(session, response.json())
                removed += 1
    for site in app.sites:
        if site_key(site) in present_keys:
            continue
        response = session.post(f"{store_name}/siteSearchEngine/targetSites", timeout=60,
                                json={"providedUriPattern": site, "type": "INCLUDE"})
        if response.status_code == 409:  # present under a form the listing did not show
            continue
        if response.status_code != 200:
            raise RuntimeError(f"Adding the site {site!r} failed: HTTP {response.status_code} {response.text[:300]}")
        _wait(session, response.json())
        present_keys.add(site_key(site))
        added += 1
    engine_name = f"{base}/engines/{app.engine}"
    existing = session.get(engine_name, timeout=60)
    if existing.ok and (existing.json().get("searchEngineConfig") or {}).get("searchTier") != tier:
        response = session.patch(engine_name, params={"updateMask": "searchEngineConfig.searchTier"}, timeout=60,
                                 json={"searchEngineConfig": {"searchTier": tier}})
        response.raise_for_status()
    if existing.status_code == 404:
        response = session.post(
            f"{base}/engines", params={"engineId": app.engine}, timeout=60,
            json={"displayName": f"MatchMiner-AI drug evidence search ({app.name})",
                  "solutionType": "SOLUTION_TYPE_SEARCH", "industryVertical": "GENERIC",
                  "dataStoreIds": [app.engine], "searchEngineConfig": {"searchTier": tier}})
        response.raise_for_status()
        _wait(session, response.json())
    return {"app": app.name, "engine": app.engine, "sites": len(app.sites), "sites_added": added,
            "sites_removed": removed, "tier": tier}


def site_search_sites(
    project: str, *, engine: str = DEFAULT_ENGINE, location: str = DEFAULT_LOCATION, session: Any = None
) -> list[str]:
    """The URL patterns a search app searches (its data stores' included sites), as Google lists them."""
    session = session or _session(project)
    base = _collection(project, location)
    response = session.get(f"{base}/engines/{engine}", timeout=60)
    response.raise_for_status()
    patterns: list[str] = []
    for store in response.json().get("dataStoreIds", []) or []:
        patterns += [site["pattern"] for site in _target_sites(session, f"{base}/dataStores/{store}")
                     if site["type"] == "INCLUDE"]
    return sorted(dict.fromkeys(patterns), key=site_key)


def compare_sites(live: Iterable[str], expected: Iterable[str]) -> dict[str, list[str]]:
    """``{"missing": expected sites the app lacks, "extra": the app's sites not expected}``, compared as Google does."""
    live_keys = {site_key(site): site for site in live}
    expected_keys = {site_key(site): site for site in expected}
    return {"missing": [site for key, site in expected_keys.items() if key not in live_keys],
            "extra": [site for key, site in live_keys.items() if key not in expected_keys]}


def check_site_search(
    project: str, app: SiteSearchApp, *, location: str = DEFAULT_LOCATION, session: Any = None
) -> str:
    """Why ``app`` cannot serve its website search ("" when it can): missing, not Enterprise, or other sites."""
    try:
        session = session or _session(project)
        response = session.get(f"{_collection(project, location)}/engines/{app.engine}", timeout=60)
    except Exception as exc:  # noqa: BLE001 - reported to the caller as a reason.
        return f"Google credentials or network failed ({type(exc).__name__})."
    setup = "run python -m matchminer_ai.trials.vertex_site_search setup --prune with the same sites file"
    if response.status_code == 404:
        return f"No search app {app.engine!r} in {project}; {setup}."
    if response.status_code != 200:
        return f"Reading the search app {app.engine!r} failed (HTTP {response.status_code})."
    tier = (response.json().get("searchEngineConfig") or {}).get("searchTier")
    if tier != "SEARCH_TIER_ENTERPRISE":
        return f"The search app {app.engine!r} is on {tier}; website search needs SEARCH_TIER_ENTERPRISE ({setup})."
    try:
        live = site_search_sites(project, engine=app.engine, location=location, session=session)
    except Exception as exc:  # noqa: BLE001 - reported to the caller as a reason.
        return f"Listing the sites of {app.engine!r} failed ({type(exc).__name__})."
    difference = compare_sites(live, app.sites)
    if difference["missing"] or difference["extra"]:
        shown = ", ".join([f"-{site}" for site in difference["missing"][:3]]
                          + [f"+{site}" for site in difference["extra"][:3]])
        return (f"The sites of {app.engine!r} differ from the list ({len(difference['missing'])} missing, "
                f"{len(difference['extra'])} extra: {shown}); {setup}.")
    return ""


class VertexSiteSearchProvider:
    """A ``GeneralWebProvider`` over one Vertex AI Search app (see :func:`setup_site_search`).

    Its name is ``vertex_<app name>``; ``follows`` and ``follow_below`` (from the app's ``after`` and ``below``) make
    its research source back up another app's (see :func:`~matchminer_ai.trials.drug_research.research_subject`).
    :meth:`check` compares the app with its site list, and :meth:`fingerprint` records the list. ``budget`` is a
    :class:`SearchBudget` shared with other providers (default: its own, capped at ``max_searches``); ``usage``
    counts this provider's searches. Requests are paced per project and location (``requests_per_minute``).
    Thread-safe: the catalog calls ``search`` from worker threads. ``session`` replaces the Google session (for tests).
    """

    def __init__(
        self,
        project: str,
        app: SiteSearchApp | None = None,
        *,
        location: str = DEFAULT_LOCATION,
        budget: SearchBudget | None = None,
        max_searches: int | None = None,
        requests_per_minute: float = DEFAULT_REQUESTS_PER_MINUTE,
        timeout: float = 60.0,
        session: Any = None,
    ) -> None:
        self.app = app or DEFAULT_APPS[0]
        self.name = f"vertex_{self.app.name}"
        self.follows = None if self.app.after is None else f"web:vertex_{self.app.after}"
        self.follow_below = self.app.below
        self.url = f"{_collection(project, location)}/engines/{self.app.engine}/servingConfigs/default_search:search"
        self.project = project
        self.location = location
        self.budget = budget or SearchBudget(max_searches)
        self._pacer = _pacer(project, location, requests_per_minute)
        self._shared_session = session
        # requests sessions are not thread-safe: each worker thread gets its own.
        self._local = threading.local()
        self.timeout = timeout
        self._lock = threading.Lock()
        self.usage = {"searches": 0, "failed": 0, "results": 0}

    def check(self) -> str:
        """Why the app cannot serve this provider ("" when it can): see :func:`check_site_search`."""
        return check_site_search(self.project, self.app, location=self.location, session=self._shared_session)

    def fingerprint(self) -> dict[str, Any]:
        """What decides this provider's results, for a build's checkpoint fingerprint (no project or credentials)."""
        return {
            "provider": self.name,
            "engine": self.app.engine,
            "after": self.app.after,
            "below": self.app.below,
            "sites": sorted(self.app.sites, key=site_key),
            "facet_words": dict(FACET_WORDS),
            "round_words": list(ROUND_WORDS),
            "request": {"query_expansion": "AUTO", "spell_correction": "AUTO", "snippets": True},
        }

    def build_query(self, subject: Any, facet: str, *, round_index: int) -> str:
        """Plain words for the web index: the subject's name, its disease if any, and the facet."""
        name = next((value for value in subject.names if value), "")
        words = [name, getattr(subject, "indication", "") or "", FACET_WORDS.get(facet, ""),
                 ROUND_WORDS[min(max(round_index, 0), len(ROUND_WORDS) - 1)]]
        return " ".join(word for word in words if word).strip()

    def search(self, query: str, *, max_results: int) -> Sequence[Mapping[str, Any]]:
        """Title/href/body mappings of the top results for ``query``."""
        self.budget.take()
        with self._lock:
            self.usage["searches"] += 1
        session = self._shared_session
        if session is None:
            session = getattr(self._local, "session", None)
            if session is None:
                session = self._local.session = _session(self.project)
        self._pacer.wait()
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


def vertex_site_search_providers(
    project: str,
    apps: Sequence[SiteSearchApp] = DEFAULT_APPS,
    *,
    max_searches: int | None = None,
    **kwargs: Any,
) -> list[VertexSiteSearchProvider]:
    """One provider per app, sharing one search budget of ``max_searches``; ``kwargs`` go to each provider."""
    budget = SearchBudget(max_searches)
    return [VertexSiteSearchProvider(project, app, budget=budget, **kwargs) for app in apps]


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
    parser = argparse.ArgumentParser(description="Set up or check the GoodOption catalog's Vertex AI Search apps.")
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("setup", help="Create or update each app's data store, sites and search app (idempotent).")
    check = sub.add_parser("check", help="Compare each app's sites with the list; exit 1 if any differ.")
    for command in (setup, check):
        command.add_argument("--project", required=True)
        command.add_argument("--location", default=DEFAULT_LOCATION)
        command.add_argument("--sites-file", default="",
                             help="YAML apps, as the packaged presets/vertex_drug_sites.yaml, or a plain site list.")
        command.add_argument("--app", action="append", default=[], help="Only this app (repeatable).")
    setup.add_argument("--tier", default="SEARCH_TIER_ENTERPRISE")
    setup.add_argument("--prune", action="store_true", help="Also remove each data store's sites not in its list.")
    args = parser.parse_args(argv)
    apps = [app for app in load_site_apps(args.sites_file or None) if not args.app or app.name in args.app]
    if not apps:
        raise SystemExit(f"No app named {', '.join(args.app)} in the sites file.")
    if args.command == "setup":
        for app in apps:
            print(json.dumps(setup_site_search(args.project, app, location=args.location, tier=args.tier,
                                               prune=args.prune)), flush=True)
        return 0
    differs = False
    for app in apps:
        live = site_search_sites(args.project, engine=app.engine, location=args.location)
        difference = compare_sites(live, app.sites)
        differs = differs or bool(difference["missing"] or difference["extra"])
        print(json.dumps({"app": app.name, "engine": app.engine, "sites": len(live), "expected": len(app.sites),
                          **difference}), flush=True)
    return 1 if differs else 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_APPS", "FACET_WORDS", "MAX_SITES_PER_APP", "SearchBudget", "SiteSearchApp", "VertexSiteSearchProvider",
    "WebSearchBudgetExhausted", "check_site_search", "compare_sites", "load_site_apps", "read_search_results",
    "setup_site_search", "site_key", "site_search_sites", "vertex_site_search_providers",
]
