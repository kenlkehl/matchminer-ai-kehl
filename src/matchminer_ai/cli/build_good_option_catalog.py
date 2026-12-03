"""Build a GoodOption evidence catalog, including drug classes, from NCT IDs.

The build reads only public ctgov trial records and public literature; no
patient data is involved, so it may run against a shared endpoint. The served
model is discovered from the endpoint and its registered sampling profile is
applied to every catalog LLM stage.

    matchminer-ai-build-good-option-catalog \
        --nct-ids-file data/no_phi/trial_ids.txt \
        --output data/no_phi/good_option_catalog_v12 \
        --server-url http://gpu-server.example:8001/v1
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from matchminer_ai import load_default_preset
from matchminer_ai.config import MMAIConfig, load_config
from matchminer_ai.good_options import ResearchSettings
from matchminer_ai.llm.model_profiles import configure_served_model
from matchminer_ai.trials.drug_catalog import (
    CATALOG_STAGES,
    build_good_option_catalog,
    catalog_research_pacing,
    validate_good_option_catalog,
)
from matchminer_ai.trials.drug_research import (
    DEFAULT_HOST_REQUESTS_PER_SECOND,
    FACETS,
    NCBI_API_KEY_REQUESTS_PER_SECOND,
    DDGSWebProvider,
)

_NCT_PATTERN = re.compile(r"NCT\d{8}")


def read_nct_ids(path: str | Path) -> list[str]:
    """Read NCT IDs from a text file (one per line, ``#`` comments) or a table."""
    source = Path(path).expanduser()
    if source.suffix.lower() in {".csv", ".parquet"}:
        frame = (
            pd.read_parquet(source)
            if source.suffix.lower() == ".parquet"
            else pd.read_csv(source)
        )
        column = "nct_id" if "nct_id" in frame.columns else "trial_id"
        values = frame[column].dropna().astype(str).tolist()
    else:
        values = [
            line.split("#", 1)[0]
            for line in source.read_text(encoding="utf-8").splitlines()
        ]
    ids = [value.strip().upper() for value in values if value.strip()]
    invalid = [value for value in ids if not _NCT_PATTERN.fullmatch(value)]
    if invalid:
        raise ValueError(f"Invalid NCT IDs in {source}: {invalid[:10]}")
    return list(dict.fromkeys(ids))


def catalog_llm_sections(config: MMAIConfig) -> tuple[str, ...]:
    """The base GoodOption LLM section plus each catalog stage override."""
    stages = sorted(key for key in config.good_option_catalog if key.endswith("_llm"))
    return ("llm_good_option", *(f"good_option_catalog.{key}" for key in stages))


def host_rate(value: str) -> tuple[str, float]:
    """Parse one ``HOST=REQUESTS_PER_SECOND`` override."""
    host, separator, rate = value.partition("=")
    try:
        if separator and host.strip():
            return host.strip(), float(rate)
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(
        f"expected HOST=REQUESTS_PER_SECOND, got {value!r}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--nct-ids-file", default="")
    parser.add_argument("--nct-id", action="append", default=[])
    parser.add_argument("--output", required=True, help="Catalog directory.")
    parser.add_argument(
        "--checkpoint-dir",
        default="",
        help="Resumable checkpoint directory; defaults to <output>_checkpoints.",
    )
    parser.add_argument(
        "--server-url",
        action="append",
        default=[],
        help="OpenAI-compatible endpoint; repeat for several identical servers.",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Expected served model; discovered from the endpoint when omitted.",
    )
    parser.add_argument("--config", default="", help="Config YAML; default preset.")
    parser.add_argument("--max-concurrent-requests", type=int, default=64)
    parser.add_argument(
        "--llm-request-timeout",
        type=float,
        default=86400.0,
        help=(
            "Seconds per LLM request, including time queued on the server. "
            "Multi-pass syntheses on one busy server exceeded 7,200 s and were "
            "silently abandoned and resent, so the default is 24 hours."
        ),
    )
    parser.add_argument(
        "--llm-batch-size",
        type=int,
        default=None,
        help=(
            "Trials screened, and drugs classified, at once (preset: 64). Each "
            "is checkpointed as soon as it finishes and the next starts in its "
            "place, so a slow answer holds one slot rather than a batch; the "
            "endpoint still runs at most --max-concurrent-requests, and the "
            "rest wait for it. Synthesis likewise checkpoints each subject when "
            "its own chain finishes, with up to --max-concurrent-requests chains "
            "in flight. Overrides good_option_catalog.screening_checkpoint_"
            "batch_size and class_checkpoint_batch_size. Scheduling only: not "
            "part of the checkpoint fingerprint, so it can change on resume."
        ),
    )
    parser.add_argument("--research-concurrency", type=int, default=None)
    parser.add_argument(
        "--subject-concurrency",
        type=int,
        default=8,
        help=(
            "Drugs, then classes, researched at once. Scheduling only: not part "
            "of the checkpoint fingerprint, so it can change on resume."
        ),
    )
    parser.add_argument(
        "--web-search-concurrency",
        type=int,
        default=12,
        help="General-web searches in flight across all subjects.",
    )
    parser.add_argument(
        "--web-search-backend",
        default="auto",
        help=(
            "ddgs engines for general-web searches, comma-separated (such as "
            "'yahoo'). Name the engines that answer from this network: 'auto' "
            "asks all of them, two at a time, so blocked engines slow searches "
            "and can lose results. Not part of the checkpoint fingerprint."
        ),
    )
    parser.add_argument(
        "--web-search-provider",
        choices=("ddgs", "claude", "vertex"),
        default="ddgs",
        help=(
            "General-web search: anonymous ddgs (default); Claude's web search "
            "tool through the site config's Databricks gateway (billed per search "
            "and per token); or vertex, Vertex AI Search apps over curated sites "
            "that back each other up (billed per query; set up with "
            "python -m matchminer_ai.trials.vertex_site_search setup). With claude or vertex "
            "the web is searched for drug and class names only, not for each "
            "disease of the indication axis. The provider is part of the "
            "checkpoint fingerprint."
        ),
    )
    parser.add_argument(
        "--vertex-project",
        default="",
        help="Google Cloud project of the Vertex AI Search app (default: the site config's vertex.project).",
    )
    parser.add_argument(
        "--vertex-sites-file",
        default="",
        help=(
            "Vertex AI Search apps and their sites (the setup command's "
            "--sites-file); default: the packaged presets/vertex_drug_sites.yaml. "
            "The build refuses an app with other sites. Part of the checkpoint "
            "fingerprint."
        ),
    )
    parser.add_argument(
        "--web-search-model",
        default="haiku",
        help="Gateway model for --web-search-provider claude (default haiku).",
    )
    parser.add_argument(
        "--web-search-max-searches",
        type=int,
        default=None,
        help=(
            "Cost cap for --web-search-provider claude or vertex: searches stop "
            "after this many and the rest fail. Not part of the checkpoint "
            "fingerprint."
        ),
    )
    parser.add_argument(
        "--exclude-source",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "Leave a research source out, such as europe_pmc; repeat per source "
            "('web' matches either web provider). Part of the checkpoint fingerprint."
        ),
    )
    parser.add_argument(
        "--host-requests-per-second",
        type=host_rate,
        action="append",
        default=[],
        metavar="HOST=RATE",
        help=(
            "Pace one host's research requests, shared by every subject; repeat "
            "per host, 0 leaves it unpaced. Overrides "
            "good_option_catalog.host_requests_per_second and the defaults ("
            + ", ".join(
                f"{host} {rate:g}"
                for host, rate in sorted(DEFAULT_HOST_REQUESTS_PER_SECOND.items())
            )
            + f"; E-utilities {NCBI_API_KEY_REQUESTS_PER_SECOND:g} with an NCBI "
            "API key). Scheduling only: not part of the checkpoint fingerprint."
        ),
    )
    parser.add_argument(
        "--ncbi-api-key-file",
        default="",
        help=(
            "File holding an NCBI API key, sent with PubMed requests for NCBI's "
            "higher E-utilities rate. Overrides good_option_catalog."
            "ncbi_api_key_file and the NCBI_API_KEY environment variable. Not "
            "part of the checkpoint fingerprint."
        ),
    )
    parser.add_argument("--research-request-timeout", type=float, default=None)
    parser.add_argument("--reset-checkpoints", action="store_true")
    parser.add_argument(
        "--restart-from",
        choices=CATALOG_STAGES,
        default=None,
        help=(
            "Reuse a checkpoint directory made with other settings: keep the "
            "stages before this one (nothing they read may have changed) and redo "
            "it and the later stages; the replaced settings stay in the "
            "manifest's history. With the directory's own settings it does "
            "nothing, so the same command resumes."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    nct_ids = list(args.nct_id)
    if args.nct_ids_file:
        nct_ids.extend(read_nct_ids(args.nct_ids_file))
    nct_ids = list(dict.fromkeys(value.strip().upper() for value in nct_ids))
    if not nct_ids:
        print("No NCT IDs supplied.", file=sys.stderr)
        return 2
    if not args.server_url:
        print("At least one --server-url is required.", file=sys.stderr)
        return 2

    config = load_config(args.config) if args.config else load_default_preset()
    model_name, profile = configure_served_model(
        config,
        args.server_url,
        sections=catalog_llm_sections(config),
        model_name=args.model or None,
    )
    config.remote["max_concurrent_requests"] = args.max_concurrent_requests
    config.remote["request_timeout"] = args.llm_request_timeout
    remote = config.llm_good_option["remote"]
    print(
        f"Model {model_name}; profile "
        f"{profile.name if profile else 'none (preset sampling)'}; "
        f"request_params={remote.get('request_params')} "
        f"extra_body={remote.get('extra_body')}",
        flush=True,
    )
    for key, stage in config.good_option_catalog.items():
        if key.endswith("_llm"):
            budget = stage.get("remote", {}).get("request_params", {})
            print(f"  {key} max_tokens={budget.get('max_tokens')}", flush=True)

    overrides = {
        key: value
        for key, value in {
            "max_concurrency": args.research_concurrency,
            "request_timeout": args.research_request_timeout,
        }.items()
        if value is not None
    }
    settings = dataclasses.replace(ResearchSettings(), **overrides)
    web_provider = web_search_provider(args)
    if args.web_search_provider in ("claude", "vertex"):
        # One billed search per query: the indication axis would search every
        # disease of a drug's trials (up to 75 queries per drug) for the web alone.
        # Each search returns about ten pages, all of them paid for, so a drug's
        # queries may use every one (the 24-document cap per drug still applies).
        settings = dataclasses.replace(
            settings,
            indication_sources=tuple(
                source for source in settings.indication_sources if source != "web"
            ),
            max_web_results_per_drug=settings.web_results_per_query * len(FACETS) * 3,
        )
        print(
            (
                f"General-web search: Claude ({args.web_search_model}) through the "
                "Databricks gateway"
                if args.web_search_provider == "claude"
                else "General-web search: Vertex AI Search apps "
                + " -> ".join(p.app.name for p in web_provider)
            )
            + ", drug and class names only"
            + (
                f", at most {args.web_search_max_searches} searches"
                if args.web_search_max_searches is not None
                else ""
            ),
            flush=True,
        )
    host_rates = dict(args.host_requests_per_second)
    rates, api_key = catalog_research_pacing(
        config,
        host_requests_per_second=host_rates,
        ncbi_api_key_file=args.ncbi_api_key_file or None,
    )
    print(
        "Research requests per second: "
        + ", ".join(f"{host} {rate:g}" for host, rate in sorted(rates.items()))
        + f"; NCBI API key {'set' if api_key else 'not set'}",
        flush=True,
    )
    started = time.monotonic()

    def progress(stage: str, completed: int, total: int, label: str) -> None:
        elapsed = (time.monotonic() - started) / 60
        print(f"[{elapsed:8.1f}m] [{stage}] {completed}/{total}: {label}", flush=True)

    catalog = asyncio.run(
        build_good_option_catalog(
            nct_ids,
            args.output,
            config=config,
            settings=settings,
            checkpoint_path=args.checkpoint_dir or None,
            reset_checkpoint=args.reset_checkpoints,
            restart_from=args.restart_from,
            overwrite=args.overwrite,
            progress_callback=progress,
            web_provider=web_provider,
            subject_concurrency=args.subject_concurrency,
            web_search_concurrency=args.web_search_concurrency,
            host_requests_per_second=host_rates,
            ncbi_api_key_file=args.ncbi_api_key_file or None,
            llm_batch_size=args.llm_batch_size,
            exclude_sources=args.exclude_source,
        )
    )
    for provider in web_provider if isinstance(web_provider, list) else [web_provider]:
        usage = getattr(provider, "usage", None)
        if usage:
            print(f"General-web search usage ({provider.name}): {usage}", flush=True)
    manifest = validate_good_option_catalog(catalog.path)
    print(f"Saved and validated {catalog.path}: counts={manifest['counts']}")
    return 0


def web_search_provider(args: argparse.Namespace):
    """The general-web provider the arguments choose; Claude's is checked against the gateway first."""
    if args.web_search_provider == "vertex":
        from matchminer_ai.site import load_site_config
        from matchminer_ai.trials.vertex_site_search import load_site_apps, vertex_site_search_providers

        project = args.vertex_project or str(load_site_config().get("vertex.project") or "")
        if not project:
            raise SystemExit("--web-search-provider vertex needs --vertex-project or the site config's vertex.project.")
        providers = vertex_site_search_providers(
            project, load_site_apps(args.vertex_sites_file or None), max_searches=args.web_search_max_searches
        )
        # Each app must exist, be on the Enterprise tier and search exactly its configured sites.
        for provider in providers:
            problem = provider.check()
            if problem:
                raise SystemExit(f"Vertex AI Search is unavailable: {problem}")
        print(
            "Vertex AI Search apps checked: "
            + ", ".join(f"{p.app.name} {len(p.app.sites)} sites" for p in providers),
            flush=True,
        )
        return providers
    if args.web_search_provider != "claude":
        return DDGSWebProvider(backend=args.web_search_backend)
    from matchminer_ai.llm.anthropic_messages import check_gateway
    from matchminer_ai.llm.connections import claude_connection, databricks_profile
    from matchminer_ai.trials.claude_web_search import ClaudeWebSearchProvider

    connection = claude_connection(args.web_search_model)
    # A failed login would otherwise fail every search of the build, one at a time.
    status = check_gateway(connection.endpoint, connection.model, profile=databricks_profile())
    if not status.get("available"):
        raise SystemExit(f"Claude web search is unavailable: {status.get('error')}")
    return ClaudeWebSearchProvider(
        args.web_search_model, max_searches=args.web_search_max_searches
    )


if __name__ == "__main__":
    raise SystemExit(main())
