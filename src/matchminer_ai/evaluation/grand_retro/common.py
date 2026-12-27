"""Shared helpers of the grand retrospective: run layout, privacy, logging, stages and LLM settings.

Nothing here prints clinical text or record numbers: ``log`` masks any run of six or more digits.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

from matchminer_ai.population.prepare import (
    check_output_location,
    completed_receipt,
    run_stage,
)

COHORT, SUMMARIES, EXTRACTION, OUTCOMES, TRIALS, TRIAL_COHORTS, MATCHING, ANALYSIS = (
    "cohort", "summaries", "extraction", "outcomes", "trials", "trial_cohorts", "matching", "analysis")
GUIDELINES, WORKUP, TREATMENT, FIDELITY_TRIALS, FIDELITY_GUIDELINES = (
    "guidelines", "workup", "treatment", "fidelity_trials", "fidelity_guidelines")
ENROLLED_RERANK = "enrolled_rerank"
#: Four rankers (base EmbeddingGemma 2, TrialSpace and its two MatchEval re-ranks) on the fidelity sample.
FIDELITY_RANKERS = "fidelity_rankers"
#: Which build of the teacher served each match label of fidelity_trials and fidelity_rankers.
LABEL_BUILDS = "label_builds"
#: The workup and treatment stages' checks answered by MatchEval with its LoRA adapters instead of the LLM.
WORKUP_DM, TREATMENT_DM = "workup_decision_model", "treatment_decision_model"
STAGES = (COHORT, SUMMARIES, EXTRACTION, OUTCOMES, TRIALS, TRIAL_COHORTS, MATCHING, ANALYSIS, GUIDELINES, WORKUP,
          TREATMENT, WORKUP_DM, TREATMENT_DM, FIDELITY_TRIALS, FIDELITY_GUIDELINES, ENROLLED_RERANK,
          FIDELITY_RANKERS, LABEL_BUILDS)
LLM_STAGES = (SUMMARIES, EXTRACTION, TRIAL_COHORTS)
KIND = "grand-retro-{}"
VERSION = "mmai-grand-retro-v1"


def private() -> None:
    """umask 077 for this process and its children: new files 600, new directories 700."""
    os.umask(0o077)


#: Seconds between a batch worker's checks that the run that started it is still alive.
PARENT_POLL_SECONDS = 5.0


def worker_init() -> None:
    """A batch worker process's start (``run_batches``, ``run_elastic``): ``private()``, and exit as soon as the run
    that started it is gone. A worker whose run was killed (or crashed) would otherwise be adopted by init and go on
    summarizing its batch, sending requests no one collects and appending to a journal a restarted run also writes.
    The worker's own pools (prompt building) then end with it."""
    import threading

    private()
    parent = os.getppid()

    def watch() -> None:
        while True:
            time.sleep(PARENT_POLL_SECONDS)
            if os.getppid() != parent:
                os._exit(1)
    threading.Thread(target=watch, name="grand-retro-parent-watch", daemon=True).start()


def mask(value) -> str:
    return re.sub(r"\d{6,}", lambda m: "#" * len(m.group()), str(value))


def log(message) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S %Z')}] {mask(message)}", flush=True)


def run_root(path, *, synthetic: bool = False) -> Path:
    """The run folder, checked to be under a PHI root (``population.prepare.check_output_location``)."""
    root = check_output_location(path, synthetic=synthetic)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def stage_dir(root, name) -> Path:
    return Path(root) / name


def receipt_id(root, name) -> str:
    return completed_receipt(stage_dir(root, name), KIND.format(name))["receipt_id"]


def stage(root, name, identity, work, *, upstream=None) -> dict:
    """The package's stage protocol (complete: skipped; other settings: refused; receipt last)."""
    return run_stage(stage_dir(root, name), KIND.format(name), {"version": VERSION, **identity}, work,
                     upstream=upstream)


def write_parquet(frame: pd.DataFrame, path) -> Path:
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    return path


def write_json(obj, path) -> Path:
    """``obj`` as JSON at ``path`` (owner-only, atomically), its folder made if missing (the fidelity stages' metrics/)."""
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    return path


def sorted_sets(frame: pd.DataFrame, key: str, column: str) -> dict:
    """``{key value: sorted distinct str values of column}``, as plain Python lists. (pandas 3 aggregates a
    nullable ``string`` column into pyarrow list values, not lists, so ``groupby().agg(list-maker)`` is avoided.)"""
    return {k: sorted({str(v) for v in group if not pd.isna(v)}) for k, group in frame.groupby(key)[column]}


def lists_for(keys: pd.Series, sets: dict) -> pd.Series:
    """Each key's list from ``sorted_sets`` (empty when absent), aligned with ``keys``."""
    return pd.Series([list(sets.get(k, [])) for k in keys], index=keys.index, dtype=object)


def batch_done(path, token: str) -> bool:
    """A batch output written under the stage settings ``token`` (its ``.done`` sidecar holds the token)."""
    path = Path(path)
    marker = path.with_name(path.name + ".done")
    return path.exists() and marker.exists() and marker.read_text().strip() == token


def mark_batch(path, token: str) -> None:
    path = Path(path)
    marker = path.with_name(path.name + ".done")
    marker.write_text(token + "\n")
    os.chmod(marker, 0o600)


def run_batches(function, items, parallel: int) -> list:
    """``function(item)`` for each item: in this process, or in ``parallel`` spawned worker processes (each LLM batch
    then runs its own request pool, so one batch's long patient chains do not hold the others up)."""
    if parallel <= 1 or len(items) <= 1:
        return [function(item) for item in items]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=min(parallel, len(items)),
                             mp_context=multiprocessing.get_context("spawn"), initializer=worker_init) as pool:
        return list(pool.map(function, items))


CONCURRENCY_FILE = "llm_concurrency.txt"


def llm_target(root, default: int):
    """A callable giving the requests in flight an elastic LLM stage aims for: the integer in
    ``<root>/llm_concurrency.txt`` when there is one (read at every check, so a long run on a shared server can be
    turned up or down without a restart), else ``default``."""
    path = Path(root) / CONCURRENCY_FILE

    def target() -> int:
        try:
            return max(1, int(path.read_text().strip()))
        except (OSError, ValueError):
            return int(default)
    return target


def live_capacity(servers, default: int):
    """A callable giving a live server registry's per-client request limit (``registry_capacity``), read at every
    call, so the scheduler follows servers added to or dropped from the registry during a run; the last good value
    (first ``default``) while the file cannot be read."""
    last = [int(default)]

    def capacity() -> int:
        try:
            value = registry_capacity(servers)
        except (OSError, ValueError, TypeError, AttributeError):
            value = 0
        if value > 0:
            last[0] = value
        return last[0]
    return capacity


def run_elastic(function, jobs, *, cap, target, demand, max_workers: int, poll: float = 30.0,
                label: str = "batch", min_share: float = 0.0, sized: bool = False) -> list:
    """``function(job)`` for each job, in order, in spawned worker processes: continuous batching across jobs.

    A running job has at most ``cap`` requests in flight (an int, or a callable read at every check: a live server
    registry's per-client limit, ``live_capacity``), and ``demand(job)`` bounds how many it can use now (its
    patients with work left; at least ``cap`` before it has started). A running job's load is the smaller of the
    two. The next job starts whenever the room under ``target()`` (the target less the running jobs' load) is at
    least ``min_share`` of ``cap`` (and more than none), so a job's tail (its last few long patient chains) does not
    leave the rest of its share of the server idle. With ``sized``, the job is called as ``function(job, size)``:
    ``size``, the room (at most ``cap``), is the requests it starts with, so starting it does not overshoot the
    target; it may grow toward ``cap`` as the server allows (the package's adaptive concurrency) and counts as up to
    ``cap`` from then on. At most ``max_workers`` jobs run at once. A failed job does not stop the others; the
    failures are raised together at the end (each job resumes from its checkpoint on a rerun). Returns the results
    in job order."""
    import multiprocessing
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    pending = list(enumerate(jobs))[::-1]
    results: list = [None] * len(jobs)
    running: dict = {}
    failures: list[str] = []
    finished, last_status = 0, 0.0
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=worker_init) as pool:
        while pending or running:
            per_job = max(1, int(cap() if callable(cap) else cap))
            load = sum(min(per_job, max(0, int(demand(job)))) for _, job in running.values())
            limit = target()
            while (pending and len(running) < max_workers and limit - load > 0
                   and limit - load >= min_share * per_job):
                i, job = pending.pop()
                size = min(per_job, limit - load)
                future = pool.submit(function, job, size) if sized else pool.submit(function, job)
                running[future] = (i, job)
                # A resumed job's demand is known at once (its checkpoint); a new one counts as ``cap``.
                load += min(per_job, max(0, int(demand(job))))
                log(f"Started {label} {i + 1} of {len(jobs)}" + (f" at {size} requests" if sized else "")
                    + f" ({len(running)} running; load {load}/{limit})")
            if time.monotonic() - last_status >= 600:
                log(f"{finished} of {len(jobs)} {label}es done, {len(running)} running, {len(pending)} waiting; "
                    f"load {load}/{limit} (up to {per_job} per {label})")
                last_status = time.monotonic()
            done, _ = wait(list(running), timeout=poll, return_when=FIRST_COMPLETED)
            for future in done:
                i, _ = running.pop(future)
                try:
                    results[i] = future.result()
                    finished += 1
                except Exception as exc:  # noqa: BLE001 - recorded, raised with the others at the end
                    failures.append(f"{label} {i + 1}: {type(exc).__name__}: {mask(exc)[:300]}")
                    log(f"{label} {i + 1} failed: {type(exc).__name__}")
    if failures:
        raise RuntimeError(f"{len(failures)} {label}(es) failed: " + "; ".join(failures))
    return results


def batches(root) -> list[str]:
    """The cohort's patient batch names, in order."""
    return json.loads((stage_dir(root, COHORT) / "batches.json").read_text())["batches"]


def source_paths() -> dict:
    """The EHR extract's folders (site config ``paths.retro_source_root``)."""
    from matchminer_ai.site import load_site_config

    root = load_site_config().get("paths.retro_source_root")
    if not root:
        raise ValueError("The site config has no paths.retro_source_root (the EHR extract).")
    root = Path(root)
    return {"root": root, "structured": root / "structured_data", "derived": root / "derived_data"}


# --------------------------------------------------------------------------------------------------- LLM settings


def served_model(endpoint: str, timeout: float = 15.0) -> str:
    """The first model id an OpenAI-compatible server lists at /v1/models."""
    url = endpoint.rstrip("/") + "/models"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        data = json.load(response)
    models = [m["id"] for m in data.get("data", [])]
    if not models:
        raise ValueError(f"{endpoint} lists no models")
    return models[0]


def llm_connection(endpoint: str, model: str | None = None, tokenizer: str | None = None):
    """A connection to an OpenAI-compatible server (thinking on), its model read from the server unless named."""
    from matchminer_ai.llm import connections

    endpoint = connections.normalize_endpoint(endpoint)
    model = model or served_model(endpoint)
    return connections.Connection(connections.LOCAL_BACKEND, model, endpoint, tokenizer or model, True)


#: Seconds between reads of the server's /metrics. The package's adaptive concurrency then halves a client's limit
#: while the server queues requests (or its KV cache is nearly full, or it preempts) and grows it only when nothing
#: waits, so a run on a shared server gives way to the server's other users. Not part of any identity.
METRICS_INTERVAL = 15.0
#: The lowest a client's limit falls under server pressure, as a fraction of its starting limit (``--llm-floor``).
DEFAULT_FLOOR = 0.125


def _base_config(connection, *, concurrency: int, timeout: float, cache_dir, floor: float = DEFAULT_FLOOR,
                 initial: int | None = None):
    """``initial``: the requests a client starts with (default ``concurrency``, never above it); it grows toward
    its servers' limits while they have room. The floor stays a share of ``concurrency``."""
    from matchminer_ai import load_default_preset

    config = load_default_preset()
    config.debug_mode = False
    config.model_metadata_cache_dir = str(cache_dir)
    config.remote.update(max_concurrent_requests=int(concurrency), request_timeout=float(timeout))
    config.remote["adaptive_concurrency"] = {**(config.remote.get("adaptive_concurrency") or {}),
                                             "enabled": True,
                                             "initial": max(1, min(int(concurrency), int(initial or concurrency))),
                                             "minimum": max(1, min(int(concurrency), int(concurrency * floor))),
                                             "metrics_interval": METRICS_INTERVAL}
    return config


def registry_servers(servers) -> list[dict]:
    """The rows of a live server registry file (the package's endpoint-pool format: ``{"servers": [{"url",
    "upstream_concurrency", optional "model"}]}``)."""
    data = json.loads(Path(servers).read_text())
    rows = data.get("servers", data.get("server_urls", [])) if isinstance(data, dict) else data
    return [{"url": r} if isinstance(r, str) else dict(r) for r in rows]


def registry_capacity(servers) -> int:
    """Requests one client may have in flight over a registry's servers: their ``upstream_concurrency``, summed."""
    return sum(int(r.get("upstream_concurrency", 0)) for r in registry_servers(servers))


def _use_servers(config, servers):
    """Spread requests over a live server registry instead of the connection's one endpoint. The endpoint pool
    rereads it every second, so servers can be added or dropped during a run; each server's
    ``upstream_concurrency`` limits each client (one per batch worker). The connection still names the model (and
    the stage identity); a row's ``model`` sends that server's requests to its own build. Not part of any identity."""
    if servers:
        config.remote["server_urls_file"] = str(Path(servers).resolve())
    return config


def summary_config(connection, *, concurrency: int, timeout: float, cache_dir, prompt_workers: int | None = None,
                   floor: float = DEFAULT_FLOOR, servers=None, initial: int | None = None):
    """The ``patient`` section (serial summaries) on ``connection``, as the population review sets it.
    ``prompt_workers``: prompt-building processes (default ``min(16, concurrency)``; not part of the identity).
    ``initial``: the requests the client starts with (``_base_config``)."""
    from matchminer_ai.llm import connections

    config = _base_config(connection, concurrency=concurrency, timeout=timeout, cache_dir=cache_dir, floor=floor,
                          initial=initial)
    connections.connect_patient_section(config, connection)
    config.patient["prompt_build_workers"] = max(1, int(prompt_workers or min(16, int(concurrency))))
    return _use_servers(config, servers)


def extraction_config(connection, *, concurrency: int, timeout: float, cache_dir, floor: float = DEFAULT_FLOOR,
                      servers=None):
    """The document and patient extraction sections on ``connection``."""
    from matchminer_ai.llm import connections

    config = _base_config(connection, concurrency=concurrency, timeout=timeout, cache_dir=cache_dir, floor=floor)
    connections.connect_remote(config, connection)
    for name in ("document_extraction", "patient_extraction"):
        connections.connect_section(getattr(config, name), name, connection)
    return _use_servers(config, servers)


def trial_config(connection, *, concurrency: int, timeout: float, cache_dir, floor: float = DEFAULT_FLOOR,
                 servers=None):
    """The ``trial`` section (ctgov cohort extraction, merge and line tags) on ``connection``."""
    from matchminer_ai.llm import connections

    config = _base_config(connection, concurrency=concurrency, timeout=timeout, cache_dir=cache_dir, floor=floor)
    connections.connect_remote(config, connection)
    connections.connect_section(config.trial, "trial", connection)
    return _use_servers(config, servers)


def llm_identity(connection) -> dict:
    """What of a connection changes outputs: the model and tokenizer (not the endpoint's address)."""
    return {"model": connection.model, "tokenizer": connection.tokenizer, "thinking": connection.thinking}
