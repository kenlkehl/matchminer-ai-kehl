"""DFCI Pathways navigations as guideline catalogs (user, 2026-12-18): a prototype third guideline corpus.

DFCI Pathways defines clinical spaces and the treatment options for each. Until the pathway definitions themselves
are available, a table of navigations stands in: each row is one clinician's navigation of a pathway, ending where a
regimen was chosen. Each unique navigation (column ``PATIENTPRESENTATIONALTERNATIVE``) becomes one space:

1. **Read** only the pathway columns (``DISPLAYPATHWAYNM``, ``PATIENTPRESENTATIONALTERNATIVE``, ``REGIMENNM``,
   ``OFFPATHWAY``) of the navigation tables (Excel or CSV). The tables also hold patient and clinician identifiers
   and dates; those columns are never read, and nothing patient-level is written. Rows of excluded pathways (the
   non-pathway diagnosis placeholder) are dropped.
2. **Group**: each unique navigation, its pathway (the most frequent display name), and the regimens chosen for
   it. On-pathway regimens come first, then regimens chosen only off pathway; each group is ordered by how often
   it was chosen. The counts order the list and are not kept.
3. **Space** (one structured request per navigation, ``pathways.space*.txt``): the nine guideline fields, a
   display name, the navigation's performance-status, eligibility and preference conditions (kept out of the
   fields, as the guideline field rules require) and uncertainties.
4. **Cohort-style key criteria**: the guideline pipeline's own step (:mod:`._guideline_cohort_criteria`), from
   the name, fields and the navigation's nodes as source lines.
5. **Export** one catalog folder per pathway in the format :func:`.guideline_catalog.load_guideline_catalog`
   reads (``paradigms.jsonl``, ``sources.json``, ``status.json``, ``validation.json``), so catalog discovery and
   the dashboard treat it like the NCCN and PDQ catalogs. ``sources.json`` says ``source_kind: dfci_pathways`` and
   ``workup_available: false``: the navigations name no recommended workup, so ``diagnostic_workup`` is empty.
   Treatment options are the regimens (category ``On-pathway regimen`` or ``Chosen off pathway``).

Requests run through any structured connection; the build used Claude Sonnet 5.5 through the Databricks gateway
(``--model sonnet``). Every request is checkpointed under ``<output>/checkpoints``, so a rerun resumes; a run whose
model, prompts or builder version differ refuses the folder. The catalogs hold DFCI-internal pathway content:
never publish them (the Hugging Face Space and dataset included).

    python -m matchminer_ai.trials.pathways_catalog --source AllNavigations.xlsx --output <folder> \\
        --version "navigations 2019-07-29 to 2023-09-30" [--model sonnet] [--workers 24] [--limit 20]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import UTC, datetime
from functools import partial
from importlib import resources
from pathlib import Path

from matchminer_ai import __version__
from matchminer_ai._storage import atomic_json, digest, directory_lock, read_json

from ._guideline_cohort_criteria import (
    PROMPT_FILES as CRITERIA_PROMPT_FILES,
    SCHEMA as CRITERIA_SCHEMA,
    VERSION as CRITERIA_VERSION,
    build_messages as criteria_messages,
    validate_criteria,
    with_cohort_criteria,
)
from ._guideline_schema import FIELDS, SPACE, STRING, STRINGS, format_space, obj
from .prompt_builder import load_prompt_text

VERSION = "dfci-pathways-catalog-v1"
SOURCE_KIND = "dfci_pathways"
PATHWAY, NAVIGATION, REGIMEN, OFF_PATHWAY = (
    "DISPLAYPATHWAYNM", "PATIENTPRESENTATIONALTERNATIVE", "REGIMENNM", "OFFPATHWAY")
COLUMNS = (PATHWAY, NAVIGATION, REGIMEN, OFF_PATHWAY)
EXCLUDED_PATHWAYS = ("ATTN: Non-Pathway Diagnosis",)
ON_CATEGORY, OFF_CATEGORY = "On-pathway regimen", "Chosen off pathway"
PROMPT_FILES = ("pathways.space.system.txt", "pathways.space.txt", "guideline.field_placement_rules.txt")
SPACE_JOB, CRITERIA_JOB = "pathway-space-", "cohort-criteria-"
NOTICE = ("Prototype from DFCI Pathways navigations (each unique navigation is one space; its treatment options "
          "are the regimens chosen for it). LLM-structured; not the pathway definitions themselves, and no "
          "recommended workup. Human review required.")
SPACE_SCHEMA = obj({"name": STRING, "space": SPACE, "navigation_conditions": STRINGS, "uncertainties": STRINGS})


def now() -> str:
    return datetime.now(UTC).isoformat()


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")


# ---------------------------------------------------------------------------------------------- the source table


def clean_text(text: str) -> str:
    """Stripped text with UTF-8 read as Windows-1252 repaired ("Burkittâ€™s" -> "Burkitt's") and curly quotes made
    straight, so one name is not two."""
    if "â€" in text or "Ã" in text:
        try:
            text = text.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return text.translate(str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})).strip()


def read_navigations(sources: list[str | Path], *, excluded=EXCLUDED_PATHWAYS):
    """The pathway columns of the navigation tables (only these columns are read), one row per navigation."""
    import pandas as pd

    frames = []
    for source in sources:
        path = Path(source)
        if path.suffix.lower() in {".xlsx", ".xls"}:
            frame = pd.read_excel(path, usecols=list(COLUMNS), dtype=str)
        else:
            frame = pd.read_csv(path, usecols=list(COLUMNS), dtype=str, keep_default_na=True)
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    for column in COLUMNS:
        frame[column] = frame[column].where(frame[column].notna(), None)
        frame[column] = frame[column].map(lambda v: clean_text(v) if isinstance(v, str) else v)
    frame = frame[frame[NAVIGATION].fillna("").ne("") & ~frame[PATHWAY].isin(excluded)]
    return frame.reset_index(drop=True)


def pathway_spaces(frame) -> list[dict]:
    """One entry per unique navigation: ``navigation_id``, ``pathway``, ``navigation`` and the ``regimens`` chosen
    (``[{name, off_pathway}]``: on-pathway first, then those chosen only off pathway, each by frequency)."""
    spaces = []
    for navigation, rows in frame.groupby(NAVIGATION, sort=True):
        pathways = Counter(p for p in rows[PATHWAY] if p)
        pathway = sorted(pathways.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] if pathways else "Unknown pathway"
        chosen = rows[rows[REGIMEN].fillna("").ne("")]
        on = Counter(chosen.loc[chosen[OFF_PATHWAY].eq("On-Pathway"), REGIMEN])
        off = Counter(r for r in chosen.loc[~chosen[OFF_PATHWAY].eq("On-Pathway"), REGIMEN] if r not in on)
        regimens = ([{"name": name, "off_pathway": False} for name, _ in sorted(on.items(), key=lambda kv: (-kv[1], kv[0]))]
                    + [{"name": name, "off_pathway": True} for name, _ in sorted(off.items(), key=lambda kv: (-kv[1], kv[0]))])
        spaces.append({"navigation_id": digest(navigation)[:16], "pathway": pathway, "navigation": navigation,
                       "regimens": regimens})
    # One catalog per pathway folder: names that differ only in case or punctuation take the most common spelling.
    spellings: dict[str, Counter] = {}
    for entry in spaces:
        spellings.setdefault(slug(entry["pathway"]), Counter())[entry["pathway"]] += 1
    canonical = {key: sorted(names.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] for key, names in spellings.items()}
    for entry in spaces:
        entry["pathway"] = canonical[slug(entry["pathway"])]
    return spaces


def navigation_lines(navigation: str) -> list[str]:
    """The navigation's nodes in order (split at line breaks and commas; an OR line stays its own node)."""
    nodes = []
    for line in navigation.splitlines():
        for part in line.split(","):
            if part.strip():
                nodes.append(" ".join(part.split()))
    return nodes


# ---------------------------------------------------------------------------------------------- the requests


def space_messages(entry: dict) -> list[dict]:
    task = load_prompt_text("pathways.space.txt").replace(
        "{field_rules}", load_prompt_text("guideline.field_placement_rules.txt").strip()).strip()
    nodes = "\n".join(f"{number}. {node}" for number, node in enumerate(navigation_lines(entry["navigation"]), 1))
    user = "\n\n".join([
        task,
        f"PATHWAY: {entry['pathway']}\nNAVIGATION (one node per line):\n{nodes}",
        'Return JSON: {"name": "...", "space": {' + ", ".join(f'"{key}": "..."' for key in FIELDS)
        + '}, "navigation_conditions": ["..."], "uncertainties": ["..."]}',
    ])
    return [{"role": "system", "content": load_prompt_text("pathways.space.system.txt").strip()},
            {"role": "user", "content": user}]


def validate_space(value: dict) -> dict:
    format_space(value["space"])  # shape and stand-alone checks
    problems = []
    if str(value["space"]["cancer_type_allowed"]).strip().rstrip(".").casefold() in {"na", "n/a"}:
        problems.append("cancer_type_allowed is NA; the pathway name states the cancer type.")
    if all(str(v).strip().rstrip(".").casefold() in {"na", "n/a"} for v in value["space"].values()):
        problems.append("Every field is NA.")
    if problems:
        raise ValueError("The space does not meet the requirements:\n- " + "\n- ".join(problems))
    return value


def evidence(entry: dict) -> list[dict]:
    nodes = navigation_lines(entry["navigation"])
    return [{"page_id": entry["navigation_id"], "printed_label": "Navigation",
             "line_ids": list(range(1, len(nodes) + 1)),
             "source_lines": [{"line": n, "text": node} for n, node in enumerate(nodes, 1)],
             "quote": " ".join(entry["navigation"].split())}]


def treatment_options(entry: dict, conditions: list[str]) -> list[dict]:
    extra = f" (navigation conditions: {'; '.join(conditions)})" if conditions else ""
    options = []
    for number, regimen in enumerate(entry["regimens"], 1):
        off = regimen["off_pathway"]
        options.append({
            "name": regimen["name"],
            "conditions": ("Chosen off pathway for this navigation; not a pathway recommendation" if off
                           else "Chosen on pathway for this navigation") + extra,
            "category": OFF_CATEGORY if off else ON_CATEGORY,
            "evidence": [{"page_id": f"{entry['navigation_id']}-regimens", "printed_label": "Regimens chosen",
                          "line_ids": [number], "quote": regimen["name"]}],
        })
    return options


def make_record(entry: dict, space_value: dict, source: dict) -> dict:
    sid = f"dfci-pathways-{slug(entry['pathway'])}-{entry['navigation_id']}"
    conditions = [c.strip() for c in space_value["navigation_conditions"] if c.strip()]
    return {
        "paradigm_id": sid,
        "space_trial_id": sid,
        "trial_id": f"guideline:{source['disease']}:{slug(source['version'])}",
        "name": space_value["name"].strip(),
        "space": space_value["space"],
        "clinical_space_summary": format_space(space_value["space"]),
        "navigation": entry["navigation"],
        "navigation_conditions": conditions,
        "evidence": evidence(entry),
        "diagnostic_workup": [],
        "treatment_options": treatment_options(entry, conditions),
        "uncertainties": [u.strip() for u in space_value["uncertainties"] if u.strip()],
        "source": {key: source[key] for key in ("disease", "title", "version", "source_sha256",
                                                 "source_fingerprint", "source_kind")},
        "general_exclusion_criteria": "NA",
        "review_required": True,
        "notice": NOTICE,
    }


# ---------------------------------------------------------------------------------------------- the build


def claude_config(model: str, workers: int, cache_dir: Path, effort: str = "medium"):
    """A structured connection to Claude through the site config's Databricks gateway (``model``: haiku, sonnet,
    opus or an endpoint name), as the guideline stage uses it."""
    from matchminer_ai.config import load_default_preset
    from matchminer_ai.llm.backends import build_llm_runtime_config
    from matchminer_ai.llm.connections import claude_connection, connect_remote, connect_section
    from matchminer_ai.llm.structured import resolve_structured_config

    from ._guideline_generation import Client

    config = load_default_preset()
    connection = claude_connection(model)
    connect_remote(config, connection)
    connect_section(config.guideline, "guideline", connection)
    runtime = build_llm_runtime_config("guideline", dict(config.guideline), config=config)
    params = {"max_tokens": 32000, "reasoning_effort": effort}
    runtime.update(tokenizer_mode="bytes", context_window=200_000, max_concurrent_requests=workers,
                   reasoning_effort=effort, sampling_params=dict(params),
                   capacity_retry_initial_seconds=10.0, capacity_retry_max_seconds=120.0)
    runtime["remote"] = {**runtime["remote"], "request_params": dict(params)}
    llm, _ = resolve_structured_config(runtime, cache_dir=cache_dir, client_type=Client)
    return llm, Client


def _identity(llm) -> dict:
    settings = json.loads(json.dumps(llm.public_dict()))
    for key in ("timeout", "attempts", "api_key_env", "stream", "max_concurrent_requests", "transport_base_url",
                "capacity_retry_initial_seconds", "capacity_retry_max_seconds"):
        settings.pop(key, None)
    return settings


def build_catalogs(sources, output, *, version, model="sonnet", workers=24, limit=None, allow_failures=False,
                   notify=print):
    """Build (or resume) the catalogs in ``output``; return the overall status."""
    from ._guideline_pipeline import parallel_jobs

    output = Path(output).resolve()
    entries = pathway_spaces(read_navigations(sources))
    if limit:
        # A pilot: a seeded spread across pathways.
        import random

        entries = random.Random(23).sample(entries, min(limit, len(entries)))
    output.mkdir(parents=True, exist_ok=True)
    llm, client_type = claude_config(model, workers, output / "checkpoints")
    prompt_files = resources.files("matchminer_ai.prompts")
    config = {
        "builder": VERSION,
        "cohort_criteria": CRITERIA_VERSION,
        "prompt_resources_sha256": {name: digest(prompt_files.joinpath(name).read_bytes())
                                    for name in (*PROMPT_FILES, *CRITERIA_PROMPT_FILES)},
        "llm": _identity(llm),
        "version": version,
    }
    config_id = digest(config)
    with directory_lock(output):
        config_path = output / "run_config.json"
        if config_path.exists() and read_json(config_path).get("config_sha256") != config_id:
            raise ValueError("The model, prompts, builder or version changed; choose a new output folder")
        atomic_json(config_path, {**config, "config_sha256": config_id, "package_version": __version__,
                                  "sources": [Path(s).name for s in sources], "llm_runtime": llm.public_dict(),
                                  "runtime": {"workers": workers, "limit": limit}})
        # The navigations as read (pathway content only), for review and reruns.
        (output / "navigations.jsonl").write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries), encoding="utf-8")
        state = {"status": "running", "stage": "spaces", "navigations": len(entries), "updated_utc": now()}
        atomic_json(output / "status.json", state)
        client = client_type(llm, output / "checkpoints")
        run_jobs = partial(parallel_jobs, notify=notify)

        def one_space(key, entry):
            return client.complete(key, space_messages(entry), SPACE_SCHEMA, validate_space)

        notify(f"structuring {len(entries)} navigations")
        spaces, failed = run_jobs([(SPACE_JOB + e["navigation_id"], e) for e in entries], workers, one_space)
        by_pathway: dict[str, list[dict]] = {}
        for entry in entries:
            by_pathway.setdefault(entry["pathway"], []).append(entry)
        sources_by_pathway = {}
        for pathway, members in by_pathway.items():
            source_sha = digest([{k: e[k] for k in ("navigation", "regimens")} for e in members])
            sources_by_pathway[pathway] = {
                "disease": f"dfci-pathways-{slug(pathway)}",
                "title": f"{pathway} (DFCI Pathways)",
                "pathway": pathway,
                "version": version,
                "source_kind": SOURCE_KIND,
                "workup_available": False,
                "source_sha256": source_sha,
                "source_fingerprint": digest({"source_sha256": source_sha, "builder": VERSION}),
                "navigations": len(members),
            }
        drafts = {}
        for entry in entries:
            value = spaces.get(SPACE_JOB + entry["navigation_id"])
            if value is not None:
                drafts[entry["navigation_id"]] = make_record(entry, value, sources_by_pathway[entry["pathway"]])

        state.update(stage="cohort_criteria", updated_utc=now())
        atomic_json(output / "status.json", state)

        def one_criteria(key, record):
            title = f"DFCI Pathways: {record['source']['title']}"
            value = client.complete(key, criteria_messages(record, title), CRITERIA_SCHEMA,
                                    lambda v: validate_criteria(record["space"], v))
            return with_cohort_criteria(record, value)

        notify(f"writing cohort-style key criteria for {len(drafts)} spaces")
        done, failed_criteria = run_jobs([(CRITERIA_JOB + nid, r) for nid, r in drafts.items()], workers, one_criteria)
        failed.update(failed_criteria)
        if failed and not allow_failures:
            state.update(status="failed", updated_utc=now(), failures=len(failed))
            atomic_json(output / "status.json", state)
            raise RuntimeError(f"{len(failed)} requests failed; rerun to resume (or --allow-failures to skip them)")
        records = {r["paradigm_id"]: r for r in done.values()}
        written = []
        for pathway, members in sorted(by_pathway.items()):
            rows = [records[f"dfci-pathways-{slug(pathway)}-{e['navigation_id']}"] for e in members
                    if f"dfci-pathways-{slug(pathway)}-{e['navigation_id']}" in records]
            if not rows:
                continue
            for number, row in enumerate(rows, 1):
                row["clinical_space_number"] = number
            folder = output / slug(pathway)
            folder.mkdir(exist_ok=True)
            export(folder, rows)
            atomic_json(folder / "sources.json", sources_by_pathway[pathway])
            audit = audit_catalog(folder, llm.model)
            atomic_json(folder / "validation.json", audit)
            atomic_json(folder / "status.json", {
                "status": "complete", "stage": "export", "paradigms": len(rows), "updated_utc": now(),
                "navigations": len(members), "skipped": len(members) - len(rows), "review_required": True,
                "clinical_completeness": "not_established"})
            written.append({"pathway": pathway, "folder": folder.name, "spaces": len(rows)})
        state.update(status="complete", stage="export", updated_utc=now(), catalogs=len(written),
                     spaces=sum(w["spaces"] for w in written), skipped=sorted(failed))
        atomic_json(output / "status.json", state)
    notify(f"{state['spaces']} spaces in {len(written)} pathway catalogs ({len(failed)} navigations skipped)")
    return state


def export(folder: Path, rows: list[dict]) -> None:
    """``paradigms.jsonl`` (the catalog), ``trial_spaces.csv`` and a readable ``report.md``."""
    import csv
    import io

    from matchminer_ai._storage import atomic_text

    atomic_text(folder / "paradigms.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    stream = io.StringIO(newline="")
    fields = ["space_trial_id", "trial_id", "clinical_space_number", "clinical_space_summary",
              "general_exclusion_criteria", "paradigm_id"]
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(folder / "trial_spaces.csv", stream.getvalue())
    lines = [f"# {rows[0]['source']['title']}", "", NOTICE, ""]
    for row in rows:
        lines += [f"## {row['name']}", "", f"`{row['paradigm_id']}`", "", "Navigation:", "",
                  *[f"    {node}" for node in navigation_lines(row["navigation"])], "",
                  row["clinical_space_summary"], "", "**Cohort key criteria:**", "",
                  *[line + "  " for line in row["key_criteria"].splitlines()], "", "### Treatment options", ""]
        lines += [f"- **{o['name']}** ({o['category']})" for o in row["treatment_options"]] or ["None recorded."]
        if row["uncertainties"]:
            lines += ["", "### Uncertainties", "", *[f"- {u}" for u in row["uncertainties"]]]
        lines.append("")
    atomic_text(folder / "report.md", "\n".join(lines) + "\n")


def audit_catalog(folder: Path, model: str) -> dict:
    """Structural checks: the records load as a catalog, every space's criteria still validate and render to its
    ``key_criteria``, and every option is a regimen of its navigation. Not clinical validation."""
    from ._guideline_cohort_criteria import render_criteria
    from .guideline_catalog import _validate_catalog

    import pandas as pd

    content = (folder / "paradigms.jsonl").read_bytes()
    rows = [json.loads(line) for line in content.decode("utf-8").splitlines() if line.strip()]
    _validate_catalog(pd.DataFrame(rows))
    for row in rows:
        validate_criteria(row["space"], {"criteria": row["key_criteria_items"]})
        if row["key_criteria"] != render_criteria(row["key_criteria_items"]):
            raise ValueError(f"{row['paradigm_id']}: key_criteria differs from its items")
        if row["diagnostic_workup"]:
            raise ValueError(f"{row['paradigm_id']}: navigations name no workup")
    return {
        "status": "passed",
        "paradigms": len(rows),
        "paradigms_sha256": digest(content),
        "builder": VERSION,
        "cohort_criteria": CRITERIA_VERSION,
        "model": model,
        "treatment_options": sum(len(r["treatment_options"]) for r in rows),
        "clinical_correctness": "not established by these structural checks",
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", nargs="+", required=True, help="Navigation tables (.xlsx or .csv)")
    p.add_argument("--output", required=True, help="The catalog root (one folder per pathway)")
    p.add_argument("--version", required=True, help="The source edition, e.g. the navigations' date range")
    p.add_argument("--model", default="sonnet", help="haiku, sonnet, opus or a gateway endpoint name")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--limit", type=int, default=None, help="A seeded sample of navigations (a pilot)")
    p.add_argument("--allow-failures", action="store_true", help="Publish without navigations whose requests failed")
    args = p.parse_args(argv)
    build_catalogs(args.source, args.output, version=args.version, model=args.model, workers=args.workers,
                   limit=args.limit, allow_failures=args.allow_failures)


if __name__ == "__main__":
    main()
