"""The Benchmarking tab's **Guideline concordance** view: a grand retrospective run's guideline stages, as aggregates.

A run root of ``evaluation.grand_retro`` with a ``guidelines/``, ``workup/`` or ``treatment/`` stage that has written
its ``counts.json`` (``grand_retro.guidelines``) is a concordance run. Its view (``view``) holds aggregates only:

- **guidelines:** the stage's counts, the share of timepoints (and of timepoints before a new treatment) whose top
  NCCN space is a match, and the matched timepoints by disease (``timepoint_spaces.parquet``).
- **workup:** the stage's counts; completion by guideline (checked decision points, item checks, share of items
  done, mean completion per decision point); completion by item (items with at least ``MIN_ITEM_CHECKS`` checks:
  done, not done, unknown); the distribution of completion per decision point (``COMPLETION_BINS``); and each
  ``training.workup_notes evaluate`` result in ``label_data/`` (``metrics_<tag>.json``: per question and per
  patient item, a decision model with or without the workup LoRA against the Nemotron labels).
- **treatment:** the stage's counts; the verdicts of the timepoints checked and of the decision points among them;
  concordance (a verdict in ``CONCORDANT``, among verdicts other than too vague) overall and by guideline (decision
  points); and the treatment options most often matched per guideline (catalog names).
- **workup_decision_model** and **treatment_decision_model** (when those stages have run): the same views of the
  checks answered by MatchEval with its LoRA adapters instead of the LLM (``grand_retro.guidelines``), with the engine
  (model and adapter, from the stage receipt) and the stage's ``agreement.json`` (agreement with the LLM's answers;
  the page's toggle shows either engine).

The tables are read column by column, and only the columns these aggregates need: never the patient, timepoint or
note IDs, the treatment given, the LLM's reasons or any note. The stages' ``report.md`` files are not served (their
breakdowns are not suppressed). Small cells are suppressed as Table 1 suppresses them
(``evaluation.demographics.suppress``): a count of 1 to 10 shows as <11, and within a breakdown that has a shown
total, larger counts are hidden as * until no hidden count follows from the total; a row's metrics are hidden when
it has fewer than 11 decision points, and a row whose count is hidden (*) keeps its rates but not its other counts.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

SMALL = 11  # evaluation.demographics.SMALL
STAGES = ("guidelines", "workup", "treatment")
#: The same checks by MatchEval + LoRA adapters (grand_retro.guidelines WORKUP_DM, TREATMENT_DM).
DM_STAGES = ("workup_decision_model", "treatment_decision_model")
MIN_ITEM_CHECKS = 20
#: Verdicts counted as concordant (grand_retro.guidelines.CONCORDANT).
CONCORDANT = ("listed", "listed_conditions_unclear")
NO_VERDICT = "No verdict (the answer could not be read)"
#: Per-decision-point completion (done / items) bins: key, label, low, high (inclusive bounds; None: open).
COMPLETION_BINS = (("none", "None done", 0.0, 0.0), ("lt25", "Under 25%", None, 0.25),
                   ("25", "25–49%", 0.25, 0.5), ("50", "50–74%", 0.5, 0.75), ("75", "75–99%", 0.75, 1.0),
                   ("all", "All done", 1.0, 1.0))
TOP_OPTIONS = 5
#: counts.json keys that count catalog entries, not patients (never suppressed).
CATALOG_COUNTS = frozenset({"spaces", "catalogs", "matched_diseases", "matched_spaces"})
#: Breakdowns within a stage's counts.json: the keys (a prefix ends in _) and the total they partition.
COUNT_SECTIONS = {"guidelines": [(("timepoints_matched", "timepoints_no_match"), "timepoints")],
                  "workup": [(("items_done", "items_not_done", "items_unknown"), "items")],
                  "treatment": [(("verdict_",), "timepoints_checked")]}
#: Counts of a subset beside their total in a stage's counts.json: (subset, total, the one hidden when the rest is
#: 1 to 10), each a breakdown of two cells (the subset and the rest), so that a small rest does not follow from the
#: two. A subset that is the exact total of a breakdown on the page (checked decision points, checked timepoints)
#: stays, and its pair's total is hidden instead.
COUNT_PAIRS = {"guidelines": [("new_tx_timepoints_matched", "new_tx_timepoints", "new_tx_timepoints_matched")],
               "workup": [("decision_points_with_summary", "decision_points", "decision_points_with_summary"),
                          ("decision_points_matched", "decision_points", "decision_points_matched"),
                          ("decision_points_checked", "decision_points_matched", "decision_points_matched"),
                          ("decision_points_all_done", "decision_points_checked", "decision_points_all_done"),
                          ("decision_points_with_unknown", "decision_points_checked", "decision_points_with_unknown")],
               "treatment": [("timepoints_matched", "timepoints", "timepoints_matched"),
                             ("timepoints_checked", "timepoints_matched", "timepoints_matched"),
                             ("trial_only", "timepoints", "trial_only")]}
HIDDEN = {"n": None, "pct": None, "text": f"<{SMALL}"}


def is_run(directory: Path) -> bool:
    return any((Path(directory) / s / "counts.json").is_file() for s in STAGES)


def read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------------------------------------- suppression


def cells(counts, total) -> list[dict]:
    """A breakdown's display cells (``demographics.suppress``): {n, pct, text}, hidden counts with text <11 or *."""
    from matchminer_ai.evaluation.demographics import suppress

    return suppress([int(c) for c in counts], total)


def lone(n) -> dict | None:
    """A count shown on its own (no total beside it): 1 to 10 as <11."""
    if n is None:
        return None
    n = int(n)
    return dict(HIDDEN) if 0 < n < SMALL else {"n": n, "pct": None, "text": None}


def rate(k, n) -> dict:
    """``k`` of ``n`` as {n: k, pct, text}: the pair (k, n - k) suppressed as a breakdown of ``n``, so neither a small
    count nor its complement follows from the percentage; no rate of fewer than 11."""
    k, n = int(k), int(n)
    if not n:
        return {"n": 0, "pct": None, "text": None}
    if n < SMALL:
        return dict(HIDDEN)
    cell = cells([k, n - k], n)[0]
    if cell["text"]:
        return {"n": None, "pct": None, "text": cell["text"]}
    return {"n": k, "pct": 100.0 * k / n, "text": None}


def counts_view(stage: str, counts) -> dict | None:
    """A stage's counts.json for the page: patient counts of 1 to 10 as <11, its breakdowns (and each subset beside
    its total, ``COUNT_PAIRS``) as Table 1 suppresses them."""
    if not isinstance(counts, dict):
        return None
    out = dict(counts)
    handled = set()

    def count(key):
        value = counts.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    for key, total, hide in COUNT_PAIRS.get(stage, ()):
        k, n = count(key), count(total)
        if k is None or n is None or k > n:
            continue
        cell = cells([k, n - k], n)[0]
        if cell["text"]:
            out[hide] = cell["text"] if hide == key else "*"
            handled.add(hide)
    for keys, total in COUNT_SECTIONS.get(stage, ()):
        names = [k for k in counts if any(k == p or (p.endswith("_") and k.startswith(p)) for p in keys)
                 and isinstance(counts[k], int) and not isinstance(counts[k], bool)]
        if not names:
            continue
        for name, cell in zip(names, cells([counts[k] for k in names], counts.get(total))):
            out[name] = cell["n"] if cell["text"] is None else cell["text"]
            handled.add(name)
    for key, value in counts.items():
        if key in handled or key in CATALOG_COUNTS or isinstance(value, bool) or not isinstance(value, int):
            continue
        if 0 < value < SMALL:
            out[key] = f"<{SMALL}"
    return out


# ------------------------------------------------------------------------------------------------- reading


def read_columns(path: Path, wanted):
    """Only ``wanted`` columns of a Parquet table (those it has)."""
    import pandas as pd
    import pyarrow.parquet as pq

    names = set(pq.read_schema(path).names)
    return pd.read_parquet(path, columns=[c for c in wanted if c in names])


def number(value) -> float | None:
    """A finite float, else None (NaN, a missing mean)."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def flag(frame, column):
    import pandas as pd

    if column not in frame:
        return pd.Series(False, index=frame.index)
    return frame[column].fillna(False).astype(bool)


def labels(frame, column, missing):
    import pandas as pd

    if column not in frame:
        return pd.Series(missing, index=frame.index)
    return frame[column].astype(object).where(frame[column].notna(), missing).astype(str)


def finished_at(folder: Path) -> str | None:
    receipt = read_json(folder / "stage_receipt.json") or {}
    return (receipt.get("provenance") or {}).get("finished_at")


def stamp(directory: Path) -> tuple:
    """What the view depends on (paths and modification times), to cache it."""
    paths = [directory / s / n for s in (*STAGES, *DM_STAGES) for n in ("counts.json", "stage_receipt.json")]
    paths += [directory / "guidelines" / "timepoint_spaces.parquet", directory / "workup" / "label_data" / "pairs.json"]
    paths += [directory / s / n for s in ("workup", DM_STAGES[0])
              for n in ("decision_points.parquet", "workup_items.parquet")]
    paths += [directory / s / "treatment_checks.parquet" for s in ("treatment", DM_STAGES[1])]
    paths += [directory / s / "agreement.json" for s in DM_STAGES]
    paths += sorted((directory / "workup" / "label_data").glob("metrics_*.json"))
    return tuple((str(p), p.stat().st_mtime) for p in paths if p.exists())


# ------------------------------------------------------------------------------------------------- stages


def guidelines_view(folder: Path) -> dict | None:
    counts = read_json(folder / "counts.json")
    if counts is None:
        return None
    out = {"counts": counts_view("guidelines", counts), "finished_at": finished_at(folder), "matched": None,
           "new_treatment_matched": None, "diseases": []}
    path = folder / "timepoint_spaces.parquet"
    if path.is_file():
        frame = read_columns(path, ["match", "disease", "new_tx_30d"])
        match = flag(frame, "match")
        out["matched"] = rate(match.sum(), len(frame))
        new_tx = flag(frame, "new_tx_30d")
        if new_tx.any():
            out["new_treatment_matched"] = rate((match & new_tx).sum(), new_tx.sum())
        diseases = labels(frame[match], "disease", "(no disease recorded)").value_counts()
        out["diseases"] = [{"disease": name, "timepoints": cell} for name, cell in
                           zip(diseases.index, cells(diseases.tolist(), int(match.sum())))]
    return out


def completion_bins(values) -> list[dict]:
    import numpy as np

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    counts = []
    for key, _label, low, high in COMPLETION_BINS:
        if key == "none":
            counts.append(int((values == 0).sum()))
        elif key == "all":
            counts.append(int((values >= 1).sum()))
        elif low is None:
            counts.append(int(((values > 0) & (values < high)).sum()))
        else:
            counts.append(int(((values >= low) & (values < high)).sum()))
    return [{"key": key, "label": label, "decision_points": cell}
            for (key, label, _l, _h), cell in zip(COMPLETION_BINS, cells(counts, len(values)))]


def workup_by_guideline(checked) -> dict:
    guideline = labels(checked, "guideline", "(no guideline)")
    rows = []
    for name, group in checked.groupby(guideline, sort=False):
        items = int(group["items"].sum()) if "items" in group else 0
        done = int(group["done"].sum()) if "done" in group else 0
        completion = group["completion"].mean() if "completion" in group else None
        rows.append((name, len(group), items, done, completion))
    rows.sort(key=lambda r: (-r[1], r[0]))
    out = []
    for (name, n, items, done, completion), cell in zip(rows, cells([r[1] for r in rows], len(checked))):
        metrics = cell["text"] != f"<{SMALL}"  # fewer than 11 decision points: no metrics
        out.append({"guideline": name, "decision_points": cell,
                    "items": lone(items) if cell["text"] is None else None,  # a hidden count's items would give it
                    "done_share": (done / items) if metrics and items else None,
                    "mean_completion": number(completion) if metrics else None})
    items = int(checked["items"].sum()) if "items" in checked else 0
    done = int(checked["done"].sum()) if "done" in checked else 0
    completion = checked["completion"].mean() if "completion" in checked and len(checked) else None
    enough = len(checked) >= SMALL
    total = {"guideline": "All guidelines", "decision_points": lone(len(checked)), "items": lone(items),
             "done_share": (done / items) if items and enough else None,
             "mean_completion": number(completion) if enough else None}
    return {"rows": out, "total": total}


def workup_by_item(states) -> list[dict]:
    import pandas as pd

    if states.empty or "item" not in states or "state" not in states:
        return []
    table = pd.crosstab(states["item"].astype(str), states["state"].astype(str))
    out = []
    for name, row in table.iterrows():
        checks = int(row.sum())
        if checks < MIN_ITEM_CHECKS:
            continue
        done, not_done, unknown = cells([int(row.get(s, 0)) for s in ("done", "not_done", "unknown")], checks)
        out.append({"item": str(name), "checks": checks, "done": done, "not_done": not_done, "unknown": unknown})
    return sorted(out, key=lambda r: (-r["checks"], r["item"]))


def metric_view(m) -> dict | None:
    """A ``training.workup_notes`` metrics block (n, positives, AUROC, AP, agreement, precision, recall)."""
    if not isinstance(m, dict):
        return None
    n = int(m.get("n") or 0)
    shown = n >= SMALL
    return {"n": lone(n), "positives": lone(m.get("positives")) if shown else None,
            **{k: (m.get(k) if shown else None) for k in ("auroc", "average_precision", "agreement", "precision",
                                                          "recall")}}


def lora_view(folder: Path) -> dict:
    """The workup label data's size and each evaluation of a decision model against its labels."""
    pairs = read_json(folder / "pairs.json") or {}
    label_data = None
    if pairs:
        tests = (pairs.get("pairs") or {}).get("test") if isinstance(pairs.get("pairs"), dict) else None
        label_data = {"decision_points": lone(tests), "items": lone(pairs.get("items")),
                      "note_rows": lone(pairs.get("note_rows")), "lookback_days": pairs.get("lookback_days"),
                      "labeled": (folder / "labels.jsonl").is_file()}
    evaluations = []
    for path in sorted(folder.glob("metrics_*.json")):
        m = read_json(path)
        if not isinstance(m, dict):
            continue
        adapter = m.get("adapter")
        evaluations.append({
            "tag": str(m.get("tag") or path.stem.removeprefix("metrics_")), "split": m.get("split"),
            "model": m.get("model"), "revision": m.get("revision"),
            "adapter": Path(str(adapter)).name if adapter else None, "cutoff": m.get("cutoff"),
            "states": lone(m.get("states")), "seconds": m.get("seconds"), "written": path.stat().st_mtime,
            "per_question": metric_view(m.get("per_question")),
            "per_patient_item": metric_view(m.get("per_patient_item"))})
    return {"label_data": label_data, "evaluations": evaluations}


def workup_view(folder: Path) -> dict | None:
    counts = read_json(folder / "counts.json")
    if counts is None:
        return None
    out = {"counts": counts_view("workup", counts), "finished_at": finished_at(folder), "by_guideline": None,
           "completion": [], "by_item": [], "min_item_checks": MIN_ITEM_CHECKS,
           "lora": lora_view(folder / "label_data")}
    path = folder / "decision_points.parquet"
    if path.is_file():
        frame = read_columns(path, ["guideline", "workup_checked", "items", "done", "completion"])
        checked = frame[flag(frame, "workup_checked")] if "workup_checked" in frame else frame[frame["items"].notna()]
        out["by_guideline"] = workup_by_guideline(checked)
        if "completion" in checked:
            out["completion"] = completion_bins(checked["completion"])
    path = folder / "workup_items.parquet"
    if path.is_file():
        out["by_item"] = workup_by_item(read_columns(path, ["item", "state"]))
    return out


def verdict_names():
    try:
        from matchminer_ai.matching.treatment_check import HEADLINES, VERDICTS
    except ImportError:  # pragma: no cover - the package always has it
        return (), {}
    return tuple(VERDICTS), dict(HEADLINES)


def treatment_view(folder: Path) -> dict | None:
    counts = read_json(folder / "counts.json")
    if counts is None:
        return None
    view = counts_view("treatment", counts)
    out = {"counts": view, "finished_at": finished_at(folder), "verdicts": [], "concordance": None,
           "by_guideline": [], "options": []}
    path = folder / "treatment_checks.parquet"
    if not path.is_file():
        for key in ("fraction_concordant", "fraction_listed_strict", "decision_points_fraction_concordant"):
            view.pop(key, None)  # not checkable against its counts here
        return out
    import pandas as pd

    frame = read_columns(path, ["checked", "decision_point", "verdict", "guideline", "matched_options"])
    checked = frame[flag(frame, "checked")]
    verdict = checked["verdict"] if "verdict" in checked else pd.Series(None, index=checked.index, dtype=object)
    point = flag(checked, "decision_point")
    order, headlines = verdict_names()
    names = [*order, *sorted({str(v) for v in verdict.dropna()} - set(order)), None]
    at_tp = [int(verdict.isna().sum()) if v is None else int((verdict == v).sum()) for v in names]
    at_dp = [int((verdict.isna() & point).sum()) if v is None else int(((verdict == v) & point).sum()) for v in names]
    out["verdicts"] = [{"verdict": v or "none", "label": headlines.get(v, v) if v else NO_VERDICT,
                        "concordant": v in CONCORDANT, "timepoints": a, "decision_points": b}
                       for v, a, b in zip(names, cells(at_tp, len(checked)), cells(at_dp, int(point.sum())))]

    decided = verdict.notna() & verdict.ne("too_vague")
    concordant = verdict.isin(CONCORDANT)
    listed = verdict.eq("listed")
    out["concordance"] = {
        "timepoints": {"decided": lone(decided.sum()), "concordant": rate((decided & concordant).sum(), decided.sum()),
                       "listed": rate((decided & listed).sum(), decided.sum())},
        "decision_points": {"decided": lone((decided & point).sum()),
                            "concordant": rate((decided & point & concordant).sum(), (decided & point).sum())}}
    # counts.json's fractions, suppressed as the rates they are
    for key, cell in (("fraction_concordant", out["concordance"]["timepoints"]["concordant"]),
                      ("fraction_listed_strict", out["concordance"]["timepoints"]["listed"]),
                      ("decision_points_fraction_concordant", out["concordance"]["decision_points"]["concordant"])):
        if key in view and cell["text"]:
            view[key] = cell["text"]

    rows = checked[decided & point]
    guideline = labels(rows, "guideline", "(no guideline)")
    groups = []
    for name, group in rows.groupby(guideline, sort=False):
        groups.append((name, len(group), int(verdict.loc[group.index].isin(CONCORDANT).sum()), group))
    groups.sort(key=lambda g: (-g[1], g[0]))
    for (name, n, k, group), cell in zip(groups, cells([g[1] for g in groups], len(rows))):
        small = cell["text"] == f"<{SMALL}"
        share = None if small else rate(k, n)
        if share is not None and cell["text"]:  # the row's count is hidden (*): its rate stays, not its count
            share = {**share, "n": None}
        out["by_guideline"].append({"guideline": name, "decision_points": cell, "concordant": share})
        if not small and "matched_options" in group:
            tally: dict[str, int] = {}
            for options in group["matched_options"]:
                if options is None:
                    continue
                for option in dict.fromkeys(str(o) for o in list(options) if o is not None):
                    tally[option] = tally.get(option, 0) + 1
            top = sorted(tally.items(), key=lambda t: (-t[1], t[0]))[:TOP_OPTIONS]
            if top:
                out["options"].append({"guideline": name,
                                       "options": [{"name": o, "decision_points": lone(c)} for o, c in top]})
    return out


def engine_view(folder: Path) -> dict | None:
    """The model and adapter a decision-model stage used (its receipt's identity): names and revisions only."""
    identity = ((read_json(folder / "stage_receipt.json") or {}).get("identity") or {}).get("decision_model")
    if not isinstance(identity, dict):
        return None
    return {"model": identity.get("model_name"), "revision": identity.get("revision"),
            "adapter": identity.get("adapter"), "adapter_revision": identity.get("adapter_fingerprint"),
            "cutoffs": identity.get("cutoffs")}


def agreement_view(folder: Path, kind: str) -> dict | None:
    """A decision-model stage's agreement with the LLM stage (``agreement.json``), suppressed as the page's counts."""
    a = read_json(folder / "agreement.json")
    if not isinstance(a, dict):
        return None
    if kind == "workup":
        n = int(a.get("items_compared") or 0)
        keys = ("both_done", "llm_done_only", "dm_done_only", "neither_done")
        shown = cells([int(a.get(k) or 0) for k in keys], n) if n else []
        return {"items_compared": lone(n), "items_unsettled": lone(a.get("items_unsettled")),
                "cells": dict(zip(keys, shown)),
                "agreement": a.get("agreement") if n >= SMALL else None}
    n = int(a.get("checks_compared") or 0)
    order, headlines = verdict_names()
    confusion = []
    for v in order:
        row = (a.get("confusion") or {}).get(v) or {}
        counts = [int(row.get(w) or 0) for w in order]
        confusion.append({"verdict": v, "label": headlines.get(v, v), "total": lone(sum(counts)),
                          "cells": cells(counts, sum(counts)) if sum(counts) else [lone(0)] * len(order)})
    shown = n >= SMALL
    return {"checks_compared": lone(n), "verdicts": [{"verdict": v, "label": headlines.get(v, v)} for v in order],
            "confusion": confusion,
            **{k: (a.get(k) if shown else None) for k in ("verdict_agreement", "listed_agreement",
                                                          "concordant_agreement")}}


def llm_model(folder: Path) -> str | None:
    """The LLM an LLM stage asked (its receipt's identity)."""
    identity = (read_json(folder / "stage_receipt.json") or {}).get("identity") or {}
    return identity.get("model") if isinstance(identity.get("model"), str) else None


def dm_view(stage_view, folder: Path, kind: str) -> dict | None:
    """A decision-model stage's view (as the LLM stage's), with its engine and agreement."""
    if stage_view is None:
        return None
    if kind == "workup":
        stage_view.pop("lora", None)  # the LoRA fidelity block belongs to the LLM labels
    return {**stage_view, "engine": engine_view(folder), "agreement": agreement_view(folder, kind)}


def view(directory: Path) -> dict:
    """A concordance run's aggregates (see the module)."""
    directory = Path(directory)
    from matchminer_ai.evaluation.demographics import RULE

    return {"name": directory.name, "folder": directory.parent.name, "rule": RULE, "small": SMALL,
            "concordant_verdicts": list(CONCORDANT),
            "llm_models": {"workup": llm_model(directory / "workup"), "treatment": llm_model(directory / "treatment")},
            "guidelines": guidelines_view(directory / "guidelines"),
            "workup": workup_view(directory / "workup"),
            "treatment": treatment_view(directory / "treatment"),
            "workup_decision_model": dm_view(workup_view(directory / DM_STAGES[0]), directory / DM_STAGES[0],
                                             "workup"),
            "treatment_decision_model": dm_view(treatment_view(directory / DM_STAGES[1]), directory / DM_STAGES[1],
                                                "treatment")}
