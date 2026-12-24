"""Stages ``fidelity_trials`` and ``fidelity_guidelines``: distillation fidelity of MatchEval on the grand
retrospective's own candidates. Nemotron is the reference: the training teacher, through training's labeler and label
contracts (``evaluation.retro_fidelity.label``). This is the measurement ``evaluation.retro_fidelity`` made on the SOC
and enrollment cohorts.

**Sample.** ``guidelines.fidelity_timepoints``: a seeded ``--fidelity-patients`` patients, one timepoint each
(timepoints with a summary). The same timepoints serve both stages.

**fidelity_trials.** The cohort table is the run's trial universe without the synthetic-training trial sample
(``--training-trials``), so no trial the models were trained on is a candidate or a query.
- **Patient-centric queries:** each sampled timepoint's top ``CANDIDATES`` cohorts open at DFCI that day, by TrialSpace
  cosine (as the matching stage ranks them).
- **Trial-centric queries:** a seeded ``TRIAL_QUERIES`` (cohort, calendar year) queries among those with a qualifying
  patient. Qualifying is as in the matching stage's trial-centric view: each patient's most similar timepoint dated in
  the year while the cohort was open, the lookback before enrollment for enrolled patients, and earlier enrollees left
  out. Each query keeps its top ``CANDIDATES`` patients by similarity.
- **Rankers** (``evaluation.retro_fidelity`` names, so the dashboard labels them): ``trialspace_round2`` is the
  TrialSpace order. ``trialspace_round2_composite`` is the same candidates reranked by MatchEval's composite match
  score, which is how the app ranks them. Each ranker's list is its top ``TOP`` (20).
- **Labels:** the five match labels of every candidate pair, one request each, scored 0-6 (contract edbff870). The
  per-criterion label covers a stratified sample of ``CRITERIA_LINES`` lines (contract 7a7eb230; yes = the patient does
  not clearly fail the line): half from patient-centric and half from trial-centric composite top-20 pairs, in a seeded
  order, every checkable line of a pair (``retro_fidelity.lists.criteria_sample``). The boilerplate question is not
  asked: the grand retrospective's matching checks every criteria line, boilerplate lines included, and never calls
  the boilerplate check.
- **MatchEval:** P(yes) of the five match questions for every pair (``score_match_quality_pairs``), and of question 7
  for every checkable line of the sampled lines' pairs (``check_eligibility_criteria``). Both are scored as the
  matching stage scores them, through the same models.
- **Metrics:** ``retro_fidelity.metrics``'s, in its ``metrics.json`` layout: retrieval P@20 and mean 0-6 score per
  workflow and ranker (cluster-bootstrap CIs; patient-centric queries clustered by person, trial-centric by trial).
  The decision tables give AUROC, AUPRC, Brier, ECE and calibration per question, pooled (clustered by person) and per
  workflow (clustered by query), on every labeled pair and on each ranker's own lists. There are also per-criterion
  rows, and the same rows restricted to lines of MatchEval-reasonable pairs (the pairs the matching stage checks line
  by line).

**fidelity_guidelines.** The same timepoints' top ``GUIDELINE_CANDIDATES`` guideline spaces from the guidelines stage
(TrialSpace order, and MatchEval's composite rerank that picks the top space). Every pair gets Nemotron's five match
labels, compared with MatchEval's P(yes). Retrieval is reported at the top 1 and top 5 (both rankers list the same
20 spaces).

The label folders, corpus and scores are PHI and stay in the stage folder. ``metrics/metrics.json`` and ``report.md``
hold counts and metrics only, and logs carry counts only. ``run_status.json`` lets the dashboard's Benchmarking tab
list the run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    FIDELITY_GUIDELINES,
    FIDELITY_TRIALS,
    GUIDELINES,
    OUTCOMES,
    SUMMARIES,
    TRIALS,
    log,
    receipt_id,
    stage,
    stage_dir,
    write_json,
    write_parquet,
)

FIDELITY_REVISION = 1
CANDIDATES = 30
TOP = 20
TRIAL_QUERIES = 800
CRITERIA_LINES = 40000
GUIDELINE_CANDIDATES = 20
TEACHER_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4"
LABELS = ("reasonableness", "cancer_type", "burden", "treatment_history", "biomarker")


def _rf():
    from matchminer_ai.evaluation.retro_fidelity import common

    return common


def rankers():
    names = _rf().RANKERS
    return names[1], names[3]          # TrialSpace order; TrialSpace reranked by the composite score (as the app)


# ------------------------------------------------------------------------------------------------- status


class Status:
    """``run_status.json`` in the retro_fidelity orchestrator's layout (``jobs``: state, tries, exit, times)."""

    def __init__(self, folder: Path, jobs):
        self.path = Path(folder) / "run_status.json"
        old = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.jobs = {j: (old.get("jobs") or {}).get(j) or dict(state="pending", tries=0, exit=None, started=None,
                                                               finished=None) for j in jobs}
        self.save()

    def set(self, job, state, exit_code=None):
        row = self.jobs[job]
        if state == "running":
            row.update(state=state, tries=row["tries"] + 1, started=time.time(), finished=None, exit=None)
        else:
            row.update(state=state, finished=time.time(), exit=exit_code)
        self.save()

    def save(self):
        write_json({"jobs": self.jobs, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "released": None},
                   self.path)


# ------------------------------------------------------------------------------------------------- corpus


def patient_rows(texts: pd.DataFrame) -> list[dict]:
    """Labeler corpus patients (``retro_fidelity`` layout): id = summary key, the summary's key section and its other
    relevant history (``patient_sections``), person = an integer per patient. ``texts``: indexed by summary key,
    with patient_id, cancer_history_summary and general_exclusion_criteria_evidence."""
    from matchminer_ai.training.trialspace.data import patient_sections

    persons = {p: i for i, p in enumerate(sorted(texts.patient_id.astype(str).unique()))}
    rows = []
    for key, r in texts.iterrows():
        text, boilerplate = patient_sections({"cancer_history_summary": r.cancer_history_summary,
                                              "general_exclusion_criteria_evidence":
                                                  r.general_exclusion_criteria_evidence})
        rows.append(dict(id=key, text=text, boilerplate=boilerplate or "", split=_rf().SPLIT,
                         person=persons[str(r.patient_id)]))
    return sorted(rows, key=lambda r: r["id"])


def cohort_rows(cohorts: pd.DataFrame) -> list[dict]:
    """Labeler corpus cohorts: the cohort's key criteria, boilerplate criteria and tagged lines."""
    from matchminer_ai.trials.cohort_boilerplate import load_criteria_items

    def text(value):
        return value.strip() if isinstance(value, str) else ""

    rows = []
    for r in cohorts.itertuples(index=False):
        rows.append(dict(id=r.cohort_trial_id, trial_id=str(r.trial_id), source=str(r.cohort_source),
                         text=text(r.cohort_key_criteria), boilerplate=text(r.cohort_boilerplate_criteria),
                         items=load_criteria_items(r.cohort_criteria_items) if text(r.cohort_criteria_items) else [],
                         split=_rf().SPLIT, cohort_name=r.cohort_name if isinstance(r.cohort_name, str) else None))
    return sorted(rows, key=lambda r: r["id"])


def write_corpus(folder: Path, patients: list[dict], cohorts: list[dict], identity: dict):
    rf = _rf()

    def work():
        rf.write_jsonl(folder / "patients.jsonl", patients)
        rf.write_jsonl(folder / "cohorts.jsonl", cohorts)
        summary = dict(patients=len(patients), persons=len({p["person"] for p in patients}), cohorts=len(cohorts),
                       trials=len({c["trial_id"] for c in cohorts}), patient_sha256=rf.digest(patients),
                       cohort_sha256=rf.digest(cohorts))
        write_json(summary, folder / "corpus.json")
        return summary

    return rf.run_stage(folder, "retro-corpus", identity, ["patients.jsonl", "cohorts.jsonl", "corpus.json"], work)


def write_candidates(folder: Path, corpus: Path, rows: list[dict]):
    """The match candidates in a folder with a stage receipt (the labeler's identity names it)."""
    rf = _rf()

    def work():
        rf.write_jsonl(folder / "match_candidates.jsonl", rows)
        return dict(pairs=len(rows))

    return rf.run_stage(folder, "retro-lists", dict(version="grand-retro-fidelity-lists-v1",
                                                     corpus=rf.stage.receipt_id(corpus), pairs=rf.digest(
                                                         [[r["patient_id"], r["cohort_id"]] for r in rows])),
                        ["match_candidates.jsonl"], work)


def candidate_rows(lists: pd.DataFrame, trial_of: dict) -> list[dict]:
    """Every pair of ``lists`` once (``retro_fidelity.common.pair_rows``), its list positions in ``sources``."""
    return list(_rf().pair_rows(lists, "ranker", "ranker", trial_of))


# ------------------------------------------------------------------------------------------------- labels


def label_command(corpus: Path, candidates: Path, output: Path, task: str, servers: Path, caps: Path,
                  model: str = TEACHER_MODEL) -> list[str]:
    """``retro_fidelity.label`` with the flags of the retro fidelity runs (run.py), on ``servers`` (a registry whose
    ``servers[].url`` the teacher pool reads) under the per-server ceilings of ``caps``."""
    command = [sys.executable, "-m", "matchminer_ai.evaluation.retro_fidelity.label", "--corpus", str(corpus),
               "--candidates", str(candidates), "--output", str(output), "--task", task,
               "--server_urls_file", str(servers), "--concurrency-control-file", str(caps),
               "--teacher-model", model, "--teacher-tokenizer", model, "--teacher-context", "250000",
               "--max_concurrent_per_server", "1024", "--initial-concurrent-per-server", "96",
               "--pending-requests", "0", "--max-auto-pending-requests", "32768", "--max_attempts", "16",
               "--request_timeout", "7200", "--scheduler-adaptive-concurrency", "--label-client-processes", "1"]
    if os.environ.get("HF_HUB_CACHE"):
        command += ["--cache-dir", os.environ["HF_HUB_CACHE"]]
    return command


def start_label(command, log_path: Path):
    handle = open(log_path, "a")
    return subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)


def label_complete(folder: Path) -> bool:
    return (Path(folder) / "stage_receipt.json").exists()


def teacher_scores(folder: Path) -> dict:
    """(patient_id, cohort_id) -> {answers, score} from a match label folder's scores.jsonl."""
    from matchminer_ai.evaluation.retro_fidelity.metrics import match_score

    out = {}
    for row in _rf().read_jsonl(Path(folder) / "scores.jsonl"):
        if row["score"] != match_score(row["answers"]):
            raise ValueError("A teacher score disagrees with its answers")
        out[(row["patient_id"], row["cohort_id"])] = dict(answers=row["answers"], score=row["score"])
    return out


def teacher_lines(folder: Path) -> pd.DataFrame:
    from matchminer_ai.evaluation.retro_fidelity.metrics import criterion_yes, read_labels

    rows = [dict(patient_id=r["patient_id"], cohort_id=r["cohort_id"], number=int(r["number"]),
                 criterion_type=r["criterion_type"], yes=criterion_yes(r["criterion"]["answer"]))
            for r in read_labels(folder, ("patient_id", "cohort_id", "number", "criterion_type", "criterion", "task"))
            if r["task"] == "criteria"]
    return pd.DataFrame(rows, columns=["patient_id", "cohort_id", "number", "criterion_type", "yes"])


# ------------------------------------------------------------------------------------------------- MatchEval


def decide_match(pairs: pd.DataFrame, texts: pd.DataFrame, cohorts: pd.DataFrame, config, cache_dir: Path):
    """MatchEval's five match P(yes) and composite score for (summary_key, cohort_trial_id) pairs, cached."""
    from .matching import MATCH_COLUMNS, PairCache, score_pairs

    cache = PairCache(cache_dir, MATCH_COLUMNS)
    score_pairs(pairs, texts, cohorts, config, cache, "Fidelity")
    scored = cache.lookup(pairs[["summary_key", "cohort_trial_id"]].drop_duplicates().reset_index(drop=True))
    return pd.DataFrame({"patient_id": scored.summary_key, "cohort_id": scored.cohort_trial_id,
                         "match_quality_score": scored.match_quality_score,
                         **{f"p_{label}": scored[f"match_quality_{label}"] for label in LABELS}})


def decide_criteria(lines: list[dict], texts: pd.DataFrame, cohorts: pd.DataFrame, config, path: Path,
                    chunk: int = 512) -> pd.DataFrame:
    """MatchEval's question-7 P(yes) of the sampled lines (every checkable line of their pairs is asked, as
    inference asks them; the sampled ones are kept), saved in parts so a rerun resumes."""
    from matchminer_ai.matching import check_eligibility_criteria

    parts = Path(path)
    parts.mkdir(mode=0o700, parents=True, exist_ok=True)
    keys = sorted({(r["patient_id"], r["cohort_id"]) for r in lines})
    done = pd.concat([pd.read_parquet(p) for p in sorted(parts.glob("part-*.parquet"))], ignore_index=True) \
        if any(parts.glob("part-*.parquet")) else pd.DataFrame(columns=["patient_id", "cohort_id", "number",
                                                                          "criterion_type", "p_yes"])
    have = set(zip(done.patient_id, done.cohort_id))
    todo = [k for k in keys if k not in have]
    items = cohorts.set_index("cohort_trial_id").cohort_criteria_items
    log(f"Fidelity: question 7 for {len(todo)} pairs ({len(keys) - len(todo)} scored before)")
    for start in range(0, len(todo), chunk):
        block = todo[start:start + chunk]
        frame = pd.DataFrame({"patient_id": [p for p, _ in block], "cohort_trial_id": [c for _, c in block],
                              "cancer_history_summary": [texts.cancer_history_summary[p] for p, _ in block],
                              "general_exclusion_criteria_evidence":
                                  [texts.general_exclusion_criteria_evidence[p] for p, _ in block],
                              "cohort_criteria_items": [items[c] for _, c in block]})
        out = check_eligibility_criteria(frame, config=config)
        part = pd.DataFrame(dict(patient_id=out.patient_id.astype(str), cohort_id=out.cohort_trial_id.astype(str),
                                 number=out.criterion_number.astype(int), criterion_type=out.criterion_type,
                                 p_yes=out.criterion_pass_probability.astype(float)))
        # pairs without a checkable line still count as scored
        empty = [k for k in block if k not in set(zip(part.patient_id, part.cohort_id))]
        if empty:
            part = pd.concat([part, pd.DataFrame(dict(patient_id=[p for p, _ in empty], cohort_id=[c for _, c in empty],
                                                      number=-1, criterion_type=None, p_yes=np.nan))],
                             ignore_index=True)
        write_parquet(part, parts / f"part-{len(list(parts.glob('part-*.parquet'))):06d}.parquet")
        done = pd.concat([done, part], ignore_index=True)
        log(f"Fidelity: question 7, {min(start + chunk, len(todo))}/{len(todo)} pairs")
    done = done[done.number >= 0]
    wanted = pd.DataFrame([dict(patient_id=r["patient_id"], cohort_id=r["cohort_id"], number=int(r["number"]))
                           for r in lines])
    return wanted.merge(done, on=["patient_id", "cohort_id", "number"], how="left")


# ------------------------------------------------------------------------------------------------- lists


def trial_centric_tops(tp, vectors, cohorts, cohort_vectors, enrollments, years, k=CANDIDATES):
    """Each (cohort, year)'s top ``k`` patients (their most similar qualifying timepoint), as the matching stage
    ranks them: rows cohort_trial_id, year, rank, similarity_score, tp_row."""
    from .matching import iter_rankings

    rows = []
    for cid, year, reps, sims, _extras in iter_rankings(tp, vectors, cohorts, cohort_vectors, enrollments, years,
                                                         "cpu"):
        for rank, (row, sim) in enumerate(zip(reps[:k], sims[:k]), 1):
            rows.append((cid, int(year), rank, float(sim), int(row)))
    return pd.DataFrame(rows, columns=["cohort_trial_id", "year", "rank", "similarity_score", "tp_row"])


def composite_lists(candidates: pd.DataFrame, decide: pd.DataFrame, b: str, d: str) -> pd.DataFrame:
    """Ranker ``b`` (the candidates' similarity order) and ``d`` (the same candidates reranked by the composite match
    score, then similarity, then cohort ID), every candidate kept with its rank (metrics cut at ``TOP``)."""
    scored = candidates.merge(decide[["patient_id", "cohort_id", "match_quality_score"]],
                              on=["patient_id", "cohort_id"], how="left")
    first = scored.assign(ranker=b)
    second = scored.sort_values(["workflow", "query_id", "match_quality_score", "similarity_score", "cohort_id"],
                                ascending=[True, True, False, False, True], kind="stable").copy()
    second["rank"] = second.groupby(["workflow", "query_id"], sort=False).cumcount() + 1
    second["ranker"] = d
    return pd.concat([first, second], ignore_index=True)[
        ["workflow", "ranker", "query_id", "patient_id", "cohort_id", "rank", "similarity_score",
         "match_quality_score"]]


# ------------------------------------------------------------------------------------------------- metrics


def decision_tables(pairs, teacher, decide, cluster_of, draws, seed):
    from matchminer_ai.evaluation.retro_fidelity.metrics import clustered_bootstrap

    keys = [k for k in pairs if k in teacher and k in decide.index]
    out = {}
    for label in LABELS:
        y = [teacher[k]["answers"][label] == "yes" for k in keys]
        p = decide.loc[keys, f"p_{label}"].to_numpy(dtype=float) if keys else np.array([])
        out[label] = clustered_bootstrap(y, p, [cluster_of(k) for k in keys], draws=draws, seed=seed)
    return out


def criterion_tables(lines: pd.DataFrame, clusters, draws, seed, suffix=""):
    from matchminer_ai.evaluation.retro_fidelity.metrics import clustered_bootstrap

    out = {}
    for name, part in ((f"criterion (all lines){suffix}", lines),
                       (f"criterion (inclusion lines){suffix}", lines[lines.criterion_type == "inclusion"]),
                       (f"criterion (exclusion lines){suffix}", lines[lines.criterion_type == "exclusion"])):
        out[name] = clustered_bootstrap(part.yes.to_numpy(), part.p_yes.to_numpy(), clusters(part), draws=draws,
                                        seed=seed)
    return out


def assemble_metrics(lists: pd.DataFrame, teacher: dict, decide: pd.DataFrame, person_of: dict,
                     query_cluster: dict, lines: pd.DataFrame | None, *, top=TOP, draws=1000, seed=42,
                     retrieval_tops=(TOP,), by_ranker=True) -> dict:
    """``retro_fidelity.metrics``'s metrics.json layout over the grand retrospective's lists.

    ``lists``: workflow, ranker, query_id, patient_id, cohort_id, rank. ``decide``: indexed by (patient_id,
    cohort_id) with p_<label>. ``person_of``: summary key -> person. ``query_cluster[workflow](query_id)``: a query's
    cluster for retrieval CIs. ``lines``: per-criterion rows (patient_id, cohort_id, stratum workflow,
    criterion_type, yes, p_yes, reasonable) or None."""
    from matchminer_ai.evaluation.retro_fidelity.metrics import retrieval_metrics

    rf = _rf()
    result = {}
    for k in retrieval_tops:
        retrieval = retrieval_metrics(lists, teacher, seed=seed, top=k, cluster_of=query_cluster)
        retrieval["paired_differences"] = {name: v for name, v in retrieval["paired_differences"].items() if v["n"]}
        result["retrieval" if k == retrieval_tops[-1] else f"retrieval_top{k}"] = retrieval

    def tables(frame, lines_part):
        out = {}
        pooled = list(dict.fromkeys(zip(frame.patient_id, frame.cohort_id)))
        out["pooled"] = decision_tables(pooled, teacher, decide, lambda key: person_of[key[0]], draws, seed)
        if lines_part is not None and len(lines_part):
            def by_person(part):
                return [person_of[p] for p in part.patient_id]
            out["pooled"].update(criterion_tables(lines_part, by_person, draws, seed))
            out["pooled"].update(criterion_tables(lines_part[lines_part.reasonable], by_person, draws, seed,
                                                  " - MatchEval-reasonable pairs"))
        for workflow in rf.WORKFLOWS:
            rows = frame[frame.workflow == workflow]
            if rows.empty:
                continue
            query_of = dict(zip(zip(rows.patient_id, rows.cohort_id), rows.query_id))
            keys = list(dict.fromkeys(query_of))
            out[workflow] = decision_tables(keys, teacher, decide, query_of.__getitem__, draws, seed)
            if lines_part is not None and len(lines_part):
                part = lines_part[lines_part.stratum == workflow]

                def by_query(sub):
                    return [query_of.get((a, b), a) for a, b in zip(sub.patient_id, sub.cohort_id)]
                out[workflow].update(criterion_tables(part, by_query, draws, seed))
                out[workflow].update(criterion_tables(part[part.reasonable], by_query, draws, seed,
                                                      " - MatchEval-reasonable pairs"))
        return out

    decision = tables(lists, lines)
    if by_ranker:
        decision["by_ranker"] = {}
        for ranker, group in lists[lists["rank"] <= top].groupby("ranker"):
            pairs = set(zip(group.patient_id, group.cohort_id))
            ranker_lines = None
            if lines is not None:
                ranker_lines = lines[[k in pairs for k in zip(lines.patient_id, lines.cohort_id)]]
            decision["by_ranker"][ranker] = {
                "counts": dict(list_rows=len(group), pairs=len(pairs),
                               pairs_with_match_labels=sum(k in teacher for k in pairs), boilerplate_combinations=0,
                               boilerplate_combinations_scored=0, boilerplate_combinations_labeled=0),
                **tables(group, ranker_lines)}
    result["decision"] = decision
    return result


def _fmt(cell, digits=3):
    if not isinstance(cell, dict) or cell.get("value") is None:
        return "–"
    v, lo, hi = cell["value"], cell.get("low"), cell.get("high")
    return f"{v:.{digits}f} ({lo:.{digits}f}–{hi:.{digits}f})" if lo is not None else f"{v:.{digits}f}"


def _mean(cell, digits=3):
    if not isinstance(cell, dict) or cell.get("mean") is None:
        return "–"
    return f"{cell['mean']:.{digits}f} ({cell['low']:.{digits}f}–{cell['high']:.{digits}f})"


def report(title: str, metrics: dict, notes: list[str]) -> str:
    lines = [f"# {title}", "", *notes, ""]
    for key in [k for k in metrics if k.startswith("retrieval")]:
        retrieval = metrics[key]
        lines += [f"## Retrieval (top {retrieval['top']})", "", "| Workflow / ranker | Queries | P@top | Mean 0-6 |",
                  "|---|---:|---:|---:|"]
        for name, row in retrieval["table"].items():
            lines.append(f"| {name} | {row['queries']} | {_mean(row['precision_at_top'])} | "
                         f"{_mean(row['mean_score'], 2)} |")
        lines.append("")
    for scope, tables in metrics.get("decision", {}).items():
        if scope == "by_ranker":
            continue
        lines += [f"## MatchEval against Nemotron: {scope}", "",
                  "| Question | n | Prevalence yes | AUROC | AUPRC (yes) | Brier | ECE |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name, cell in tables.items():
            if not cell.get("n"):
                continue
            lines.append(f"| {name} | {cell['n']} | {cell['prevalence_yes']:.3f} | {_fmt(cell.get('auroc'))} | "
                         f"{_fmt(cell.get('auprc_yes'))} | {_fmt(cell.get('brier'))} | {_fmt(cell.get('ece'))} |")
        lines.append("")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------- stages


def _servers_ready(servers: Path, caps: Path):
    for _ in range(60):
        if servers.exists() and caps.exists():
            return
        time.sleep(2)
    raise RuntimeError("The label server registry or its caps file is missing")


def _wait(children: dict, status: Status) -> None:
    for name, child in children.items():
        code = child.wait()
        status.set(name, "done" if code == 0 else "failed", code)
        if code:
            raise RuntimeError(f"Fidelity: {name} exited {code}")


def build_fidelity(root, name, *, servers, caps=None, model: str = TEACHER_MODEL, max_in_flight: int = 512,
                   patients: int = 2000, seed: int = 23, device: str = "cpu", training_trials=None, catalogs=None,
                   trial_queries: int = TRIAL_QUERIES, criteria_lines: int = CRITERIA_LINES) -> dict:
    caps = Path(caps) if caps else Path(servers).with_name(Path(servers).stem + "_caps.json")
    if name == FIDELITY_TRIALS:
        if not training_trials:
            raise SystemExit("--training-trials is needed for fidelity_trials (no training trials in a real "
                             "evaluation)")
        return build_fidelity_trials(root, servers=Path(servers), caps=caps, model=model, patients=patients,
                                     seed=seed, device=device, training_trials=training_trials,
                                     trial_queries=trial_queries, criteria_lines=criteria_lines)
    if name == FIDELITY_GUIDELINES:
        if not catalogs:
            raise SystemExit("--catalogs (the guidelines stage's) is needed for fidelity_guidelines")
        return build_fidelity_guidelines(root, servers=Path(servers), caps=caps, model=model, patients=patients,
                                         seed=seed, catalogs=catalogs)
    raise ValueError(name)


def build_fidelity_trials(root, *, servers: Path, caps: Path, model, patients, seed, device, training_trials,
                          trial_queries, criteria_lines) -> dict:
    from matchminer_ai.evaluation.retro_cohorts.trials import load_training_nct_ids
    from matchminer_ai.evaluation.retro_fidelity.lists import criteria_sample
    from matchminer_ai.labeling import contract_hash

    from . import definitions as d
    from .guidelines import fidelity_timepoints
    from .matching import (
        embed,
        first_enrollments,
        matching_config,
        models_identity,
        patient_centric_candidates,
        timepoint_summaries,
    )
    from .trials import load_trial_cohorts

    rf = _rf()
    b, dd = rankers()
    out = stage_dir(root, FIDELITY_TRIALS)
    config = matching_config(device, out / "model_metadata")
    excluded = load_training_nct_ids(training_trials)
    upstream = {"summaries": receipt_id(root, SUMMARIES), "trials": receipt_id(root, TRIALS),
                "outcomes": receipt_id(root, OUTCOMES)}
    identity = {"models": models_identity(config), "teacher": model,
                "contracts": {t: contract_hash(t) for t in ("match", "criteria")}, "patients": patients, "seed": seed,
                "candidates": CANDIDATES, "top": TOP, "trial_queries": trial_queries, "criteria_lines": criteria_lines,
                "excluded_trials": rf.digest(sorted(excluded)), "upstream": upstream, "revision": FIDELITY_REVISION}

    def work():
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
        status = Status(out, ["lists", "corpus", "label_match", "decide_match", "criteria_sample",
                              "label_criteria", "decide_criteria", "metrics"])
        write_json(design_notes(patients, trial_queries, criteria_lines, len(excluded)), out / "design_notes.json")
        status.set("lists", "running")
        tp = timepoint_summaries(root)
        tp["patient_id"] = tp.patient_id.astype(str)
        # iter_rankings needs the rows grouped by patient in np.unique's order
        tp = tp.sort_values(["patient_id", "timepoint_index"], kind="stable").reset_index(drop=True)
        cohorts = load_trial_cohorts(root)
        cohorts = cohorts[cohorts.cohort_key_criteria.fillna("").str.strip().ne("")]
        all_cohorts = len(cohorts)
        cohorts = cohorts[~cohorts.trial_id.astype(str).str.strip().str.upper().isin(excluded)].reset_index(drop=True)
        log(f"Fidelity (trials): {len(cohorts)} cohorts of {cohorts.trial_id.nunique()} trials "
            f"({all_cohorts - len(cohorts)} training-trial cohorts left out)")
        cohort_vectors = embed(cohorts[["cohort_trial_id", "cohort_key_criteria"]], "trial", config,
                               out / "embeddings" / "cohorts.parquet")
        vectors = _vectors(root, tp, config, out)
        sample = fidelity_timepoints(tp, patients, seed)
        pc, _ = patient_centric_candidates(sample, vectors, cohorts, cohort_vectors, CANDIDATES)
        pc = pd.DataFrame({"workflow": "patient_centric", "query_id": pc.timepoint_id.astype(str),
                           "patient_id": pc.summary_key, "cohort_id": pc.cohort_trial_id, "rank": pc["rank"],
                           "similarity_score": pc.similarity_score})
        years = list(range(pd.Timestamp(d.WINDOW_START).year, pd.Timestamp(d.WINDOW_END).year + 1))
        tops = trial_centric_tops(tp, vectors, cohorts, cohort_vectors, first_enrollments(root), years)
        queries = tops[["cohort_trial_id", "year"]].drop_duplicates().sort_values(["cohort_trial_id", "year"])
        rng = np.random.default_rng(seed)
        chosen = queries.iloc[np.sort(rng.permutation(len(queries))[:trial_queries])]
        tops = tops.merge(chosen, on=["cohort_trial_id", "year"])
        tc = pd.DataFrame({"workflow": "trial_centric",
                           "query_id": tops.cohort_trial_id + "|" + tops.year.astype(str),
                           "patient_id": tp.summary_key.to_numpy()[tops.tp_row.to_numpy()],
                           "cohort_id": tops.cohort_trial_id, "rank": tops["rank"],
                           "similarity_score": tops.similarity_score})
        candidates = pd.concat([pc, tc], ignore_index=True)
        trial_of = dict(zip(cohorts.cohort_trial_id, cohorts.trial_id.astype(str)))
        keys = sorted(set(candidates.patient_id))
        person_tp = tp.drop_duplicates("summary_key").set_index("summary_key").loc[keys]
        lists_dir = out / "lists"
        write_parquet(candidates, lists_dir / "candidates.parquet")
        status.set("lists", "done", 0)

        status.set("corpus", "running")
        used = sorted(set(candidates.cohort_id))
        corpus = out / "corpus"
        write_corpus(corpus, patient_rows(person_tp[["patient_id", "cancer_history_summary",
                                                     "general_exclusion_criteria_evidence"]]),
                     cohort_rows(cohorts[cohorts.cohort_trial_id.isin(used)]),
                     dict(version="grand-retro-fidelity-corpus-v1", stage="corpus", identity=rf.digest(identity),
                          pairs=rf.digest(sorted(zip(candidates.patient_id, candidates.cohort_id)))))
        match_dir = out / "candidates_match"
        write_candidates(match_dir, corpus, candidate_rows(candidates.assign(ranker=b), trial_of))
        status.set("corpus", "done", 0)

        _servers_ready(servers, caps)
        children = {}
        if not label_complete(out / "labels" / "match"):
            status.set("label_match", "running")
            children["label_match"] = start_label(
                label_command(corpus, match_dir / "match_candidates.jsonl", out / "labels" / "match", "match",
                              servers, caps, model), out / "label_match.log")
        else:
            status.set("label_match", "done", 0)

        status.set("decide_match", "running")
        texts = person_tp
        decide = decide_match(candidates.rename(columns={"patient_id": "summary_key", "cohort_id": "cohort_trial_id"}),
                              texts, cohorts, config, out / "scores" / "match")
        write_parquet(decide, out / "decide" / "match.parquet")
        lists = composite_lists(candidates, decide, b, dd)
        write_parquet(lists, lists_dir / "lists.parquet")
        status.set("decide_match", "done", 0)

        status.set("criteria_sample", "running")
        crit_dir = out / "candidates_criteria"
        corpus_cohorts = {r["id"]: r for r in rf.read_jsonl(corpus / "cohorts.jsonl")}
        top_d = lists[(lists.ranker == dd) & (lists["rank"] <= TOP)]

        def sample_lines():
            rows, counts = criteria_sample(top_d, corpus_cohorts, [("patient_centric", dd), ("trial_centric", dd)],
                                           criteria_lines // 2, seed)
            rf.write_jsonl(crit_dir / "criteria_lines.jsonl", rows)
            write_json(dict(kind="stratified", strata=counts, per_stratum=criteria_lines // 2, seed=seed,
                            lines=len(rows)), crit_dir / "criteria_sample.json")
            return dict(lines=len(rows))

        rf.run_stage(crit_dir, "retro-lists", dict(version="grand-retro-fidelity-criteria-v1",
                                                    corpus=rf.stage.receipt_id(corpus), lines=criteria_lines,
                                                    seed=seed), ["criteria_lines.jsonl", "criteria_sample.json"],
                     sample_lines)
        lines = rf.read_jsonl(crit_dir / "criteria_lines.jsonl")
        status.set("criteria_sample", "done", 0)
        if not label_complete(out / "labels" / "criteria"):
            status.set("label_criteria", "running")
            children["label_criteria"] = start_label(
                label_command(corpus, crit_dir / "criteria_lines.jsonl", out / "labels" / "criteria", "criteria",
                              servers, caps, model), out / "label_criteria.log")
        else:
            status.set("label_criteria", "done", 0)
        status.set("decide_criteria", "running")
        line_scores = decide_criteria(lines, texts, cohorts, config, out / "decide" / "criteria")
        write_parquet(line_scores, out / "decide" / "criteria.parquet")
        status.set("decide_criteria", "done", 0)
        _wait(children, status)

        status.set("metrics", "running")
        teacher = teacher_scores(out / "labels" / "match")
        crit = teacher_lines(out / "labels" / "criteria").merge(
            line_scores, on=["patient_id", "cohort_id", "number"], how="inner", suffixes=("", "_d"),
            validate="one_to_one")
        if not crit.criterion_type.eq(crit.criterion_type_d).all():
            raise ValueError("Teacher and MatchEval line types differ")
        stratum = {(r["patient_id"], r["cohort_id"], int(r["number"])): r["stratum"].split("/")[0] for r in lines}
        crit["stratum"] = [stratum[(a, c, int(n))] for a, c, n in zip(crit.patient_id, crit.cohort_id, crit.number)]
        cutoff = float(config.raw["match_quality"]["reasonableness_cutoff"])
        reasonable = decide.set_index(["patient_id", "cohort_id"]).p_reasonableness >= cutoff
        crit["reasonable"] = [bool(reasonable.get((a, c), False)) for a, c in zip(crit.patient_id, crit.cohort_id)]
        crit = crit[crit.p_yes.notna()]
        person_of = dict(zip(person_tp.index, person_tp.patient_id))
        persons = {p: i for i, p in enumerate(sorted(set(person_of.values())))}
        person_of = {k: persons[v] for k, v in person_of.items()}
        query_person = dict(zip(pc.query_id, pc.patient_id.map(person_of)))
        metrics = assemble_metrics(
            lists, teacher, decide.set_index(["patient_id", "cohort_id"]), person_of,
            {"patient_centric": query_person.__getitem__,
             "trial_centric": lambda q: trial_of[q.rsplit("|", 1)[0]]}, crit)
        metrics["counts"] = dict(
            timepoints=int(pc.query_id.nunique()), patient_centric_queries=int(pc.query_id.nunique()),
            trial_centric_queries=int(tc.query_id.nunique()), cohort_years_available=len(queries),
            cohorts=len(cohorts), training_trial_cohorts_left_out=all_cohorts - len(cohorts),
            candidate_pairs=int(len(set(zip(candidates.patient_id, candidates.cohort_id)))),
            labeled_pairs=len(teacher), criteria_lines_sampled=len(lines), criteria_lines_scored=len(crit),
            criteria_lines_of_reasonable_pairs=int(crit.reasonable.sum()))
        metrics["criteria_sample"] = json.loads((crit_dir / "criteria_sample.json").read_text())
        metrics["clusters"] = dict(patient_centric="person", trial_centric="trial")
        metrics.update(source="grand_retro", evaluation="trials", candidates=CANDIDATES, top=TOP)
        write_json(metrics, out / "metrics" / "metrics.json")
        (out / "report.md").write_text(report(
            "Grand retrospective: MatchEval distillation fidelity on trial matching", metrics,
            [f"{metrics['counts']['patient_centric_queries']} sampled timepoints (one per patient) x top {CANDIDATES} "
             f"open cohorts; {metrics['counts']['trial_centric_queries']} sampled cohort-years x top {CANDIDATES} "
             f"patients; {metrics['counts']['labeled_pairs']} pairs with Nemotron match labels; "
             f"{metrics['counts']['criteria_lines_scored']} criteria lines with labels and MatchEval scores."]))
        status.set("metrics", "done", 0)
        log(f"Fidelity (trials): {metrics['counts']}")
        return ["metrics/metrics.json", "report.md", "design_notes.json", "run_status.json"], metrics["counts"]

    return stage(root, FIDELITY_TRIALS, identity, work, upstream=upstream)


def _vectors(root, tp, config, out):
    """TrialSpace summary vectors: the matching stage's cache, and this stage's own for any it lacks."""
    from .guidelines import matching_vectors
    from .matching import embed

    keys = tp.summary_key.unique()
    vectors = matching_vectors(root, keys)
    missing = [k for k in keys if k not in vectors]
    if missing:
        texts = tp.drop_duplicates("summary_key").set_index("summary_key").loc[missing]
        vectors.update(embed(texts.reset_index().rename(columns={"summary_key": "patient_id"})[
            ["patient_id", "cancer_history_summary"]], "patient", config, out / "embeddings" / "summaries.parquet"))
    return vectors


def design_notes(patients, trial_queries, criteria_lines, excluded) -> list[str]:
    return [
        f"Sample: {patients} patients, one seeded timepoint each (timepoints with a summary), the grand "
        "retrospective's 2025-01-01 to 2026-06-01 window.",
        f"Patient-centric: each timepoint's top {CANDIDATES} cohorts open that day by TrialSpace-1226 cosine; "
        f"trial-centric: {trial_queries} seeded cohort-years, top {CANDIDATES} patients (the matching stage's "
        "qualifying timepoints).",
        f"Cohort table: the run's trial universe without the {excluded} synthetic-training sample trials.",
        "Rankers: B = TrialSpace order; D = the same candidates reranked by MatchEval's composite match score (as the "
        f"app ranks them); lists are each ranker's top {TOP}.",
        "Teacher: Nemotron 3.5 Super (NVFP4, grand-retro B200 servers) through training's labeler and contracts "
        "(match edbff870, criteria 7a7eb230).",
        f"Per-criterion: about {criteria_lines} lines, half patient-centric and half trial-centric, from ranker D's "
        "top-20 pairs in a seeded order (every checkable line of a pair). No boilerplate question (the grand "
        "retrospective does not ask it).",
        "MatchEval-1226 scores through the grand retro matching services (the matching stage's models and identity).",
    ]


def build_fidelity_guidelines(root, *, servers: Path, caps: Path, model, patients, seed, catalogs) -> dict:
    from matchminer_ai.evaluation.retro_fidelity.prepare import guideline_rows
    from matchminer_ai.labeling import contract_hash

    from matchminer_ai.population.prepare import completed_receipt

    from .guidelines import load_spaces
    from .matching import timepoint_summaries

    rf = _rf()
    b, dd = rankers()
    out = stage_dir(root, FIDELITY_GUIDELINES)
    upstream = {"guidelines": receipt_id(root, GUIDELINES), "summaries": receipt_id(root, SUMMARIES)}
    identity = {"teacher": model, "contract": contract_hash("match"), "patients": patients, "seed": seed,
                "candidates": GUIDELINE_CANDIDATES, "upstream": upstream, "revision": FIDELITY_REVISION}

    def work():
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
        status = Status(out, ["lists", "corpus", "label_match", "metrics"])
        g = stage_dir(root, GUIDELINES)
        write_json([f"Sample: the trial fidelity's {patients} timepoints (one per patient).",
                    f"Candidates: each timepoint's top {GUIDELINE_CANDIDATES} guideline spaces by TrialSpace-1226 "
                    "(the guidelines stage's NCCN catalogs); B = TrialSpace order, D = MatchEval's composite rerank "
                    "(rank 1 = the top space the workup and treatment stages use).",
                    "Teacher: Nemotron 3.5 Super through training's labeler (match contract edbff870), the five "
                    "match labels per pair; MatchEval's P(yes) from the guidelines stage's scores."],
                   out / "design_notes.json")
        status.set("lists", "running")
        spaces_at = pd.read_parquet(g / "timepoint_spaces.parquet")
        sample = spaces_at[spaces_at.fidelity_sample]
        scored = pd.read_parquet(g / "space_candidates.parquet")
        scored = scored[scored.summary_key.isin(set(sample.summary_key))]
        query_of = dict(zip(sample.summary_key, sample.timepoint_id.astype(str)))
        base = pd.DataFrame({"workflow": "patient_centric", "query_id": scored.summary_key.map(query_of),
                             "patient_id": scored.summary_key, "cohort_id": scored.space_trial_id,
                             "similarity_score": scored.similarity_score,
                             "match_quality_score": scored.match_quality_score})
        lists = pd.concat([base.assign(ranker=b, rank=scored.retrieval_rank.astype(int).to_numpy()),
                           base.assign(ranker=dd, rank=scored["rank"].astype(int).to_numpy())], ignore_index=True)
        write_parquet(lists, out / "lists" / "lists.parquet")
        status.set("lists", "done", 0)
        status.set("corpus", "running")
        frame, meta = load_spaces(catalogs)
        recorded = completed_receipt(g, "grand-retro-guidelines")["identity"]["catalog_sha256"]
        if meta.get("catalog_sha256") != recorded:
            raise ValueError("--catalogs are not the catalogs the guidelines stage matched against")
        used = set(lists.cohort_id)
        tp = timepoint_summaries(root)
        tp["patient_id"] = tp.patient_id.astype(str)
        texts = tp.drop_duplicates("summary_key").set_index("summary_key").loc[sorted(set(lists.patient_id))]
        corpus = out / "corpus"
        cohort_records = [r for r in guideline_rows(frame[frame.space_trial_id.isin(used)])]
        write_corpus(corpus, patient_rows(texts[["patient_id", "cancer_history_summary",
                                                 "general_exclusion_criteria_evidence"]]), cohort_records,
                     dict(version="grand-retro-fidelity-corpus-v1", stage="guideline_corpus",
                          identity=rf.digest(identity)))
        trial_of = {r["id"]: r["trial_id"] for r in cohort_records}
        match_dir = out / "candidates_match"
        write_candidates(match_dir, corpus, candidate_rows(lists[lists.ranker == b], trial_of))
        status.set("corpus", "done", 0)
        _servers_ready(servers, caps)
        if not label_complete(out / "labels" / "match"):
            status.set("label_match", "running")
            child = start_label(label_command(corpus, match_dir / "match_candidates.jsonl", out / "labels" / "match",
                                              "match", servers, caps, model), out / "label_match.log")
            _wait({"label_match": child}, status)
        else:
            status.set("label_match", "done", 0)
        status.set("metrics", "running")
        teacher = teacher_scores(out / "labels" / "match")
        decide = scored.rename(columns={"summary_key": "patient_id", "space_trial_id": "cohort_id"})
        decide = pd.DataFrame({"patient_id": decide.patient_id, "cohort_id": decide.cohort_id,
                               **{f"p_{label}": decide[f"match_quality_{label}"] for label in LABELS}}
                              ).drop_duplicates(["patient_id", "cohort_id"]).set_index(["patient_id", "cohort_id"])
        persons = {p: i for i, p in enumerate(sorted(texts.patient_id.unique()))}
        person_of = {k: persons[v] for k, v in zip(texts.index, texts.patient_id)}
        query_person = {q: person_of[k] for k, q in query_of.items()}
        metrics = assemble_metrics(lists, teacher, decide, person_of,
                                   {"patient_centric": query_person.__getitem__, "trial_centric": lambda q: q}, None,
                                   retrieval_tops=(1, 5), by_ranker=False)
        top1 = lists[(lists.ranker == dd) & (lists["rank"] == 1)]
        top_reasonable = [teacher[k]["answers"]["reasonableness"] == "yes"
                          for k in zip(top1.patient_id, top1.cohort_id) if k in teacher]
        metrics["counts"] = dict(timepoints=int(lists.query_id.nunique()), spaces=len(used),
                                 candidate_pairs=int(len(set(zip(lists.patient_id, lists.cohort_id)))),
                                 labeled_pairs=len(teacher),
                                 top_space_teacher_reasonable=int(sum(top_reasonable)),
                                 top_space_labeled=len(top_reasonable))
        metrics["clusters"] = dict(patient_centric="person")
        metrics.update(source="grand_retro", evaluation="guidelines", candidates=GUIDELINE_CANDIDATES,
                       top=GUIDELINE_CANDIDATES)
        write_json(metrics, out / "metrics" / "metrics.json")
        (out / "report.md").write_text(report(
            "Grand retrospective: MatchEval distillation fidelity on NCCN guideline space matching", metrics,
            [f"{metrics['counts']['timepoints']} sampled timepoints x top {GUIDELINE_CANDIDATES} guideline spaces; "
             f"{metrics['counts']['labeled_pairs']} pairs with Nemotron match labels. The top reranked space is "
             f"teacher-reasonable for {metrics['counts']['top_space_teacher_reasonable']} of "
             f"{metrics['counts']['top_space_labeled']} timepoints."]))
        status.set("metrics", "done", 0)
        log(f"Fidelity (guidelines): {metrics['counts']}")
        return ["metrics/metrics.json", "report.md", "design_notes.json", "run_status.json"], metrics["counts"]

    return stage(root, FIDELITY_GUIDELINES, identity, work, upstream=upstream)
