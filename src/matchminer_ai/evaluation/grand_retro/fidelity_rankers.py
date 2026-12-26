"""Stage ``fidelity_rankers``: four rankers' retrieval on the distillation-fidelity sample, against the teacher's
labels (precision at k and mean average precision at k), in the patient-centric and the trial-centric workflow.

User, 2026-12-26: "do we have precision, precision at K, and mean average precision at K metrics for Trialspace vs
Trialspace with MatchEval reranking vs google's embedding gemma 2 (from which Trialspace was fine-tuned?) If not, we
need it. Maybe we can base this on the same sample we otherwise used for distillation fidelity eval?"; "we need these
distillation fidelity evals for both the patient-centric and trial-centric workflows also".

Built on ``fidelity_trials``: its queries, its TrialSpace candidates, their MatchEval scores and their teacher labels.

- **Queries** (fidelity_trials'): *patient-centric*, each sampled timepoint (one per sampled patient) ranks the
  cohorts open at DFCI that day; *trial-centric*, each sampled (cohort, calendar year) ranks the patients qualifying
  for it, as the matching stage's trial-centric view defines them (each patient once, at their most similar
  qualifying timepoint of that year).
- **Rankers** (``retro_fidelity.common.RANKERS``, so the names match the earlier fidelity runs):
  - ``embeddinggemma2``: base google/embeddinggemma-2 (``EMBEDDINGGEMMA``, the model TrialSpace was fine-tuned
    from), cosine order. Encoded exactly as TrialSpace is (the preset's encoder settings, prompts and summary
    fitting; only the weights differ), with its own candidates: in the trial-centric workflow, each patient's most
    similar qualifying timepoint by EmbeddingGemma's similarity.
  - ``trialspace_round2``: TrialSpace-1226's cosine order (fidelity_trials' candidates, its top ``CANDIDATES``).
  - ``trialspace_round2_decision``: those candidates re-ranked by MatchEval's P(reasonable consideration).
  - ``trialspace_round2_composite``: the same re-ranked by MatchEval's composite match score (as the app ranks);
    checked equal to fidelity_trials' composite lists.
- **Labels:** every pair in any ranker's top ``TOP`` has the teacher's five match answers: fidelity_trials' labels
  cover TrialSpace's candidates (so all three TrialSpace rankers), and this stage labels the EmbeddingGemma pairs
  they lack, with the same labeler and match contract. The new labels may come from another build of the teacher
  (the server registry's), so a seeded ``AGREEMENT_PAIRS`` of fidelity_trials' labeled pairs are labeled again in the
  same run and the agreement between the two labelings is reported.
- **Relevance:** a pair is relevant when the teacher calls it a reasonable consideration.
- **Metrics**, per workflow and ranker, each the mean over the workflow's queries (cluster-bootstrap 95% CIs:
  patient-centric queries clustered by patient, trial-centric by trial; paired differences per query):
  - *P@k* (``KS``): relevant items among the query's top k, divided by k (by the list's length when it is shorter).
  - *AP@k* (``MAP_K``): the sum of P@i over the ranks i <= k that hold a relevant item, divided by min(k, R), where R
    is the query's relevant items among every pair judged for it (the union of the four rankers' lists: pooled
    relevance, as in TREC). *MAP@k* is the mean over the queries with R > 0; queries with R = 0 are counted and left
    out (their P@k is 0 for every ranker and is included).
  - An item is a cohort in the patient-centric workflow and a patient in the trial-centric one (R counts patients
    with any relevant judged timepoint for the query).
  - The mean teacher score (0-6) of the top ``TOP``.

The label folders, lists and vectors are PHI and stay in the stage folder; ``metrics/metrics.json`` and
``report.md`` hold counts and metrics only, and logs carry counts only. No ``run_status.json``: the dashboard's
Benchmarking tab lists only folders in the retro_fidelity metrics layout, which this stage's metrics are not.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    FIDELITY_RANKERS,
    FIDELITY_TRIALS,
    log,
    receipt_id,
    stage,
    stage_dir,
    write_json,
    write_parquet,
)

REVISION = 1
TOP = 20
KS = (1, 5, 10, 20)
MAP_K = 20
AGREEMENT_PAIRS = 2000
EMBEDDINGGEMMA = ("google/embeddinggemma-2", "914f7f89142e33e77833254d9c9b90c3cef7303b")
PART = 4096
LABELS = ("reasonableness", "cancer_type", "burden", "treatment_history", "biomarker")
#: Paired differences reported: (first, second) ranker indices into RANKERS, first minus second.
COMPARISONS = ((1, 0), (2, 1), (3, 1), (3, 0), (3, 2))


def rankers() -> tuple[str, str, str, str]:
    from matchminer_ai.evaluation.retro_fidelity.common import RANKERS

    return tuple(RANKERS)


# ------------------------------------------------------------------------------------------------- embedding


def embeddinggemma_config(device: str, metadata_dir):
    """The matching stage's config with base EmbeddingGemma 2 in TrialSpace's place (the complete snapshot under the
    site config's ``paths.embeddinggemma2_cache``): the same encoder settings, prompts and summary fitting."""
    from matchminer_ai.site import load_site_config

    from .matching import matching_config

    cache = load_site_config().get("paths.embeddinggemma2_cache")
    if not cache:
        raise ValueError("The site config has no paths.embeddinggemma2_cache (the EmbeddingGemma 2 snapshot)")
    model, revision = EMBEDDINGGEMMA
    snapshot = Path(cache) / f"models--{model.replace('/', '--')}" / "snapshots" / revision
    if not (snapshot / "model.safetensors").is_file():
        raise ValueError(f"No complete {model} snapshot at revision {revision[:8]} in paths.embeddinggemma2_cache")
    config = matching_config(device, metadata_dir)
    config.embedding["model_path"], config.embedding["revision"] = str(snapshot), None
    return config


def part_vectors(frame: pd.DataFrame, entity: str, config, folder: Path, part: int = PART) -> dict[str, np.ndarray]:
    """Vectors by id (``patient_id`` = summary key, or ``cohort_trial_id``), encoded ``part`` texts at a time into
    ``folder/part-NNNNN.parquet`` (resumable; a part whose ids differ is an error), each part's summary fitting in
    its ``.fit.json``."""
    from matchminer_ai.embedding import embed_for_matching

    id_col, text_col = (("patient_id", "cancer_history_summary") if entity == "patient"
                        else ("cohort_trial_id", "cohort_key_criteria"))
    frame = frame[[id_col, text_col]].drop_duplicates(id_col).sort_values(id_col).reset_index(drop=True)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = {}
    for number, start in enumerate(range(0, len(frame), part)):
        chunk = frame.iloc[start:start + part]
        path = folder / f"part-{number:05d}.parquet"
        if path.exists():
            done = pd.read_parquet(path)
            if done[id_col].tolist() != chunk[id_col].tolist():
                raise ValueError(f"{path.name} holds other {entity} texts: remove the folder to re-embed")
        else:
            vectors, metadata = embed_for_matching(chunk, entity_type=entity, config=config, return_metadata=True)
            done = chunk[[id_col]].merge(vectors[[id_col, "embedding"]], on=id_col, how="left", validate="one_to_one")
            if done.embedding.isna().any():
                raise ValueError(f"EmbeddingGemma 2 returned no vector for some {entity} texts")
            done["embedding"] = done.embedding.map(lambda v: np.asarray(v, dtype=np.float32))
            write_parquet(done, path)
            write_json(metadata.get("patient_text_fit") or {}, path.with_suffix(".fit.json"))
            log(f"EmbeddingGemma 2: {start + len(chunk)}/{len(frame)} {entity} texts")
        out.update({k: np.asarray(v, dtype=np.float32) for k, v in zip(done[id_col], done.embedding)})
    return out


def fit_counts(folder: Path) -> dict:
    """The summary fitting of every part, summed (counts only)."""
    total = {}
    for path in sorted(Path(folder).glob("part-*.fit.json")):
        for key, value in json.loads(path.read_text()).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                total[key] = total.get(key, 0) + value
    return total


# ------------------------------------------------------------------------------------------------- lists


def rerank(candidates: pd.DataFrame, column: str, ranker: str) -> pd.DataFrame:
    """The candidates re-ranked within each query by ``column`` (descending), then similarity, then cohort ID: the
    tie-breaking of ``fidelity.composite_lists``."""
    out = candidates.sort_values(["workflow", "query_id", column, "similarity_score", "cohort_id"],
                                 ascending=[True, True, False, False, True], kind="stable").copy()
    out["rank"] = out.groupby(["workflow", "query_id"], sort=False).cumcount() + 1
    return out.assign(ranker=ranker)


def ranker_lists(candidates: pd.DataFrame, decide: pd.DataFrame, embeddinggemma: pd.DataFrame) -> pd.DataFrame:
    """The four rankers' lists: ``candidates`` (TrialSpace's, every candidate with its rank), ``decide`` (MatchEval's
    p_reasonableness and match_quality_score by patient_id and cohort_id) and EmbeddingGemma's own top lists."""
    a, b, c, d = rankers()
    scored = candidates.merge(decide[["patient_id", "cohort_id", "p_reasonableness", "match_quality_score"]],
                              on=["patient_id", "cohort_id"], how="left", validate="many_to_one")
    if scored.p_reasonableness.isna().any() or scored.match_quality_score.isna().any():
        raise ValueError("Some TrialSpace candidates have no MatchEval score")
    frames = [scored.assign(ranker=b), rerank(scored, "p_reasonableness", c), rerank(scored, "match_quality_score", d),
              embeddinggemma.assign(ranker=a)]
    columns = ["workflow", "ranker", "query_id", "patient_id", "cohort_id", "rank", "similarity_score"]
    return pd.concat([f[columns] for f in frames], ignore_index=True)


# ------------------------------------------------------------------------------------------------- metrics


def average_precision(relevant: list[bool], k: int, total_relevant: int) -> float:
    """AP@k of one ranked list: the sum of P@i over the ranks i <= k holding a relevant item, divided by
    min(k, total_relevant); NaN when the query has no relevant item."""
    if total_relevant <= 0:
        return float("nan")
    hits, total = 0, 0.0
    for i, rel in enumerate(relevant[:k], 1):
        if rel:
            hits += 1
            total += hits / i
    return total / min(k, total_relevant)


def query_metrics(lists: pd.DataFrame, teacher: dict, item_of, *, ks=KS, map_k=MAP_K, top=TOP) -> pd.DataFrame:
    """One row per (workflow, ranker, query): n (list length up to the largest cut), R (the query's relevant items
    among every pair judged for it), p_at_<k>, ap (AP@``map_k``), mean_score (top ``top``) and unlabeled (pairs of
    the top ``max(ks, map_k, top)`` without a label). ``teacher``: (patient_id, cohort_id) -> {answers, score};
    ``item_of(workflow, patient_id, cohort_id)``: the ranked item (cohort or patient)."""
    cut = max(max(ks), map_k, top)

    def rel(pair):
        t = teacher.get(pair)
        return t is not None and t["answers"]["reasonableness"] == "yes"

    pool = {}
    for w, q, p, c in zip(lists.workflow, lists.query_id, lists.patient_id, lists.cohort_id):
        pool.setdefault((w, q), set()).add((p, c))
    relevant_items = {key: len({item_of(key[0], p, c) for p, c in pairs if rel((p, c))})
                      for key, pairs in pool.items()}
    rows = []
    ordered = lists[lists["rank"] <= cut].sort_values(["workflow", "ranker", "query_id", "rank"], kind="stable")
    for (w, r, q), group in ordered.groupby(["workflow", "ranker", "query_id"], sort=True):
        pairs = list(zip(group.patient_id, group.cohort_id))
        flags = [rel(x) for x in pairs]
        scores = [teacher[x]["score"] for x in pairs[:top] if x in teacher]
        total = relevant_items[(w, q)]
        row = dict(workflow=w, ranker=r, query_id=q, n=len(pairs), R=total,
                   unlabeled=sum(x not in teacher for x in pairs),
                   ap=average_precision(flags, map_k, total),
                   mean_score=float(np.mean(scores)) if scores else float("nan"))
        for k in ks:
            row[f"p_at_{k}"] = sum(flags[:k]) / min(k, len(flags)) if flags else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def retrieval_table(per_query: pd.DataFrame, cluster_of: dict, *, ks=KS, draws=2000, seed=42) -> dict:
    """Per workflow and ranker, the means over queries with cluster-bootstrap CIs, and the paired differences of
    ``COMPARISONS``. ``cluster_of[workflow](query_id)``: a query's cluster."""
    from matchminer_ai.evaluation.retro_fidelity.metrics import cluster_bootstrap_mean

    names = rankers()
    metrics = [f"p_at_{k}" for k in ks] + ["ap", "mean_score"]
    table, differences = {}, {}
    for workflow, rows in per_query.groupby("workflow", sort=True):
        by_ranker = {r: g.set_index("query_id") for r, g in rows.groupby("ranker")}
        for ranker in names:
            if ranker not in by_ranker:
                continue
            g = by_ranker[ranker]
            clusters = [cluster_of[workflow](q) for q in g.index]
            table[f"{workflow}/{ranker}"] = dict(
                queries=len(g), clusters=len(set(clusters)), queries_without_relevant=int((g.R == 0).sum()),
                queries_shorter_than_top=int((g.n < TOP).sum()), unlabeled_pairs=int(g.unlabeled.sum()),
                **{m: cluster_bootstrap_mean(g[m].to_numpy(dtype=float), clusters, draws=draws, seed=seed)
                   for m in metrics})
        for first, second in COMPARISONS:
            x, y = names[first], names[second]
            if x not in by_ranker or y not in by_ranker:
                continue
            both = by_ranker[x].index.intersection(by_ranker[y].index)
            clusters = [cluster_of[workflow](q) for q in both]
            for m in metrics:
                deltas = by_ranker[x].loc[both, m].to_numpy(dtype=float) - by_ranker[y].loc[both, m].to_numpy(dtype=float)
                differences[f"{workflow}/{m}/{x}-minus-{y}"] = cluster_bootstrap_mean(deltas, clusters, draws=draws,
                                                                                      seed=seed)
    return dict(top=TOP, ks=list(ks), map_k=MAP_K, table=table, paired_differences=differences)


def kappa(a: list[bool], b: list[bool]) -> float:
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if not len(a):
        return float("nan")
    observed = float((a == b).mean())
    expected = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return float("nan") if expected == 1 else (observed - expected) / (1 - expected)


def agreement(first: dict, second: dict, pairs) -> dict:
    """The two labelings' agreement on ``pairs`` (labeled in both): per question the share answered alike and
    Cohen's kappa, the share with the same 0-6 score, and the mean score difference (second minus first)."""
    keys = [k for k in pairs if k in first and k in second]
    out = dict(pairs=len(keys), questions={})
    for label in LABELS:
        x = [first[k]["answers"][label] == "yes" for k in keys]
        y = [second[k]["answers"][label] == "yes" for k in keys]
        out["questions"][label] = dict(agreement=float(np.mean([i == j for i, j in zip(x, y)])) if keys else None,
                                       kappa=kappa(x, y) if keys else None,
                                       yes_first=int(sum(x)), yes_second=int(sum(y)))
    out["same_score"] = float(np.mean([first[k]["score"] == second[k]["score"] for k in keys])) if keys else None
    out["mean_score_difference"] = (float(np.mean([second[k]["score"] - first[k]["score"] for k in keys]))
                                    if keys else None)
    return out


# ------------------------------------------------------------------------------------------------- report


def _cell(c, digits=3):
    if not c or c.get("mean") is None:
        return "-"
    return f"{c['mean']:.{digits}f} ({c['low']:.{digits}f} to {c['high']:.{digits}f})"


def stage_report(metrics: dict) -> str:
    names = rankers()
    lines = ["# Grand retrospective: four rankers on the distillation-fidelity sample", "",
             f"Counts: {json.dumps(metrics['counts'])}", ""]
    for workflow in ("patient_centric", "trial_centric"):
        lines += [f"## {workflow}", "", "| Ranker | Queries | " + " | ".join(f"P@{k}" for k in KS)
                  + f" | MAP@{MAP_K} | Mean score |", "|---|---|" + "---|" * (len(KS) + 2)]
        for r in names:
            cell = metrics["retrieval"]["table"].get(f"{workflow}/{r}")
            if cell:
                lines.append(f"| {r} | {cell['queries']} | " + " | ".join(_cell(cell[f'p_at_{k}']) for k in KS)
                             + f" | {_cell(cell['ap'])} | {_cell(cell['mean_score'], 2)} |")
        lines.append("")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------- stage


def _rf_digest(value) -> str:
    from matchminer_ai.evaluation.retro_fidelity.common import digest

    return digest(value)


def fid_identity_of(root) -> dict:
    return json.loads((stage_dir(root, FIDELITY_TRIALS) / "stage_receipt.json").read_text())["identity"]


def build_fidelity_rankers(root, *, servers, model: str, training_trials, caps=None, device: str = "auto",
                           agreement_pairs: int = AGREEMENT_PAIRS, seed: int = 23) -> dict:
    from matchminer_ai.evaluation.retro_cohorts.trials import load_training_nct_ids
    from matchminer_ai.evaluation.retro_fidelity import common as rf
    from matchminer_ai.labeling import contract_hash

    from . import definitions as d
    from .fidelity import (
        CANDIDATES,
        _servers_ready,
        candidate_rows,
        cohort_rows,
        label_command,
        label_complete,
        patient_rows,
        start_label,
        teacher_scores,
        trial_centric_tops,
        write_candidates,
        write_corpus,
    )
    from .guidelines import fidelity_timepoints
    from .matching import (
        first_enrollments,
        patient_centric_candidates,
        timepoint_summaries,
    )
    from .trials import load_trial_cohorts

    excluded = load_training_nct_ids(training_trials)
    if _rf_digest(sorted(excluded)) != fid_identity_of(root).get("excluded_trials"):
        raise SystemExit("--training-trials differs from the trial sample fidelity_trials left out")
    servers = Path(servers)
    caps = Path(caps) if caps else servers.with_name(servers.stem + "_caps.json")
    a, b, _c, dd = rankers()
    out = stage_dir(root, FIDELITY_RANKERS)
    fid = stage_dir(root, FIDELITY_TRIALS)
    fid_identity = fid_identity_of(root)
    config = embeddinggemma_config(device, out / "model_metadata")
    upstream = {FIDELITY_TRIALS: receipt_id(root, FIDELITY_TRIALS)}
    encoder = {k: config.embedding.get(k) for k in ("dtype", "autocast", "prompt_profile", "default_prompt_name",
                                                    "include_prompt_in_pooling", "max_seq_length", "text_only")}
    identity = {"embedder": list(EMBEDDINGGEMMA), "encoder": encoder,
                "teacher": model, "contract": contract_hash("match"), "top": TOP, "ks": list(KS), "map_k": MAP_K,
                "agreement_pairs": agreement_pairs, "seed": seed, "excluded_trials": fid_identity["excluded_trials"],
                "upstream": upstream, "revision": REVISION}

    def work():
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
        tp = timepoint_summaries(root)
        tp["patient_id"] = tp.patient_id.astype(str)
        tp = tp.sort_values(["patient_id", "timepoint_index"], kind="stable").reset_index(drop=True)
        cohorts = load_trial_cohorts(root)
        cohorts = cohorts[cohorts.cohort_key_criteria.fillna("").str.strip().ne("")]
        # fidelity_trials' cohort table: every cohort with key criteria, without the synthetic-training trials
        cohorts = cohorts[~cohorts.trial_id.astype(str).str.strip().str.upper().isin(excluded)].reset_index(drop=True)
        candidates = pd.read_parquet(fid / "lists" / "candidates.parquet")
        log(f"Rankers: {len(tp)} timepoints, {len(cohorts)} cohorts")
        cohort_vectors = part_vectors(cohorts, "trial", config, out / "embeddings" / "cohorts")
        texts = tp.drop_duplicates("summary_key")[["summary_key", "cancer_history_summary"]].rename(
            columns={"summary_key": "patient_id"})
        vectors = part_vectors(texts, "patient", config, out / "embeddings" / "summaries")

        sample = fidelity_timepoints(tp, int(fid_identity["patients"]), int(fid_identity["seed"]))
        pc, _ = patient_centric_candidates(sample, vectors, cohorts, cohort_vectors, TOP)
        pc = pd.DataFrame({"workflow": "patient_centric", "query_id": pc.timepoint_id.astype(str),
                           "patient_id": pc.summary_key, "cohort_id": pc.cohort_trial_id, "rank": pc["rank"],
                           "similarity_score": pc.similarity_score})
        fid_pc = candidates[candidates.workflow == "patient_centric"]
        if set(pc.query_id) != set(fid_pc.query_id):
            raise ValueError("The patient-centric queries differ from fidelity_trials'")
        fid_tc = candidates[candidates.workflow == "trial_centric"]
        chosen = fid_tc.query_id.drop_duplicates().str.rsplit("|", n=1, expand=True)
        chosen = pd.DataFrame({"cohort_trial_id": chosen[0], "year": chosen[1].astype(int)})
        years = list(range(pd.Timestamp(d.WINDOW_START).year, pd.Timestamp(d.WINDOW_END).year + 1))
        sub = cohorts[cohorts.cohort_trial_id.isin(set(chosen.cohort_trial_id))]
        tops = trial_centric_tops(tp, vectors, sub, cohort_vectors, first_enrollments(root), years, k=TOP)
        tops = tops.merge(chosen, on=["cohort_trial_id", "year"])
        tc = pd.DataFrame({"workflow": "trial_centric", "query_id": tops.cohort_trial_id + "|" + tops.year.astype(str),
                           "patient_id": tp.summary_key.to_numpy()[tops.tp_row.to_numpy()],
                           "cohort_id": tops.cohort_trial_id, "rank": tops["rank"],
                           "similarity_score": tops.similarity_score})
        if set(tc.query_id) != set(fid_tc.query_id):
            raise ValueError("The trial-centric queries differ from fidelity_trials'")
        decide = pd.read_parquet(fid / "decide" / "match.parquet")
        lists = ranker_lists(candidates, decide, pd.concat([pc, tc], ignore_index=True))
        theirs = pd.read_parquet(fid / "lists" / "lists.parquet")
        theirs = theirs[theirs.ranker == dd].sort_values(["workflow", "query_id", "rank"])
        ours = lists[lists.ranker == dd].sort_values(["workflow", "query_id", "rank"])
        if ours[["workflow", "query_id", "patient_id", "cohort_id", "rank"]].values.tolist() != \
                theirs[["workflow", "query_id", "patient_id", "cohort_id", "rank"]].values.tolist():
            raise ValueError("The composite re-rank differs from fidelity_trials' lists")
        write_parquet(lists, out / "lists" / "lists.parquet")

        existing = teacher_scores(fid / "labels" / "match")
        top_a = lists[(lists.ranker == a) & (lists["rank"] <= TOP)]
        new = top_a[[k not in existing for k in zip(top_a.patient_id, top_a.cohort_id)]]
        rng = np.random.default_rng(seed)
        labeled = sorted(existing)
        again = {labeled[i] for i in rng.permutation(len(labeled))[:agreement_pairs]}
        b_rows = lists[lists.ranker == b]
        again_rows = b_rows[[k in again for k in zip(b_rows.patient_id, b_rows.cohort_id)]].drop_duplicates(
            ["patient_id", "cohort_id"])
        to_label = pd.concat([new, again_rows], ignore_index=True)
        trial_of = dict(zip(cohorts.cohort_trial_id, cohorts.trial_id.astype(str)))
        person_tp = tp.drop_duplicates("summary_key").set_index("summary_key")
        corpus = out / "corpus"
        write_corpus(corpus, patient_rows(person_tp.loc[sorted(set(to_label.patient_id)),
                                                        ["patient_id", "cancer_history_summary",
                                                         "general_exclusion_criteria_evidence"]]),
                     cohort_rows(cohorts[cohorts.cohort_trial_id.isin(set(to_label.cohort_id))]),
                     dict(version="grand-retro-fidelity-rankers-corpus-v1", identity=rf.digest(identity),
                          pairs=rf.digest(sorted(zip(to_label.patient_id, to_label.cohort_id)))))
        match_dir = out / "candidates_match"
        write_candidates(match_dir, corpus, candidate_rows(to_label, trial_of))
        log(f"Rankers: {len(set(zip(new.patient_id, new.cohort_id)))} new pairs and {len(again)} agreement pairs "
            "to label")
        if not label_complete(out / "labels" / "match"):
            _servers_ready(servers, caps)
            child = start_label(label_command(corpus, match_dir / "match_candidates.jsonl", out / "labels" / "match",
                                              "match", servers, caps, model), out / "label_match.log")
            code = child.wait()
            if code:
                raise RuntimeError(f"Rankers: the labeler exited {code}")

        fresh = teacher_scores(out / "labels" / "match")
        teacher = {**existing, **{k: v for k, v in fresh.items() if k not in existing}}
        person_of = dict(zip(person_tp.index, person_tp.patient_id))
        persons = {p: i for i, p in enumerate(sorted(set(person_of.values())))}

        def item_of(workflow, patient, cohort):
            return cohort if workflow == "patient_centric" else persons[person_of[patient]]

        per_query = query_metrics(lists, teacher, item_of)
        if per_query.unlabeled.sum():
            raise ValueError(f"{int(per_query.unlabeled.sum())} listed pairs have no teacher label")
        query_person = dict(zip(pc.query_id, pc.patient_id.map(lambda k: persons[person_of[k]])))
        retrieval = retrieval_table(per_query, {"patient_centric": query_person.__getitem__,
                                                "trial_centric": lambda q: trial_of[q.rsplit("|", 1)[0]]})
        pooled = lists.drop_duplicates(["workflow", "query_id", "patient_id", "cohort_id"]).groupby(
            ["workflow", "query_id"]).size()
        metrics = dict(
            source="grand_retro", evaluation="rankers", rankers=list(rankers()), embedder=list(EMBEDDINGGEMMA),
            candidates=CANDIDATES, retrieval=retrieval,
            agreement=agreement(existing, fresh, sorted(again)),
            labels=dict(teacher=model, existing_teacher=fid_identity.get("teacher")),
            fit=dict(summaries=fit_counts(out / "embeddings" / "summaries")),
            counts=dict(patient_centric_queries=int(pc.query_id.nunique()),
                        trial_centric_queries=int(tc.query_id.nunique()), timepoints_embedded=len(vectors),
                        cohorts_embedded=len(cohort_vectors),
                        new_pairs_labeled=int(sum(k in fresh for k in set(zip(new.patient_id, new.cohort_id)))),
                        agreement_pairs=len(again), existing_labels=len(existing),
                        judged_pairs_per_query={w: dict(min=int(s.min()), median=float(s.median()), max=int(s.max()))
                                                for w, s in pooled.groupby(level=0)}))
        write_parquet(per_query, out / "metrics" / "per_query.parquet")
        write_json(metrics, out / "metrics" / "metrics.json")
        (out / "report.md").write_text(stage_report(metrics))
        log(f"Rankers: {metrics['counts']}")
        return ["metrics/metrics.json", "report.md"], metrics["counts"]

    return stage(root, FIDELITY_RANKERS, identity, work, upstream=upstream)
