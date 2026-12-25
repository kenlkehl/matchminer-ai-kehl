"""Stage ``enrolled_rerank``: where each enrolled trial lands when TrialSpace's top 50 is re-ranked by MatchEval.

Requested 2026-12-25: "for each of these patients we pull the top 50 with trialspace and score all those, re-ranking
by the MatchEval composite score, and recalculate the enrolled trial's rank on that basis". The matching stage's lists
are TrialSpace's top ``TOP_K`` (30) open cohorts, filtered (not reordered) by MatchEval, and its
``enrolled_trial_ranks`` place each trial a patient enrolled on by TrialSpace similarity alone. This stage asks
whether a longer TrialSpace list ordered by MatchEval puts the enrolled trial nearer the top.

**Timepoints.** Every timepoint of the matching stage's ``enrolled_trial_ranks``: followed by an enrollment on a trial
with a known NCT ID within the sensitivity window (``ENROLLMENT_SENSITIVITY_DAYS``), flagged when within the primary
window (``ENROLLMENT_DAYS``) too.

**Candidates.** The top ``TOP_N`` cohorts open on the timepoint's date by TrialSpace cosine similarity to its summary's
key section (``patient_centric_candidates``, the matching stage's own function, on its embeddings, read only): the
matching stage's top 30 and the next 20.

**Scores.** MatchEval's five match questions for every candidate (``score_match_quality_pairs``), with the matching
stage's models (other models are refused). Scores the matching stage holds (its ``scores/match`` cache, read only) are
reused, and the rest are scored here and cached in this stage's ``scores/match``. ``PARITY_PAIRS`` of the reused pairs
are scored again here to show how close the two devices' scores are. The composite is the package's match score,
``match_quality_score`` = P(reasonable) x (1 + P(cancer type) + P(burden) + P(treatment history) + 2 P(biomarker)) / 6.

**Ranks.** Each timepoint's candidates in two orders: TrialSpace (similarity, the matching stage's order) and composite
(``match_quality_score``; ties by similarity). A trial sits at its best cohort in each order: its *cohort rank* is that
cohort's position among the ``TOP_N`` candidates, its *trial rank* its position among the candidates' distinct
trials. An enrolled trial outside TrialSpace's top ``TOP_N`` (or not ranked at all) has no rank in either order.

Outputs: ``candidates.parquet`` (every timepoint's candidates with both ranks and MatchEval's answers),
``enrolled_reranks.parquet`` (each enrolled pair in both orders), ``summary.json`` and ``report.md``
(``render_report``, self-contained).
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import definitions as d
from .common import (
    ENROLLED_RERANK,
    KIND,
    MATCHING,
    OUTCOMES,
    SUMMARIES,
    TRIALS,
    completed_receipt,
    log,
    receipt_id,
    stage,
    stage_dir,
    write_json,
    write_parquet,
)

TOP_N = 50
RERANK_REVISION = 1
#: Ranks counted (top 1, 5, 10 and the matching stage's list length).
RANK_CUTS = (1, 5, 10, d.TOP_K)
ORDERS = ("trialspace", "composite")
ORDER_TEXT = {"trialspace": "TrialSpace", "composite": "MatchEval composite"}
PARITY_PAIRS = 512
PARITY_SEED = 23
KEYS = ["summary_key", "cohort_trial_id"]
QUESTION_TEXT = {
    "reasonableness": ("Reasonable", "potentially eligible after review of the two texts (vs clearly ineligible)"),
    "cancer_type": ("Cancer type", "the cohort specifically requires a cancer type and the patient documentedly has it"),
    "burden": ("Burden", "the cohort specifically requires an extent of disease and the patient documentedly meets it"),
    "treatment_history": ("Treatment history", "the cohort specifically requires a treatment history and the patient "
                                               "documentedly meets it"),
    "biomarker": ("Biomarker", "the cohort specifically requires a biomarker and the patient documentedly has it"),
}
DENOMINATOR_TEXT = {
    "all": ("All timepoints", "every timepoint"),
    "treatment_reasonable": ("Summary says new treatment reasonable",
                             "timepoints whose summary answered Yes to \"New treatment reasonable\""),
    "new_treatment_started": ("New treatment started within 30 days",
                              "timepoints followed by a first-ever antineoplastic agent or a trial treatment start "
                              f"within {d.NEW_TREATMENT_DAYS} days"),
}
#: A cohort *names no disease* when its key criteria open it to solid tumors, any histology or malignancies and
#: mention none of these disease terms (a text heuristic, for the report's breakdown only).
OPEN_TERMS = r"solid tumou?r|any histolog|tumou?r[- ]agnostic|malignanc"
DISEASE_TERMS = (r"breast|lung|nsclc|sclc|prostat|colo|rect|crc|pancrea|gastr|esoph|hepato|liver|biliar|cholang|"
                 r"bladder|urothel|renal|kidney|ovar|endomet|uter|cervi|melanom|head and neck|hnscc|glio|sarcom|leuk|"
                 r"lymphom|myelom|mds|myelodys|mesothel|thyroid|salivar|merkel|neuroendocrine|germ cell|nasophar|thym")
PHASE_GROUPS = (("Phase 1 or 1/2", ("I", "I/II")), ("Phase 2", ("II",)), ("Phase 2/3 or 3", ("II/III", "III")))


# ------------------------------------------------------------------------------------------------- inputs


def names_no_disease(text) -> bool:
    t = str(text or "").lower()
    return bool(re.search(OPEN_TERMS, t)) and not re.search(DISEASE_TERMS, t)


def read_vectors(path, id_col, needed) -> dict[str, np.ndarray]:
    """The matching stage's TrialSpace vectors for ``needed`` ids (read only; a missing one raises)."""
    frame = pd.read_parquet(path)
    frame = frame[frame[id_col].isin(needed)]
    missing = set(needed) - set(frame[id_col])
    if missing:
        raise ValueError(f"{Path(path).name}: {len(missing)} vectors missing; run the matching stage again")
    return {k: np.asarray(v, dtype=np.float32) for k, v in zip(frame[id_col], frame.embedding)}


def stored_scores(folder, keys: pd.DataFrame, columns) -> pd.DataFrame:
    """The scores of ``keys`` (summary_key, cohort_trial_id) in a ``PairCache`` folder, read only: where a pair was
    cached twice, the later part's (as ``PairCache`` keeps)."""
    wanted = {f"{a}|{b}" for a, b in zip(keys.summary_key, keys.cohort_trial_id)}
    frames = []
    for part in sorted(Path(folder).glob("part-*.parquet")):
        t = pd.read_parquet(part, columns=[*KEYS, *columns])
        hit = [f"{a}|{b}" in wanted for a, b in zip(t.summary_key, t.cohort_trial_id)]
        if any(hit):
            frames.append(t[hit])
    if not frames:
        return pd.DataFrame(columns=[*KEYS, *columns])
    return pd.concat(frames, ignore_index=True).drop_duplicates(KEYS, keep="last").reset_index(drop=True)


def trial_attributes(root, cohorts: pd.DataFrame, trial_ids=()) -> pd.DataFrame:
    """Per trial (of ``cohorts`` and ``trial_ids``): its phase group (OnCore phase of its protocols) and whether
    every pool cohort names no disease (False for a trial with none in the pool)."""
    pw = pd.read_parquet(stage_dir(root, TRIALS) / "protocol_windows.parquet")
    phase = pw.dropna(subset=["nct_id"]).groupby("nct_id").oncore_phase.agg(
        lambda s: s.dropna().iloc[0] if s.notna().any() else None)
    group = {p: label for label, phases in PHASE_GROUPS for p in phases}
    generic = cohorts.assign(g=cohorts.cohort_key_criteria.map(names_no_disease)).groupby("trial_id").g.all()
    trials = pd.DataFrame({"trial_id": sorted(set(cohorts.trial_id) | {str(t) for t in trial_ids})})
    trials["phase"] = trials.trial_id.map(phase).map(lambda p: group.get(p, "Other or unknown"))
    trials["names_no_disease"] = trials.trial_id.map(generic).fillna(False).astype(bool)
    return trials


def denominators(root) -> pd.DataFrame:
    """Per timepoint: the summary's "New treatment reasonable" call (``ntr``) and a new treatment start within
    ``NEW_TREATMENT_DAYS`` (``new_tx_30d``), as the analysis stage defines its denominators."""
    from .summaries import load_summaries

    outcomes = pd.read_parquet(stage_dir(root, OUTCOMES) / "timepoint_outcomes.parquet",
                               columns=["timepoint_id", "new_tx_30d"])
    calls = load_summaries(root)[["timepoint_id", "new_treatment_reasonable"]]
    frame = outcomes.merge(calls, on="timepoint_id", how="left")
    frame["ntr"] = frame.new_treatment_reasonable.astype("boolean")
    return frame[["timepoint_id", "ntr", "new_tx_30d"]]


# ------------------------------------------------------------------------------------------------- ranks


def rerank(candidates: pd.DataFrame) -> pd.DataFrame:
    """Scored candidates (``rank`` = TrialSpace's cohort rank) with ``trialspace_rank``, ``composite_rank`` (by
    ``match_quality_score``, ties by similarity, then TrialSpace rank) and per order ``<order>_trial_rank``: the
    position of the row's trial, at its best cohort in that order, among the timepoint's distinct trials."""
    c = candidates.rename(columns={"rank": "trialspace_rank"}).copy()
    c["trialspace_rank"] = c.trialspace_rank.astype(int)
    c = c.sort_values(["timepoint_id", "match_quality_score", "similarity_score", "trialspace_rank"],
                      ascending=[True, False, False, True], kind="mergesort")
    c["composite_rank"] = c.groupby("timepoint_id").cumcount() + 1
    for order in ORDERS:
        best = c.groupby(["timepoint_id", "trial_id"])[f"{order}_rank"].min().rename("best").reset_index()
        best[f"{order}_trial_rank"] = best.groupby("timepoint_id").best.rank(method="min").astype(int)
        c = c.merge(best[["timepoint_id", "trial_id", f"{order}_trial_rank"]], on=["timepoint_id", "trial_id"],
                    how="left")
    return c.sort_values(["timepoint_id", "trialspace_rank"]).reset_index(drop=True)


MATCHEVAL_LABELS = ("reasonableness", "cancer_type", "burden", "treatment_history", "biomarker")


def enrolled_reranks(ranks: pd.DataFrame, candidates: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """Each enrolled pair (an ``enrolled_trial_ranks`` row) with, when its trial is among the timepoint's candidates,
    its ranks in both orders and MatchEval's answers for its best cohort by the composite (``in_top_n``)."""
    keys = ["timepoint_id", "trial_id"]
    ts = candidates.groupby(keys).agg(trialspace_rank=("trialspace_rank", "min"),
                                      trialspace_trial_rank=("trialspace_trial_rank", "min")).reset_index()
    best = candidates.sort_values("composite_rank").drop_duplicates(keys)[
        [*keys, "cohort_trial_id", "composite_rank", "composite_trial_rank", "similarity_score", "match_quality_score",
         *[f"match_quality_{q}" for q in MATCHEVAL_LABELS]]].rename(columns={"cohort_trial_id": "best_cohort"})
    out = ranks.merge(ts, on=keys, how="left").merge(best, on=keys, how="left")
    out["in_top_n"] = out.trialspace_rank.notna()
    out["reasonable"] = out.in_top_n & (out.match_quality_reasonableness.astype(float) >= cutoff)
    for column in ("trialspace_rank", "trialspace_trial_rank", "composite_rank", "composite_trial_rank"):
        out[column] = out[column].astype("Int64")
    return out


def closest(rows: pd.DataFrame) -> pd.DataFrame:
    """Per patient and trial, the latest of ``rows``' timepoints: the one closest before the enrollment."""
    return rows.sort_values("timepoint_date").drop_duplicates(["patient_id", "trial_id"], keep="last")


def _quantile(series, q):
    s = series.dropna().astype(float)
    return float(s.quantile(q)) if len(s) else None


def order_stats(rows: pd.DataFrame) -> dict:
    """Counts of one set of enrolled pairs: why unranked ones were not ranked, how many were among the candidates,
    and per order the pairs whose trial ranked within each of ``RANK_CUTS`` (cohort and trial ranks), the median
    ranks among the candidates' pairs, and how the composite moved them."""
    top = rows[rows.in_top_n]
    out = {"pairs": len(rows), "timepoints": int(rows.timepoint_id.nunique()),
           "patients": int(rows.patient_id.nunique()), "trials": int(rows.trial_id.nunique()),
           "not_in_pool": int(rows.status.eq("not_in_pool").sum()), "not_open": int(rows.status.eq("not_open").sum()),
           "ranked": int(rows.status.eq("ranked").sum()), "in_top_n": len(top)}
    for order in ORDERS:
        cohort, trial = top[f"{order}_rank"].astype(float), top[f"{order}_trial_rank"].astype(float)
        out[order] = {**{f"top_{k}": int((cohort <= k).sum()) for k in RANK_CUTS},
                      **{f"trial_top_{k}": int((trial <= k).sum()) for k in RANK_CUTS},
                      "median_rank": _quantile(cohort, .5), "q1_rank": _quantile(cohort, .25),
                      "q3_rank": _quantile(cohort, .75), "median_trial_rank": _quantile(trial, .5)}
    ts, comp = top.trialspace_rank.astype(float), top.composite_rank.astype(float)
    out["moves"] = {"up": int((comp < ts).sum()), "same": int((comp == ts).sum()), "down": int((comp > ts).sum()),
                    "median_change": _quantile(comp - ts, .5),
                    "into_top_k": int(((ts > d.TOP_K) & (comp <= d.TOP_K)).sum()),
                    "out_of_top_k": int(((ts <= d.TOP_K) & (comp > d.TOP_K)).sum()),
                    "beyond_top_k": int((ts > d.TOP_K).sum()),
                    "reasonable": int(top.reasonable.sum()),
                    "reasonable_beyond_top_k": int((top.reasonable & (ts > d.TOP_K)).sum())}
    return out


def answers_table(enrolled: pd.DataFrame, candidates: pd.DataFrame) -> dict:
    """For enrolled pairs among the candidates: MatchEval's answers (median P(yes) and share >= 0.5) for the
    enrolled trial's best cohort and for the other candidate trials' best cohorts, at the same timepoints."""
    pairs = enrolled[enrolled.in_top_n][["timepoint_id", "trial_id"]].drop_duplicates()
    best = candidates.sort_values("composite_rank").drop_duplicates(["timepoint_id", "trial_id"])
    best = best[best.timepoint_id.isin(set(pairs.timepoint_id))]
    mine = best.merge(pairs.assign(enrolled=True), on=["timepoint_id", "trial_id"], how="left")
    mine["enrolled"] = mine.enrolled.fillna(False).astype(bool)
    out = {"enrolled_trials": int(mine.enrolled.sum()), "other_trials": int((~mine.enrolled).sum())}
    for label in (*MATCHEVAL_LABELS, "score"):
        column = f"match_quality_{label}"
        values = {}
        for name, group in (("enrolled", mine[mine.enrolled]), ("other", mine[~mine.enrolled])):
            v = group[column].astype(float)
            values[name] = {"median": _quantile(v, .5), "share_yes": float((v >= .5).mean()) if len(v) else None}
        out[label] = values
    return out


def group_table(rows: pd.DataFrame, column: str) -> dict:
    """``order_stats``' top-``TOP_K`` counts and medians per value of ``column``."""
    out = {}
    for value, g in rows.groupby(column, sort=False):
        s = order_stats(g)
        out[str(value)] = {"pairs": s["pairs"], "ranked": s["ranked"], "in_top_n": s["in_top_n"],
                           **{f"{o}_top_k": s[o][f"top_{d.TOP_K}"] for o in ORDERS},
                           **{f"{o}_median_rank": s[o]["median_rank"] for o in ORDERS}}
    return out


def summarize(enrolled: pd.DataFrame, candidates: pd.DataFrame, denominators_frame: pd.DataFrame) -> dict:
    """``order_stats`` per denominator, window and unit (every pair; the closest timepoint before each enrollment),
    MatchEval's answers, and the breakdowns by phase and by whether the trial's cohorts name a disease (closest
    timepoint, sensitivity window)."""
    from .analysis import DENOMINATORS

    out = {"denominators": {}}
    for name, column in DENOMINATORS.items():
        members = (denominators_frame if column is None else
                   denominators_frame[denominators_frame[column].fillna(False).astype(bool)])
        mine = enrolled[enrolled.timepoint_id.isin(set(members.timepoint_id))]
        windows = ((f"{d.ENROLLMENT_DAYS}d", mine[mine.within_primary]), (f"{d.ENROLLMENT_SENSITIVITY_DAYS}d", mine))
        out["denominators"][name] = {w: {"pairs": order_stats(rows), "closest": order_stats(closest(rows))}
                                     for w, rows in windows}
    wide = closest(enrolled)
    out["answers"] = answers_table(wide, candidates)
    out["by_phase"] = group_table(wide, "phase")
    out["by_names_no_disease"] = group_table(wide.assign(
        names=np.where(wide.names_no_disease, "Every cohort names no disease", "A cohort names a disease")), "names")
    return out


# ------------------------------------------------------------------------------------------------- stage


def parity(sample: pd.DataFrame, texts, criteria, config, columns) -> dict:
    """``sample``'s stored scores against the same pairs scored again here: the largest and mean absolute
    difference of each column, and agreement on reasonable."""
    from matchminer_ai.matching import score_match_quality_pairs

    if sample.empty:
        return {"pairs": 0}
    rows, _ = score_match_quality_pairs(
        cancer_history_summaries=[texts[k] for k in sample.summary_key],
        cohort_key_criteria=[criteria[c] for c in sample.cohort_trial_id], config=config)
    again = pd.DataFrame(rows)
    out = {"pairs": len(sample)}
    for column in columns:
        diff = (sample[column].astype(float).values - again[column].astype(float).values)
        out[column] = {"max_abs_diff": float(np.abs(diff).max()), "mean_abs_diff": float(np.abs(diff).mean())}
    cutoff = float(config.raw["match_quality"]["reasonableness_cutoff"])
    out["reasonable_agreement"] = float(((sample.match_quality_reasonableness.astype(float).values >= cutoff) ==
                                         (again.match_quality_reasonableness.astype(float).values >= cutoff)).mean())
    return out


def build_enrolled_rerank(root, *, device: str = "auto", top_n: int = TOP_N) -> dict:
    from .matching import (
        MATCH_COLUMNS,
        PairCache,
        matching_config,
        models_identity,
        patient_centric_candidates,
        score_pairs,
        timepoint_summaries,
    )
    from .trials import load_trial_cohorts

    out = stage_dir(root, ENROLLED_RERANK)
    config = matching_config(device, out / "model_metadata")
    matching = completed_receipt(stage_dir(root, MATCHING), KIND.format(MATCHING))
    models = models_identity(config)
    if models != matching["identity"]["models"]:
        raise ValueError("TrialSpace or MatchEval differ from the matching stage's models; its scores cannot be reused")
    upstream = {"matching": matching["receipt_id"], "summaries": receipt_id(root, SUMMARIES),
                "outcomes": receipt_id(root, OUTCOMES)}
    identity = {"models": models, "top_n": int(top_n), "order": "match_quality_score", "upstream": upstream,
                "revision": RERANK_REVISION}

    def work():
        mdir = stage_dir(root, MATCHING)
        ranks = pd.read_parquet(mdir / "enrolled_trial_ranks.parquet")
        tp = timepoint_summaries(root)
        tp = tp[tp.timepoint_id.isin(set(ranks.timepoint_id))].reset_index(drop=True)
        texts = tp.drop_duplicates("summary_key").set_index("summary_key").cancer_history_summary
        cohorts = load_trial_cohorts(root)
        cohorts = cohorts[cohorts.cohort_key_criteria.fillna("").str.strip().ne("")].reset_index(drop=True)
        vectors = read_vectors(mdir / "embeddings" / "summaries.parquet", "patient_id", set(tp.summary_key))
        cohort_vectors = read_vectors(mdir / "embeddings" / "cohorts.parquet", "cohort_trial_id",
                                      set(cohorts.cohort_trial_id))
        log(f"Re-ranking: {len(tp)} timepoints with an enrolled trial, top {top_n} of {len(cohorts)} cohorts")
        candidates, _ = patient_centric_candidates(tp, vectors, cohorts, cohort_vectors, top_n)
        keys = candidates[KEYS].drop_duplicates().reset_index(drop=True)
        stored = stored_scores(mdir / "scores" / "match", keys, MATCH_COLUMNS)
        own = PairCache(out / "scores" / "match", MATCH_COLUMNS)
        todo = keys.merge(stored[KEYS].assign(stored=True), on=KEYS, how="left")
        todo = todo[todo.stored.isna()][KEYS].reset_index(drop=True)
        log(f"{len(keys)} candidate pairs: {len(stored)} scored by the matching stage, {len(todo)} to score here")
        criteria = cohorts.set_index("cohort_trial_id").cohort_key_criteria
        score_pairs(todo, pd.DataFrame({"cancer_history_summary": texts}), cohorts, config, own, "Re-rank candidates")
        here = own.lookup(todo)
        scores = pd.concat([stored.assign(scored_by="matching stage"), here.assign(scored_by="this stage")],
                           ignore_index=True)
        candidates = candidates.merge(scores, on=KEYS, how="left")
        if candidates.match_quality_score.isna().any():
            raise RuntimeError("some candidate pairs have no MatchEval score")
        sample = stored.sample(min(PARITY_PAIRS, len(stored)), random_state=PARITY_SEED) if len(stored) else stored
        check = parity(sample.reset_index(drop=True), texts, criteria, config, MATCH_COLUMNS)
        log(f"Parity on {check['pairs']} reused pairs: reasonable agreement {check.get('reasonable_agreement')}")

        cutoff = float(config.raw["match_quality"]["reasonableness_cutoff"])
        candidates = rerank(candidates)
        candidates["reasonable"] = candidates.match_quality_reasonableness.astype(float) >= cutoff
        enrolled = enrolled_reranks(ranks, candidates, cutoff).merge(
            trial_attributes(root, cohorts, ranks.trial_id), on="trial_id", how="left")
        enrolled["phase"] = enrolled.phase.fillna("Other or unknown")
        enrolled["names_no_disease"] = enrolled.names_no_disease.fillna(False).astype(bool)
        ranked = enrolled[enrolled.status.eq("ranked")]
        mismatch = int((ranked.cohort_rank.le(top_n).fillna(False).astype(bool) != ranked.in_top_n).sum() +
                       (ranked.in_top_n & ranked.cohort_rank.ne(ranked.trialspace_rank).fillna(True)).sum())
        summary = {"top_n": int(top_n), "top_k": d.TOP_K, "cutoff": cutoff,
                   "timepoints": len(tp), "candidate_pairs": len(keys), "reused_pairs": len(stored),
                   "scored_pairs": len(todo), "rank_mismatches": mismatch, "parity": check, "device": device,
                   **summarize(enrolled, candidates, denominators(root))}
        write_parquet(candidates, out / "candidates.parquet")
        write_parquet(enrolled, out / "enrolled_reranks.parquet")
        write_json(summary, out / "summary.json")
        write_report(root, out)
        all30 = summary["denominators"]["all"][f"{d.ENROLLMENT_DAYS}d"]["pairs"]
        content = {k: summary[k] for k in ("timepoints", "candidate_pairs", "reused_pairs", "scored_pairs",
                                           "rank_mismatches")}
        content.update(pairs_30d=all30["pairs"], in_top_n_30d=all30["in_top_n"],
                       trialspace_top_k_30d=all30["trialspace"][f"top_{d.TOP_K}"],
                       composite_top_k_30d=all30["composite"][f"top_{d.TOP_K}"],
                       parity_reasonable_agreement=check.get("reasonable_agreement"))
        return ["candidates.parquet", "enrolled_reranks.parquet", "summary.json", "report.md"], content

    return stage(root, ENROLLED_RERANK, identity, work, upstream=upstream)


# ------------------------------------------------------------------------------------------------- report


def _receipt(root, name):
    try:
        return completed_receipt(stage_dir(root, name), KIND.format(name))
    except (ValueError, OSError):
        return None


def gather(root, out) -> dict:
    out = Path(out)
    return {"run": Path(root).name, "generated": date.today().isoformat(),
            "summary": json.loads((out / "summary.json").read_text()),
            "receipts": {name: _receipt(root, name) for name in (SUMMARIES, OUTCOMES, TRIALS, MATCHING)}}


def _pair(ts, comp, base):
    from .report import _n, _pct

    if not base:
        return f"{_n(ts)} → {_n(comp)}"
    return f"{_n(ts)} → {_n(comp)} ({_pct(ts / base)} → {_pct(comp / base)})"


def _share_cell(stats, key):
    return _pair(stats["trialspace"][key], stats["composite"][key], stats["ranked"])


def _rank_table(rows, n, *, trial=False):
    from .report import _n, _num, _table

    prefix = "trial_top_" if trial else "top_"
    median = "median_trial_rank" if trial else "median_rank"
    header = ["Denominator", "Window", "Pairs (patients, trials)", "Not ranked", "Ranked", f"In top {n}",
              *[f"Top {k}" for k in RANK_CUTS], f"Median {'trial' if trial else 'cohort'} rank (in top {n})"]
    body = []
    for label, window, s in rows:
        body.append((label, window, f"{_n(s['pairs'])} ({_n(s['patients'])}, {_n(s['trials'])})",
                     _n(s["not_in_pool"] + s["not_open"]), _n(s["ranked"]), _n(s["in_top_n"]),
                     *[_share_cell(s, f"{prefix}{k}") for k in RANK_CUTS],
                     f"{_num(s['trialspace'][median])} → {_num(s['composite'][median])}"))
    return _table(header, body)


def render_report(ctx) -> str:
    from .report import _n, _num, _of, _pct, _table

    s = ctx["summary"]
    n, k = s["top_n"], s["top_k"]
    days, wide_days = f"{d.ENROLLMENT_DAYS}d", f"{d.ENROLLMENT_SENSITIVITY_DAYS}d"
    dens = s["denominators"]
    main, main_c = dens["all"][days]["pairs"], dens["all"][days]["closest"]
    wide_c = dens["all"][wide_days]["closest"]
    models = (((ctx["receipts"].get(MATCHING) or {}).get("identity") or {}).get("models") or {})
    ts_model = (models.get("trialspace") or ["TrialSpace"])[0]
    me_model = (models.get("matcheval") or ["MatchEval"])[0]
    L = ["# Re-ranking TrialSpace's top 50 by MatchEval: where enrolled trials land", "",
         f"A self-contained account of one evaluation on run `{ctx['run']}`. For every timepoint followed by an "
         f"enrollment on a trial, the {n} open cohorts most similar to the patient's summary by TrialSpace were "
         "scored with MatchEval and put in order of MatchEval's composite match score, and the trial the patient "
         "enrolled on was located in both orders. Aggregate counts only; research analysis of model outputs, not "
         "clinical decisions.", ""]

    def top(stats, order, cut=k):
        return stats[order][f"top_{cut}"]

    L += ["## Key results", "",
          f"- **Pairs:** {_n(main['pairs'])} pairs of a timepoint and a trial the patient enrolled on within "
          f"{d.ENROLLMENT_DAYS} days ({_n(main['patients'])} patients, {_n(main['trials'])} trials); "
          f"{_n(main['ranked'])} could be ranked, and for {_of(main['in_top_n'], main['ranked'])} the trial was "
          f"among TrialSpace's top {n}.",
          f"- **In the top {k}:** {_of(top(main, 'trialspace'), main['ranked'])} by TrialSpace alone (the order the "
          f"matching stage's lists come from); {_of(top(main, 'composite'), main['ranked'])} when TrialSpace's top {n} is "
          f"re-ranked by the MatchEval composite and cut at {k}.",
          f"- **In the top 10:** {_of(top(main, 'trialspace', 10), main['ranked'])} by TrialSpace; "
          f"{_of(top(main, 'composite', 10), main['ranked'])} by the composite. **Top 1:** "
          f"{_n(top(main, 'trialspace', 1))} vs {_n(top(main, 'composite', 1))}.",
          f"- **Median cohort rank** of the pairs in the top {n}: {_num(main['trialspace']['median_rank'])} by "
          f"TrialSpace, {_num(main['composite']['median_rank'])} by the composite "
          f"({_n(main['moves']['up'])} moved up, {_n(main['moves']['same'])} stayed, "
          f"{_n(main['moves']['down'])} moved down).",
          f"- **Closest timepoint before each enrollment** ({_n(main_c['pairs'])} enrollments): top {k} "
          f"{_of(top(main_c, 'trialspace'), main_c['ranked'])} by TrialSpace, "
          f"{_of(top(main_c, 'composite'), main_c['ranked'])} by the composite.",
          f"- **MatchEval's call:** the enrolled trial was reasonable in "
          f"{_of(main['moves']['reasonable'], main['in_top_n'])} pairs in the top {n}; of the "
          f"{_n(main['moves']['beyond_top_k'])} ranked {k + 1}-{n} by TrialSpace, "
          f"{_n(main['moves']['reasonable_beyond_top_k'])} were reasonable (they would join the reasonable list if "
          f"it were {n} long) and {_n(main['moves']['into_top_k'])} moved into the top {k} by the composite.", ""]

    L += ["## 1. The question", "",
          f"The grand retrospective's trial lists are built at each timepoint (a patient-day with at least one "
          f"clinical note) from TrialSpace's top {k} open cohorts, which MatchEval then filters (reasonable, "
          "potentially eligible after the per-criterion check, or matching a specificity question) without "
          "reordering. The run's report places the trial each patient went on to enroll on by TrialSpace "
          f"similarity alone; here, {_pct(1 - top(main, 'trialspace') / main['ranked']) if main['ranked'] else '-'} "
          f"of the ranked pairs (primary window) had it outside the top {k}. This evaluation asks whether "
          f"retrieving a longer list ({n}) and ordering it by MatchEval's composite match score puts the enrolled "
          "trial nearer the top.", ""]

    L += ["## 2. Data", "",
          "- **Timepoints and summaries:** each timepoint's patient summary written by the run's summary model from "
          "the notes up to that day (summaries stage). Retrieval and MatchEval read its key section "
          "(cancer type, histology, current extent, biomarkers and treatment history: the text before \"Other "
          "relevant history\").",
          "- **Trials:** the run's matching pool, cohorts with key criteria (eligibility criteria without the "
          "boilerplate), each open between dates reconstructed from accrual, registration, research-plan and "
          "ClinicalTrials.gov dates (trials stage). A cohort is a candidate at a timepoint only if it is open on "
          "that date.",
          "- **Enrollments:** therapeutic trial registrations and research treatment plans with a known NCT ID "
          f"(outcomes stage), in the {d.ENROLLMENT_DAYS} days after the timepoint (primary window) or the "
          f"{d.ENROLLMENT_SENSITIVITY_DAYS} days after it (sensitivity window). Enrollments on a masked protocol "
          "with no research plan naming the trial have no known trial and are not counted here.",
          "- **Pairs:** a timepoint and a trial the patient enrolled on within the window after it. A patient with "
          "several timepoints before an enrollment contributes several pairs. *Not ranked*: the trial has no cohorts "
          "in the matching pool, or none open on the timepoint's date.",
          "- **Closest timepoint:** for each patient and trial, only the latest timepoint before the enrollment "
          "(one row per enrollment; the summary that best reflects the patient's situation when the trial was "
          "chosen).",
          "- **Denominators:** the pairs of " + "; ".join(f"*{v[0]}* ({v[1]})" for v in DENOMINATOR_TEXT.values())
          + ".", ""]

    q = s["parity"]
    score_q = q.get("match_quality_score") or {}
    L += ["## 3. Method", "",
          "### 3.1 TrialSpace candidates", "",
          f"TrialSpace (`{ts_model}`, an embedding model fine-tuned from EmbeddingGemma 2) turns the summary's key "
          "section and each cohort's key criteria into vectors; their cosine similarity ranks every cohort open on "
          f"the timepoint's date. The top {n} are the candidates: the matching stage's top {k} and the next "
          f"{n - k}. Embeddings are the matching stage's.", "",
          "### 3.2 MatchEval scores", "",
          f"MatchEval (`{me_model}`, a 2-billion-parameter decision model fine-tuned from LiquidAI d1-2B) reads the "
          "same two texts and answers five questions, each as a probability of yes:", ""]
    L += _table(["Question", "P(yes) means"], list(QUESTION_TEXT.values()))
    L += [f"A pair is *reasonable* when P(reasonable) >= {s['cutoff']}. The **composite** is the package's match "
          "score: P(reasonable) x (1 + P(cancer type) + P(burden) + P(treatment history) + 2 P(biomarker)) / 6, "
          "from 0 to 1. It is high only for a reasonable pair whose cohort specifically requires the patient's "
          "cancer type, extent, treatment history and (counted twice) biomarker. By the questions' definition, a "
          "cohort open to any solid tumor does not specifically require a cancer type, so it cannot gain from that "
          "question however well it fits.", "",
          f"Of the {_n(s['candidate_pairs'])} distinct (summary, cohort) candidate pairs, "
          f"{_n(s['reused_pairs'])} had been scored by the matching stage and their scores were reused; "
          f"{_n(s['scored_pairs'])} were scored here (device `{s['device']}`). To show the two devices agree, "
          f"{_n(q.get('pairs'))} reused pairs were scored again here: the composite differed by at most "
          f"{_num(score_q.get('max_abs_diff'), 3)} (mean {_num(score_q.get('mean_abs_diff'), 4)}), and the "
          f"reasonable call agreed on {_pct(q.get('reasonable_agreement'))}.", "",
          "### 3.3 Ranks", "",
          f"Each timepoint's {n} candidates are put in two orders: TrialSpace similarity, and the composite (ties by "
          "similarity). A trial sits at its best cohort in each order. Its *cohort rank* is that cohort's position "
          f"among the {n}; its *trial rank* its position among the candidates' distinct trials (a trial's cohorts "
          f"often rank together, so {n} cohorts hold fewer trials). A pair counts in *top x* when its rank is x or "
          f"better. Shares are of the ranked pairs, so an enrolled trial beyond TrialSpace's top {n} is a miss in "
          f"both orders; medians are over the pairs in the top {n}. Re-ranking reorders the {n} candidates only: "
          f"it cannot reach a trial TrialSpace ranked below {n}.", ""]

    L += ["## 4. Results", "",
          "### 4.1 Every pair, by denominator and window", "",
          "Each cell reads *TrialSpace → composite*. Shares are of the ranked pairs.", ""]
    rows = [(DENOMINATOR_TEXT[name][0], w, dens[name][w]["pairs"]) for name in dens for w in (days, wide_days)]
    L += ["Cohort ranks:", ""] + _rank_table(rows, n)
    L += ["Trial ranks (the trial's position among the candidates' distinct trials):", ""] + \
        _rank_table(rows, n, trial=True)
    L += ["### 4.2 The closest timepoint before each enrollment", "",
          "One row per patient and trial: the latest timepoint before the enrollment.", ""]
    L += _rank_table([(DENOMINATOR_TEXT[name][0], w, dens[name][w]["closest"]) for name in dens
                      for w in (days, wide_days)], n)

    L += ["### 4.3 How the composite moved the enrolled trial", "",
          f"Pairs whose trial was in TrialSpace's top {n}. *Into the top {k}*: ranked {k + 1}-{n} by TrialSpace "
          f"and within {k} by the composite; *out of the top {k}*: the reverse.", ""]
    move_rows = []
    for label, stats in ((f"Every pair, {days}", main), (f"Every pair, {wide_days}", dens["all"][wide_days]["pairs"]),
                         (f"Closest timepoint, {days}", main_c), (f"Closest timepoint, {wide_days}", wide_c)):
        m = stats["moves"]
        move_rows.append((label, _n(stats["in_top_n"]), _n(m["up"]), _n(m["same"]), _n(m["down"]),
                          _num(m["median_change"]), _n(m["into_top_k"]), _n(m["out_of_top_k"]),
                          _of(m["reasonable"], stats["in_top_n"]),
                          f"{_n(m['reasonable_beyond_top_k'])} of {_n(m['beyond_top_k'])}"))
    L += _table(["Pairs", f"In top {n}", "Moved up", "Same", "Moved down", "Median change in cohort rank",
                 f"Into top {k}", f"Out of top {k}", "Enrolled trial reasonable",
                 f"Reasonable among those ranked {k + 1}-{n}"], move_rows)
    L += ["A negative change is a move toward the top.", ""]

    a = s["answers"]
    L += ["### 4.4 What MatchEval said about the enrolled trial and the other candidates", "",
          f"Closest timepoint before each enrollment, {d.ENROLLMENT_SENSITIVITY_DAYS}-day window, enrolled trial in "
          f"the top {n}: each trial at its best cohort by the composite. {_n(a['enrolled_trials'])} enrolled trials "
          f"and {_n(a['other_trials'])} other candidate trials at the same timepoints. Median P(yes), and the share "
          "with P(yes) >= 0.5.", ""]
    ans_rows = []
    for label in (*MATCHEVAL_LABELS, "score"):
        name = "Composite score" if label == "score" else QUESTION_TEXT[label][0]
        e, o = a[label]["enrolled"], a[label]["other"]
        ans_rows.append((name, f"{_num(e['median'], 2)} ({_pct(e['share_yes'])})",
                         f"{_num(o['median'], 2)} ({_pct(o['share_yes'])})"))
    L += _table(["Question", "Enrolled trial", "Other candidate trials"], ans_rows)

    L += ["### 4.5 By trial phase and by whether the trial's cohorts name a disease", "",
          f"Closest timepoint before each enrollment, {d.ENROLLMENT_SENSITIVITY_DAYS}-day window. Phase is OnCore's "
          "for the trial's protocols. A cohort *names no disease* when its key criteria open it to solid tumors, any "
          "histology or malignancies and mention no specific cancer (a text heuristic); the second table splits "
          "trials whose every cohort names no disease from the rest.", ""]
    for key, title in (("by_phase", "Phase"), ("by_names_no_disease", "Cohort text")):
        g_rows = []
        groups = s[key]
        order = ([lab for lab, _ in PHASE_GROUPS] + ["Other or unknown"]) if key == "by_phase" else list(groups)
        for value in [v for v in order if v in groups]:
            g = groups[value]
            g_rows.append((value, _n(g["pairs"]), _n(g["ranked"]), _n(g["in_top_n"]),
                           _pair(g["trialspace_top_k"], g["composite_top_k"], g["ranked"]),
                           f"{_num(g['trialspace_median_rank'])} → {_num(g['composite_median_rank'])}"))
        L += _table([title, "Enrollments", "Ranked", f"In top {n}", f"Top {k}: TrialSpace → composite",
                     f"Median cohort rank (in top {n})"], g_rows)

    L += ["## 5. Points to keep in mind", "",
          f"- Re-ranking reorders TrialSpace's top {n}; a trial TrialSpace ranked below {n}, or could not rank (no "
          "cohorts in the pool or none open that day), stays missed in both orders.",
          "- The composite rewards specificity: cohorts that specifically require the patient's cancer type, "
          "extent, treatment history and biomarker can score highest. Broad cohorts (dose escalation, any solid "
          "tumor) can score low even when MatchEval calls them reasonable, so the composite can move them down "
          "(section 4.5).",
          "- The enrolled trial is the one the patient and clinician chose among several reasonable options; "
          "another trial above it is not necessarily a worse match.",
          "- MatchEval scores were reused where the matching stage held them and computed here for the rest; the "
          "parity check in section 3.2 shows how closely the two agree.",
          "- The counts are not small-cell suppressed: suppress counts of 1-10 (and the cells that would reveal "
          "them) before publication.", ""]

    L += ["## 6. Files and provenance", "",
          f"Run folder `{ctx['run']}`; report generated {ctx['generated']}. Files of this stage's folder:", ""]
    L += _table(["File", "Contents"], [
        ("`report.md`", "this report"),
        ("`summary.json`", "every number of the report, by section"),
        ("`candidates.parquet`", f"each timepoint's {n} candidates: similarity, both ranks, MatchEval's answers and "
                                 "where each score came from"),
        ("`enrolled_reranks.parquet`", "each enrolled pair: status, ranks in both orders, MatchEval's answers for "
                                       "the enrolled trial, phase and the cohort-text flag"),
        ("`scores/match/`", "the MatchEval scores computed by this stage")])
    rows = []
    for name, r in ctx["receipts"].items():
        if r:
            rows.append((name, f"`{str(r.get('receipt_id', '-'))[:16]}`",
                         str((r.get("provenance") or {}).get("finished_at", "-"))[:10],
                         (r.get("provenance") or {}).get("package_version", "-")))
    if rows:
        L += ["Upstream stages:", ""] + _table(["Stage", "Receipt", "Finished", "Package version"], rows)
    if models:
        L += [f"Models: TrialSpace `{ts_model}` revision `{str((models.get('trialspace') or ['', ''])[1])[:12]}`; "
              f"MatchEval `{me_model}` revision `{str((models.get('matcheval') or ['', ''])[1])[:12]}`.", ""]
    return "\n".join(L).rstrip() + "\n"


def write_report(root, out) -> Path:
    path = Path(out) / "report.md"
    path.write_text(render_report(gather(root, out)))
    return path
