"""Stage ``enrolled_rerank``: where each enrolled trial lands when TrialSpace's candidates are re-ranked by MatchEval.

Requested 2026-12-25: "for each of these patients we pull the top 50 with trialspace and score all those, re-ranking
by the MatchEval composite score, and recalculate the enrolled trial's rank on that basis". Revision 2 (same day):
"add the version we just did [the enrolled trial added to the list and ranked by the composite] to the report, and
then do the disease-agnostic cohorts plus trialspace top 30 idea" (every open cohort naming no disease scored
alongside TrialSpace's top 30). The matching stage's lists are TrialSpace's top ``TOP_K`` (30) open cohorts, filtered
(not reordered) by MatchEval, and its ``enrolled_trial_ranks`` place each trial a patient enrolled on by TrialSpace
similarity alone. This stage asks whether other candidate lists, ordered by MatchEval, put the enrolled trial nearer
the top.

**Timepoints.** Every timepoint of the matching stage's ``enrolled_trial_ranks``: followed by an enrollment on a trial
with a known NCT ID within the sensitivity window (``ENROLLMENT_SENSITIVITY_DAYS``), flagged when within the primary
window (``ENROLLMENT_DAYS``) too.

**Candidates.** Every cohort open on the timepoint's date, ranked by TrialSpace cosine similarity to its summary's key
section (``patient_centric_candidates``, the matching stage's own function, on its embeddings, read only;
``similarity_rank``). Kept and scored: the top ``TOP_N``, every open cohort that names no disease
(``names_no_disease``, a text heuristic: *disease-agnostic*), and every open cohort of a trial the patient enrolled on.

**Scores.** MatchEval's five match questions for every kept candidate (``score_match_quality_pairs``), with the
matching stage's models (other models are refused). Scores the matching stage holds (its ``scores/match`` cache, read
only) are reused, and the rest are scored for this stage and cached in its ``scores/match``. ``PARITY_PAIRS`` of the
reused pairs are scored again here to show how close the devices' scores are. The composite is the package's match
score, ``match_quality_score`` = P(reasonable) x (1 + P(cancer type) + P(burden) + P(treatment history) +
2 P(biomarker)) / 6.

**Orders** (``ORDERS``; composite ties by similarity, then similarity rank):

- ``trialspace``: TrialSpace's top ``TOP_N`` by similarity (the matching stage's order);
- ``composite_k``: TrialSpace's top ``TOP_K``, by the composite;
- ``composite``: TrialSpace's top ``TOP_N``, by the composite;
- ``agnostic_k``: TrialSpace's top ``TOP_K`` plus every open disease-agnostic cohort, by the composite;
- ``oracle_k`` / ``oracle_n``: TrialSpace's top ``TOP_K`` / ``TOP_N`` cohorts of the other trials plus every open
  cohort of the enrolled trial, by the composite: the rank the enrolled trial would have had had retrieval found it
  (an optimistic bound: only that trial is added).

A trial sits at its best cohort in each order: its *cohort rank* is that cohort's position in the order's list, its
*trial rank* its position among the list's distinct trials. An enrolled trial not in an order's list has no rank in
it; one not ranked at all (no cohorts in the pool, or none open that day) has none in any.

Outputs: ``candidates.parquet`` (every timepoint's kept candidates with their ranks in each list and MatchEval's
answers), ``enrolled_reranks.parquet`` (each enrolled pair in every order), ``summary.json`` and ``report.md``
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
RERANK_REVISION = 2
#: Ranks counted (top 1, 5, 10 and the matching stage's list length).
RANK_CUTS = (1, 5, 10, d.TOP_K)
#: Orders kept in a list per timepoint: (membership column of the candidates, sort).
LIST_ORDERS = {"trialspace": ("in_top_n", "similarity"), "composite_k": ("in_top_k", "composite"),
               "composite": ("in_top_n", "composite"), "agnostic_k": ("in_agnostic_k", "composite")}
#: Orders that add the enrolled trial to a base list: (membership column of the base list).
ORACLE_ORDERS = {"oracle_k": "in_top_k", "oracle_n": "in_top_n"}
ORDERS = (*LIST_ORDERS, *ORACLE_ORDERS)
PARITY_PAIRS = 512
PARITY_SEED = 23
KEYS = ["summary_key", "cohort_trial_id"]
SORT_COMPOSITE = (["match_quality_score", "similarity_score", "similarity_rank"], [False, False, True])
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
#: mention none of these disease terms (a text heuristic: the disease-agnostic cohorts).
OPEN_TERMS = r"solid tumou?r|any histolog|tumou?r[- ]agnostic|malignanc"
DISEASE_TERMS = (r"breast|lung|nsclc|sclc|prostat|colo|rect|crc|pancrea|gastr|esoph|hepato|liver|biliar|cholang|"
                 r"bladder|urothel|renal|kidney|ovar|endomet|uter|cervi|melanom|head and neck|hnscc|glio|sarcom|leuk|"
                 r"lymphom|myelom|mds|myelodys|mesothel|thyroid|salivar|merkel|neuroendocrine|germ cell|nasophar|thym")
PHASE_GROUPS = (("Phase 1 or 1/2", ("I", "I/II")), ("Phase 2", ("II",)), ("Phase 2/3 or 3", ("II/III", "III")))
#: Groups of section 4.6: the trial's cohorts naming a disease or not, by MatchEval's biomarker answer for the
#: enrolled trial's best cohort (by the composite, over all its open cohorts).
AGNOSTIC_GROUPS = ("Names no disease, biomarker credited", "Names no disease, no biomarker credit",
                   "Names a disease, biomarker credited", "Names a disease, no biomarker credit")


def order_text(n: int, k: int) -> dict[str, tuple[str, str]]:
    """Each order's short label and its list, for the report."""
    return {
        "trialspace": ("TrialSpace", f"TrialSpace's top {n}, by similarity (the matching stage's order)"),
        "composite_k": (f"Top {k} re-ranked", f"TrialSpace's top {k}, by the composite"),
        "composite": (f"Top {n} re-ranked", f"TrialSpace's top {n}, by the composite"),
        "agnostic_k": (f"Top {k} + disease-agnostic", f"TrialSpace's top {k} plus every open disease-agnostic "
                                                       "cohort, by the composite"),
        "oracle_k": (f"Top {k} + enrolled trial (bound)", f"TrialSpace's top {k} with every open cohort of the "
                                                          "enrolled trial added, by the composite"),
        "oracle_n": (f"Top {n} + enrolled trial (bound)", f"TrialSpace's top {n} with every open cohort of the "
                                                          "enrolled trial added, by the composite"),
    }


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


# ------------------------------------------------------------------------------------------------- candidates


def keep_candidates(full: pd.DataFrame, agnostic_ids, enrolled_pairs: pd.DataFrame, top_n: int,
                    top_k: int = d.TOP_K) -> pd.DataFrame:
    """Of every open cohort ranked at each timepoint (``full``: patient_centric_candidates' rows, ``rank`` =
    TrialSpace rank among the open cohorts), those kept and scored: TrialSpace's top ``top_n``, the disease-agnostic
    cohorts (``agnostic_ids``) and every cohort of a trial enrolled on after the timepoint (``enrolled_pairs``:
    timepoint_id, trial_id), flagged by list membership."""
    c = full.rename(columns={"rank": "similarity_rank"}).copy()
    c["similarity_rank"] = c.similarity_rank.astype(int)
    c["in_top_k"] = c.similarity_rank <= top_k
    c["in_top_n"] = c.similarity_rank <= top_n
    c["agnostic"] = c.cohort_trial_id.isin(set(agnostic_ids))
    c["in_agnostic_k"] = c.in_top_k | c.agnostic
    pairs = enrolled_pairs[["timepoint_id", "trial_id"]].drop_duplicates().assign(enrolled_trial=True)
    c = c.merge(pairs, on=["timepoint_id", "trial_id"], how="left")
    c["enrolled_trial"] = c.enrolled_trial.fillna(False).astype(bool)
    return c[c.in_top_n | c.agnostic | c.enrolled_trial].reset_index(drop=True)


def _sort(rows: pd.DataFrame, by: str) -> pd.DataFrame:
    if by == "similarity":
        return rows.sort_values(["timepoint_id", "similarity_rank"], kind="mergesort")
    columns, ascending = SORT_COMPOSITE
    return rows.sort_values(["timepoint_id", *columns], ascending=[True, *ascending], kind="mergesort")


def list_ranks(candidates: pd.DataFrame) -> pd.DataFrame:
    """``candidates`` with, per order of ``LIST_ORDERS``, ``<order>_rank`` (the row's position in the timepoint's
    list; missing when not in it) and ``<order>_trial_rank`` (the position of its trial, at its best cohort, among
    the list's distinct trials)."""
    c = candidates.copy()
    for order, (member, by) in LIST_ORDERS.items():
        rows = _sort(c[c[member]], by)
        rank = rows.groupby("timepoint_id").cumcount() + 1
        r = pd.DataFrame({"row": rows.index, "rank": rank.values, "timepoint_id": rows.timepoint_id.values,
                          "trial_id": rows.trial_id.values})
        best = r.groupby(["timepoint_id", "trial_id"])["rank"].min().rename("best").reset_index()
        best["trial_rank"] = best.groupby("timepoint_id").best.rank(method="min").astype(int)
        r = r.merge(best[["timepoint_id", "trial_id", "trial_rank"]], on=["timepoint_id", "trial_id"])
        c[f"{order}_rank"] = pd.Series(r["rank"].values, index=r.row).reindex(c.index).astype("Int64")
        c[f"{order}_trial_rank"] = pd.Series(r["trial_rank"].values, index=r.row).reindex(c.index).astype("Int64")
    return c


def rerank(candidates: pd.DataFrame, top_n: int = TOP_N, top_k: int = d.TOP_K) -> pd.DataFrame:
    """Scored candidates (``rank`` = TrialSpace rank, every row kept) with every list order's ranks."""
    c = candidates.rename(columns={"rank": "similarity_rank"}).copy()
    c["similarity_rank"] = c.similarity_rank.astype(int)
    for column, value in (("in_top_k", c.similarity_rank <= top_k), ("in_top_n", c.similarity_rank <= top_n),
                          ("agnostic", False), ("enrolled_trial", False)):
        if column not in c:
            c[column] = value
    c["in_agnostic_k"] = c.in_top_k | c.agnostic.astype(bool)
    return list_ranks(c)


MATCHEVAL_LABELS = ("reasonableness", "cancer_type", "burden", "treatment_history", "biomarker")
ANSWER_COLUMNS = ["match_quality_score", *[f"match_quality_{q}" for q in MATCHEVAL_LABELS]]


def oracle_ranks(candidates: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """For each (timepoint_id, trial_id) of ``pairs`` whose trial has cohorts among the candidates: the trial's best
    cohort by the composite over all its open cohorts (``oracle_cohort`` and its answers, ``oracle_*``), and per order
    of ``ORACLE_ORDERS`` its cohort and trial rank when added to that base list of the other trials' cohorts."""
    columns, ascending = SORT_COMPOSITE
    by_tp = {t: g for t, g in candidates.groupby("timepoint_id", sort=False)}
    rows = []
    for t, trial in pairs[["timepoint_id", "trial_id"]].drop_duplicates().itertuples(index=False):
        g = by_tp.get(t)
        if g is None:
            continue
        mine = g[g.trial_id.eq(trial)]
        if mine.empty:
            continue
        b = mine.sort_values(columns, ascending=ascending, kind="mergesort").iloc[0]
        row = {"timepoint_id": t, "trial_id": trial, "oracle_cohort": b.cohort_trial_id,
               **{f"oracle_{c.replace('match_quality_', '')}": float(b[c]) for c in ANSWER_COLUMNS}}
        for order, member in ORACLE_ORDERS.items():
            base = g[g[member] & g.trial_id.ne(trial)]
            s, sim = base.match_quality_score.to_numpy(float), base.similarity_score.to_numpy(float)
            before = (s > b.match_quality_score) | ((s == b.match_quality_score) & (
                (sim > b.similarity_score) | ((sim == b.similarity_score) &
                                              (base.similarity_rank.to_numpy() < b.similarity_rank))))
            row[f"{order}_rank"] = 1 + int(before.sum())
            row[f"{order}_trial_rank"] = 1 + int(base.trial_id[before].nunique())
        rows.append(row)
    out = pd.DataFrame(rows, columns=["timepoint_id", "trial_id", "oracle_cohort",
                                      *[f"oracle_{c.replace('match_quality_', '')}" for c in ANSWER_COLUMNS],
                                      *[f"{o}_{x}" for o in ORACLE_ORDERS for x in ("rank", "trial_rank")]])
    return out


def enrolled_reranks(ranks: pd.DataFrame, candidates: pd.DataFrame, cutoff: float,
                     question_cutoff: float = 0.5) -> pd.DataFrame:
    """Each enrolled pair (an ``enrolled_trial_ranks`` row) with its trial's ranks in every order, MatchEval's
    answers for its best cohort by the composite among TrialSpace's top ``TOP_N`` (``in_top_n``; ``best_cohort``,
    ``match_quality_*``, ``reasonable``) and over all its open cohorts (``oracle_*``, ``biomarker_credit``)."""
    keys = ["timepoint_id", "trial_id"]
    out = ranks.copy()
    agg = {f"{o}_{x}": (f"{o}_{x}", "min") for o in LIST_ORDERS for x in ("rank", "trial_rank")}
    out = out.merge(candidates.groupby(keys).agg(similarity_rank=("similarity_rank", "min"), **agg).reset_index(),
                    on=keys, how="left")
    top = candidates[candidates.composite_rank.notna()]
    best = top.sort_values("composite_rank").drop_duplicates(keys)[
        [*keys, "cohort_trial_id", "similarity_score", *ANSWER_COLUMNS]].rename(columns={"cohort_trial_id": "best_cohort"})
    out = out.merge(best, on=keys, how="left")
    ranked = out[out.status.eq("ranked")] if "status" in out else out
    out = out.merge(oracle_ranks(candidates, ranked), on=keys, how="left")
    out["in_top_n"] = out.trialspace_rank.notna()
    out["reasonable"] = out.in_top_n & (out.match_quality_reasonableness.astype(float) >= cutoff)
    out["biomarker_credit"] = out.oracle_biomarker.astype(float) >= question_cutoff
    for column in ("similarity_rank", *[f"{o}_{x}" for o in ORDERS for x in ("rank", "trial_rank")]):
        out[column] = out[column].astype("Int64")
    return out


def closest(rows: pd.DataFrame) -> pd.DataFrame:
    """Per patient and trial, the latest of ``rows``' timepoints: the one closest before the enrollment."""
    return rows.sort_values("timepoint_date").drop_duplicates(["patient_id", "trial_id"], keep="last")


def _quantile(series, q):
    s = series.dropna().astype(float)
    return float(s.quantile(q)) if len(s) else None


def order_stats(rows: pd.DataFrame) -> dict:
    """Counts of one set of enrolled pairs: why unranked ones were not ranked, how many were in TrialSpace's top
    ``TOP_N``, and per order the pairs whose trial was in the order's list (``found``) and ranked within each of
    ``RANK_CUTS`` (cohort and trial ranks), the median ranks of those found, and how the composite moved the pairs in
    TrialSpace's top ``TOP_N``."""
    top = rows[rows.in_top_n]
    out = {"pairs": len(rows), "timepoints": int(rows.timepoint_id.nunique()),
           "patients": int(rows.patient_id.nunique()), "trials": int(rows.trial_id.nunique()),
           "not_in_pool": int(rows.status.eq("not_in_pool").sum()), "not_open": int(rows.status.eq("not_open").sum()),
           "ranked": int(rows.status.eq("ranked").sum()), "in_top_n": len(top)}
    for order in ORDERS:
        cohort = rows[f"{order}_rank"].astype("Float64").astype(float)
        trial = rows[f"{order}_trial_rank"].astype("Float64").astype(float)
        out[order] = {"found": int(cohort.notna().sum()),
                      **{f"top_{k}": int((cohort <= k).sum()) for k in RANK_CUTS},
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
    """For enrolled pairs in TrialSpace's top ``TOP_N``: MatchEval's answers (median P(yes) and share >= 0.5) for the
    enrolled trial's best cohort and for the other candidate trials' best cohorts (by the composite, among the top
    ``TOP_N``), at the same timepoints."""
    pairs = enrolled[enrolled.in_top_n][["timepoint_id", "trial_id"]].drop_duplicates()
    top = candidates[candidates.composite_rank.notna()]
    best = top.sort_values("composite_rank").drop_duplicates(["timepoint_id", "trial_id"])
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
    """``order_stats``' top-``TOP_K`` counts and medians per value of ``column``, and the median composite of the
    enrolled trial's best cohort over all its open cohorts."""
    out = {}
    for value, g in rows.groupby(column, sort=False):
        s = order_stats(g)
        out[str(value)] = {"pairs": s["pairs"], "ranked": s["ranked"], "in_top_n": s["in_top_n"],
                           "median_oracle_score": _quantile(g.oracle_score, .5) if "oracle_score" in g else None,
                           **{f"{o}_top_k": s[o][f"top_{d.TOP_K}"] for o in ORDERS},
                           **{f"{o}_top_10": s[o]["top_10"] for o in ORDERS},
                           **{f"{o}_median_rank": s[o]["median_rank"] for o in ORDERS}}
    return out


def agnostic_group(rows: pd.DataFrame) -> pd.Series:
    """Each pair's group of ``AGNOSTIC_GROUPS`` (missing for pairs not ranked)."""
    names = np.where(rows.names_no_disease.astype(bool), "Names no disease", "Names a disease")
    credit = np.where(rows.biomarker_credit.fillna(False).astype(bool), "biomarker credited", "no biomarker credit")
    group = pd.Series([f"{a}, {b}" for a, b in zip(names, credit)], index=rows.index)
    return group.where(rows.status.eq("ranked"))


def summarize(enrolled: pd.DataFrame, candidates: pd.DataFrame, denominators_frame: pd.DataFrame) -> dict:
    """``order_stats`` per denominator, window and unit (every pair; the closest timepoint before each enrollment),
    MatchEval's answers, the breakdowns by phase, by whether the trial's cohorts name a disease and by that and
    biomarker credit (closest timepoint, sensitivity window), and the disease-agnostic lists' sizes."""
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
    out["by_agnostic_biomarker"] = group_table(wide.assign(group=agnostic_group(wide)).dropna(subset=["group"]),
                                               "group")
    per_tp = candidates.groupby("timepoint_id").agg(agnostic=("agnostic", "sum"), listed=("in_agnostic_k", "sum"))
    added =candidates[candidates.agnostic & ~candidates.in_top_k].groupby("timepoint_id").size()
    out["agnostic"] = {"open_per_timepoint_median": _quantile(per_tp.agnostic, .5),
                       "added_per_timepoint_median": _quantile(added.reindex(per_tp.index, fill_value=0), .5),
                       "list_length_median": _quantile(per_tp.listed, .5)}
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
        QUESTION_CUTOFF,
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
    identity = {"models": models, "top_n": int(top_n), "top_k": d.TOP_K, "order": "match_quality_score",
                "orders": list(ORDERS), "agnostic_rule": {"open": OPEN_TERMS, "disease": DISEASE_TERMS},
                "upstream": upstream, "revision": RERANK_REVISION}

    def work():
        mdir = stage_dir(root, MATCHING)
        ranks = pd.read_parquet(mdir / "enrolled_trial_ranks.parquet")
        tp = timepoint_summaries(root)
        tp = tp[tp.timepoint_id.isin(set(ranks.timepoint_id))].reset_index(drop=True)
        texts = tp.drop_duplicates("summary_key").set_index("summary_key").cancer_history_summary
        cohorts = load_trial_cohorts(root)
        cohorts = cohorts[cohorts.cohort_key_criteria.fillna("").str.strip().ne("")].reset_index(drop=True)
        agnostic_ids = set(cohorts.cohort_trial_id[cohorts.cohort_key_criteria.map(names_no_disease)])
        vectors = read_vectors(mdir / "embeddings" / "summaries.parquet", "patient_id", set(tp.summary_key))
        cohort_vectors = read_vectors(mdir / "embeddings" / "cohorts.parquet", "cohort_trial_id",
                                      set(cohorts.cohort_trial_id))
        log(f"Re-ranking: {len(tp)} timepoints with an enrolled trial, {len(cohorts)} cohorts "
            f"({len(agnostic_ids)} disease-agnostic), top {top_n}")
        full, _ = patient_centric_candidates(tp, vectors, cohorts, cohort_vectors, None)
        candidates = keep_candidates(full, agnostic_ids, ranks[ranks.status.eq("ranked")], top_n)
        del full
        keys = candidates[KEYS].drop_duplicates().reset_index(drop=True)
        stored = stored_scores(mdir / "scores" / "match", keys, MATCH_COLUMNS)
        own = PairCache(out / "scores" / "match", MATCH_COLUMNS)
        todo = keys.merge(stored[KEYS].assign(stored=True), on=KEYS, how="left")
        todo = todo[todo.stored.isna()][KEYS].reset_index(drop=True)
        new = len(own.missing(todo))
        log(f"{len(keys)} candidate pairs: {len(stored)} scored by the matching stage, {len(todo) - new} already in "
            f"this stage's cache, {new} to score here")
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
        candidates = list_ranks(candidates)
        candidates["reasonable"] = candidates.match_quality_reasonableness.astype(float) >= cutoff
        enrolled = enrolled_reranks(ranks, candidates, cutoff, QUESTION_CUTOFF).merge(
            trial_attributes(root, cohorts, ranks.trial_id), on="trial_id", how="left")
        enrolled["phase"] = enrolled.phase.fillna("Other or unknown")
        enrolled["names_no_disease"] = enrolled.names_no_disease.fillna(False).astype(bool)
        ranked = enrolled[enrolled.status.eq("ranked")]
        # Checks: the full TrialSpace ranking reproduces the matching stage's ranks, and each order's list holds the
        # trial exactly when it should.
        mismatch = int(ranked.similarity_rank.ne(ranked.cohort_rank).fillna(True).sum() +
                       (ranked.cohort_rank.le(top_n).fillna(False).astype(bool) != ranked.in_top_n).sum() +
                       (ranked.in_top_n & ranked.trialspace_rank.ne(ranked.cohort_rank).fillna(True)).sum() +
                       ranked.oracle_n_rank.isna().sum() +
                       (ranked.in_top_n & ranked.oracle_n_rank.gt(ranked.composite_rank).fillna(True)).sum())
        summary = {"top_n": int(top_n), "top_k": d.TOP_K, "cutoff": cutoff, "question_cutoff": QUESTION_CUTOFF,
                   "timepoints": len(tp), "cohorts": len(cohorts), "agnostic_cohorts": len(agnostic_ids),
                   "candidate_pairs": len(keys), "reused_pairs": len(stored), "scored_pairs": len(todo),
                   "scored_now": new, "rank_mismatches": mismatch, "parity": check, "device": device,
                   **summarize(enrolled, candidates, denominators(root))}
        write_parquet(candidates, out / "candidates.parquet")
        write_parquet(enrolled, out / "enrolled_reranks.parquet")
        write_json(summary, out / "summary.json")
        write_report(root, out)
        all30 = summary["denominators"]["all"][f"{d.ENROLLMENT_DAYS}d"]["pairs"]
        content = {k: summary[k] for k in ("timepoints", "agnostic_cohorts", "candidate_pairs", "reused_pairs",
                                           "scored_pairs", "scored_now", "rank_mismatches")}
        content.update(pairs_30d=all30["pairs"], ranked_30d=all30["ranked"], in_top_n_30d=all30["in_top_n"],
                       **{f"{o}_top_k_30d": all30[o][f"top_{d.TOP_K}"] for o in ORDERS},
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


def _orders_table(stats, n, k, *, trial=False):
    """One row per order: the enrolled trial in the list, top 1/5/10/k (shares of the ranked pairs) and medians."""
    from .report import _num, _of, _rate, _table

    text = order_text(n, k)
    prefix = "trial_top_" if trial else "top_"
    ranked = stats["ranked"]
    rows = []
    for order in ORDERS:
        o = stats[order]
        rows.append((text[order][0], _of(o["found"], ranked), *[_rate(o[f"{prefix}{c}"], ranked) for c in RANK_CUTS],
                     _num(o["median_trial_rank" if trial else "median_rank"])))
    what = "trial" if trial else "cohort"
    return _table(["Order", "Enrolled trial in the list", *[f"Top {c}" for c in RANK_CUTS],
                   f"Median {what} rank (in the list)"], rows)


def _cut_table(dens, unit, cut, k, n, names, windows):
    """Rows of denominator x window, a column per order: pairs whose trial ranked within ``cut``."""
    from .report import _n, _rate, _table

    text = order_text(n, k)
    orders = [o for o in ORDERS if not (cut == k and o == "composite_k")]   # same k cohorts as TrialSpace's
    rows = []
    for name in names:
        for w in windows:
            s = dens[name][w][unit]
            rows.append((DENOMINATOR_TEXT[name][0], w, _n(s["pairs"]), _n(s["ranked"]),
                         *[_rate(s[o][f"top_{cut}"], s["ranked"]) for o in orders]))
    return _table(["Denominator", "Window", "Pairs", "Ranked", *[text[o][0] for o in orders]], rows)


def render_report(ctx) -> str:
    from .report import _n, _num, _of, _pct, _rate, _table

    s = ctx["summary"]
    n, k = s["top_n"], s["top_k"]
    text = order_text(n, k)
    days, wide_days = f"{d.ENROLLMENT_DAYS}d", f"{d.ENROLLMENT_SENSITIVITY_DAYS}d"
    dens = s["denominators"]
    names = list(dens)
    main, main_c = dens["all"][days]["pairs"], dens["all"][days]["closest"]
    wide_c = dens["all"][wide_days]["closest"]
    ag = s.get("agnostic") or {}
    models = (((ctx["receipts"].get(MATCHING) or {}).get("identity") or {}).get("models") or {})
    ts_model = (models.get("trialspace") or ["TrialSpace"])[0]
    me_model = (models.get("matcheval") or ["MatchEval"])[0]
    L = ["# Re-ranking TrialSpace's candidates by MatchEval: where enrolled trials land", "",
         f"A self-contained account of one evaluation on run `{ctx['run']}`. For every timepoint followed by an "
         "enrollment on a trial, candidate cohorts retrieved by TrialSpace (and, in one variant, every open cohort "
         "that names no disease) were scored with MatchEval and put in order of MatchEval's composite match score, and "
         "the trial the patient enrolled on was located in each order. Aggregate counts only; research analysis of "
         "model outputs, not clinical decisions.", ""]

    def top(stats, order, cut=k):
        return stats[order][f"top_{cut}"]

    def share(stats, order, cut=k):
        return _of(top(stats, order, cut), stats["ranked"])

    L += ["## Key results", "",
          f"- **Pairs:** {_n(main['pairs'])} pairs of a timepoint and a trial the patient enrolled on within "
          f"{d.ENROLLMENT_DAYS} days ({_n(main['patients'])} patients, {_n(main['trials'])} trials); "
          f"{_n(main['ranked'])} could be ranked, and for {_of(main['in_top_n'], main['ranked'])} the trial was "
          f"among TrialSpace's top {n}. Shares below are of the ranked pairs.",
          f"- **In the top {k}:** {share(main, 'trialspace')} by TrialSpace alone (the order the matching stage's "
          f"lists come from); {share(main, 'composite')} when TrialSpace's top {n} is re-ranked by the MatchEval "
          f"composite; {share(main, 'agnostic_k')} when TrialSpace's top {k} plus every open disease-agnostic cohort "
          "is ranked by the composite. Re-ranking TrialSpace's own top "
          f"{k} cannot change which cohorts are in it.",
          f"- **In the top 10:** {share(main, 'trialspace', 10)} by TrialSpace; {share(main, 'composite_k', 10)} with "
          f"its top {k} re-ranked; {share(main, 'composite', 10)} with its top {n} re-ranked; "
          f"{share(main, 'agnostic_k', 10)} with the disease-agnostic cohorts added. **Top 1:** "
          + ", ".join(f"{_n(top(main, o, 1))} ({text[o][0]})" for o in LIST_ORDERS) + ".",
          f"- **If retrieval had found the enrolled trial** (its open cohorts added to TrialSpace's top {k} or "
          f"{n} and ranked by the composite; an optimistic bound): top 10 {share(main, 'oracle_k', 10)} and "
          f"{share(main, 'oracle_n', 10)}; top 1 {_n(top(main, 'oracle_k', 1))} and {_n(top(main, 'oracle_n', 1))}. "
          f"In the top {k}: {share(main, 'oracle_k')} and {share(main, 'oracle_n')}; against TrialSpace's top {k} "
          f"that is nearly automatic, since the enrolled trial competes with only {k} other cohorts.",
          f"- **Closest timepoint before each enrollment** ({_n(main_c['pairs'])} enrollments): top {k} "
          + "; ".join(f"{share(main_c, o)} ({text[o][0]})" for o in ORDERS if o != "composite_k") + ".",
          f"- **Median cohort rank** of the pairs in TrialSpace's top {n}: {_num(main['trialspace']['median_rank'])} "
          f"by TrialSpace, {_num(main['composite']['median_rank'])} by the composite "
          f"({_n(main['moves']['up'])} moved up, {_n(main['moves']['same'])} stayed, "
          f"{_n(main['moves']['down'])} moved down).", ""]
    groups = s.get("by_agnostic_biomarker") or {}
    g1 = groups.get(AGNOSTIC_GROUPS[0])
    if g1:
        L[-1:-1] = [f"- **Disease-agnostic trials with a biomarker MatchEval credits** (closest timepoint, "
                    f"{d.ENROLLMENT_SENSITIVITY_DAYS}-day window): {_n(g1['ranked'])} enrollments; top {k} "
                    f"{_rate(g1['trialspace_top_k'], g1['ranked'])} by TrialSpace, "
                    f"{_rate(g1['agnostic_k_top_k'], g1['ranked'])} with the disease-agnostic cohorts added, "
                    f"{_rate(g1['oracle_k_top_k'], g1['ranked'])} if retrieval had found them (section 4.6)."]

    L += ["## 1. The question", "",
          f"The grand retrospective's trial lists are built at each timepoint (a patient-day with at least one "
          f"clinical note) from TrialSpace's top {k} open cohorts, which MatchEval then filters (reasonable, "
          "potentially eligible after the per-criterion check, or matching a specificity question) without "
          "reordering. The run's report places the trial each patient went on to enroll on by TrialSpace "
          f"similarity alone; here, {_pct(1 - top(main, 'trialspace') / main['ranked']) if main['ranked'] else '-'} "
          f"of the ranked pairs (primary window) had it outside the top {k}. This evaluation asks three questions:",
          "",
          f"1. Does ordering TrialSpace's candidates by MatchEval's composite match score (its top {k}, or a longer "
          f"list of {n}) put the enrolled trial nearer the top?",
          "2. Cohorts open to any solid tumor (dose escalation, tumor-agnostic and biomarker-selected cohorts) "
          "describe no disease, so TrialSpace often ranks them low. Does scoring every open such cohort alongside "
          f"TrialSpace's top {k} recover them?",
          "3. Where would the enrolled trial have ranked by the composite if retrieval had found it? (An upper "
          "bound for any list ordered by the composite.)", ""]

    L += ["## 2. Data", "",
          "- **Timepoints and summaries:** each timepoint's patient summary written by the run's summary model from "
          "the notes up to that day (summaries stage). Retrieval and MatchEval read its key section "
          "(cancer type, histology, current extent, biomarkers and treatment history: the text before \"Other "
          "relevant history\").",
          "- **Trials:** the run's matching pool, cohorts with key criteria (eligibility criteria without the "
          "boilerplate), each open between dates reconstructed from accrual, registration, research-plan and "
          "ClinicalTrials.gov dates (trials stage). A cohort is a candidate at a timepoint only if it is open on "
          f"that date. {_n(s.get('cohorts'))} cohorts in the pool.",
          f"- **Disease-agnostic cohorts:** {_n(s.get('agnostic_cohorts'))} pool cohorts whose key criteria open them "
          "to solid tumors, any histology or malignancies and name no specific cancer (a text heuristic). A median "
          f"of {_num(ag.get('open_per_timepoint_median'))} were open on a timepoint's date, "
          f"{_num(ag.get('added_per_timepoint_median'))} of them outside TrialSpace's top {k}.",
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
          f"the timepoint's date. Kept and scored: the top {n} (the matching stage's top {k} and the next "
          f"{n - k}), every open disease-agnostic cohort, and every open cohort of the trial the patient enrolled on. "
          "Embeddings are the matching stage's.", "",
          "### 3.2 MatchEval scores", "",
          f"MatchEval (`{me_model}`, a 2-billion-parameter decision model fine-tuned from LiquidAI d1-2B) reads the "
          "same two texts and answers five questions, each as a probability of yes:", ""]
    L += _table(["Question", "P(yes) means"], list(QUESTION_TEXT.values()))
    L += [f"A pair is *reasonable* when P(reasonable) >= {s['cutoff']}. The **composite** is the package's match "
          "score: P(reasonable) x (1 + P(cancer type) + P(burden) + P(treatment history) + 2 P(biomarker)) / 6, "
          "from 0 to 1. It is high only for a reasonable pair whose cohort specifically requires the patient's "
          "cancer type, extent, treatment history and (counted twice) biomarker. By the questions' definition, a "
          "cohort open to any solid tumor does not specifically require a cancer type, so it cannot gain from that "
          "question however well it fits: its composite is at most 5/6 when it requires a biomarker the patient is "
          "documented to have, and at most 1/2 when it requires no biomarker.", "",
          f"Of the {_n(s['candidate_pairs'])} distinct (summary, cohort) candidate pairs, "
          f"{_n(s['reused_pairs'])} had been scored by the matching stage and their scores were reused; "
          f"{_n(s['scored_pairs'])} were scored for this evaluation (this stage's cache). To show that devices agree, "
          f"{_n(q.get('pairs'))} reused pairs were scored again here (device `{s['device']}`): the composite differed "
          f"by at most {_num(score_q.get('max_abs_diff'), 3)} (mean {_num(score_q.get('mean_abs_diff'), 4)}), and "
          f"the reasonable call agreed on {_pct(q.get('reasonable_agreement'))}.", "",
          "### 3.3 Orders", "",
          "Each timepoint's candidates are put in six orders. Composite ties are broken by similarity.", ""]
    L += _table(["Order", "List and ranking"], [text[o] for o in ORDERS])
    L += ["A trial sits at its best cohort in each order. Its *cohort rank* is that cohort's position in the order's "
          "list; its *trial rank* its position among the list's distinct trials (a trial's cohorts often rank "
          "together, so a list holds fewer trials than cohorts). A pair counts in *top x* when its rank is x or "
          "better. Shares are of the ranked pairs, so an enrolled trial missing from an order's list is a miss in "
          "that order; medians are over the pairs whose trial is in the list. The lists differ in length "
          f"(TrialSpace's top {k} or {n}; the disease-agnostic list is TrialSpace's top {k} plus a median of "
          f"{_num(ag.get('added_per_timepoint_median'))} more cohorts), but *top x* always counts the first x "
          f"entries. The two bounds add only the enrolled trial: the other trials' cohorts are TrialSpace's top {k} "
          f"or {n}, so a wider retrieval that also brought in other trials would rank the enrolled trial lower than "
          "they do.", ""]

    L += ["## 4. Results", "",
          f"### 4.1 Every pair, all timepoints, {d.ENROLLMENT_DAYS}-day window", "",
          f"{_n(main['pairs'])} pairs ({_n(main['patients'])} patients, {_n(main['trials'])} trials); "
          f"{_n(main['not_in_pool'] + main['not_open'])} not ranked; {_n(main['ranked'])} ranked. Shares are of the "
          "ranked pairs.", "", "Cohort ranks:", ""]
    L += _orders_table(main, n, k)
    L += ["Trial ranks (the trial's position among the list's distinct trials):", ""]
    L += _orders_table(main, n, k, trial=True)
    L += [f"**Every denominator and window, top {k}** (pairs whose trial's best cohort ranked within {k}; "
          f"{text['composite_k'][0]} is left out because it holds the same {k} cohorts as TrialSpace):", ""]
    L += _cut_table(dens, "pairs", k, k, n, names, (days, wide_days))
    L += ["**Top 10:**", ""]
    L += _cut_table(dens, "pairs", 10, k, n, names, (days, wide_days))

    L += ["### 4.2 The closest timepoint before each enrollment", "",
          "One row per patient and trial: the latest timepoint before the enrollment. All timepoints, "
          f"{d.ENROLLMENT_SENSITIVITY_DAYS}-day window ({_n(wide_c['pairs'])} enrollments, {_n(wide_c['ranked'])} "
          "ranked):", ""]
    L += _orders_table(wide_c, n, k)
    L += [f"**Every denominator and window, top {k}:**", ""]
    L += _cut_table(dens, "closest", k, k, n, names, (days, wide_days))
    L += ["**Top 10:**", ""]
    L += _cut_table(dens, "closest", 10, k, n, names, (days, wide_days))

    L += [f"### 4.3 How the composite moved the enrolled trial within TrialSpace's top {n}", "",
          f"Pairs whose trial was in TrialSpace's top {n}, TrialSpace order vs the same {n} by the composite. *Into "
          f"the top {k}*: ranked {k + 1}-{n} by TrialSpace and within {k} by the composite; *out of the top {k}*: "
          "the reverse.", ""]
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
          f"TrialSpace's top {n}: each trial at its best cohort by the composite. {_n(a['enrolled_trials'])} enrolled "
          f"trials and {_n(a['other_trials'])} other candidate trials at the same timepoints. Median P(yes), and the "
          "share with P(yes) >= 0.5.", ""]
    ans_rows = []
    for label in (*MATCHEVAL_LABELS, "score"):
        name = "Composite score" if label == "score" else QUESTION_TEXT[label][0]
        e, o = a[label]["enrolled"], a[label]["other"]
        ans_rows.append((name, f"{_num(e['median'], 2)} ({_pct(e['share_yes'])})",
                         f"{_num(o['median'], 2)} ({_pct(o['share_yes'])})"))
    L += _table(["Question", "Enrolled trial", "Other candidate trials"], ans_rows)

    top_k_orders = [o for o in ORDERS if o != "composite_k"]

    def group_rows(groups, order):
        rows = []
        for value in [v for v in order if v in groups]:
            g = groups[value]
            rows.append((value, _n(g["pairs"]), _n(g["ranked"]), _n(g["in_top_n"]),
                         *[_rate(g[f"{o}_top_k"], g["ranked"]) for o in top_k_orders]))
        return rows

    group_head = ["Enrollments", "Ranked", f"In TrialSpace's top {n}", *[f"Top {k}: {text[o][0]}" for o in top_k_orders]]
    L += ["### 4.5 By trial phase and by whether the trial's cohorts name a disease", "",
          f"Closest timepoint before each enrollment, {d.ENROLLMENT_SENSITIVITY_DAYS}-day window; shares of the ranked "
          f"enrollments in the top {k} of each order. Phase is OnCore's for the trial's protocols. The second table "
          "splits trials whose every cohort names no disease (the heuristic of section 2) from the rest.", ""]
    L += _table(["Phase", *group_head], group_rows(s["by_phase"], [lab for lab, _ in PHASE_GROUPS] +
                                                   ["Other or unknown"]))
    L += _table(["Cohort text", *group_head], group_rows(s["by_names_no_disease"], ["Every cohort names no disease",
                                                                                     "A cohort names a disease"]))
    if groups:
        L += ["### 4.6 Disease-agnostic trials and biomarker credit", "",
              f"Closest timepoint before each enrollment, {d.ENROLLMENT_SENSITIVITY_DAYS}-day window, ranked "
              "enrollments. *Biomarker credited*: MatchEval's P(biomarker) >= "
              f"{s.get('question_cutoff', 0.5)} for the enrolled trial's best cohort by the composite over all its "
              "open cohorts (the cohort requires a biomarker and the summary documents that the patient has it). "
              "*Names no disease*: every cohort of the trial names no disease. The last column is the median "
              "composite of that best cohort.", ""]
        rows = []
        for value in [v for v in AGNOSTIC_GROUPS if v in groups]:
            g = groups[value]
            rows.append((value, _n(g["ranked"]), _n(g["in_top_n"]),
                         *[_rate(g[f"{o}_top_k"], g["ranked"]) for o in top_k_orders],
                         _rate(g["oracle_k_top_10"], g["ranked"]), _num(g["median_oracle_score"], 2)))
        L += _table(["Enrolled trial", "Ranked", f"In TrialSpace's top {n}", *[f"Top {k}: {text[o][0]}"
                                                                             for o in top_k_orders],
                     f"Top 10: {text['oracle_k'][0]}", "Median composite"], rows)

    L += ["## 5. Points to keep in mind", "",
          f"- Re-ranking reorders a list; it cannot reach a trial the list lacks. Re-ranking TrialSpace's top {k} "
          f"changes only positions within those {k} cohorts.",
          "- The composite rewards specificity: cohorts that specifically require the patient's cancer type, "
          "extent, treatment history and biomarker can score highest. Broad cohorts (dose escalation, any solid "
          "tumor) without a biomarker the summary documents score at most 1/2, so the composite can move them down "
          "(sections 4.5 and 4.6).",
          "- The disease-agnostic set is a text heuristic over the key criteria; it misses cohorts phrased "
          "differently and can include some that name a cancer in words it does not list.",
          "- The bounds (enrolled trial added) are optimistic: only the enrolled trial is added to TrialSpace's list. "
          f"Added to TrialSpace's top {k}, the enrolled trial competes with only {k} cohorts, so its top-{k} share "
          "is nearly automatic; its top 10 and top 1 are the informative counts.",
          "- The enrolled trial is the one the patient and clinician chose among several reasonable options; "
          "another trial above it is not necessarily a worse match.",
          "- MatchEval scores were reused where the matching stage held them and computed for this evaluation for "
          "the rest; the parity check in section 3.2 shows how closely devices agree.",
          "- The counts are not small-cell suppressed: suppress counts of 1-10 (and the cells that would reveal "
          "them) before publication.", ""]

    L += ["## 6. Files and provenance", "",
          f"Run folder `{ctx['run']}`; report generated {ctx['generated']}. Files of this stage's folder:", ""]
    L += _table(["File", "Contents"], [
        ("`report.md`", "this report"),
        ("`summary.json`", "every number of the report, by section"),
        ("`candidates.parquet`", f"each timepoint's kept candidates (TrialSpace's top {n}, the disease-agnostic "
                                 "cohorts and the enrolled trial's cohorts): similarity and its rank, list "
                                 "memberships, ranks in each list, MatchEval's answers and where each score came "
                                 "from"),
        ("`enrolled_reranks.parquet`", "each enrolled pair: status, ranks in every order, MatchEval's answers for the "
                                       "enrolled trial's best cohort (in the top "
                                       f"{n}, and over all its open cohorts), phase and the cohort-text flag"),
        ("`scores/match/`", "the MatchEval scores computed for this evaluation")])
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
