"""Stage ``matching``: the trials each timepoint could have been matched to, and each trial's patients by year.

**Patient-centric (every timepoint).** The timepoint's summary (its key section, ``cancer_history_summary``) and
every universe cohort are embedded with TrialSpace (``embed_for_matching``, TrialSpace-1226 pinned; a summary over
its input limit loses the fewest middle lines of its Treatment history, replaced by a ``<history truncated>`` line,
or when that is not enough middle words of its Current extent (``<extent truncated>``), not its end: the counts are
in ``embeddings/summaries.fit.json`` and the stage's counts). Among the
cohorts open at DFCI on the timepoint's date (trials stage), the top ``TOP_K`` by cosine similarity
(``generate_candidate_matches``) are scored with MatchEval's match questions (``score_match_quality_pairs``):
**reasonable** = P(reasonable consideration) >= ``REASONABLE_CUTOFF``. Every reasonable pair's tagged criteria lines
are then checked with MatchEval (``check_eligibility_criteria``): **potentially eligible** = reasonable and no line
clearly failed (P(not clearly failing) < ``CRITERION_FAIL_CUTOFF`` on none). MatchEval's four other match questions
(``QUESTIONS``: cancer type, burden, treatment history, biomarker) ask whether the cohort specifically requires that
dimension and the patient documentedly meets it; a reasonable pair **matches** a question when P(yes) >=
``QUESTION_CUTOFF`` (as the package's match score counts them only for reasonable pairs). A timepoint's lists are
the trials of its reasonable and potentially eligible cohorts and of its cohorts matching each question.

**Trial-centric (each cohort, each calendar year of the window).** A patient's qualifying timepoints for a cohort and
year are those dated in the year while the trial was open; for a patient enrolled on the trial (first enrollment on
it, outcomes stage) in that year, those in the ``TRIAL_CENTRIC_LOOKBACK_DAYS`` before the enrollment date instead
(was the patient flagged before enrolling?), and a patient enrolled on it in an earlier year is left out. Each
patient is represented by their qualifying timepoint most similar to the cohort, and the patients are ranked by that
similarity. MatchEval then scores:
- ``cutoff``: the package's adaptive trial-centric cutoff (``find_trial_centric_cutoff``) on the complete ranking,
  then every patient above it;
- ``exhaustive``: every ranked patient;
- ``both``: every ranked patient, and the cutoff search too (its recall is reported);
- ``off``: no trial-side scoring (the patient-centric pairs only).
Every qualifying timepoint of an enrolled patient is scored too. A patient is potentially eligible for the cohort in
the year when any scored qualifying timepoint, or any patient-centric pair at a qualifying timepoint, is reasonable.

**Enrolled trials' ranks.** For every timepoint followed by an enrollment within the sensitivity window (outcomes
stage), where the trial enrolled on ranked that day in the same patient-centric ranking, over every open cohort (the
trial at its best cohort), or why it was not ranked (no cohorts in the pool, or none open that day):
``enrolled_trial_ranks.parquet``. The "enrolled on a listed trial" outcomes depend on the top-``TOP_K`` cut; these
ranks show how much.

Pair scores are cached by summary text and cohort (``scores/``), so repeated summaries (timepoints whose summary was
carried forward) and reruns are scored once.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import definitions as d
from .common import (
    MATCHING,
    OUTCOMES,
    SUMMARIES,
    TRIAL_COHORTS,
    TRIALS,
    lists_for,
    log,
    receipt_id,
    sorted_sets,
    stage,
    stage_dir,
    write_json,
    write_parquet,
)

# 2: enrolled_trial_ranks.parquet (where each enrolled trial ranked at the timepoints before enrollment).
MATCHING_REVISION = 3

MATCH_COLUMNS = ["match_quality_score", "match_quality_reasonableness", "match_quality_cancer_type",
                 "match_quality_burden", "match_quality_treatment_history", "match_quality_biomarker"]
CRITERIA_COLUMNS = ["criteria_lines", "criteria_fail", "criteria_fail_key", "criteria_fail_boilerplate",
                    "criteria_fail_inclusion", "criteria_fail_exclusion", "criteria_min_pass_probability",
                    "criteria_failing_lines"]
SCORE_CHUNK = 4096
CRITERIA_CHUNK = 1024
COHORT_BLOCK = 64
TRIAL_CENTRIC_LOOKBACK_DAYS = 90
#: MatchEval's specificity questions (``match_quality_<question>``) and the P(yes) at which a reasonable pair
#: matches one (the package sets no cutoff for them; 0.5 as for reasonableness).
QUESTIONS = ("cancer_type", "burden", "treatment_history", "biomarker")
QUESTION_CUTOFF = 0.5
#: A timepoint's trial lists: reasonable, potentially eligible, and matching each question.
LIST_KINDS = ("reasonable", "eligible", *QUESTIONS)
TRIAL_CENTRIC_MODES = ("cutoff", "exhaustive", "both", "off")


# ------------------------------------------------------------------------------------------------- configuration


def matching_config(device: str, metadata_dir=None):
    """The package preset with TrialSpace-1226 pinned at the preset's revision (not a site's local copy), and both
    models on ``device``.

    The package records a Hub model's metadata (``huggingface_hub.model_info``) with its embeddings, cached in
    ``metadata_dir``. Offline (``HF_HUB_OFFLINE``), the cache is seeded with the pinned revision being loaded.
    """
    import os

    from matchminer_ai import load_default_preset

    config = load_default_preset()
    emb = config.embedding
    emb["model_path"], emb["revision"] = emb["default_model"], emb["default_revision"]
    emb["device"] = device
    config.raw.setdefault("decision_model", {})["device"] = device
    if metadata_dir is not None:
        metadata_dir = Path(metadata_dir)
        metadata_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        config.model_metadata_cache_dir = str(metadata_dir)
        seed = metadata_dir / f"{emb['model_path'].replace('/', '_')}.json"
        if not seed.exists() and os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on"):
            seed.write_text(json.dumps({"model_name": emb["model_path"], "model_sha": emb["revision"],
                                        "created_at": None, "last_modified": None,
                                        "source": "pinned revision, loaded offline from the local hub cache"}))
    return config


def models_identity(config) -> dict:
    dm = config.raw["decision_model"]
    return {"trialspace": [config.embedding["model_path"], config.embedding["revision"]],
            "matcheval": [dm["model_name"], dm.get("revision")],
            "reasonableness_cutoff": float(config.raw["match_quality"]["reasonableness_cutoff"]),
            "criteria_fail_cutoff": float(config.raw["criteria_check"]["fail_cutoff"]),
            "question_cutoff": QUESTION_CUTOFF}


def summary_key(history: str, evidence: str) -> str:
    return hashlib.sha256(f"{history}\n\x1f\n{evidence}".encode()).hexdigest()[:24]


# ------------------------------------------------------------------------------------------------- inputs


def timepoint_summaries(root) -> pd.DataFrame:
    from .cohort import load_timepoints
    from .summaries import load_summaries

    summaries = load_summaries(root)
    tp = load_timepoints(root)[["patient_id", "timepoint_id", "batch"]]
    frame = summaries.merge(tp, on=["patient_id", "timepoint_id"], how="left")
    for column in ("cancer_history_summary", "general_exclusion_criteria_evidence"):
        frame[column] = frame[column].fillna("").astype(str)
    frame = frame[frame.cancer_history_summary.str.strip().ne("")].copy()
    frame["timepoint_date"] = pd.to_datetime(frame.timepoint_date).dt.normalize()
    frame["summary_key"] = [summary_key(h, e) for h, e in
                            zip(frame.cancer_history_summary, frame.general_exclusion_criteria_evidence)]
    return frame.sort_values(["patient_id", "timepoint_index"]).reset_index(drop=True)


def first_enrollments(root) -> pd.DataFrame:
    """Each patient's first enrollment date on each trial (NCT ID), from the outcomes stage."""
    events = pd.read_parquet(stage_dir(root, OUTCOMES) / "enrollment_events.parquet")
    events = events[events.nct_id.notna()]
    first = events.groupby(["dfci_mrn", "nct_id"]).enroll_dt.min().reset_index()
    return pd.DataFrame({"patient_id": first.dfci_mrn.astype(str), "trial_id": first.nct_id.astype(str),
                         "enroll_dt": pd.to_datetime(first.enroll_dt).dt.normalize()})


# ------------------------------------------------------------------------------------------------- embeddings


def embed(frame: pd.DataFrame, entity: str, config, path) -> dict[str, np.ndarray]:
    """TrialSpace vectors by id (``patient_id`` = summary key, or ``cohort_trial_id``), cached in ``path``."""
    from matchminer_ai.embedding import embed_for_matching

    id_col = "patient_id" if entity == "patient" else "cohort_trial_id"
    cached = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=[id_col, "embedding"])
    todo = frame[~frame[id_col].isin(set(cached[id_col]))]
    if len(todo):
        log(f"Embedding {len(todo)} {entity} texts with TrialSpace")
        vectors, metadata = embed_for_matching(todo, entity_type=entity, config=config, return_metadata=True)
        vectors["embedding"] = vectors.embedding.map(lambda v: np.asarray(v, dtype=np.float32))
        cached = pd.concat([cached, vectors[[id_col, "embedding"]]], ignore_index=True)
        write_parquet(cached, path)
        fit = metadata.get("patient_text_fit")
        if fit:
            report = fit_report(path)
            for key in FIT_COUNTS:
                report[key] = int(report.get(key, 0)) + int(fit.get(key, 0))
            report.update(rule=fit["rule"], limit=fit["limit"])
            fit_report_path(path).write_text(json.dumps(report, indent=2, sort_keys=True))
            log(f"{fit['over_limit']} of {fit['texts']} summaries were over TrialSpace's {fit['limit']}-token input: "
                f"{fit['fitted']} fit once shortened in the middle of their treatment history or current extent "
                f"({fit['extent_shortened']} the extent), {fit['cut_at_end']} are still cut at the end")
    return {k: np.asarray(v, dtype=np.float32) for k, v in zip(cached[id_col], cached.embedding)}


#: How many summaries ``embed`` found over TrialSpace's input and how they were fitted (``embedding.inference.
#: fit_patient_texts``), summed over the runs that filled its cache.
FIT_COUNTS = ("texts", "over_limit", "fitted", "cut_at_end", "lines_removed", "extent_shortened", "extent_words_removed")


def fit_report_path(path) -> Path:
    return Path(path).with_suffix(".fit.json")


def fit_report(path) -> dict:
    report = fit_report_path(path)
    return json.loads(report.read_text()) if report.exists() else {}


# ------------------------------------------------------------------------------------------------- score caches


class PairCache:
    """Scores by (summary_key, cohort_trial_id), kept as parquet parts so an interrupted run resumes; looked up
    through a dict, so membership stays fast at tens of millions of pairs."""

    def __init__(self, folder, columns):
        self.folder, self.columns = folder, list(columns)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        parts = sorted(folder.glob("part-*.parquet"))
        self.values: dict[str, tuple] = {}
        for part in parts:
            self._remember(pd.read_parquet(part))
        self.next = len(parts)

    @staticmethod
    def keys(frame) -> list[str]:
        return [f"{a}|{b}" for a, b in zip(frame.summary_key, frame.cohort_trial_id)]

    def _remember(self, frame) -> None:
        cols = [frame[c].tolist() for c in self.columns]
        for key, *vals in zip(self.keys(frame), *cols):
            self.values[key] = tuple(vals)

    def missing(self, pairs: pd.DataFrame) -> pd.DataFrame:
        keys = pairs[["summary_key", "cohort_trial_id"]].drop_duplicates()
        known = np.array([k in self.values for k in self.keys(keys)], dtype=bool)
        return keys[~known].reset_index(drop=True)

    def add(self, scored: pd.DataFrame) -> None:
        if scored.empty:
            return
        frame = scored[["summary_key", "cohort_trial_id", *self.columns]].reset_index(drop=True)
        write_parquet(frame, self.folder / f"part-{self.next:06d}.parquet")
        self.next += 1
        self._remember(frame)

    def lookup(self, pairs: pd.DataFrame) -> pd.DataFrame:
        """``pairs`` with the cached columns (missing where not scored), in the same order."""
        empty = (None,) * len(self.columns)
        rows = [self.values.get(k, empty) for k in self.keys(pairs)]
        found = pd.DataFrame(rows, columns=self.columns, index=pairs.index)
        out = pairs.drop(columns=[c for c in self.columns if c in pairs.columns])
        return pd.concat([out, found], axis=1)

    def __len__(self) -> int:
        return len(self.values)


class ProbeBatcher:
    """Scores the probe windows of many concurrent cutoff searches together (``find_trial_centric_cutoff``'s
    ``scorer``): windows queue up for up to ``wait`` seconds or ``max_rows`` rows, then are scored in one MatchEval
    call, reusing cached scores."""

    def __init__(self, score_rows, *, max_rows: int = 2048, wait: float = 0.25):
        import queue
        import threading

        self.score_rows, self.max_rows, self.wait = score_rows, max_rows, wait
        self.queue, self.closed = queue.Queue(), False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def __call__(self, rows: pd.DataFrame) -> pd.DataFrame:
        from concurrent.futures import Future

        future = Future()
        self.queue.put((rows, future))
        return future.result()

    def _loop(self) -> None:
        import queue

        while not self.closed:
            try:
                items = [self.queue.get(timeout=0.1)]
            except queue.Empty:
                continue
            count, deadline = len(items[0][0]), time.monotonic() + self.wait
            while count < self.max_rows:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    item = self.queue.get(timeout=remaining)
                except queue.Empty:
                    break
                items.append(item)
                count += len(item[0])
            try:
                scored = self.score_rows(pd.concat([rows for rows, _ in items], ignore_index=True))
                offset = 0
                for rows, future in items:
                    future.set_result(scored.iloc[offset:offset + len(rows)].reset_index(drop=True))
                    offset += len(rows)
            except BaseException as exc:          # every waiting search sees the failure
                for _, future in items:
                    if not future.done():
                        future.set_exception(exc)

    def close(self) -> None:
        self.closed = True
        self.thread.join(timeout=5)


def score_pairs(pairs, texts, cohorts, config, cache: PairCache, label: str, *, quiet: bool = False) -> None:
    """MatchEval's match questions for the pairs not yet in ``cache``."""
    from matchminer_ai.matching import score_match_quality_pairs

    todo = cache.missing(pairs)
    if todo.empty:
        return
    if not quiet:
        log(f"{label}: scoring {len(todo)} pairs with MatchEval")
    history = texts.cancer_history_summary
    criteria = cohorts.set_index("cohort_trial_id").cohort_key_criteria
    for start in range(0, len(todo), SCORE_CHUNK):
        chunk = todo.iloc[start:start + SCORE_CHUNK]
        began = time.monotonic()
        rows, _ = score_match_quality_pairs(
            cancer_history_summaries=[history[k] for k in chunk.summary_key],
            cohort_key_criteria=[criteria[c] for c in chunk.cohort_trial_id], config=config)
        scored = pd.concat([chunk.reset_index(drop=True), pd.DataFrame(rows)[MATCH_COLUMNS]], axis=1)
        cache.add(scored)
        if not quiet:
            log(f"{label}: {min(start + SCORE_CHUNK, len(todo))}/{len(todo)} pairs scored "
                f"({len(chunk) / max(time.monotonic() - began, 1e-9):.1f} pairs/s)")


def summarize_criteria(lines: pd.DataFrame) -> pd.DataFrame:
    """Per pair: lines checked, lines clearly failed (all, key, boilerplate, inclusion, exclusion), the lowest
    P(not clearly failing), and the failing lines' numbers (JSON)."""
    keys = ["summary_key", "cohort_trial_id"]
    if lines.empty:
        return pd.DataFrame(columns=[*keys, *CRITERIA_COLUMNS])
    fail = lines.criterion_clearly_fails.astype(bool)
    boiler = lines.boilerplate.astype(bool)
    flags = pd.DataFrame({
        **{k: lines[k] for k in keys}, "criteria_lines": 1, "criteria_fail": fail.astype(int),
        "criteria_fail_key": (fail & ~boiler).astype(int), "criteria_fail_boilerplate": (fail & boiler).astype(int),
        "criteria_fail_inclusion": (fail & lines.criterion_type.eq("inclusion")).astype(int),
        "criteria_fail_exclusion": (fail & lines.criterion_type.eq("exclusion")).astype(int),
        "criteria_min_pass_probability": lines.criterion_pass_probability.astype(float)})
    agg = flags.groupby(keys).agg({**{c: "sum" for c in CRITERIA_COLUMNS[:6]},
                                   "criteria_min_pass_probability": "min"}).reset_index()
    failing = lines[fail].groupby(keys).criterion_number.agg(lambda s: json.dumps(sorted(int(n) for n in s)))
    agg["criteria_failing_lines"] = [failing.get((a, b), "[]") for a, b in zip(agg.summary_key, agg.cohort_trial_id)]
    return agg


def check_pairs(pairs, texts, cohorts, config, cache: PairCache, label: str) -> None:
    """MatchEval's per-criterion check of the pairs not yet in ``cache``, summarized per pair."""
    from matchminer_ai.matching import check_eligibility_criteria

    todo = cache.missing(pairs)
    if todo.empty:
        return
    log(f"{label}: checking the criteria lines of {len(todo)} pairs with MatchEval")
    items = cohorts.set_index("cohort_trial_id").cohort_criteria_items
    for start in range(0, len(todo), CRITERIA_CHUNK):
        chunk = todo.iloc[start:start + CRITERIA_CHUNK].reset_index(drop=True)
        began = time.monotonic()
        frame = pd.DataFrame({
            "patient_id": chunk.summary_key, "cohort_trial_id": chunk.cohort_trial_id,
            "cohort_criteria_items": [items[c] for c in chunk.cohort_trial_id],
            "cancer_history_summary": [texts.cancer_history_summary[k] for k in chunk.summary_key],
            "general_exclusion_criteria_evidence": [texts.general_exclusion_criteria_evidence[k]
                                                    for k in chunk.summary_key]})
        lines = check_eligibility_criteria(frame, config=config).rename(columns={"patient_id": "summary_key"})
        agg = summarize_criteria(lines)
        scored = chunk.merge(agg, on=["summary_key", "cohort_trial_id"], how="left")
        # A cohort with no checkable line has nothing to fail.
        scored["criteria_lines"] = scored.criteria_lines.fillna(0).astype(int)
        for column in ("criteria_fail", "criteria_fail_key", "criteria_fail_boilerplate", "criteria_fail_inclusion",
                       "criteria_fail_exclusion"):
            scored[column] = scored[column].fillna(0).astype(int)
        scored["criteria_failing_lines"] = scored.criteria_failing_lines.fillna("[]")
        cache.add(scored)
        log(f"{label}: {min(start + CRITERIA_CHUNK, len(todo))}/{len(todo)} pairs checked "
            f"({len(chunk) / max(time.monotonic() - began, 1e-9):.1f} pairs/s)")


# ------------------------------------------------------------------------------------------------- patient-centric


def open_cohorts_on(cohorts: pd.DataFrame, day) -> pd.Series:
    return (cohorts.open_start <= day) & (cohorts.open_end >= day)


def patient_centric_candidates(tp, vectors, cohorts, cohort_vectors, k) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Top-k open cohorts per timepoint (``generate_candidate_matches`` per date), and per-timepoint counts."""
    from matchminer_ai.matching import generate_candidate_matches

    frames, counts = [], []
    for day, group in tp.groupby("timepoint_date", sort=True):
        open_ = cohorts[open_cohorts_on(cohorts, day)]
        counts.append({"timepoint_date": day, "open_cohorts": len(open_), "open_trials": open_.trial_id.nunique()})
        if open_.empty:
            continue
        keys = group.summary_key.unique()
        query = pd.DataFrame({"patient_id": keys, "embedding": [vectors[x] for x in keys]})
        corpus = pd.DataFrame({"cohort_trial_id": open_.cohort_trial_id.values,
                               "embedding": [cohort_vectors[c] for c in open_.cohort_trial_id]})
        found = generate_candidate_matches(query, corpus, k=k).rename(columns={"patient_id": "summary_key"})
        frames.append(group[["patient_id", "timepoint_id", "timepoint_index", "timepoint_date", "summary_key"]]
                      .merge(found, on="summary_key"))
    pairs = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["patient_id", "timepoint_id", "timepoint_index", "timepoint_date", "summary_key",
                 "cohort_trial_id", "similarity_score", "rank"])
    pairs = pairs.merge(cohorts[["cohort_trial_id", "trial_id"]], on="cohort_trial_id", how="left")
    return pairs, pd.DataFrame(counts)


def enrolled_trials(outcomes: pd.DataFrame) -> pd.DataFrame:
    """One row per timepoint and NCT ID the patient enrolled on within the sensitivity window after it (outcomes
    stage), flagged when within the primary window too."""
    wide, primary = (f"enrolled_ncts_{d.ENROLLMENT_SENSITIVITY_DAYS}d", f"enrolled_ncts_{d.ENROLLMENT_DAYS}d")
    rows = [(t, str(n), str(n) in {str(x) for x in p})
            for t, w, p in zip(outcomes.timepoint_id, outcomes[wide], outcomes[primary]) for n in w]
    return pd.DataFrame(rows, columns=["timepoint_id", "trial_id", "within_primary"])


ENROLLED_RANK_COLUMNS = ["timepoint_id", "patient_id", "timepoint_date", "trial_id", "within_primary", "status",
                         "cohort_rank", "trial_rank", "open_cohorts", "open_trials", "in_candidates"]


def enrolled_trial_ranks(tp, vectors, cohorts, cohort_vectors, enrolled, pairs) -> pd.DataFrame:
    """Where each trial a patient enrolled on (``enrolled_trials``) ranked at the timepoint, among the cohorts open on
    its date, by the patient-centric ranking (``generate_candidate_matches`` over every open cohort; the trial at its
    best cohort). ``status``: ``ranked``; ``not_open`` (the trial has cohorts, none open that day); ``not_in_pool`` (no
    cohort of the trial in the matching pool). ``cohort_rank`` is among open cohorts (the patient-centric list is the
    top ``TOP_K``), ``trial_rank`` among open trials, and ``in_candidates`` whether the trial is in ``pairs``."""
    from matchminer_ai.matching import generate_candidate_matches

    frame = enrolled.merge(tp[["timepoint_id", "patient_id", "timepoint_date", "summary_key"]], on="timepoint_id")
    listed = set(zip(pairs.timepoint_id, pairs.trial_id))
    pool = set(cohorts.trial_id)
    rows = []
    for day, group in frame.groupby("timepoint_date", sort=True):
        open_ = cohorts[open_cohorts_on(cohorts, day)]
        ranked = pd.DataFrame({"summary_key": [], "trial_id": [], "rank": pd.Series(dtype="int64")})
        if len(open_):
            keys = group.summary_key.unique()
            ranked = generate_candidate_matches(
                pd.DataFrame({"patient_id": keys, "embedding": [vectors[x] for x in keys]}),
                pd.DataFrame({"cohort_trial_id": open_.cohort_trial_id.values,
                              "embedding": [cohort_vectors[c] for c in open_.cohort_trial_id]}),
                k=None).rename(columns={"patient_id": "summary_key"})
            ranked = ranked.merge(open_[["cohort_trial_id", "trial_id"]], on="cohort_trial_id")
        best = ranked.groupby(["summary_key", "trial_id"])["rank"].min().rename("cohort_rank").reset_index()
        best["trial_rank"] = best.groupby("summary_key").cohort_rank.rank(method="min")
        found = {(s, t): (int(c), int(tr)) for s, t, c, tr in
                 zip(best.summary_key, best.trial_id, best.cohort_rank, best.trial_rank)}
        for r in group.itertuples(index=False):
            cohort_rank, trial_rank = found.get((r.summary_key, r.trial_id), (None, None))
            rows.append({"timepoint_id": r.timepoint_id, "patient_id": r.patient_id, "timepoint_date": day,
                         "trial_id": r.trial_id, "within_primary": bool(r.within_primary),
                         "status": ("ranked" if cohort_rank is not None else
                                    "not_open" if r.trial_id in pool else "not_in_pool"),
                         "cohort_rank": cohort_rank, "trial_rank": trial_rank,
                         "open_cohorts": len(open_), "open_trials": int(open_.trial_id.nunique()),
                         "in_candidates": (r.timepoint_id, r.trial_id) in listed})
    out = pd.DataFrame(rows, columns=ENROLLED_RANK_COLUMNS)
    return out.astype({"cohort_rank": "Int64", "trial_rank": "Int64"})


def question_matches(pairs: pd.DataFrame) -> pd.DataFrame:
    """``pairs`` (scored, with ``reasonable``) with a ``<question>`` flag for each of ``QUESTIONS``."""
    pairs = pairs.copy()
    for q in QUESTIONS:
        pairs[q] = pairs.reasonable.astype(bool) & (pairs[f"match_quality_{q}"].astype(float) >= QUESTION_CUTOFF)
    return pairs


def timepoint_lists(tp, pairs, counts) -> pd.DataFrame:
    """Per timepoint: open cohorts and trials, and for each list (``LIST_KINDS`` present in ``pairs`` as a flag) its
    trials, their number and the number of its cohorts."""
    out = tp[["patient_id", "timepoint_id", "timepoint_index", "timepoint_date", "summary_key"]].merge(
        counts, on="timepoint_date", how="left")
    out["candidates"] = out.timepoint_id.map(pairs.groupby("timepoint_id").size()).fillna(0).astype(int)
    for name in (k for k in LIST_KINDS if k in pairs):
        hits = pairs[pairs[name].fillna(False).astype(bool)]
        out[f"{name}_trials"] = lists_for(out.timepoint_id, sorted_sets(hits, "timepoint_id", "trial_id"))
        out[f"n_{name}_trials"] = out[f"{name}_trials"].map(len)
        out[f"{name}_cohorts"] = out.timepoint_id.map(hits.groupby("timepoint_id").size()).fillna(0).astype(int)
    return out


# ------------------------------------------------------------------------------------------------- trial-centric


def iter_rankings(tp, vectors, cohorts, cohort_vectors, enrollments, years, device):
    """For each cohort and year, yield ``(cohort_trial_id, year, rows, sims, extras)``: the timepoint rows (into
    ``tp`` sorted by patient and timepoint) of each patient's most similar qualifying timepoint, in rank order, their
    similarities, and ``(row, similarity)`` of every qualifying timepoint of the patients enrolled on the trial that
    year. Similarities are computed on ``device`` a block of cohorts at a time."""
    import torch

    dev = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    patients, patient_idx = np.unique(tp.patient_id.values, return_inverse=True)
    n_tp, n_pat = len(tp), len(patients)
    t_vec = torch.nn.functional.normalize(torch.tensor(np.stack([vectors[k] for k in tp.summary_key]), device=dev),
                                          dim=1)
    t_day = torch.tensor(tp.timepoint_date.values.astype("datetime64[D]").astype(np.int64), device=dev)
    t_year = torch.tensor(tp.timepoint_date.dt.year.values, device=dev)
    t_pat = torch.tensor(patient_idx, device=dev)
    starts = np.searchsorted(patient_idx, np.arange(n_pat))
    ends = np.searchsorted(patient_idx, np.arange(n_pat), side="right")
    pat_pos = {p: i for i, p in enumerate(patients)}
    enrolled = {t: g for t, g in enrollments[enrollments.patient_id.isin(pat_pos)].groupby("trial_id")}
    c = cohorts.reset_index(drop=True)
    c_start = c.open_start.values.astype("datetime64[D]").astype(np.int64)
    c_end = c.open_end.values.astype("datetime64[D]").astype(np.int64)
    arange = torch.arange(n_tp, device=dev)
    for block in range(0, len(c), COHORT_BLOCK):
        cb = c.iloc[block:block + COHORT_BLOCK]
        width = len(cb)
        vec = torch.nn.functional.normalize(
            torch.tensor(np.stack([cohort_vectors[x] for x in cb.cohort_trial_id]), device=dev), dim=1)
        sims = t_vec @ vec.T                                   # (n_tp, width)
        lo = torch.tensor(c_start[block:block + width], device=dev)
        hi = torch.tensor(c_end[block:block + width], device=dev)
        open_ = (t_day[:, None] >= lo[None, :]) & (t_day[:, None] <= hi[None, :])
        for year in years:
            mask = open_ & (t_year[:, None] == year)
            extras = {j: [] for j in range(width)}
            # Enrolled patients: the lookback before their enrollment instead; earlier enrollees are left out.
            for j, trial in enumerate(cb.trial_id):
                for e in (enrolled[trial].itertuples(index=False) if trial in enrolled else ()):
                    i = pat_pos[e.patient_id]
                    s, t = starts[i], ends[i]
                    if e.enroll_dt.year < year:
                        mask[s:t, j] = False
                    elif e.enroll_dt.year == year:
                        e_day = int(np.datetime64(e.enroll_dt, "D").astype(np.int64))
                        window = (t_day[s:t] >= e_day - TRIAL_CENTRIC_LOOKBACK_DAYS) & (t_day[s:t] < e_day)
                        mask[s:t, j] = window & open_[s:t, j]
                        rows_ = s + np.nonzero(mask[s:t, j].cpu().numpy())[0]
                        extras[j] += [(int(r), float(sims[r, j])) for r in rows_]
            masked = torch.where(mask, sims, torch.full_like(sims, -torch.inf))
            index = t_pat[:, None].expand(-1, width)
            best = torch.full((n_pat, width), -torch.inf, device=dev).scatter_reduce(0, index, masked, "amax")
            is_best = (masked == best[t_pat]) & mask
            first = torch.where(is_best, arange[:, None], torch.full_like(arange, n_tp)[:, None])
            rep = torch.full((n_pat, width), n_tp, device=dev, dtype=torch.long).scatter_reduce(0, index, first, "amin")
            rep_np, best_np = rep.cpu().numpy(), best.cpu().numpy()
            for j, cid in enumerate(cb.cohort_trial_id):
                have = np.nonzero(rep_np[:, j] < n_tp)[0]
                order = have[np.argsort(-best_np[have, j], kind="stable")]
                if len(order) or extras[j]:
                    yield cid, year, rep_np[order, j], best_np[order, j], extras[j]


RANKING_COLUMNS = ["cohort_trial_id", "year", "rank", "ranked", "representative", "similarity_score", "tp_row"]


SEARCH_THREADS = 256


def trial_centric_rows(tp, texts, vectors, cohorts, cohort_vectors, enrollments, years, device, mode, config,
                       match_cache) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The trial-centric rows kept for scoring (``RANKING_COLUMNS`` plus timepoint, patient and flags) and, with the
    cutoff search, each cohort-year's cutoff. Only the rows to be scored are kept: every ranked patient
    (``exhaustive``, ``both``) or those above the cutoff and the probes (``cutoff``), and enrollees' rows.

    The cutoff searches (``find_trial_centric_cutoff``, unchanged) run ``SEARCH_THREADS`` at a time; their probe
    windows are scored together (``ProbeBatcher``) and cached."""
    from concurrent.futures import ThreadPoolExecutor

    from matchminer_ai.matching.adaptive_cutoff import find_trial_centric_cutoff

    tp = tp.sort_values(["patient_id", "timepoint_index"]).reset_index(drop=True)
    searching = mode in ("cutoff", "both")
    criteria = cohorts.set_index("cohort_trial_id").cohort_key_criteria if searching else None
    history = texts.cancer_history_summary if searching else None
    total = len(cohorts) * len(years)

    def probe_scores(rows: pd.DataFrame) -> pd.DataFrame:
        score_pairs(rows, texts, cohorts, config, match_cache, "Trial-centric probes", quiet=True)
        return match_cache.lookup(rows)

    batcher = ProbeBatcher(probe_scores) if searching else None

    def finish(cid, year, rows_, sims_, extras):
        n = len(rows_)
        ranks = np.arange(1, n + 1)
        selected = np.ones(n, dtype=bool) if mode in ("exhaustive", "both") else np.zeros(n, dtype=bool)
        above = np.zeros(n, dtype=bool)
        cut = None
        if searching and n:
            frame = pd.DataFrame({"patient_id": tp.patient_id.values[rows_], "rank": ranks, "cohort_trial_id": cid,
                                  "cohort_key_criteria": criteria[cid],
                                  "summary_key": tp.summary_key.values[rows_],
                                  "cancer_history_summary": [history[k] for k in tp.summary_key.values[rows_]]})
            result = find_trial_centric_cutoff(frame, check_method="decision_model", config=config, scorer=batcher)
            above = ranks <= int(result.cutoff)
            probed = set(result.scored_candidates.patient_id) if len(result.scored_candidates) else set()
            is_probe = np.array([p in probed for p in frame.patient_id], dtype=bool)
            selected |= above | is_probe
            cut = {"cohort_trial_id": cid, "year": year, "cutoff": int(result.cutoff), "ranked": n,
                   "probes": int(is_probe.sum())}
        rows = [(cid, year, int(rank), n, True, float(sim), int(r), bool(a))
                for r, sim, rank, a in zip(rows_[selected], sims_[selected], ranks[selected], above[selected])]
        rows += [(cid, year, 0, n, False, float(sim), int(r), False) for r, sim in extras]
        return rows, cut

    keep, cutoffs, done = [], [], 0
    with ThreadPoolExecutor(max_workers=SEARCH_THREADS if searching else 1) as pool:
        pending = []
        for item in iter_rankings(tp, vectors, cohorts, cohort_vectors, enrollments, years, device):
            pending.append(pool.submit(finish, *item))
            if len(pending) >= 4 * SEARCH_THREADS:
                for future in pending:
                    rows, cut = future.result()
                    keep += rows
                    cutoffs += [cut] if cut else []
                    done += 1
                pending = []
                log(f"Trial-centric: {done} cohort-years done (of at most {total}); {len(match_cache)} pairs cached")
        for future in pending:
            rows, cut = future.result()
            keep += rows
            cutoffs += [cut] if cut else []
            done += 1
    if batcher is not None:
        batcher.close()
    log(f"Trial-centric: {done} cohort-years done")
    out = pd.DataFrame(keep, columns=[*RANKING_COLUMNS, "above_cutoff"])
    meta = tp[["patient_id", "timepoint_id", "timepoint_date", "summary_key"]]
    out = pd.concat([out.drop(columns="tp_row"), meta.iloc[out.tp_row.values].reset_index(drop=True)], axis=1)
    out = out.merge(cohorts[["cohort_trial_id", "trial_id"]], on="cohort_trial_id", how="left")
    out = out.merge(enrollments, on=["patient_id", "trial_id"], how="left")
    out["enrolled_on_trial"] = out.enroll_dt.notna() & (out.enroll_dt.dt.year == out.year)
    # An enrolled patient's representative row is also one of their lookback rows; keep the representative.
    out = out.sort_values(["cohort_trial_id", "year", "timepoint_id", "representative"],
                          ascending=[True, True, True, False])
    out = out.drop_duplicates(["cohort_trial_id", "year", "timepoint_id"]).reset_index(drop=True)
    return out, pd.DataFrame(cutoffs, columns=["cohort_trial_id", "year", "cutoff", "ranked", "probes"])


def qualifying_hits(pairs: pd.DataFrame, enrollments: pd.DataFrame, years) -> pd.DataFrame:
    """Patient-centric pairs at timepoints that qualify for the trial-centric view, with the year they count for.

    A pair (open by construction) counts for its own year unless the patient enrolled on the trial in an earlier
    year, or in the same year with the timepoint outside the lookback before enrolling; it also counts for the next
    year when the patient enrolled then and the timepoint is in the lookback."""
    p = pairs.merge(enrollments, on=["patient_id", "trial_id"], how="left")
    t = pd.to_datetime(p.timepoint_date)
    lag = (p.enroll_dt - t).dt.days
    in_lookback = (lag > 0) & (lag <= TRIAL_CENTRIC_LOOKBACK_DAYS)
    own = t.dt.year
    e_year = p.enroll_dt.dt.year
    same = p.enroll_dt.isna() | (e_year > own) | ((e_year == own) & in_lookback)
    a = p[same].assign(year=own[same])
    nxt = p.enroll_dt.notna() & (e_year == own + 1) & in_lookback
    b = p[nxt].assign(year=own[nxt] + 1)
    out = pd.concat([a, b], ignore_index=True)
    out = out[out.year.isin(years)]
    out["enrolled_on_trial"] = out.enroll_dt.notna() & (out.enroll_dt.dt.year == out.year)
    return out


# ------------------------------------------------------------------------------------------------- stage


def build_matching(root, *, device: str = "auto", trial_centric: str = "cutoff") -> dict:
    from matchminer_ai.patients.summary_fit import FIT_RULE

    from .trials import load_trial_cohorts

    if trial_centric not in TRIAL_CENTRIC_MODES:
        raise ValueError(f"trial_centric must be one of {TRIAL_CENTRIC_MODES}")
    out = stage_dir(root, MATCHING)
    config = matching_config(device, out / "model_metadata")
    has_extracted = (stage_dir(root, TRIAL_COHORTS) / "stage_receipt.json").exists()
    upstream = {"summaries": receipt_id(root, SUMMARIES), "trials": receipt_id(root, TRIALS),
                "outcomes": receipt_id(root, OUTCOMES)}
    if has_extracted:
        upstream["trial_cohorts"] = receipt_id(root, TRIAL_COHORTS)
    identity = {"models": models_identity(config), "top_k": d.TOP_K, "trial_centric": trial_centric,
                "lookback_days": TRIAL_CENTRIC_LOOKBACK_DAYS, "upstream": upstream, "revision": MATCHING_REVISION,
                "patient_text_fit": FIT_RULE}

    def work():
        tp = timepoint_summaries(root)
        texts = tp.drop_duplicates("summary_key").set_index("summary_key")[
            ["cancer_history_summary", "general_exclusion_criteria_evidence"]]
        cohorts = load_trial_cohorts(root)
        cohorts = cohorts[cohorts.cohort_key_criteria.fillna("").str.strip().ne("")].reset_index(drop=True)
        log(f"Matching {len(tp)} timepoints ({len(texts)} distinct summaries) against {len(cohorts)} cohorts of "
            f"{cohorts.trial_id.nunique()} trials")
        cohort_vectors = embed(cohorts[["cohort_trial_id", "cohort_key_criteria"]], "trial", config,
                               out / "embeddings" / "cohorts.parquet")
        vectors = embed(texts.reset_index().rename(columns={"summary_key": "patient_id"})[
            ["patient_id", "cancer_history_summary"]], "patient", config, out / "embeddings" / "summaries.parquet")
        match_cache = PairCache(out / "scores" / "match", MATCH_COLUMNS)
        criteria_cache = PairCache(out / "scores" / "criteria", CRITERIA_COLUMNS)
        cutoff = float(config.raw["match_quality"]["reasonableness_cutoff"])

        # Patient-centric
        pairs, counts = patient_centric_candidates(tp, vectors, cohorts, cohort_vectors, d.TOP_K)
        score_pairs(pairs, texts, cohorts, config, match_cache, "Patient-centric")
        pairs = match_cache.lookup(pairs)
        pairs["reasonable"] = pairs.match_quality_reasonableness >= cutoff
        check_pairs(pairs[pairs.reasonable], texts, cohorts, config, criteria_cache, "Patient-centric")
        pairs = criteria_cache.lookup(pairs)
        pairs["eligible"] = pairs.reasonable & pairs.criteria_fail.fillna(0).eq(0)
        pairs = question_matches(pairs)
        write_parquet(pairs, out / "patient_centric_pairs.parquet")
        lists = timepoint_lists(tp, pairs, counts)
        write_parquet(lists, out / "timepoint_lists.parquet")
        result = {"timepoints": len(tp), "distinct_summaries": len(texts), "cohorts": len(cohorts),
                  "patient_centric_pairs": len(pairs), "reasonable_pairs": int(pairs.reasonable.sum()),
                  "eligible_pairs": int(pairs.eligible.sum()),
                  **{f"timepoints_with_{k}_trial": int((lists[f"n_{k}_trials"] > 0).sum()) for k in LIST_KINDS},
                  **{f"median_{k}_trials": float(lists[f"n_{k}_trials"].median()) for k in LIST_KINDS},
                  **{f"summaries_trialspace_{k}": int(v) for k, v in
                     fit_report(out / "embeddings" / "summaries.parquet").items() if k in FIT_COUNTS}}
        names = ["patient_centric_pairs.parquet", "timepoint_lists.parquet"]

        # Where the trials patients enrolled on ranked at each timepoint before enrolling.
        outcomes = pd.read_parquet(stage_dir(root, OUTCOMES) / "timepoint_outcomes.parquet")
        ranks = enrolled_trial_ranks(tp, vectors, cohorts, cohort_vectors, enrolled_trials(outcomes), pairs)
        write_parquet(ranks, out / "enrolled_trial_ranks.parquet")
        names.append("enrolled_trial_ranks.parquet")
        top = ranks.cohort_rank.le(d.TOP_K).fillna(False).astype(bool)
        result.update(enrolled_trial_rows=len(ranks), enrolled_trials_ranked=int(ranks.status.eq("ranked").sum()),
                      enrolled_trials_in_candidates=int(ranks.in_candidates.sum()),
                      enrolled_trial_rank_mismatches=int((top != ranks.in_candidates).sum()))

        # Trial-centric
        if trial_centric != "off":
            years = list(range(pd.Timestamp(d.WINDOW_START).year, pd.Timestamp(d.WINDOW_END).year + 1))
            enrollments = first_enrollments(root)
            log("Trial-centric rankings")
            rankings, cutoffs = trial_centric_rows(tp, texts, vectors, cohorts, cohort_vectors, enrollments, years,
                                                   device, trial_centric, config, match_cache)
            if trial_centric in ("cutoff", "both"):
                write_parquet(cutoffs, out / "trial_centric_cutoffs.parquet")
                names.append("trial_centric_cutoffs.parquet")
            score_pairs(rankings, texts, cohorts, config, match_cache, "Trial-centric")
            rankings = match_cache.lookup(rankings)
            rankings["reasonable"] = rankings.match_quality_reasonableness >= cutoff
            # The trial-centric view counts MatchEval-reasonable patients; criteria results only where the
            # patient-centric pass already checked the same summary and cohort.
            rankings = criteria_cache.lookup(rankings)
            rankings["criteria_checked"] = rankings.criteria_lines.notna()
            rankings["eligible"] = rankings.reasonable & rankings.criteria_checked & \
                rankings.criteria_fail.fillna(0).eq(0)
            write_parquet(rankings, out / "trial_centric_rankings.parquet")
            hits = qualifying_hits(pairs, enrollments, years)[
                ["cohort_trial_id", "trial_id", "year", "patient_id", "timepoint_id", "timepoint_date",
                 "similarity_score", "rank", "reasonable", "eligible", "enrolled_on_trial"]]
            write_parquet(hits, out / "trial_centric_patient_centric_hits.parquet")
            names += ["trial_centric_rankings.parquet", "trial_centric_patient_centric_hits.parquet"]
            result.update(trial_centric_rows=len(rankings),
                          trial_centric_reasonable=int(rankings.reasonable.sum()),
                          trial_centric_cohort_years=len(cutoffs) if len(cutoffs) else None)
            if trial_centric == "both":
                reps = rankings[rankings.representative]
                found = int(reps.reasonable.sum())
                result["cutoff_recall_of_reasonable"] = (float((reps.reasonable & reps.above_cutoff).sum() / found)
                                                         if found else None)
                result["cutoff_fraction_scored"] = float(reps.above_cutoff.mean()) if len(reps) else None
        result = {k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()}
        write_json(result, out / "counts.json")
        names.append("counts.json")
        log(f"Matching: {result}")
        return names, result

    return stage(root, MATCHING, identity, work, upstream=upstream)
