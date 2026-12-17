"""Stage ``trials``: the DFCI therapeutic trials, the window each was open at DFCI, and their cohorts.

Open window per OnCore protocol (user's hybrid rule, 2026-12-15):
- **DFCI accrual dates known** (the protocol's unmasked PROTOCOL_ENROLLMENT rows carry STUDY_ACCRUAL_OPEN/CLOSE_DT):
  open from the accrual open date to the accrual close date; with no close date, through the extract if OnCore
  (October 2026) says it is still accruing, else through its last DFCI registration or research-plan start.
- **Otherwise** (a protocol still active at the extract, whose registrations are masked, or one never accrued):
  open from its first DFCI research-plan start, else its ClinicalTrials.gov start; through the extract if OnCore
  says it is still accruing, else through its last DFCI research-plan start (v22's window), else its ctgov
  completion.
A trial (NCT ID) is open on a day when any of its protocols is. ``window_source`` records which rule applied.

The universe is every OnCore therapeutic protocol with an NCT ID (summary-only protocols count when patients were
registered to them as therapeutic or had research plans on them) whose window overlaps the study window.

Cohorts come from the existing ctgov-listing extractions (the enrolled-trial cohorts of 2026-11-18 first, then the
OA run's for trials not in it). Trials of the synthetic-training sample are dropped (standing rule: no training
trials in a real evaluation, user 2026-11-24); universe trials without extracted cohorts are listed.

Stage ``trial_cohorts`` extracts those trials' cohorts from their ctgov listings with the package's
``process_trials`` (cancer-treatment screen, cohorts, merge, line tags) on the run's LLM, in groups of 500 trials,
each group saved as it completes. Trials the screen rejects get no cohorts. ``load_trial_cohorts`` returns both
stages' cohorts. Neither stage depends on the patient sample.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from matchminer_ai.evaluation.retro_cohorts.io_utils import ctgov_date_bounds

from . import definitions as d
from . import sources
from .common import (
    TRIAL_COHORTS,
    TRIALS,
    log,
    receipt_id,
    stage,
    stage_dir,
    write_json,
    write_parquet,
)

ENROLLED_COHORTS = "phi/retro_trial_cohorts_20261118/enrolled_trials/trial_cohort_lineitems_deboilerplated.csv"
OA_COHORTS = "phi/real_time/trial_data/ctgov/cohorts.parquet"
COHORT_COLUMNS = ["cohort_trial_id", "trial_id", "cohort_number", "cohort_name", "cohort_key_criteria",
                  "cohort_boilerplate_criteria", "cohort_criteria_items", "cohort_source"]


def _paths() -> dict:
    from matchminer_ai.evaluation.retro_cohorts.sample_soc_trials import RUN
    from matchminer_ai.site import data_root
    from matchminer_ai.training.paths import no_phi

    root = data_root()
    return {"enrolled_cohorts": root / ENROLLED_COHORTS, "oa_cohorts": root / OA_COHORTS,
            "training_trials": no_phi(RUN, "registry_sample_trials.csv")}


def protocol_windows(protocols, regs, plans, dates) -> pd.DataFrame:
    """One row per protocol: its open window and the rule that set it."""
    extract_end = pd.Timestamp(d.EXTRACT_END)
    named = regs[~regs.masked & regs.protocol_nbr.notna()]
    acc = named.groupby("protocol_nbr").agg(
        accrual_open=("accrual_open_dt", "min"), accrual_close=("accrual_close_dt", "max"),
        _any_null_close=("accrual_close_dt", lambda s: bool(s.isna().any())),
        first_reg=("registration_dt", "min"), last_reg=("registration_dt", "max"))
    acc.loc[acc._any_null_close, "accrual_close"] = pd.NaT
    plan = plans.groupby("protocol_nbr").plan_start_dt.agg(first_plan="min", last_plan="max")
    therapeutic = set(named.protocol_nbr.astype("int64")) | set(plans.protocol_nbr.astype("int64"))
    p = protocols[protocols.oncore_protocol_type.eq("Treatment")
                  | protocols.protocol_nbr.isin(therapeutic)].copy()
    p = p.join(acc.drop(columns="_any_null_close"), on="protocol_nbr").join(plan, on="protocol_nbr")
    p = p.merge(dates, on="nct_id", how="left")
    p["ctgov_first"], _ = ctgov_date_bounds(p.ctgov_start_date)
    _, p["ctgov_last"] = ctgov_date_bounds(p.ctgov_completion_date)
    accruing = p.oncore_status.isin(d.ACCRUING_STATUSES)
    known = p.accrual_open.notna()
    last_activity = p[["last_reg", "last_plan"]].max(axis=1)

    start = pd.Series(pd.NaT, index=p.index, dtype="datetime64[ns]")
    end = start.copy()
    source = pd.Series("", index=p.index, dtype=object)
    start[known] = p.accrual_open[known]
    end[known] = p.accrual_close[known]
    still = known & p.accrual_close.isna()
    end[still & accruing] = extract_end
    end[still & ~accruing] = last_activity[still & ~accruing]
    source[known] = np.where(p.accrual_close[known].notna(), "accrual_dates",
                             np.where(accruing[known], "accrual_open_still_accruing", "accrual_open_last_activity"))
    other = ~known
    start[other] = p.first_plan[other].fillna(p.ctgov_first[other])
    end[other & accruing] = extract_end
    by_plan = other & ~accruing & p.last_plan.notna()
    end[by_plan] = p.last_plan[by_plan]
    by_ctgov = other & ~accruing & p.last_plan.isna()
    end[by_ctgov] = p.ctgov_last[by_ctgov]
    source[other & accruing] = np.where(p.first_plan[other & accruing].notna(), "first_plan_still_accruing",
                                        "ctgov_start_still_accruing")
    source[by_plan] = "v22_plan_window"
    source[by_ctgov] = "ctgov_window"
    p["open_start"], p["open_end"], p["window_source"] = start, end, source
    keep = ["protocol_number", "protocol_nbr", "nct_id", "oncore_status", "oncore_phase", "oncore_protocol_type",
            "accrual_open", "accrual_close", "first_reg", "last_reg", "first_plan", "last_plan", "ctgov_first",
            "ctgov_last", "open_start", "open_end", "window_source"]
    return p[keep].reset_index(drop=True)


def trial_windows(windows: pd.DataFrame) -> pd.DataFrame:
    """One row per NCT ID: the union of its protocols' windows (earliest start, latest end)."""
    ok = windows[windows.open_start.notna() & windows.open_end.notna() & (windows.open_end >= windows.open_start)]
    return (ok.groupby("nct_id").agg(open_start=("open_start", "min"), open_end=("open_end", "max"),
                                     protocols=("protocol_number", lambda s: ";".join(sorted(set(s)))),
                                     window_source=("window_source", lambda s: ";".join(sorted(set(s)))),
                                     oncore_status=("oncore_status", lambda s: ";".join(sorted(set(s.dropna())))))
            .reset_index())


def load_cohorts(paths) -> pd.DataFrame:
    enrolled = pd.read_csv(paths["enrolled_cohorts"], dtype={"cohort_number": "Int64"}).assign(
        cohort_source="enrolled_trials_20261118")
    oa = pd.read_parquet(paths["oa_cohorts"]).assign(cohort_source="oa_ctgov")
    oa = oa[~oa.trial_id.isin(set(enrolled.trial_id))]
    cohorts = pd.concat([enrolled[COHORT_COLUMNS], oa[COHORT_COLUMNS]], ignore_index=True)
    cohorts = cohorts[cohorts.cohort_key_criteria.fillna("").str.strip().ne("")]
    return cohorts.drop_duplicates("cohort_trial_id").reset_index(drop=True)


def build_trials(root) -> dict:
    from matchminer_ai.labeling.files import file_stamp

    paths = _paths()
    identity = {"definitions": d.as_identity(), "inputs": {**sources.stamps(),
                                                          **{k: file_stamp(v) for k, v in paths.items()}}}
    out = stage_dir(root, TRIALS)

    def work():
        log("Reading OnCore protocols, registrations and research plans (all patients)")
        protocols = sources.oncore_protocols()
        regs = sources.registrations()
        plans = sources.research_plans()
        windows = protocol_windows(protocols, regs, plans, sources.trial_dates())
        trials = trial_windows(windows)
        lo, hi = pd.Timestamp(d.WINDOW_START), pd.Timestamp(d.WINDOW_END)
        trials["open_in_study_window"] = (trials.open_start <= hi) & (trials.open_end >= lo)
        training = set(pd.read_csv(paths["training_trials"], dtype=str).nct_id.str.strip().str.upper())
        trials["in_training_sample"] = trials.nct_id.isin(training)
        cohorts = load_cohorts(paths)
        trials["has_cohorts"] = trials.nct_id.isin(set(cohorts.trial_id))
        universe = trials[trials.open_in_study_window & ~trials.in_training_sample]
        cohorts = cohorts[cohorts.trial_id.isin(set(universe.nct_id))].merge(
            universe[["nct_id", "open_start", "open_end"]].rename(columns={"nct_id": "trial_id"}), on="trial_id")
        write_parquet(windows, out / "protocol_windows.parquet")
        write_parquet(trials, out / "trial_windows.parquet")
        write_parquet(cohorts, out / "cohorts.parquet")
        missing = universe[~universe.has_cohorts][["nct_id", "open_start", "open_end", "window_source"]]
        write_parquet(missing, out / "universe_trials_without_cohorts.parquet")
        counts = {
            "protocols": len(windows),
            "protocol_window_sources": {str(k): int(v) for k, v in windows.window_source.value_counts().items()},
            "trials": len(trials), "trials_open_in_study_window": int(trials.open_in_study_window.sum()),
            "training_sample_trials_open_dropped": int((trials.open_in_study_window & trials.in_training_sample).sum()),
            "universe_trials": len(universe), "universe_trials_with_cohorts": int(universe.has_cohorts.sum()),
            "universe_trials_without_cohorts": len(missing), "cohorts": len(cohorts),
        }
        write_json(counts, out / "counts.json")
        log(f"Trials: {counts}")
        return (["protocol_windows.parquet", "trial_windows.parquet", "cohorts.parquet",
                 "universe_trials_without_cohorts.parquet", "counts.json"], counts)

    return stage(root, TRIALS, identity, work)


CTGOV_LISTINGS = "no_phi/ctgov_trials.csv"
EXTRACT_GROUP = 500


def ctgov_listings(path, nct_ids) -> pd.DataFrame:
    """The listings of ``nct_ids`` as ``process_trials`` reads them (trial_id, title, summary, criteria)."""
    import duckdb

    con = duckdb.connect()
    con.register("wanted", pd.DataFrame({"nct_id": sorted(set(nct_ids))}))
    frame = con.execute(
        "SELECT nct_id AS trial_id, title AS trial_title, brief_summary, eligibility_criteria "
        "FROM read_csv(?, header=true, all_varchar=true, delim=',', quote='\"', escape='\"', max_line_size=20000000) "
        "JOIN wanted USING (nct_id)",
        [str(path)]).df()
    con.close()
    text = frame[["trial_title", "brief_summary", "eligibility_criteria"]].fillna("")
    frame = frame[text.apply(lambda c: c.str.strip()).ne("").any(axis=1)]
    return frame.drop_duplicates("trial_id").sort_values("trial_id").reset_index(drop=True)


def build_trial_cohorts(root, connection, *, concurrency: int = 64, timeout: float = 3600.0,
                        floor: float | None = None, servers=None) -> dict:
    import hashlib
    import json

    from matchminer_ai.labeling.files import file_stamp
    from matchminer_ai.site import data_root

    from .common import DEFAULT_FLOOR, llm_identity, trial_config

    floor = DEFAULT_FLOOR if floor is None else floor

    listings_path = data_root() / CTGOV_LISTINGS
    out = stage_dir(root, TRIAL_COHORTS)
    upstream = {"trials": receipt_id(root, TRIALS)}
    probe = trial_config(connection, concurrency=concurrency, timeout=timeout, cache_dir=out / "model_metadata")
    from matchminer_ai.trials.cohort_workflow import load_prompts, prompt_sha256

    identity = {"llm": llm_identity(connection), "listings": file_stamp(listings_path),
                "trial_prompts": prompt_sha256(load_prompts(probe.trial["cohorts"].get("prompt_files")))["combined"],
                "group": EXTRACT_GROUP}

    def work():
        from matchminer_ai.trials import process_trials

        missing = pd.read_parquet(stage_dir(root, TRIALS) / "universe_trials_without_cohorts.parquet")
        trials = pd.read_parquet(stage_dir(root, TRIALS) / "trial_windows.parquet")
        log(f"Reading ctgov listings of {len(missing)} universe trials without cohorts")
        listings = ctgov_listings(listings_path, missing.nct_id)
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:16]
        parts = out / "parts" / digest
        parts.mkdir(mode=0o700, parents=True, exist_ok=True)
        config = trial_config(connection, concurrency=concurrency, timeout=timeout, cache_dir=out / "model_metadata",
                              floor=floor, servers=servers)
        frames, decisions = [], []
        groups = [listings.iloc[i:i + EXTRACT_GROUP] for i in range(0, len(listings), EXTRACT_GROUP)]
        for k, group in enumerate(groups):
            rows_path, decisions_path = parts / f"{k:04d}.parquet", parts / f"{k:04d}.decisions.parquet"
            if not (rows_path.exists() and decisions_path.exists()):
                log(f"Extracting cohorts: group {k + 1} of {len(groups)} ({len(group)} trials)")
                rows, meta = process_trials(group, source="ctgov", config=config,
                                            output_dir=out / "process_trials" / digest, return_metadata=True)
                extraction = meta["extraction"]
                decided = [{"trial_id": t,
                            "outcome": ("failed" if t in extraction["trial_errors"] else
                                        "not_cancer_treatment" if t in extraction["trial_rejections"] else
                                        "cancer_treatment"),
                            "decision": json.dumps(extraction["trial_decisions"].get(t), default=str)}
                           for t in group.trial_id]
                write_parquet(pd.DataFrame(rows).reset_index(drop=True), rows_path)
                write_parquet(pd.DataFrame(decided), decisions_path)
            frames.append(pd.read_parquet(rows_path))
            decisions.append(pd.read_parquet(decisions_path))
        rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COHORT_COLUMNS)
        decided = pd.concat(decisions, ignore_index=True) if decisions else pd.DataFrame(
            columns=["trial_id", "outcome", "decision"])
        rows["cohort_source"] = "grand_retro_ctgov"
        rows = rows[rows.cohort_key_criteria.fillna("").str.strip().ne("")]
        cohorts = rows[COHORT_COLUMNS].merge(
            trials[["nct_id", "open_start", "open_end"]].rename(columns={"nct_id": "trial_id"}), on="trial_id")
        no_listing = sorted(set(missing.nct_id) - set(listings.trial_id))
        write_parquet(cohorts, out / "cohorts.parquet")
        write_parquet(decided, out / "decisions.parquet")
        counts = {"trials_without_cohorts": len(missing), "with_listing": len(listings),
                  "without_listing": len(no_listing),
                  "outcomes": {str(k): int(v) for k, v in decided.outcome.value_counts().items()},
                  "trials_with_cohorts": int(cohorts.trial_id.nunique()), "cohorts": len(cohorts)}
        write_json(counts, out / "counts.json")
        log(f"Trial cohorts: {counts}")
        return ["cohorts.parquet", "decisions.parquet", "counts.json"], counts

    return stage(root, TRIAL_COHORTS, identity, work, upstream=upstream)


def load_trial_cohorts(root, *, extracted: bool = True) -> pd.DataFrame:
    """The universe's cohorts: the existing extractions, plus stage ``trial_cohorts``'s when it has run."""
    cohorts = pd.read_parquet(stage_dir(root, TRIALS) / "cohorts.parquet")
    path = stage_dir(root, TRIAL_COHORTS) / "cohorts.parquet"
    if extracted and path.exists():
        cohorts = pd.concat([cohorts, pd.read_parquet(path)], ignore_index=True)
    return cohorts.drop_duplicates("cohort_trial_id").reset_index(drop=True)
