"""Stage ``outcomes``: demographics and the structured outcomes after every timepoint (no model calls).

New treatment within ``NEW_TREATMENT_DAYS`` of a timepoint T (events dated in (T, T + days]):
- the first-ever administration of an antineoplastic agent in MEDICATIONS_SUMMARY (the agent's NCIt concept is
  Antineoplastic Agent or below it; ophthalmic and skin-directed routes excluded), or
- a therapeutic trial registration or protocol treatment start (PROTOCOL_ENROLLMENT, masked protocols included),
  or a research chemo plan's first start on a protocol (TREATMENT_PLAN).

Trial enrollment within ``ENROLLMENT_DAYS`` (and ``ENROLLMENT_SENSITIVITY_DAYS``): a therapeutic registration's day
(the earliest of REG_DT, PROTOCOL_ON_DT, TREATMENT_START_DT). The protocol of a masked registration ('0000', a
protocol still active at the extract) is the protocol of the patient's research chemo plan starting
``MASKED_PLAN_BEFORE_DAYS`` before to ``MASKED_PLAN_AFTER_DAYS`` after it, else unknown. A research plan's first start
on a protocol with no registration nearby is an enrollment too. Protocols map to NCT IDs through OnCore.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import definitions as d
from . import sources
from .cohort import load_timepoints
from .common import (
    OUTCOMES,
    lists_for,
    log,
    receipt_id,
    sorted_sets,
    stage,
    stage_dir,
    write_json,
    write_parquet,
)

# 2: enrolled NCT lists kept under pandas 3's nullable string dtype (revision 1 wrote them all empty).
OUTCOMES_REVISION = 2


def enrollment_events(regs: pd.DataFrame, plans: pd.DataFrame, protocols: pd.DataFrame) -> pd.DataFrame:
    """One row per enrollment: patient, day, numeric protocol key (or NA), NCT ID (or NA) and its source."""
    nct_of = protocols.drop_duplicates("protocol_nbr").set_index("protocol_nbr").nct_id
    first_plan = plans.sort_values("plan_start_dt").drop_duplicates(["dfci_mrn", "protocol_nbr"])

    named = regs[~regs.masked & regs.protocol_nbr.notna()]
    named = (named.sort_values("registration_dt").drop_duplicates(["dfci_mrn", "protocol_nbr"])
             [["dfci_mrn", "registration_dt", "protocol_nbr"]].assign(source="registration"))

    masked = regs[regs.masked][["dfci_mrn", "registration_dt"]].drop_duplicates().reset_index(drop=True)
    masked["_row"] = np.arange(len(masked))
    near = masked.merge(first_plan, on="dfci_mrn")
    lag = (near.plan_start_dt - near.registration_dt).dt.days
    near = near[(lag >= -d.MASKED_PLAN_BEFORE_DAYS) & (lag <= d.MASKED_PLAN_AFTER_DAYS)].assign(_gap=lag.abs())
    near = near.sort_values(["_gap", "plan_start_dt"]).drop_duplicates("_row")
    masked = masked.merge(near[["_row", "protocol_nbr"]], on="_row", how="left").drop(columns="_row")
    masked["source"] = np.where(masked.protocol_nbr.notna(), "masked_registration_plan", "masked_registration")
    # A protocol named both ways keeps its earliest registration.
    events = pd.concat([named, masked.rename(columns={})], ignore_index=True)
    known = events[events.protocol_nbr.notna()].sort_values("registration_dt").drop_duplicates(
        ["dfci_mrn", "protocol_nbr"])
    events = pd.concat([known, events[events.protocol_nbr.isna()]], ignore_index=True)

    # Research plan starts with no registration of the patient 90 days before to 14 days after.
    regs_any = regs[["dfci_mrn", "registration_dt"]].drop_duplicates()
    plan_rows = first_plan.reset_index(drop=True).assign(_row=lambda x: np.arange(len(x)))
    pair = plan_rows.merge(regs_any, on="dfci_mrn")
    lag = (pair.plan_start_dt - pair.registration_dt).dt.days
    explained = set(pair[(lag >= -d.MASKED_PLAN_BEFORE_DAYS) & (lag <= d.MASKED_PLAN_AFTER_DAYS)]._row)
    already = set(map(tuple, known[["dfci_mrn", "protocol_nbr"]].astype("int64").values.tolist()))
    extra = plan_rows[~plan_rows._row.isin(explained)]
    extra = extra.loc[np.array([(m, int(p)) not in already for m, p in zip(extra.dfci_mrn, extra.protocol_nbr)],
                               dtype=bool)]
    extra = extra.rename(columns={"plan_start_dt": "registration_dt"})[["dfci_mrn", "registration_dt",
                                                                        "protocol_nbr"]].assign(source="research_plan")
    events = pd.concat([events, extra], ignore_index=True).rename(columns={"registration_dt": "enroll_dt"})
    events["protocol_nbr"] = events.protocol_nbr.astype("Int64")
    events["nct_id"] = events.protocol_nbr.map(nct_of)
    return events.sort_values(["dfci_mrn", "enroll_dt"]).reset_index(drop=True)


def new_treatment_events(first_agents: pd.DataFrame, regs: pd.DataFrame, plans: pd.DataFrame) -> pd.DataFrame:
    """Every new-treatment event: patient, day and kind."""
    parts = [
        first_agents.rename(columns={"first_start": "event_dt"})[["dfci_mrn", "event_dt"]].assign(kind="new_agent"),
        regs[["dfci_mrn", "registration_dt"]].rename(columns={"registration_dt": "event_dt"}).assign(
            kind="trial_registration"),
        regs[regs.treatment_start_dt.notna()][["dfci_mrn", "treatment_start_dt"]].rename(
            columns={"treatment_start_dt": "event_dt"}).assign(kind="trial_treatment_start"),
        plans.sort_values("plan_start_dt").drop_duplicates(["dfci_mrn", "protocol_nbr"])[
            ["dfci_mrn", "plan_start_dt"]].rename(columns={"plan_start_dt": "event_dt"}).assign(
            kind="research_plan_start"),
    ]
    events = pd.concat(parts, ignore_index=True).dropna(subset=["event_dt"]).drop_duplicates()
    return events.sort_values(["dfci_mrn", "event_dt"]).reset_index(drop=True)


def _in_window(tp: pd.DataFrame, events: pd.DataFrame, date_col: str, days: int) -> pd.DataFrame:
    """(timepoint_id, event rows) for events dated in (T, T + days] of each timepoint."""
    pairs = tp[["timepoint_id", "dfci_mrn", "_t"]].merge(events, on="dfci_mrn")
    delta = (pairs[date_col] - pairs._t).dt.days
    return pairs[(delta > 0) & (delta <= days)]


def _any(tp, hits) -> pd.Series:
    return tp.timepoint_id.isin(set(hits.timepoint_id))


def timepoint_outcomes(tp, demo, payer, first_agents, tx_events, enroll) -> pd.DataFrame:
    out = tp[["timepoint_id", "patient_id", "timepoint_index", "timepoint_date", "batch"]].copy()
    tp = tp.assign(dfci_mrn=tp.patient_id.astype("int64"), _t=pd.to_datetime(tp.timepoint_date))

    hits = _in_window(tp, tx_events, "event_dt", d.NEW_TREATMENT_DAYS)
    out["new_tx_30d"] = _any(tp, hits).to_numpy()
    out["new_agent_30d"] = _any(tp, hits[hits.kind == "new_agent"]).to_numpy()
    out["trial_start_30d"] = _any(tp, hits[hits.kind != "new_agent"]).to_numpy()
    for days in (d.ENROLLMENT_DAYS, d.ENROLLMENT_SENSITIVITY_DAYS):
        got = _in_window(tp, enroll, "enroll_dt", days)
        out[f"enrolled_any_{days}d"] = _any(tp, got).to_numpy()
        out[f"enrolled_ncts_{days}d"] = lists_for(out.timepoint_id,
                                                  sorted_sets(got[got.nct_id.notna()], "timepoint_id", "nct_id"))
        out[f"enrolled_unknown_protocol_{days}d"] = _any(tp, got[got.nct_id.isna()]).to_numpy()

    # State at T: earlier treatment and trial registrations.
    prior = tp[["timepoint_id", "dfci_mrn", "_t"]].merge(first_agents[["dfci_mrn", "first_start"]], on="dfci_mrn")
    out["prior_antineoplastic"] = out.timepoint_id.isin(set(prior[prior.first_start <= prior._t].timepoint_id))
    prior_enroll = tp[["timepoint_id", "dfci_mrn", "_t"]].merge(enroll[["dfci_mrn", "enroll_dt"]], on="dfci_mrn")
    lag = (prior_enroll._t - prior_enroll.enroll_dt).dt.days
    out["enrolled_prior_365d"] = out.timepoint_id.isin(set(prior_enroll[(lag >= 0) & (lag <= 365)].timepoint_id))

    # Demographics as of T.
    demo = demo.copy()
    merged = tp[["timepoint_id", "dfci_mrn", "_t"]].merge(demo, on="dfci_mrn", how="left")
    out["age_at_timepoint"] = ((merged._t - merged.birth_dt).dt.days / 365.25).to_numpy()
    death_lag = (merged.death_dt - merged._t).dt.days
    out["died_within_30d"] = ((death_lag >= 0) & (death_lag <= 30)).to_numpy()
    for column in ["gender_nm", "sex_at_birth_nm", "derived_race_nm", "hispanic_ind", "prim_lang_nm",
                   "interpreter_required_ind", "marital_status_nm", "education_level_nm", "employment_status_nm",
                   "veteran_status_nm", "home_state_province_nm", "miles_from_longwood", "patient_mychart_status"]:
        out[column] = merged[column].to_numpy() if column in merged else None
    # The registry's payer at the latest diagnosis on or before T.
    reg = tp[["timepoint_id", "dfci_mrn", "_t"]].merge(payer.dropna(subset=["diagnosis_dt"]), on="dfci_mrn")
    reg = reg[reg.diagnosis_dt <= reg._t].sort_values("diagnosis_dt").drop_duplicates("timepoint_id", keep="last")
    out["payer_at_dx"] = out.timepoint_id.map(reg.set_index("timepoint_id").payer_at_dx)
    return out


def build_outcomes(root) -> dict:
    identity = {"cohort": receipt_id(root, "cohort"), "definitions": d.as_identity(), "inputs": sources.stamps(),
                "revision": OUTCOMES_REVISION}
    out = stage_dir(root, OUTCOMES)

    def work():
        tp = load_timepoints(root)
        mrns = sorted(tp.patient_id.astype("int64").unique())
        log(f"Reading structured tables for {len(mrns)} patients")
        demo = sources.demographics(mrns)
        payer = sources.registry_payer(mrns)
        agents = sources.medication_agents(mrns)
        flags = sources.antineoplastic_codes(agents.nci_id.dropna().unique())
        agents["antineoplastic"] = agents.nci_id.map(flags).fillna(False).astype(bool) & ~agents.route.isin(
            d.EXCLUDED_ROUTES)
        first_agents = (agents[agents.antineoplastic].groupby(["dfci_mrn", "nci_id"])
                        .agg(first_start=("start_dt", "min"), agent=("agent", "first")).reset_index())
        regs = sources.registrations(mrns)
        plans = sources.research_plans(mrns)
        protocols = sources.oncore_protocols()
        enroll = enrollment_events(regs, plans, protocols)
        tx = new_treatment_events(first_agents, regs, plans)
        result = timepoint_outcomes(tp, demo, payer, first_agents, tx, enroll)
        write_parquet(result, out / "timepoint_outcomes.parquet")
        write_parquet(enroll, out / "enrollment_events.parquet")
        write_parquet(tx, out / "new_treatment_events.parquet")
        write_parquet(first_agents, out / "first_agent_starts.parquet")
        # Agent audit: names and counts only (which agents counted as antineoplastic).
        audit = (agents.groupby(["agent", "route", "antineoplastic"]).size().rename("plan_slots").reset_index()
                 .sort_values("plan_slots", ascending=False))
        write_parquet(audit, out / "agent_audit.parquet")
        counts = {"timepoints": len(result),
                  **{c: int(result[c].sum()) for c in result.columns
                     if c.endswith("d") and result[c].dtype == bool},
                  "enrollment_events_by_source": {str(k): int(v) for k, v in enroll.source.value_counts().items()},
                  "enrollment_events_with_nct": int(enroll.nct_id.notna().sum()),
                  **{f"timepoints_with_enrolled_nct_{n}d": int(result[f"enrolled_ncts_{n}d"].map(len).gt(0).sum())
                     for n in (d.ENROLLMENT_DAYS, d.ENROLLMENT_SENSITIVITY_DAYS)}}
        write_json(counts, out / "counts.json")
        log(f"Outcomes: {counts}")
        return (["timepoint_outcomes.parquet", "enrollment_events.parquet", "new_treatment_events.parquet",
                 "first_agent_starts.parquet", "agent_audit.parquet", "counts.json"], counts)

    return stage(root, OUTCOMES, identity, work, upstream={"cohort": identity["cohort"]})


def load_outcomes(root) -> pd.DataFrame:
    return pd.read_parquet(stage_dir(root, OUTCOMES) / "timepoint_outcomes.parquet")
