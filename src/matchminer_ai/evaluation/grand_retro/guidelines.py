"""Stages ``guidelines``, ``workup`` and ``treatment``: guideline spaces at the timepoints, the workup documented
before treatment decisions, and whether the treatments started were listed options.

**guidelines.** For the timepoints in scope (``treatment``: every timepoint followed by a new treatment within
``TREATMENT_WINDOW_DAYS`` days, plus the fidelity sample of ``FIDELITY_PATIENTS`` patients, one timepoint each;
``all``: every timepoint), each distinct summary's top guideline space, chosen as
``matching.retrieve_guideline_considerations`` (and ``population.concordance.match_guideline_spaces``) choose it:
the ``CANDIDATE_K`` nearest catalog spaces by TrialSpace (cosine between the summary's key section and each space's
cohort key criteria; both models as the matching stage pins them), reranked by MatchEval's match-quality score
(ties: similarity, then space ID). The top space is **no match** when its P(reasonable) < ``MIN_REASONABLENESS``.
The catalogs are the latest complete, audited catalog of each disease with recommended workup under the catalog root
(``population.concordance.catalog_paths``). Scores are cached by summary and space (``scores/match``); summary vectors
are reused from the matching stage's cache where it has them.

**workup.** A **decision point** is the last timepoint before a new treatment (outcomes stage: a new antineoplastic
agent, a trial registration, a trial treatment start or a research plan start) when the treatment starts within
``TREATMENT_WINDOW_DAYS`` days of it. There is one decision point per treatment start; starts within those days of the
same last timepoint share it. For each decision point whose top space is a match, the space's recommended workup is
checked against the patient's notes dated from ``WORKUP_LOOKBACK_DAYS`` days before the timepoint through it
(clinical, imaging and pathology notes). The workup is ``diagnostic_workup`` without history-and-physical items, as
``training.workup_notes`` cleans it. The check goes note by note, through the package's LLM note path
(``training.workup_notes label``: ``patients.workup_notes.answer_note_questions_with_llm``, one request per note
unit and item). An item is **done** when any note documents it, **not done** when every note was answered and none
does, and **unknown** when a note's answer failed and none says done. The label folder (``label_data``) has
``training.workup_notes``'s layout, so ``training.workup_notes evaluate`` can score a decision model (MatchEval with
or without the workup LoRA) against the labels.

**treatment.** For every timepoint followed by a new treatment within ``TREATMENT_WINDOW_DAYS`` days whose top space
is a match, the treatment started is compared with the space's treatment options
(``matching.treatment_check.check_proposed_treatments_with_llm``, given the timepoint's summary for the options'
conditions). The treatment started is the antineoplastic agents first given in those days, in order of first
administration, plus "clinical trial" when a trial registration, trial treatment start or research plan started then.
The verdicts and the options matched are kept, and decision points are flagged.

**workup_decision_model** and **treatment_decision_model** answer the same checks with MatchEval and its LoRA
adapters instead of the LLM, for comparison (the dashboard's Benchmarking toggle): the workup stage's note units and
items scored by the note-by-note decision model (``patients.workup_notes``, preset ``workup_note_decision_model``:
MatchEval-1226 with the workup LoRA; an item is done when its highest P(done) over the note units reaches the done
cutoff), and the treatment stage's checks by ``matching.treatment_check_decision`` (preset
``treatment_check_decision_model``: the treatment-check LoRA). Each writes the LLM stage's own files
(``decision_points.parquet``, ``workup_items.parquet`` / ``treatment_checks.parquet``, ``counts.json``,
``report.md``) and ``agreement.json``: aggregate agreement with the LLM stage's answers.

Patient text, notes and the LLM's explanations stay in the run folder (under a PHI root); logs carry counts only.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    COHORT,
    GUIDELINES,
    MATCHING,
    OUTCOMES,
    SUMMARIES,
    TREATMENT,
    TREATMENT_DM,
    WORKUP,
    WORKUP_DM,
    log,
    receipt_id,
    stage,
    stage_dir,
    write_json,
    write_parquet,
)

GUIDELINE_STAGES = (GUIDELINES, WORKUP, TREATMENT)
GUIDELINES_REVISION = 1
CANDIDATE_K = 20
MIN_REASONABLENESS = 0.5
TREATMENT_WINDOW_DAYS = 30
WORKUP_LOOKBACK_DAYS = 60
#: The distillation-fidelity sample (``fidelity_timepoints``): patients, one timepoint each.
FIDELITY_PATIENTS = 2000
FIDELITY_SEED = 23
SCOPES = ("treatment", "all")
TRIAL_KINDS = ("trial_registration", "trial_treatment_start", "research_plan_start")
TRIAL_ONLY_PROPOSAL = "Treatment on a clinical trial (the study agents are not recorded)"
SPACE_FIELDS = ("space_trial_id", "trial_id", "name", "source", "clinical_space_summary", "cohort_key_criteria",
                "diagnostic_workup", "treatment_options")
DEFAULT_LABEL_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4"
QUERY_BLOCK = 4096
ITEM_STATES = ("done", "not_done", "unknown")


# ------------------------------------------------------------------------------------------------- timepoints


def fidelity_timepoints(tp: pd.DataFrame, n: int = FIDELITY_PATIENTS, seed: int = FIDELITY_SEED) -> pd.DataFrame:
    """A seeded sample of ``n`` patients and one timepoint of each, from ``tp`` (``matching.timepoint_summaries``
    rows: timepoints with a summary). The same sample serves the trial and guideline fidelity evaluations."""
    frame = tp.assign(patient_id=tp.patient_id.astype(str)).sort_values(["patient_id", "timepoint_index"])
    patients = np.array(sorted(frame.patient_id.unique()))
    rng = np.random.default_rng(seed)
    chosen = patients[rng.permutation(len(patients))[:n]]
    groups = {pid: group for pid, group in frame.groupby("patient_id", sort=False)}
    rows = [groups[pid].iloc[int(rng.integers(len(groups[pid])))] for pid in chosen]
    return pd.DataFrame(rows).reset_index(drop=True)


def treatment_events(root) -> pd.DataFrame:
    """The outcomes stage's new treatment events: patient_id, event_date, kind."""
    events = pd.read_parquet(stage_dir(root, OUTCOMES) / "new_treatment_events.parquet")
    return pd.DataFrame({"patient_id": events.dfci_mrn.astype(str),
                         "event_date": pd.to_datetime(events.event_dt).dt.normalize().astype("datetime64[ns]"),
                         "kind": events.kind.astype(str)})


def decision_points(timepoints: pd.DataFrame, events: pd.DataFrame,
                    window_days: int = TREATMENT_WINDOW_DAYS) -> pd.DataFrame:
    """One row per decision point (see the module): the last timepoint strictly before a treatment start that is
    within ``window_days`` days of it. Columns: patient_id, timepoint_id, timepoint_index, timepoint_date,
    first_start, days_to_start, start_kinds (sorted distinct kinds of the starts assigned to it), starts."""
    t = timepoints[["patient_id", "timepoint_id", "timepoint_index", "timepoint_date"]].copy()
    t["patient_id"] = t.patient_id.astype(str)
    t["timepoint_date"] = pd.to_datetime(t.timepoint_date).dt.normalize().astype("datetime64[ns]")
    e = events[["patient_id", "event_date", "kind"]].copy()
    e["patient_id"] = e.patient_id.astype(str)
    e["event_date"] = pd.to_datetime(e.event_date).dt.normalize().astype("datetime64[ns]")
    matched = pd.merge_asof(e.sort_values("event_date"), t.sort_values("timepoint_date"), left_on="event_date",
                            right_on="timepoint_date", by="patient_id", direction="backward",
                            allow_exact_matches=False)
    matched = matched[matched.timepoint_id.notna()]
    matched = matched[(matched.event_date - matched.timepoint_date).dt.days <= window_days]
    columns = ["patient_id", "timepoint_id", "timepoint_index", "timepoint_date", "first_start", "days_to_start",
               "start_kinds", "starts"]
    if matched.empty:
        return pd.DataFrame(columns=columns)
    grouped = matched.groupby("timepoint_id", sort=False)
    out = grouped.agg(patient_id=("patient_id", "first"), timepoint_index=("timepoint_index", "first"),
                      timepoint_date=("timepoint_date", "first"), first_start=("event_date", "min"),
                      starts=("event_date", "size")).reset_index()
    kinds = {k: sorted(set(g)) for k, g in grouped.kind}
    out["start_kinds"] = [kinds[k] for k in out.timepoint_id]
    out["days_to_start"] = (out.first_start - out.timepoint_date).dt.days.astype(int)
    out["timepoint_index"] = out.timepoint_index.astype(int)
    return out[columns].sort_values(["patient_id", "timepoint_index"]).reset_index(drop=True)


def treatment_proposals(timepoints: pd.DataFrame, agents: pd.DataFrame, events: pd.DataFrame,
                        window_days: int = TREATMENT_WINDOW_DAYS) -> pd.DataFrame:
    """The treatment started in (T, T + ``window_days``] for each timepoint (patient_id, timepoint_id,
    timepoint_date): ``agents`` (antineoplastic agents first given then, in order of first administration, then
    name), ``trial`` (a trial registration, trial treatment start or research plan started then) and ``proposal``
    (the text checked; empty when nothing started).

    ``agents``: patient_id, start, agent (the outcomes stage's first_agent_starts); ``events``: ``treatment_events``.
    """
    t = timepoints[["patient_id", "timepoint_id", "timepoint_date"]].copy()
    t["patient_id"] = t.patient_id.astype(str)
    t["timepoint_date"] = pd.to_datetime(t.timepoint_date).dt.normalize().astype("datetime64[ns]")
    end = t.timepoint_date + pd.Timedelta(days=window_days)
    t = t.assign(_end=end)
    a = t.merge(agents[["patient_id", "start", "agent"]], on="patient_id")
    a = a[(a.start > a.timepoint_date) & (a.start <= a._end)].sort_values(["timepoint_id", "start", "agent"])
    names: dict[str, list[str]] = {}
    for key, group in a.groupby("timepoint_id", sort=False):
        names[key] = list(dict.fromkeys(str(x) for x in group.agent))
    trials = events[events.kind.isin(TRIAL_KINDS)]
    tr = t.merge(trials[["patient_id", "event_date"]], on="patient_id")
    on_trial = set(tr[(tr.event_date > tr.timepoint_date) & (tr.event_date <= tr._end)].timepoint_id)
    out = t.drop(columns="_end").copy()
    out["agents"] = [names.get(k, []) for k in out.timepoint_id]
    out["trial"] = out.timepoint_id.isin(on_trial)
    out["proposal"] = [proposal_text(a_, trial) for a_, trial in zip(out.agents, out.trial)]
    return out


def proposal_text(agents: list[str], trial: bool) -> str:
    if agents:
        return " + ".join(agents) + (" (started on a clinical trial)" if trial else "")
    return TRIAL_ONLY_PROPOSAL if trial else ""


def first_agent_starts(root) -> pd.DataFrame:
    agents = pd.read_parquet(stage_dir(root, OUTCOMES) / "first_agent_starts.parquet")
    return pd.DataFrame({"patient_id": agents.dfci_mrn.astype(str),
                         "start": pd.to_datetime(agents.first_start).dt.normalize().astype("datetime64[ns]"),
                         "agent": agents.agent.astype(str)})


# ------------------------------------------------------------------------------------------------- catalogs


def load_spaces(catalogs) -> tuple[pd.DataFrame, dict]:
    """The catalog spaces with cohort key criteria (``load_guideline_catalog`` over ``catalog_paths``)."""
    from matchminer_ai.population.concordance import catalog_paths
    from matchminer_ai.trials import load_guideline_catalog

    spaces, metadata = load_guideline_catalog(catalog_paths(catalogs), return_metadata=True)
    spaces = spaces[spaces.cohort_key_criteria.fillna("").astype(str).str.strip().ne("")].reset_index(drop=True)
    return spaces, metadata


def workup_items(space) -> list[dict]:
    """A space's recommended workup as ``training.workup_notes`` gives it to the labeler: name and conditions,
    history-and-physical items left out."""
    from matchminer_ai.patients.workup import is_history_and_physical

    items = space.get("diagnostic_workup") if isinstance(space, dict) else space
    return [{"name": str(i["name"]).strip(), "conditions": str(i.get("conditions") or "").strip()}
            for i in items or [] if str(i.get("name") or "").strip() and not is_history_and_physical(i)]


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def read_spaces(root) -> dict[str, dict]:
    """The guidelines stage's space records by ID (``spaces.jsonl``)."""
    out = {}
    with open(stage_dir(root, GUIDELINES) / "spaces.jsonl") as handle:
        for line in handle:
            record = json.loads(line)
            out[record["space_trial_id"]] = record
    return out


# ------------------------------------------------------------------------------------------------- guidelines


def matching_vectors(root, keys) -> dict[str, np.ndarray]:
    """The matching stage's TrialSpace summary vectors for ``keys`` (summary keys), where it has them."""
    path = stage_dir(root, MATCHING) / "embeddings" / "summaries.parquet"
    if not path.exists():
        return {}
    wanted = set(keys)
    frame = pd.read_parquet(path)
    frame = frame[frame.patient_id.isin(wanted)]
    return {k: np.asarray(v, dtype=np.float32) for k, v in zip(frame.patient_id, frame.embedding)}


def top_spaces(scored: pd.DataFrame) -> pd.DataFrame:
    """Rank each summary's candidates by match-quality score, then similarity, then space ID (rank 1 = top)."""
    scored = scored.sort_values(["summary_key", "match_quality_score", "similarity_score", "space_trial_id"],
                                ascending=[True, False, False, True], kind="stable").reset_index(drop=True)
    scored["rank"] = scored.groupby("summary_key", sort=False).cumcount() + 1
    return scored


def build_guidelines(root, *, catalogs, device: str = "cpu", scope: str = "treatment",
                     fidelity_patients: int = FIDELITY_PATIENTS, fidelity_seed: int = FIDELITY_SEED) -> dict:
    from matchminer_ai.matching import generate_candidate_matches
    from matchminer_ai.trials.guideline_catalog import source_label

    from .matching import (
        MATCH_COLUMNS,
        PairCache,
        embed,
        matching_config,
        models_identity,
        score_pairs,
        timepoint_summaries,
    )

    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}")
    out = stage_dir(root, GUIDELINES)
    config = matching_config(device, out / "model_metadata")
    spaces, catalog = load_spaces(catalogs)
    upstream = {"summaries": receipt_id(root, SUMMARIES), "outcomes": receipt_id(root, OUTCOMES)}
    identity = {"models": models_identity(config), "catalog_sha256": catalog.get("catalog_sha256"),
                "catalog_spaces": len(spaces), "candidate_k": CANDIDATE_K, "min_reasonableness": MIN_REASONABLENESS,
                "scope": scope, "fidelity_sample": [fidelity_patients, fidelity_seed],
                "treatment_window_days": TREATMENT_WINDOW_DAYS, "upstream": upstream, "revision": GUIDELINES_REVISION}

    def work():
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
        tp = timepoint_summaries(root)
        tp["patient_id"] = tp.patient_id.astype(str)
        outcomes = pd.read_parquet(stage_dir(root, OUTCOMES) / "timepoint_outcomes.parquet",
                                   columns=["timepoint_id", "new_tx_30d"])
        tp = tp.merge(outcomes, on="timepoint_id", how="left")
        tp["new_tx_30d"] = tp.new_tx_30d.fillna(False).astype(bool)
        sample = fidelity_timepoints(tp, fidelity_patients, fidelity_seed)
        tp["fidelity_sample"] = tp.timepoint_id.isin(set(sample.timepoint_id))
        scoped = tp if scope == "all" else tp[tp.new_tx_30d | tp.fidelity_sample]
        texts = scoped.drop_duplicates("summary_key").set_index("summary_key")[["cancer_history_summary"]]
        log(f"Guidelines: {len(scoped)} timepoints ({len(texts)} distinct summaries; {int(scoped.new_tx_30d.sum())} "
            f"before a new treatment, {int(scoped.fidelity_sample.sum())} in the fidelity sample) against "
            f"{len(spaces)} spaces of {spaces.trial_id.nunique()} catalogs")
        with open(out / "spaces.jsonl.tmp", "w") as handle:
            for record in spaces[list(SPACE_FIELDS)].to_dict("records"):
                handle.write(json.dumps(_jsonable(record), default=str) + "\n")
        (out / "spaces.jsonl.tmp").replace(out / "spaces.jsonl")
        cohorts = spaces.rename(columns={"space_trial_id": "cohort_trial_id"})[["cohort_trial_id",
                                                                                "cohort_key_criteria"]]
        space_vectors = embed(cohorts, "trial", config, out / "embeddings" / "spaces.parquet")
        vectors = matching_vectors(root, texts.index)
        missing = [k for k in texts.index if k not in vectors]
        log(f"Guidelines: {len(texts) - len(missing)} summary vectors from the matching stage, {len(missing)} to embed")
        if missing:
            vectors.update(embed(texts.loc[missing].reset_index().rename(columns={"summary_key": "patient_id"})[
                ["patient_id", "cancer_history_summary"]], "patient", config, out / "embeddings" / "summaries.parquet"))
        keys = list(texts.index)
        corpus = pd.DataFrame({"cohort_trial_id": cohorts.cohort_trial_id.values,
                               "embedding": [space_vectors[c] for c in cohorts.cohort_trial_id]})
        frames = []
        for start in range(0, len(keys), QUERY_BLOCK):
            block = keys[start:start + QUERY_BLOCK]
            query = pd.DataFrame({"patient_id": block, "embedding": [vectors[k] for k in block]})
            frames.append(generate_candidate_matches(query, corpus, k=CANDIDATE_K))
        candidates = pd.concat(frames, ignore_index=True).rename(columns={"patient_id": "summary_key",
                                                                          "rank": "retrieval_rank"})
        cache = PairCache(out / "scores" / "match", MATCH_COLUMNS)
        score_pairs(candidates, texts, cohorts, config, cache, "Guidelines")
        scored = cache.lookup(candidates).rename(columns={"cohort_trial_id": "space_trial_id"})
        if scored.match_quality_score.isna().any():
            raise RuntimeError("Guidelines: candidate pairs without a match-quality score")
        scored = top_spaces(scored)
        write_parquet(scored, out / "space_candidates.parquet")

        info = pd.DataFrame({
            "space_trial_id": spaces.space_trial_id, "space_name": spaces["name"].astype(str),
            "catalog": spaces.trial_id.astype(str),
            "disease": [(s or {}).get("disease") for s in spaces.source],
            "guideline": [source_label(s or {}) for s in spaces.source],
            "catalog_version": [(s or {}).get("version") for s in spaces.source],
            "workup_items": [len(workup_items(w)) for w in spaces.diagnostic_workup],
            "treatment_options": [len(o) if o is not None else 0 for o in spaces.treatment_options]})
        top = scored[scored["rank"] == 1][["summary_key", "space_trial_id", "retrieval_rank", "similarity_score",
                                           *MATCH_COLUMNS]].merge(info, on="space_trial_id", how="left")
        rows = scoped[["patient_id", "timepoint_id", "timepoint_index", "timepoint_date", "summary_key",
                       "new_tx_30d", "fidelity_sample"]].merge(top, on="summary_key", how="left")
        rows["match"] = rows.match_quality_reasonableness >= MIN_REASONABLENESS
        write_parquet(rows, out / "timepoint_spaces.parquet")
        matched = rows[rows.match]
        result = {"timepoints": len(rows), "distinct_summaries": len(texts), "spaces": len(spaces),
                  "catalogs": int(spaces.trial_id.nunique()), "candidate_pairs": len(scored),
                  "timepoints_matched": int(rows.match.sum()), "timepoints_no_match": int((~rows.match).sum()),
                  "new_tx_timepoints": int(rows.new_tx_30d.sum()),
                  "new_tx_timepoints_matched": int((rows.new_tx_30d & rows.match).sum()),
                  "fidelity_timepoints": int(rows.fidelity_sample.sum()),
                  "matched_diseases": int(matched.disease.nunique()),
                  "matched_spaces": int(matched.space_trial_id.nunique()),
                  "median_top_reasonableness": float(rows.match_quality_reasonableness.median())}
        write_json(result, out / "counts.json")
        log(f"Guidelines: {result}")
        return ["spaces.jsonl", "space_candidates.parquet", "timepoint_spaces.parquet", "counts.json"], result

    return stage(root, GUIDELINES, identity, work, upstream=upstream)


def load_timepoint_spaces(root) -> pd.DataFrame:
    return pd.read_parquet(stage_dir(root, GUIDELINES) / "timepoint_spaces.parquet")


# ------------------------------------------------------------------------------------------------- LLM settings


def label_config(servers, *, model: str = DEFAULT_LABEL_MODEL, timeout: int = 7200, metadata_dir=None):
    """The default preset on a live server registry (fixed per-server ceilings, its ``upstream_concurrency``)."""
    from matchminer_ai import load_default_preset

    config = load_default_preset()
    if metadata_dir is not None:
        Path(metadata_dir).mkdir(mode=0o700, parents=True, exist_ok=True)
        config.model_metadata_cache_dir = str(metadata_dir)
    remote = dict(enabled=True, provider="openai", request_timeout=timeout, server_urls=[],
                  server_urls_file=str(Path(servers).resolve()), use_endpoint_pool=True)
    remote["adaptive_concurrency"] = {**dict(config.remote.get("adaptive_concurrency") or {}), "enabled": False}
    config.remote.update(remote)
    return config


# ------------------------------------------------------------------------------------------------- workup


def workup_label_rows(decisions: pd.DataFrame, spaces: dict[str, dict]) -> list[dict]:
    """``training.workup_notes`` pairs rows, one per decision point with a matched top space and workup items:
    ``patient_id`` is the decision point's ID (``decision_id``), the split ``test``."""
    rows = []
    for d in decisions.itertuples():
        items = workup_items(spaces[d.space_trial_id]) if isinstance(d.space_trial_id, str) else []
        if not items:
            continue
        rows.append(dict(patient_id=d.decision_id, split="test", space_trial_id=d.space_trial_id,
                         space_name=d.space_name, catalog=d.catalog, own_items=len(items), items=items))
    return rows


def workup_notes(root, decisions: pd.DataFrame, lookback_days: int = WORKUP_LOOKBACK_DAYS) -> pd.DataFrame:
    """The notes of each decision point (``decision_id``): every note of the patient dated from ``lookback_days``
    days before the timepoint through the timepoint date, in ``training.workup_notes``'s notes layout."""
    frames = []
    for batch, group in decisions.groupby("batch", sort=True):
        notes = pd.read_parquet(stage_dir(root, COHORT) / "notes" / f"{batch}.parquet",
                                columns=["patient_id", "note_id", "note_date", "note_type", "note_text"])
        notes["patient_id"] = notes.patient_id.astype(str)
        notes = notes[notes.patient_id.isin(set(group.patient_id))]
        notes["_day"] = pd.to_datetime(notes.note_date, errors="coerce", format="mixed").dt.normalize()
        notes["_day"] = notes._day.astype("datetime64[ns]")
        joined = group[["decision_id", "patient_id", "timepoint_date"]].merge(notes, on="patient_id")
        start = joined.timepoint_date - pd.Timedelta(days=lookback_days)
        joined = joined[(joined._day >= start) & (joined._day <= joined.timepoint_date)]
        joined = joined[joined.note_text.fillna("").astype(str).str.strip().ne("")]
        frames.append(joined[["decision_id", "note_id", "note_text", "note_date", "note_type"]])
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["decision_id", "note_id", "note_text", "note_date", "note_type"])
    out = out.rename(columns={"decision_id": "patient_id"})
    out["note_date"] = out.note_date.astype(str)
    return out.sort_values(["patient_id", "note_date", "note_id"], kind="stable").reset_index(drop=True)


def item_states(rows: list[dict], labels_path: Path, units: dict[str, list[str]]) -> pd.DataFrame:
    """Per decision point and item: notes (units) answered yes / no / failed and the state (``ITEM_STATES``).

    ``units``: each decision point's note unit keys (``training.workup_notes._unit_key``). The last parsed answer of
    each question counts; a question with no parsed answer counts as failed."""
    from matchminer_ai.labeling.files import read_jsonl

    answers: dict[tuple, str] = {}
    if labels_path.exists():
        for line in read_jsonl(labels_path):
            key = (line["patient_id"], line["unit"], int(line["item_index"]))
            if line.get("done") in ("yes", "no"):
                answers[key] = line["done"]
            else:
                answers.setdefault(key, "failed")
    out = []
    for row in rows:
        keys = units.get(row["patient_id"], [])
        for index, item in enumerate(row["items"]):
            got = Counter(answers.get((row["patient_id"], unit, index), "failed") for unit in keys)
            state = "done" if got["yes"] else ("not_done" if keys and got["no"] == len(keys) else "unknown")
            out.append(dict(decision_id=row["patient_id"], space_trial_id=row["space_trial_id"], item_index=index,
                            item=item["name"], note_units=len(keys), yes_units=got["yes"], no_units=got["no"],
                            failed_units=got["failed"], state=state))
    return pd.DataFrame(out)


def build_workup(root, *, servers, model: str = DEFAULT_LABEL_MODEL, max_in_flight: int = 512,
                 max_tokens: int = 4096, reasoning_effort: str = "high", timeout: int = 3600,
                 lookback_days: int = WORKUP_LOOKBACK_DAYS) -> dict:
    from matchminer_ai.patients.workup_notes import prompts_digest, workup_note_llm_settings
    from matchminer_ai.training import workup_notes as wn
    from matchminer_ai.labeling.files import write_jsonl

    from .cohort import load_timepoints

    out = stage_dir(root, WORKUP)
    upstream = {"guidelines": receipt_id(root, GUIDELINES), "outcomes": receipt_id(root, OUTCOMES),
                "cohort": receipt_id(root, COHORT)}
    identity = {"model": model, "reasoning_effort": reasoning_effort, "max_tokens": max_tokens,
                "prompts_sha256": prompts_digest("llm"), "lookback_days": lookback_days,
                "treatment_window_days": TREATMENT_WINDOW_DAYS, "upstream": upstream, "revision": GUIDELINES_REVISION}

    def work():
        timepoints = load_timepoints(root)
        timepoints["patient_id"] = timepoints.patient_id.astype(str)
        decisions = decision_points(timepoints, treatment_events(root))
        decisions = decisions.merge(timepoints[["timepoint_id", "batch"]], on="timepoint_id", how="left")
        decisions["decision_id"] = decisions.timepoint_id.astype(str)
        spaces_at = load_timepoint_spaces(root)[["timepoint_id", "space_trial_id", "space_name", "catalog",
                                                 "disease", "guideline", "match", "match_quality_reasonableness",
                                                 "match_quality_score"]]
        decisions = decisions.merge(spaces_at, on="timepoint_id", how="left")
        decisions["has_summary"] = decisions.space_trial_id.notna()
        decisions["match"] = decisions["match"].fillna(False).astype(bool)
        spaces = read_spaces(root)
        rows = workup_label_rows(decisions[decisions.match], spaces)
        labeled = {r["patient_id"] for r in rows}
        decisions["workup_checked"] = decisions.decision_id.isin(labeled)
        data = out / "label_data"
        data.mkdir(mode=0o700, parents=True, exist_ok=True)
        notes = workup_notes(root, decisions[decisions.workup_checked], lookback_days)
        with_notes = set(notes.patient_id)
        rows = [r for r in rows if r["patient_id"] in with_notes]
        decisions["workup_checked"] = decisions.decision_id.isin({r["patient_id"] for r in rows})
        write_jsonl(data / "pairs.jsonl", rows)
        write_parquet(notes, data / "notes.parquet")
        write_json({"source": "grand retrospective decision points", "pairs": {"test": len(rows)},
                    "note_rows": len(notes), "items": sum(len(r["items"]) for r in rows),
                    "lookback_days": lookback_days, "retrieval": "TrialSpace top 20, MatchEval rerank, top space"},
                   data / "pairs.json")
        log(f"Workup: {len(decisions)} decision points; {int(decisions.match.sum())} with a matched space, "
            f"{len(rows)} checked ({sum(len(r['items']) for r in rows)} items, {len(notes)} notes)")
        args = wn.parser().parse_args([
            "label", "--data-dir", str(data), "--servers-file", str(servers), "--model", model,
            "--reasoning-effort", reasoning_effort, "--max-in-flight", str(max_in_flight),
            "--max-tokens", str(max_tokens), "--request-timeout", str(timeout)])
        wn.label(args)

        from matchminer_ai import load_default_preset

        settings = workup_note_llm_settings(load_default_preset())
        units = {pid: [wn._unit_key(u) for u in us] for pid, us in wn._units_by_patient(
            notes[notes.patient_id.isin({r["patient_id"] for r in rows})], settings).items()}
        states = item_states(rows, data / "labels.jsonl", units)
        states = states.merge(decisions[["decision_id", "patient_id", "timepoint_id", "disease", "guideline"]],
                              on="decision_id", how="left")
        write_parquet(states, out / "workup_items.parquet")
        per = states.groupby("decision_id").agg(items=("state", "size"),
                                                done=("state", lambda s: int((s == "done").sum())),
                                                not_done=("state", lambda s: int((s == "not_done").sum())),
                                                unknown=("state", lambda s: int((s == "unknown").sum())),
                                                note_units=("note_units", "first")).reset_index()
        decisions = decisions.merge(per, on="decision_id", how="left")
        decisions["completion"] = decisions.done / decisions["items"]
        write_parquet(decisions.drop(columns=["batch"]), out / "decision_points.parquet")
        result = workup_counts(decisions, states)
        write_json(result, out / "counts.json")
        (out / "report.md").write_text(workup_report(decisions, states, result))
        log(f"Workup: {result}")
        return ["decision_points.parquet", "workup_items.parquet", "counts.json", "report.md",
                "label_data/pairs.jsonl", "label_data/notes.parquet", "label_data/labels.jsonl"], result

    return stage(root, WORKUP, identity, work, upstream=upstream)


def workup_counts(decisions: pd.DataFrame, states: pd.DataFrame) -> dict:
    checked = decisions[decisions.workup_checked]
    state_counts = states.state.value_counts().to_dict() if len(states) else {}
    return {
        "decision_points": len(decisions), "patients": int(decisions.patient_id.nunique()),
        "decision_points_with_summary": int(decisions.has_summary.sum()),
        "decision_points_matched": int(decisions.match.sum()),
        "decision_points_checked": len(checked),
        "items": len(states), **{f"items_{s}": int(state_counts.get(s, 0)) for s in ITEM_STATES},
        "fraction_items_done": float((states.state == "done").mean()) if len(states) else None,
        "mean_completion": float(checked.completion.mean()) if len(checked) else None,
        "median_completion": float(checked.completion.median()) if len(checked) else None,
        "decision_points_all_done": int((checked.done == checked["items"]).sum()),
        "decision_points_with_unknown": int((checked.unknown > 0).sum()),
        "median_note_units": float(checked.note_units.median()) if len(checked) else None,
    }


def _pct(x) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def workup_report(decisions: pd.DataFrame, states: pd.DataFrame, counts: dict) -> str:
    checked = decisions[decisions.workup_checked]
    lines = ["# Workup completion before treatment decisions", "",
             "Internal report (PHI root): counts are not small-cell suppressed; the dashboard serves suppressed "
             "aggregates.", "",
             f"Decision points: {counts['decision_points']} ({counts['patients']} patients); with a matched guideline "
             f"space: {counts['decision_points_matched']}; checked: {counts['decision_points_checked']}.", "",
             f"Recommended workup items checked: {counts['items']}; documented as done: "
             f"{_pct(counts['fraction_items_done'])}; mean completion per decision point: "
             f"{_pct(counts['mean_completion'])} (median {_pct(counts['median_completion'])}); all items done: "
             f"{counts['decision_points_all_done']}.", "",
             "## By guideline", "", "| Guideline | Decision points | Items | Done | Mean completion |",
             "|---|---:|---:|---:|---:|"]
    if len(checked):
        by = checked.groupby("guideline").agg(n=("decision_id", "size"), items=("items", "sum"), done=("done", "sum"),
                                              completion=("completion", "mean")).sort_values("n", ascending=False)
        for name, r in by.iterrows():
            lines.append(f"| {name} | {int(r.n)} | {int(r['items'])} | {_pct(r.done / r['items'])} | "
                         f"{_pct(r.completion)} |")
    lines += ["", "## Items most often not documented (at least 20 checks)", "", "| Item | Checks | Done |",
              "|---|---:|---:|"]
    if len(states):
        by = states.groupby("item").agg(n=("state", "size"), done=("state", lambda s: (s == "done").mean()))
        for name, r in by[by.n >= 20].sort_values("done").head(25).iterrows():
            lines.append(f"| {name} | {int(r.n)} | {_pct(r.done)} |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------- treatment


def build_treatment(root, *, servers, model: str = DEFAULT_LABEL_MODEL, max_in_flight: int = 256,
                    timeout: int = 7200) -> dict:
    from matchminer_ai.matching.treatment_check import (
        SECTION,
        SYSTEM_PROMPT,
        USER_PROMPT,
        check_proposed_treatments_with_llm,
        treatment_check_messages,
    )
    from matchminer_ai.llm.prompts import load_prompt_text

    out = stage_dir(root, TREATMENT)
    upstream = {"guidelines": receipt_id(root, GUIDELINES), "outcomes": receipt_id(root, OUTCOMES)}
    prompts = hashlib.sha256((load_prompt_text(SYSTEM_PROMPT) + "\x1f" +
                                            load_prompt_text(USER_PROMPT)).encode()).hexdigest()
    identity = {"model": model, "prompts_sha256": prompts, "treatment_window_days": TREATMENT_WINDOW_DAYS,
                "upstream": upstream, "revision": GUIDELINES_REVISION}

    def work():
        from .cohort import load_timepoints
        from .matching import timepoint_summaries

        rows = load_timepoint_spaces(root)
        rows = rows[rows.new_tx_30d].copy()
        proposals = treatment_proposals(rows, first_agent_starts(root), treatment_events(root))
        rows = rows.merge(proposals[["timepoint_id", "agents", "trial", "proposal"]], on="timepoint_id", how="left")
        timepoints = load_timepoints(root)
        timepoints["patient_id"] = timepoints.patient_id.astype(str)
        decisions = decision_points(timepoints, treatment_events(root))
        rows["decision_point"] = rows.timepoint_id.isin(set(decisions.timepoint_id))
        spaces = read_spaces(root)
        # Spaces that list no treatment options (some workup or surveillance spaces) leave nothing to check against.
        rows["space_has_options"] = [isinstance(s, str) and bool((spaces.get(s) or {}).get("treatment_options"))
                                     for s in rows.space_trial_id]
        rows["checkable"] = rows["match"].fillna(False).astype(bool) & rows.proposal.fillna("").ne("")
        rows["checked"] = rows.checkable & rows.space_has_options
        summaries = timepoint_summaries(root).drop_duplicates("summary_key").set_index("summary_key")
        journal = out / "checks.jsonl"
        done: dict[str, dict] = {}
        if journal.exists():
            for line in journal.read_text().splitlines():
                record = json.loads(line)
                if record["result"].get("verdict"):
                    done[record["timepoint_id"]] = record
        todo = rows[rows.checked & ~rows.timepoint_id.isin(set(done))]
        log(f"Treatment: {len(rows)} timepoints before a new treatment, {int(rows.checked.sum())} to check "
            f"({len(done)} checked before, {len(todo)} now)")
        config = label_config(servers, model=model, timeout=timeout, metadata_dir=out / "model_metadata")
        config.raw[SECTION]["remote"]["model_name"] = model
        requests, ids, spaces_of, invalid = [], [], [], 0
        for r in todo.itertuples():
            request = {"space": spaces[r.space_trial_id], "proposal": r.proposal,
                       "patient_summary": summaries.cancer_history_summary[r.summary_key]}
            try:
                treatment_check_messages(request["space"], request["proposal"], request["patient_summary"])
            except ValueError:
                invalid += 1  # left without a verdict
                continue
            requests.append(request)
            ids.append(r.timepoint_id)
            spaces_of.append(r.space_trial_id)
        if invalid:
            log(f"Treatment: {invalid} checks could not be asked (the check rejected the space or proposal)")
        started, settled = time.time(), [0]
        handle = journal.open("a")

        def on_result(index, result):
            handle.write(json.dumps({"timepoint_id": ids[index], "space_trial_id": spaces_of[index],
                                     "result": result}, default=str) + "\n")
            handle.flush()
            settled[0] += 1

        def progress(n, total):
            rate = n / max(1.0, time.time() - started) * 3600
            log(f"Treatment: {n}/{total} checked, {rate:,.0f}/hour")

        try:
            if requests:
                check_proposed_treatments_with_llm(requests, config=config, max_concurrent_requests=max_in_flight,
                                                   on_result=on_result, progress_callback=progress)
        finally:
            handle.close()
        results: dict[str, dict] = {}
        for line in journal.read_text().splitlines():
            record = json.loads(line)
            if record["result"].get("verdict") or record["timepoint_id"] not in results:
                results[record["timepoint_id"]] = record["result"]
        rows["verdict"] = [results.get(t, {}).get("verdict") if c else None
                           for t, c in zip(rows.timepoint_id, rows.checked)]
        rows["parse_status"] = [results.get(t, {}).get("parse_status") if c else None
                                for t, c in zip(rows.timepoint_id, rows.checked)]
        rows["matched_options"] = [[m["option"]["name"] for m in results.get(t, {}).get("matches", [])] if c else []
                                   for t, c in zip(rows.timepoint_id, rows.checked)]
        rows["match_fits"] = [[m.get("fit") for m in results.get(t, {}).get("matches", [])] if c else []
                              for t, c in zip(rows.timepoint_id, rows.checked)]
        rows["reason"] = [results.get(t, {}).get("reason") if c else None
                          for t, c in zip(rows.timepoint_id, rows.checked)]
        write_parquet(rows, out / "treatment_checks.parquet")
        result = treatment_counts(rows)
        write_json(result, out / "counts.json")
        (out / "report.md").write_text(treatment_report(rows, result))
        log(f"Treatment: {result}")
        return ["treatment_checks.parquet", "checks.jsonl", "counts.json", "report.md"], result

    return stage(root, TREATMENT, identity, work, upstream=upstream)


#: Verdicts counted as concordant with the guideline (a listed option whose conditions hold or are not settled).
CONCORDANT = ("listed", "listed_conditions_unclear")


def treatment_counts(rows: pd.DataFrame) -> dict:
    from matchminer_ai.matching.treatment_check import VERDICTS

    checked = rows[rows.checked]
    verdicts = checked.verdict.value_counts(dropna=False).to_dict()
    decided = checked[checked.verdict.notna() & checked.verdict.ne("too_vague")]
    dp = decided[decided.decision_point]
    return {
        "timepoints": len(rows), "patients": int(rows.patient_id.nunique()),
        "timepoints_matched": int(rows["match"].fillna(False).sum()),
        "timepoints_checked": len(checked), "decision_points_checked": int(checked.decision_point.sum()),
        "timepoints_space_without_options": int((rows.checkable & ~rows.space_has_options).sum()),
        "trial_only": int((rows.trial & rows.agents.map(len).eq(0)).sum()),
        **{f"verdict_{v}": int(verdicts.get(v, 0)) for v in VERDICTS},
        "verdict_failed": int(checked.verdict.isna().sum()),
        "fraction_concordant": float(decided.verdict.isin(CONCORDANT).mean()) if len(decided) else None,
        "fraction_listed_strict": float(decided.verdict.eq("listed").mean()) if len(decided) else None,
        "decision_points_fraction_concordant": float(dp.verdict.isin(CONCORDANT).mean()) if len(dp) else None,
    }


def treatment_report(rows: pd.DataFrame, counts: dict) -> str:
    from matchminer_ai.matching.treatment_check import HEADLINES, VERDICTS

    checked = rows[rows.checked]
    lines = ["# Treatment concordance with the matched guideline space", "",
             "Internal report (PHI root): counts are not small-cell suppressed; the dashboard serves suppressed "
             "aggregates.", "",
             f"Timepoints followed by a new treatment within {TREATMENT_WINDOW_DAYS} days: {counts['timepoints']} "
             f"({counts['patients']} patients); with a matched guideline space and a treatment to check: "
             f"{counts['timepoints_checked']} ({counts['decision_points_checked']} decision points). Not checked "
             f"because the matched space lists no treatment options: {counts['timepoints_space_without_options']}.", "",
             f"Concordant (listed, conditions met or unsettled), among checks with a verdict other than too vague: "
             f"{_pct(counts['fraction_concordant'])} of timepoints; "
             f"{_pct(counts['decision_points_fraction_concordant'])} of decision points.", "",
             "| Verdict | Timepoints | Decision points |", "|---|---:|---:|"]
    for v in VERDICTS:
        lines.append(f"| {HEADLINES[v]} | {int((checked.verdict == v).sum())} | "
                     f"{int(((checked.verdict == v) & checked.decision_point).sum())} |")
    lines.append(f"| No verdict (the answer could not be read) | {int(checked.verdict.isna().sum())} | "
                 f"{int((checked.verdict.isna() & checked.decision_point).sum())} |")
    lines += ["", "## By guideline (decision points)", "", "| Guideline | Checked | Concordant |", "|---|---:|---:|"]
    dp = checked[checked.decision_point & checked.verdict.notna() & checked.verdict.ne("too_vague")]
    if len(dp):
        by = dp.groupby("guideline").agg(n=("verdict", "size"), c=("verdict", lambda s: s.isin(CONCORDANT).mean()))
        for name, r in by.sort_values("n", ascending=False).iterrows():
            lines.append(f"| {name} | {int(r.n)} | {_pct(r.c)} |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------- decision model

DM_CHUNK = 2048  # note units (workup) or checks (treatment) per scored chunk, each saved before the next


def _chunk_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("chunk_*.parquet"))


def workup_agreement(llm: pd.DataFrame, dm: pd.DataFrame) -> dict:
    """Aggregate agreement of the decision model's item states with the LLM's (items both settled: done or not)."""
    joined = llm[["decision_id", "item_index", "state"]].merge(
        dm[["decision_id", "item_index", "state"]], on=["decision_id", "item_index"], suffixes=("_llm", "_dm"))
    settled = joined[joined.state_llm.isin(("done", "not_done")) & joined.state_dm.isin(("done", "not_done"))]
    both = int(((settled.state_llm == "done") & (settled.state_dm == "done")).sum())
    llm_only = int(((settled.state_llm == "done") & (settled.state_dm != "done")).sum())
    dm_only = int(((settled.state_llm != "done") & (settled.state_dm == "done")).sum())
    neither = len(settled) - both - llm_only - dm_only
    return {"items_compared": len(settled), "items_unsettled": len(joined) - len(settled),
            "both_done": both, "llm_done_only": llm_only, "dm_done_only": dm_only, "neither_done": neither,
            "agreement": (both + neither) / len(settled) if len(settled) else None}


def build_workup_decision_model(root, *, device: str = "auto") -> dict:
    """Stage ``workup_decision_model`` (see the module): the workup stage's checks by the note-by-note decision
    model, on the same note units and items as the LLM labels."""
    from matchminer_ai import load_default_preset
    from matchminer_ai.labeling.files import read_jsonl
    from matchminer_ai.patients.workup_notes import (
        answer_note_questions_with_decision_model,
        decision_identity,
        workup_note_decision_settings,
        workup_note_llm_settings,
    )
    from matchminer_ai.training import workup_notes as wn

    out = stage_dir(root, WORKUP_DM)
    upstream = {"workup": receipt_id(root, WORKUP)}
    config = load_default_preset()
    config.raw.setdefault("workup_note_decision_model", {})["device"] = device
    settings = workup_note_decision_settings(config)
    units_settings = workup_note_llm_settings(config)  # the LLM labels' note units, so both answer the same units
    identity = {"decision_model": decision_identity(settings), "upstream": upstream,
                "units": {k: units_settings[k] for k in ("max_note_chars", "note_overlap_chars")},
                "revision": GUIDELINES_REVISION}

    def work():
        src = stage_dir(root, WORKUP)
        data = src / "label_data"
        rows = list(read_jsonl(data / "pairs.jsonl"))
        notes = pd.read_parquet(data / "notes.parquet")
        units = wn._units_by_patient(notes[notes.patient_id.isin({r["patient_id"] for r in rows})], units_settings)
        requests, keys = [], []
        for row in rows:
            for unit in units.get(row["patient_id"], []):
                requests.append((unit, row["items"]))
                keys.append((row["patient_id"], wn._unit_key(unit)))
        scores_dir = out / "scores"
        scores_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        done_chunks = {int(p.stem.split("_")[1]) for p in _chunk_files(scores_dir)}
        chunks = range(0, len(requests), DM_CHUNK)
        log(f"Workup (decision model): {len(rows)} decision points, {len(requests)} note units "
            f"({len(done_chunks)} of {len(chunks)} chunks scored before)")
        started = time.time()
        for n, start in enumerate(chunks):
            if n in done_chunks:
                continue
            part = requests[start:start + DM_CHUNK]
            scores, _ = answer_note_questions_with_decision_model(part, config=config)
            frame = pd.DataFrame([dict(decision_id=k[0], unit=k[1], item_index=i, p_done=p)
                                  for k, ps in zip(keys[start:start + DM_CHUNK], scores) for i, p in enumerate(ps)])
            write_parquet(frame, scores_dir / f"chunk_{n:05d}.parquet")
            rate = (start + len(part)) / max(1.0, time.time() - started) * 3600
            log(f"Workup (decision model): {start + len(part)}/{len(requests)} note units, {rate:,.0f}/hour")
        scores = pd.concat([pd.read_parquet(f) for f in _chunk_files(scores_dir)], ignore_index=True)
        cut = settings["cutoffs"]
        best = scores.groupby(["decision_id", "item_index"]).p_done.agg(["max", "size"])
        yes = scores.assign(y=scores.p_done >= cut["done"], n=scores.p_done < cut["not_done"]).groupby(
            ["decision_id", "item_index"])[["y", "n"]].sum()
        llm_items = pd.read_parquet(src / "workup_items.parquet")
        states = []
        for row in rows:
            for index, item in enumerate(row["items"]):
                key = (row["patient_id"], index)
                if key in best.index:
                    p, n_units = float(best.loc[key, "max"]), int(best.loc[key, "size"])
                    state = "done" if p >= cut["done"] else "not_done" if p < cut["not_done"] else "unknown"
                    y, no = int(yes.loc[key, "y"]), int(yes.loc[key, "n"])
                else:
                    p, n_units, state, y, no = None, 0, "unknown", 0, 0
                states.append(dict(decision_id=row["patient_id"], space_trial_id=row["space_trial_id"],
                                   item_index=index, item=item["name"], note_units=n_units, yes_units=y, no_units=no,
                                   failed_units=0, state=state, max_p_done=p))
        states = pd.DataFrame(states)
        llm_points = pd.read_parquet(src / "decision_points.parquet")
        states = states.merge(llm_points[["decision_id", "patient_id", "timepoint_id", "disease", "guideline"]],
                              on="decision_id", how="left")
        write_parquet(states, out / "workup_items.parquet")
        per = states.groupby("decision_id").agg(items=("state", "size"),
                                                done=("state", lambda s: int((s == "done").sum())),
                                                not_done=("state", lambda s: int((s == "not_done").sum())),
                                                unknown=("state", lambda s: int((s == "unknown").sum())),
                                                note_units=("note_units", "max")).reset_index()
        decisions = llm_points.drop(columns=[c for c in ("items", "done", "not_done", "unknown", "note_units",
                                                         "completion") if c in llm_points])
        decisions = decisions.merge(per, on="decision_id", how="left")
        decisions["completion"] = decisions.done / decisions["items"]
        write_parquet(decisions, out / "decision_points.parquet")
        result = workup_counts(decisions, states)
        write_json(result, out / "counts.json")
        write_json(workup_agreement(llm_items, states), out / "agreement.json")
        (out / "report.md").write_text(workup_report(decisions, states, result).replace(
            "# Workup completion before treatment decisions",
            "# Workup completion before treatment decisions (decision model)", 1))
        log(f"Workup (decision model): {result}")
        return ["decision_points.parquet", "workup_items.parquet", "counts.json", "agreement.json", "report.md"], result

    return stage(root, WORKUP_DM, identity, work, upstream=upstream)


def treatment_agreement(llm: pd.DataFrame, dm: pd.DataFrame) -> dict:
    """Aggregate agreement of the decision model's verdicts with the LLM's (checks where both gave one)."""
    from matchminer_ai.matching.treatment_check import VERDICTS

    listed = ("listed", "listed_conditions_unclear", "listed_conditions_not_met")
    joined = llm[llm.checked][["timepoint_id", "verdict"]].merge(dm[dm.checked][["timepoint_id", "verdict"]],
                                                                on="timepoint_id", suffixes=("_llm", "_dm"))
    both = joined[joined.verdict_llm.notna() & joined.verdict_dm.notna()]
    concordant_llm, concordant_dm = both.verdict_llm.isin(CONCORDANT), both.verdict_dm.isin(CONCORDANT)
    return {"checks_compared": len(both),
            "verdict_agreement": float((both.verdict_llm == both.verdict_dm).mean()) if len(both) else None,
            "listed_agreement": float((both.verdict_llm.isin(listed) == both.verdict_dm.isin(listed)).mean())
            if len(both) else None,
            "concordant_agreement": float((concordant_llm == concordant_dm).mean()) if len(both) else None,
            "confusion": {v: {w: int(((both.verdict_llm == v) & (both.verdict_dm == w)).sum()) for w in VERDICTS}
                          for v in VERDICTS}}


def build_treatment_decision_model(root, *, device: str = "auto") -> dict:
    """Stage ``treatment_decision_model`` (see the module): the treatment stage's checks by MatchEval with the
    treatment-check LoRA."""
    from matchminer_ai import load_default_preset
    from matchminer_ai.matching import treatment_check_decision as tcd

    out = stage_dir(root, TREATMENT_DM)
    upstream = {"treatment": receipt_id(root, TREATMENT)}
    config = load_default_preset()
    config.raw.setdefault(tcd.SECTION, {})["device"] = device
    settings = tcd.treatment_check_settings(config)
    identity = {"decision_model": tcd.identity(settings), "upstream": upstream, "revision": GUIDELINES_REVISION}

    def work():
        from .matching import timepoint_summaries

        llm_rows = pd.read_parquet(stage_dir(root, TREATMENT) / "treatment_checks.parquet")
        rows = llm_rows.drop(columns=[c for c in ("verdict", "parse_status", "matched_options", "match_fits",
                                                  "reason") if c in llm_rows])
        spaces = read_spaces(root)
        summaries = timepoint_summaries(root).drop_duplicates("summary_key").set_index("summary_key")
        requests, ids, invalid = [], [], 0
        for r in rows[rows.checked].itertuples():
            request = {"space": spaces[r.space_trial_id], "proposal": r.proposal,
                       "patient_summary": summaries.cancer_history_summary[r.summary_key]}
            try:
                tcd.check_state(request["space"], request["proposal"], request["patient_summary"])
            except ValueError:
                invalid += 1  # left without a verdict, as in the LLM stage
                continue
            requests.append(request)
            ids.append(r.timepoint_id)
        checks_dir = out / "checks"
        checks_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        done_chunks = {int(p.stem.split("_")[1]) for p in _chunk_files(checks_dir)}
        chunks = range(0, len(requests), DM_CHUNK)
        log(f"Treatment (decision model): {len(requests)} checks ({invalid} could not be asked; "
            f"{len(done_chunks)} of {len(chunks)} chunks checked before)")
        started = time.time()
        for n, start in enumerate(chunks):
            if n in done_chunks:
                continue
            results, _ = tcd.check_proposed_treatments_with_decision_model(requests[start:start + DM_CHUNK],
                                                                           config=config)
            frame = pd.DataFrame([dict(timepoint_id=t, verdict=x["verdict"], p_too_vague=x.get("p_too_vague"),
                                       matched_options=[m["option"]["name"] for m in x["matches"]],
                                       match_fits=[m["fit"] for m in x["matches"]],
                                       match_conditions=[m["conditions"] for m in x["matches"]])
                                  for t, x in zip(ids[start:start + DM_CHUNK], results)])
            write_parquet(frame, checks_dir / f"chunk_{n:05d}.parquet")
            rate = (start + len(results)) / max(1.0, time.time() - started) * 3600
            log(f"Treatment (decision model): {start + len(results)}/{len(requests)} checked, {rate:,.0f}/hour")
        results = pd.concat([pd.read_parquet(f) for f in _chunk_files(checks_dir)], ignore_index=True) \
            if _chunk_files(checks_dir) else pd.DataFrame(columns=["timepoint_id", "verdict", "matched_options",
                                                                   "match_fits", "match_conditions", "p_too_vague"])
        by_id = results.set_index("timepoint_id")
        got = rows.timepoint_id.isin(set(by_id.index)) & rows.checked
        rows["verdict"] = [by_id.verdict[t] if g else None for t, g in zip(rows.timepoint_id, got)]
        for column in ("matched_options", "match_fits", "match_conditions"):
            rows[column] = [list(by_id[column][t]) if g else [] for t, g in zip(rows.timepoint_id, got)]
        rows["p_too_vague"] = [float(by_id.p_too_vague[t]) if g else None for t, g in zip(rows.timepoint_id, got)]
        write_parquet(rows, out / "treatment_checks.parquet")
        result = treatment_counts(rows)
        write_json(result, out / "counts.json")
        write_json(treatment_agreement(llm_rows, rows), out / "agreement.json")
        (out / "report.md").write_text(treatment_report(rows, result).replace(
            "# Treatment concordance with the matched guideline space",
            "# Treatment concordance with the matched guideline space (decision model)", 1))
        log(f"Treatment (decision model): {result}")
        return ["treatment_checks.parquet", "counts.json", "agreement.json", "report.md"], result

    return stage(root, TREATMENT_DM, identity, work, upstream=upstream)
