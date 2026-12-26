"""Patients and matching: the patient corpus, both matching directions and their PDF and CSV downloads,
decision-model scoring and the LLM checks (the GoodOption check, and the LLM decision checks: the LLM alternative to
the decision model's scores)."""
from __future__ import annotations

import time
from typing import Annotated, Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ..core.errors import InputError
from ..guidelines.settings import LLM_DECISIONS_TASK
from ..llm import Connection
from ..llm_decisions import MAX_PAIRS
from ..state import DashState
from .common import cohort_detail, cohort_row, owner, type_labels

DIRECTIONS = ("patients_for_cohort", "trials_for_patient")


class PatientsForCohort(BaseModel):
    cohort_id: str
    k: int | None = None
    cancer_type: str = ""
    sex: str = ""
    #: Only patients the mode's extraction record store holds (for criteria screening on their records).
    with_records: bool = False


class TrialsForPatient(BaseModel):
    patient_id: str | None = None
    summary: str | None = Field(default=None, max_length=100_000)  # an entered cancer summary (embedded with the round's encoder)
    boilerplate: str | None = Field(default=None, max_length=100_000)  # its common-exclusion evidence ("Other relevant history")
    k: int | None = None
    scope: str = "dashboard"  # "dashboard": the cohorts the dashboards show; "all": both versions of every trial
    per_trial: bool = True
    # Only the cohorts with slots available on Trial management, each matched on its own criteria: a subcohort or an
    # original cohort with slots is searched as itself, not as its merged cohort, and a trial can appear once per
    # such cohort (user, 2026-11-23: "break the merge"; off by default, when the dashboard's cohorts are searched).
    open_slots_only: bool = False


class ScoreRequest(BaseModel):
    direction: str
    query_id: str
    target_ids: list[str] = Field(default_factory=list)


class PairRequest(BaseModel):
    patient_id: str
    cohort_id: str


class LLMCheckRequest(BaseModel):
    patient_id: str
    trial_id: str | None = None  # the GoodOption check
    rerun: bool = False


class LLMPairsRequest(BaseModel):
    """The LLM decision checks of a search's pairs: the query (a cohort or a patient) and its results."""
    direction: str
    query_id: str
    target_ids: list[str] = Field(default_factory=list, max_length=MAX_PAIRS)
    families: list[Literal["match", "boilerplate"]] = Field(default_factory=lambda: ["match", "boilerplate"],
                                                            min_length=1, max_length=2)
    rerun: bool = False
    #: A run of more than LARGE_RUN requests needs the user's confirmation (the page shows the estimate first).
    confirm: bool = False


# Downloads of a search's results (results_export): the browser posts the rows it shows, in its order, and what only
# it knows (the scorer, the requirements and filters checked, the counts, the records screen's outcome); every text
# comes from the app's own state.

Label = Annotated[str, StringConstraints(max_length=200)]
MAX_EXPORT_ROWS = 500  # the searches' max_k


class ExportRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=300)
    cosine: float | None = None


class ExportRequirements(BaseModel):
    """The match requirements checked (match-requirements.tsx)."""
    model_config = ConfigDict(extra="forbid")
    reasonableness: bool = False
    boilerplate: bool = False
    cancer_type: bool = False
    burden: bool = False
    treatment_history: bool = False
    biomarker: bool = False


class ExportCounts(BaseModel):
    model_config = ConfigDict(extra="forbid")
    retrieved: int = Field(default=0, ge=0)  # rows the search returned
    searched: int = Field(default=0, ge=0)  # patients or cohorts it searched
    hidden: int = Field(default=0, ge=0)  # not meeting the match requirements
    unscored: int = Field(default=0, ge=0)  # not scored yet


class ExportBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["pdf", "csv"] = "pdf"
    rows: list[ExportRow] = Field(min_length=1, max_length=MAX_EXPORT_ROWS)
    scorer: Literal["model", "llm"] = "model"
    requirements: ExportRequirements = Field(default_factory=ExportRequirements)
    filters: list[Label] = Field(default_factory=list, max_length=50)
    counts: ExportCounts = Field(default_factory=ExportCounts)


class RecordsOutcome(BaseModel):
    """One patient's records screen: line numbers and counts only."""
    model_config = ConfigDict(extra="forbid")
    checked: int = Field(default=0, ge=0)
    lines: int = Field(default=0, ge=0)
    failed: list[int] = Field(default_factory=list, max_length=1000)


class RecordsScreen(BaseModel):
    model_config = ConfigDict(extra="forbid")
    engine: Label = ""
    store: Label = ""
    #: The screened patients with records (a patient shown but absent had none).
    patients: dict[str, RecordsOutcome] = Field(default_factory=dict, max_length=MAX_EXPORT_ROWS)


class PatientsExport(ExportBody):
    cohort_id: str = Field(min_length=1, max_length=300)
    records: RecordsScreen | None = None


class NewTreatmentIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: bool | None = None
    text: str = Field(default="", max_length=5000)
    as_of: str | None = Field(default=None, max_length=40)


class TrialsExport(ExportBody):
    patient_id: str = Field(min_length=1, max_length=300)
    open_slots_only: bool = False
    #: An entered summary's New treatment reasonable section (only the browser has it); ignored for corpus patients.
    new_treatment: NewTreatmentIn | None = None


class LLMCriteriaRequest(BaseModel):
    patient_id: str
    cohort_id: str
    rerun: bool = False
    confirm: bool = False
    #: Only the session's cached answer and an estimate of the run (no model calls).
    lookup: bool = False


def router(state: DashState) -> APIRouter:
    api = APIRouter()

    @api.get("/api/patients")
    def patients(q: str = "", cancer_type: str = "", sex: str = "", records: bool = False, offset: int = 0,
                 limit: int = 50):
        """``records``: only patients the mode's extraction store holds. Each row says whether it has stored records."""
        mask = state.patient_mask(cancer_type, "", "")
        if records:
            held = state.records_mask()
            mask = held if mask is None else mask & held
        out = state.corpus.search_patients(q, "", sex, max(0, offset), max(1, min(limit, 500)), mask, "text")
        stored = state.guidelines.records.patient_ids()
        out["rows"] = [{**state.patient_summary(r["id"]), "has_records": r["id"] in stored} for r in out["rows"]]
        out["with_records"] = len(stored)
        return out

    @api.get("/api/patients/{pid}")
    def patient(pid: str):
        entity = state.patient_entity(pid)
        return {**state.patient_summary(pid), "key": entity["key"], "boilerplate": entity["boilerplate"],
                "new_treatment": entity.get("new_treatment"),
                "cancer_type_labels": type_labels(state.patient_summary(pid).get("cancer_types") or [])}

    @api.get("/api/patients/{pid}/notes")
    def patient_notes(pid: str):
        entity = state.patient_entity(pid)
        if entity["custom"]:
            return {"state": "none", "notes": [], "message": "An entered summary has no notes."}
        current = state.notes.ensure()
        if current != "ready":
            return {"state": current, "notes": [], "message": state.notes.error or "Indexing the notes (about 30 s, once)."}
        return {"state": "ready", "notes": state.notes.notes(pid)}

    def require_round():
        if state.vectors is None:
            raise HTTPException(503, "no valid TrialSpace round")

    def require_patients():
        require_round()
        if state.patient_vectors is None:
            raise HTTPException(503, state.patients_error or "no patient vectors")

    @api.post("/api/match/patients-for-cohort")
    def patients_for_cohort(request: PatientsForCohort):
        require_patients()
        started = time.monotonic()
        with state.round_lock:
            cohort = state.cohort(request.cohort_id)  # its current criteria (edits, originals, subcohorts)
            vector = state.cohort_vectors.vector(cohort["key"])
            if vector is None:
                job = state.embed_cohorts([cohort["key"]])
                return JSONResponse({"error": "This cohort's TrialSpace vector is still being made; try again shortly.",
                                     "pending": True, "job": job.describe(False) if job else None}, status_code=409)
            k = max(1, min(int(request.k or state.settings.default_k), state.settings.max_k))
            mask = state.patient_mask(request.cancer_type, request.sex, "")
            if request.with_records:
                held = state.records_mask()
                mask = held if mask is None else mask & held
            hits = state.patient_vectors.search(vector, "patients", k, mask)
            searched = len(state.corpus.patients) if mask is None else int(mask.sum())
        rows = [{"rank": rank, "patient": state.patient_summary(state.corpus.patients[i]["id"]), "cosine": round(c, 5)}
                for rank, (i, c) in enumerate(hits, 1)]
        pairs = [state.pair(r["patient"]["id"], cohort["id"]) for r in rows]
        for row, cached in zip(rows, state.decisions.cached_scores(pairs)):
            row["scores"] = cached
        return {"direction": "patients_for_cohort", "query": cohort_detail(state, cohort), "k": k, "searched": searched,
                "of": len(state.corpus.patients), "round": state.round.number,
                "search_ms": round((time.monotonic() - started) * 1000, 1), "results": rows}

    @api.post("/api/match/trials-for-patient")
    def trials_for_patient(request: TrialsForPatient):
        require_round()
        from matchminer_ai.matching.retrieval import stable_top_k

        started = time.monotonic()
        with state.round_lock:
            if request.patient_id:
                require_patients()
                entity = state.patient_entity(request.patient_id)
            elif request.summary and request.summary.strip():
                entity = state.add_custom_patient(request.summary, request.boilerplate or "")
            else:
                raise ValueError("choose a patient or enter a cancer summary")
            store = state.store
            scope = [c["id"] for c in store["cohorts"].values() if request.scope == "all" or c["primary"]]
            open_slots = state.management.open_slots()
            own = {u["id"]: u for units in open_slots.values() for u in units}
            if request.open_slots_only:
                scope = [unit_id for unit_id in own if state.management.effective(unit_id) is not None]
                if not scope:
                    return {"direction": "trials_for_patient",
                            "patient": {**state.patient_summary(entity["id"]), "key": entity["key"],
                                        "boilerplate": entity["boilerplate"]},
                            "k": 0, "searched": 0, "of": 0, "round": state.round.number, "search_ms": 0.0,
                            "open_slots_only": True, "results": []}
            ids, matrix = state.cohort_matrix(scope)
            unembedded = len(scope) - len(ids)
            if unembedded and request.open_slots_only:
                state.embed_cohorts()  # cohorts given slots before their criteria had a vector
            if not ids:
                raise HTTPException(409, "The trial cohorts' TrialSpace vectors are still being made; try again shortly.")
            scores = (matrix @ np.asarray(state.patient_vector(entity), dtype=np.float32)).astype(np.float64)
        k = max(1, min(int(request.k or state.settings.default_k), state.settings.max_k))
        per_trial = request.per_trial and not request.open_slots_only
        order, seen = [], set()
        for i in stable_top_k(scores, len(ids)):
            trial_id = (store["cohorts"].get(ids[i]) or state.cohort(ids[i]))["trial_id"]
            if per_trial and trial_id in seen:
                continue
            seen.add(trial_id)
            order.append(i)
            if len(order) == k:
                break
        rows = [{"rank": rank, "cohort": cohort_row(state, state.cohort(ids[i])), "cosine": round(float(scores[i]), 5),
                 "open_slots": [own[ids[i]]] if request.open_slots_only else open_slots.get(ids[i], [])}
                for rank, i in enumerate(order, 1)]
        pairs = [state.pair(entity["id"], r["cohort"]["cohort_id"]) for r in rows]
        for row, cached in zip(rows, state.decisions.cached_scores(pairs)):
            row["scores"] = cached
        return {"direction": "trials_for_patient", "patient": {**state.patient_summary(entity["id"]), "key": entity["key"],
                                                                "boilerplate": entity["boilerplate"]},
                "k": k, "searched": len(ids), "of": len(scope), "round": state.round.number,
                "search_ms": round((time.monotonic() - started) * 1000, 1),
                "open_slots_only": request.open_slots_only,
                "unembedded": unembedded if request.open_slots_only else 0, "results": rows}

    # Downloads of the results the page shows (results_export): no state per search, so each row is gathered again
    # from its IDs, scores from the decision model's cache or the session's LLM answers (no model calls). Nothing
    # is kept or logged.

    def decision_label() -> str:
        d = state.decisions
        if d.local:
            return f"MatchMiner-AI decision model: {d.why}, fingerprint {str(d.fingerprint)[:12]}"
        return f"MatchMiner-AI decision model: {d.model}{f' @ {d.revision[:8]}' if d.revision else ''}"

    def export_scores(body: ExportBody, pairs: list, request: Request):
        """(decision-model scores, LLM answers, the scorer's label) for the rows, one list per scorer."""
        if body.scorer == "llm":
            chosen = connection(request, LLM_DECISIONS_TASK)
            found = state.llm_decisions.lookup(owner(request), pairs, ("match", "boilerplate"), chosen)
            return [None] * len(pairs), found, f"LLM: {chosen.label}"
        return state.decisions.cached_scores(pairs), [None] * len(pairs), decision_label()

    def export_context(body: ExportBody, scorer_label: str) -> dict:
        from ..pipeline import branding
        from ..results_export import DEFAULT_BANNER

        if len(body.rows) > state.settings.max_k:
            raise InputError(f"download at most {state.settings.max_k} results at a time")
        real = state.settings.real
        site = branding(real)
        return {"real": real, "banner": (site["confidentiality"] or DEFAULT_BANNER) if real else "",
                "generated_at": time.time(), "scorer": body.scorer, "scorer_label": scorer_label,
                "requirements": body.requirements.model_dump(), "filters": list(body.filters),
                "counts": body.counts.model_dump(), "pi_label": site["pi_label"]}

    def export_response(kind: str, body: ExportBody, context: dict) -> Response:
        from .. import results_export

        build = getattr(results_export, f"{kind}_{body.format}")
        name = results_export.file_name(kind, context, body.format)
        return Response(build(context), media_type="application/pdf" if body.format == "pdf" else "text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @api.post("/api/export/patients-for-cohort")
    def export_patients(body: PatientsExport, request: Request):
        """Find patients' results as a PDF or a CSV, one row per patient shown."""
        cohort = state.cohort(body.cohort_id)
        pairs = [state.pair(row.id, cohort["id"]) for row in body.rows]  # an unknown ID: 404
        scores, answers, label = export_scores(body, pairs, request)
        lines = {item["number"]: item for item in cohort["items"]}
        screen = body.records
        rows = []
        for row, pair_scores, llm in zip(body.rows, scores, answers):
            entity = state.patient_entity(row.id)
            records = None
            if screen is not None:
                found = screen.patients.get(row.id)
                records = {"held": False} if found is None else {
                    "held": True, "checked": found.checked, "lines": found.lines,
                    "failed": [{"number": n, "text": lines[n]["text"]} for n in found.failed if n in lines]}
            rows.append({**state.patient_summary(row.id), "similarity": row.cosine, "scores": pair_scores, "llm": llm,
                         "records": records, "key": entity["key"], "boilerplate": entity["boilerplate"],
                         "new_treatment": entity.get("new_treatment")})
        context = {**export_context(body, label), "noun": "patients" if state.settings.real else "synthetic patients",
                   "cohort": cohort_detail(state, cohort), "rows": rows,
                   "records": {"engine": screen.engine, "store": screen.store} if screen is not None else None}
        return export_response("patients", body, context)

    @api.post("/api/export/trials-for-patient")
    def export_trials(body: TrialsExport, request: Request):
        """Patient-centric Trials' results as a PDF or a CSV, one row per trial cohort shown."""
        entity = state.patient_entity(body.patient_id)
        cohorts = [state.cohort(row.id) for row in body.rows]
        pairs = [state.pair(entity["id"], cohort["id"]) for cohort in cohorts]
        scores, answers, label = export_scores(body, pairs, request)
        open_slots = state.management.open_slots()
        own = {u["id"]: u for units in open_slots.values() for u in units}
        rows = [{"cohort": cohort_row(state, cohort), "similarity": row.cosine, "scores": pair_scores, "llm": llm,
                 "open_slots": ([own[cohort["id"]]] if cohort["id"] in own else []) if body.open_slots_only
                 else open_slots.get(cohort["id"], [])}
                for row, cohort, pair_scores, llm in zip(body.rows, cohorts, scores, answers)]
        entered = body.new_treatment
        new_treatment = (entity.get("new_treatment") if not entity["custom"]
                         else entered.model_dump() if entered is not None and entered.text.strip() else None)
        patient = {**state.patient_summary(entity["id"]), "key": entity["key"], "boilerplate": entity["boilerplate"],
                   "new_treatment": new_treatment}
        context = {**export_context(body, label), "noun": "cohorts", "patient": patient, "rows": rows}
        return export_response("trials", body, context)

    def search_pairs(direction: str, query_id: str, target_ids: list[str], limit: int):
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}")
        if not target_ids:
            raise ValueError("give target_ids")
        if len(target_ids) > limit:
            raise ValueError(f"score at most {limit} pairs at a time")
        if direction == "patients_for_cohort":
            return [state.pair(t, query_id) for t in target_ids]
        return [state.pair(query_id, t) for t in target_ids]

    @api.post("/api/score")
    def score(request: ScoreRequest):
        pairs = search_pairs(request.direction, request.query_id, request.target_ids, state.settings.max_score_n)
        job = state.jobs.submit("score", f"{len(pairs)} pairs",
                                lambda progress: {"scores": state.decisions.score(pairs, ("match", "boilerplate"), progress)},
                                device=state.decisions.device)
        return {"job": job.describe(with_result=False)}

    @api.post("/api/criteria")
    def criteria(request: PairRequest):
        pair = state.pair(request.patient_id, request.cohort_id)
        if not pair.items:
            raise ValueError("this cohort has no tagged criteria")
        job = state.jobs.submit("criteria", f"{request.patient_id} x {request.cohort_id}",
                                lambda progress: state.decisions.criteria(pair, progress), device=state.decisions.device)
        return {"job": job.describe(with_result=False)}

    # LLM checks (the configured endpoint)

    def connection(request: Request, task: str) -> Connection:
        """The session's connection for the check (Data and Models)."""
        return Connection.for_task(state.guidelines.task_settings(owner(request), task))

    def guideline_check(request: Request, task: str, what: str) -> dict:
        """Whether the session's connection for a guideline check's LLM option (the note-by-note LLM workup check,
        the treatment check) can send now; the toggle beside the decision model's option shows why not."""
        from ..treatment_check import unavailable

        chosen = connection(request, task)
        reason = unavailable(chosen, what)
        return {"available": reason is None, "reason": reason, "connection": chosen.describe()}

    @api.get("/api/llm")
    def llm(request: Request):
        return {**state.llm.describe({"good_option": connection(request, "good_option")}),
                "decisions": state.llm_decisions.describe(connection(request, LLM_DECISIONS_TASK), owner(request)),
                # "Checks with: MatchEval + adapter | LLM" (Patient-centric Guidelines, Guideline concordance
                # reporting): the LLM side's connections.
                "guideline_checks": {
                    "workup": guideline_check(request, "workup", "the guideline concordance checks"),
                    "treatment_check": guideline_check(request, "treatment_check", "the guideline treatment check")}}

    @api.post("/api/good-option")
    def good_option(body: LLMCheckRequest, request: Request):
        if not body.trial_id:
            raise ValueError("give trial_id")
        trial = state.trial(body.trial_id)
        entity = state.patient_entity(body.patient_id)
        return state.llm.good_option({"id": entity["id"], "key": entity["key"]}, trial["id"], trial.get("drugs") or [],
                                     body.rerun, connection=connection(request, "good_option"))

    # LLM decision checks: the LLM alternative to the decision model (its answers stay in the session's memory)

    @api.post("/api/llm-decisions/lookup")
    def llm_lookup(body: LLMPairsRequest, request: Request):
        """The session's LLM answers for a search's pairs, and what asking for the rest would send (no model calls)."""
        chosen = connection(request, LLM_DECISIONS_TASK)
        pairs = search_pairs(body.direction, body.query_id, body.target_ids, MAX_PAIRS)
        return {"results": state.llm_decisions.lookup(owner(request), pairs, body.families, chosen),
                "estimate": state.llm_decisions.estimate(owner(request), pairs, body.families, chosen,
                                                         fresh=body.rerun)}

    @api.post("/api/llm-decisions/score")
    def llm_score(body: LLMPairsRequest, request: Request):
        """Ask the LLM about a search's pairs (a session job), or return the session's answers when it has them."""
        session, chosen = owner(request), connection(request, LLM_DECISIONS_TASK)
        decisions = state.llm_decisions
        decisions.require(chosen)
        pairs = search_pairs(body.direction, body.query_id, body.target_ids, MAX_PAIRS)
        estimate = decisions.estimate(session, pairs, body.families, chosen, fresh=body.rerun)
        if not estimate["requests"]:
            return {"results": decisions.lookup(session, pairs, body.families, chosen), "estimate": estimate}
        decisions.check_size(estimate, body.confirm)
        return {**decisions.start(session, f"LLM decision checks: {len(pairs)} pairs", lambda progress: {
            "results": decisions.score(session, pairs, body.families, chosen, progress, rerun=body.rerun)}),
            "estimate": estimate}

    @api.post("/api/llm-decisions/criteria")
    def llm_criteria(body: LLMCriteriaRequest, request: Request):
        """The LLM's per-criterion check of a patient and a cohort: the session's answer, else a session job."""
        session, chosen = owner(request), connection(request, LLM_DECISIONS_TASK)
        decisions = state.llm_decisions
        pair = state.pair(body.patient_id, state.cohort(body.cohort_id)["id"])
        if not pair.items:
            raise InputError("this cohort has no tagged criteria (per-criterion checks need them)")
        cached = None if body.rerun else decisions.criteria_cached(session, pair, chosen)
        estimate = decisions.estimate(session, [pair], ("criteria",), chosen, fresh=body.rerun)
        if cached or body.lookup:
            return {"result": cached, "estimate": estimate}
        decisions.require(chosen)
        decisions.check_size(estimate, body.confirm)
        return {**decisions.start(session, f"LLM criteria check {pair.patient_id} x {pair.cohort_id}",
                                  lambda progress: decisions.criteria(session, pair, chosen, progress)),
                "estimate": estimate}

    @api.get("/api/llm-decisions/answers/{key}")
    def llm_answer(key: str, request: Request):
        """One of the session's LLM answers in full (parsed answer, raw output, reasoning)."""
        found = state.llm_decisions.answer(owner(request), key)
        if found is None:
            raise HTTPException(404, "This answer has expired or belongs to another browser session.")
        return found

    return api
