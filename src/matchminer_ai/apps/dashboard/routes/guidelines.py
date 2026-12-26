"""The Patient tab's notes and guideline workup, and the model connections of every LLM task.

- ``/api/patient/*``: a session's patient notes (upload, synthetic examples in synthetic mode), summarization and
  the saved workspace.
- ``/api/guidelines/*``: the guideline library (per guideline source: ``dashboard.guideline_corpora``),
  guideline-space retrieval for a summary in one source, and workup reviews (with extraction-cost and note-by-note
  request estimates that make no model calls; a source without recommended workup, such as DFCI Pathways, has none
  to review).
- ``/api/guidelines/treatment-check``: is a proposed treatment one of a retrieved space's treatment options
  (``apps.dashboard.treatment_check``): ``method`` ``llm`` (the default) is a job of the session's LLM jobs on the
  ``treatment_check`` connection; ``decision_model`` is MatchEval with its treatment-check adapter, a job of the
  guideline checks on the app's decision-model device (no LLM).
- ``/api/models*``: the session's connection per LLM task (``guidelines.settings.LLM_TASKS``) and connection
  checks. Vertex, Claude and OpenRouter destinations are built on the server, never from browser input; Claude
  through the Databricks gateway serves every task (since 2026-11-21). With ``--local-server-only`` both refuse
  every connection but the app's ready local model server (and OpenRouter with ``--allow-openrouter``;
  ``GuidelineState.refusal``).
- ``/api/models/openrouter-key``: a session's own OpenRouter key (synthetic mode only), kept in the app's memory;
  no response ever contains it (``GuidelineState.set_openrouter_key``).

Long work runs as session jobs (``guidelines.state.GuidelineState.jobs``) polled through ``/api/jobs/{id}``.
"""
from __future__ import annotations

import asyncio
import os
from typing import Literal

import httpx
from fastapi import APIRouter, File, Query, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from matchminer_ai.llm import connections, openrouter

from ..core.errors import InputError
from ..guidelines.services import NO_WORKUP, mark_workup, parse_upload, synthetic_notes
from ..guidelines.settings import (
    CLAUDE_BACKENDS, CLAUDE_ENDPOINT_NAME, VERTEX_BACKENDS, VERTEX_LABELS, claude_backends,
    databricks_profile, normalize_endpoint, vertex_profiles, vertex_project,
)
from ..guidelines.state import GuidelineState
from ..llm_decisions import search_connection
from .common import owner as session_owner

LLMBackend = Literal["local", "gemini4_vertex", "gemini_vertex", "gemma_vertex", "claude_databricks", "openrouter"]
LLMTask = Literal["summarize", "workup", "workup_sql", "workup_full_backup", "workup_agent_backup", "good_option",
                  "llm_decisions", "assistant", "criteria_labels", "treatment_check"]
EXTRACTION_METHODS = {"extractions", "extraction_sql"}


def claude_endpoint_name(value):
    if not CLAUDE_ENDPOINT_NAME.fullmatch(value or ""):
        raise ValueError("Enter the full three-part Databricks endpoint name, such as "
                         "ai_gateway_model_services_prod.<team>_<project>.<team>_<project>-claude-sonnet-5-5.")
    return value


class LLMSettings(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    llm_backend: LLMBackend = "local"
    endpoint: str = Field(min_length=1, max_length=2048)
    model: str = Field(min_length=1, max_length=512)
    tokenizer: str = Field(default="", max_length=512)
    task: LLMTask | None = None
    apply_to_all: bool = False
    reasoning: bool = False
    backup_enabled: bool = False
    failure_threshold: int = Field(default=3, ge=1, le=10)

    @model_validator(mode="after")
    def backup_task(self):
        if self.apply_to_all and self.task is None:
            raise ValueError("Choose a source task when applying a model to all tasks.")
        if self.backup_enabled and self.task not in {"workup_full_backup", "workup_agent_backup"}:
            raise ValueError("Enable backup only for a concordance backup task.")
        if self.llm_backend in CLAUDE_BACKENDS:
            claude_endpoint_name(self.model)
        if self.llm_backend == "openrouter":
            openrouter.valid_model(self.model)
        return self

    @field_validator("endpoint")
    @classmethod
    def endpoint_url(cls, value):
        return normalize_endpoint(value)


class EndpointCheck(BaseModel):
    task: LLMTask | None = None
    llm_backend: LLMBackend | None = None
    endpoint: str | None = Field(default=None, max_length=2048)
    model: str | None = Field(default=None, max_length=512)

    @field_validator("endpoint")
    @classmethod
    def endpoint_url(cls, value):
        return normalize_endpoint(value) if value is not None else None


class Note(BaseModel):
    note_text: str = Field(min_length=1, max_length=2_000_000)
    note_date: str | None = None
    note_type: str | None = Field(default=None, max_length=1000)


class NotesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=2_000_000)
    notes: list[Note] | None = Field(default=None, max_length=5000)


class SearchRequest(BaseModel):
    summary: str = Field(min_length=1, max_length=100_000)
    # The guideline source (``/api/guidelines/catalogs``' corpora); None: the default (the first).
    corpus: str | None = Field(default=None, max_length=64)
    # Catalog ids of that source; empty: all of its catalogs.
    catalogs: list[str] = Field(default_factory=list, max_length=100)
    top_n: int = Field(default=3, ge=1, le=20)
    candidate_k: int = Field(default=10, ge=1, le=100)
    # Who ranks TrialSpace's candidates: the decision model, or the LLM decision checks' connection.
    scorer: Literal["decision_model", "llm"] = "decision_model"
    confirm: bool = False  # the user confirmed a large LLM run's estimate

    @model_validator(mode="after")
    def check(self):
        if not self.summary.strip() or self.candidate_k < self.top_n:
            raise ValueError("Supply a summary and candidate_k >= top_n")
        return self


class WorkupRequest(NotesRequest):
    retrieval_job_id: str = Field(min_length=1, max_length=100)
    space_index: int = Field(ge=0, le=19)
    # extractions: compiled extraction queries; extraction_sql: the SQL agent's queries; decision_model: the base d1-2B
    # decision model on the app's device (no LLM); note_llm: the LLM asked about each item in each note (the guideline
    # concordance connection); note_decision_model: the note-by-note decision model on the app's device (no LLM).
    method: Literal["full_notes", "agentic", "extractions", "extraction_sql", "decision_model", "note_llm",
                    "note_decision_model"] = "full_notes"
    # Extraction methods only: extract each note, or also build a patient-level record.
    extraction_levels: Literal["document", "document_and_patient"] = "document"
    # Extraction methods only: the corpus patient whose notes these are, so the mode's extraction store's records
    # serve the review.
    patient_id: str | None = Field(default=None, max_length=200)


class ExtractionCostRequest(NotesRequest):
    retrieval_job_id: str = Field(min_length=1, max_length=100)
    space_index: int = Field(ge=0, le=19)
    extraction_levels: Literal["document", "document_and_patient"] = "document"
    method: Literal["extractions", "extraction_sql"] = "extractions"
    patient_id: str | None = Field(default=None, max_length=200)


class NoteCostRequest(NotesRequest):
    retrieval_job_id: str = Field(min_length=1, max_length=100)
    space_index: int = Field(ge=0, le=19)


class TreatmentCheckRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    retrieval_job_id: str = Field(min_length=1, max_length=100)
    space_index: int = Field(ge=0, le=19)
    proposal: str = Field(min_length=1, max_length=2000)
    # llm: the session's treatment_check connection; decision_model: MatchEval with its treatment-check adapter on the
    # app's decision-model device (no LLM). The dashboard always sends the session's choice.
    method: Literal["llm", "decision_model"] = "llm"


def router(g: GuidelineState) -> APIRouter:
    api = APIRouter()
    settings, jobs, corpora = g.settings, g.jobs, g.corpora

    def submit(owner, kind, label, run, restore=None):
        job = jobs.submit(kind, label, run, owner=owner, restore=restore, device=settings.device)
        return {"job": job.describe(with_result=False)}

    def finished(owner, job_id, kind):
        job = jobs.get(job_id, owner) if job_id else None
        return job if job is not None and job.kind == kind and job.status == "done" else None

    # ------------------------------------------------------------------ model connections

    @api.get("/api/models")
    def models(request: Request):
        owner = session_owner(request)
        return g.config_view(g.current_settings(owner), owner)

    @api.post("/api/models")
    def update_models(body: LLMSettings, request: Request):
        values = body.model_dump(exclude={"task", "apply_to_all"})
        values["tokenizer"] = body.tokenizer or body.model
        if body.llm_backend in VERTEX_BACKENDS:
            # The Google destination is built on the server; ADC never goes to a browser-supplied endpoint.
            values.update(vertex_profiles()[body.llm_backend])
        elif body.llm_backend in CLAUDE_BACKENDS:
            # The same for Databricks tokens: the server fixes the gateway URL; the browser picks only the
            # gateway's endpoint name.
            profile = claude_backends()[body.llm_backend]
            values.update(endpoint=profile["endpoint"], tokenizer=profile["tokenizer"])
        elif body.llm_backend == "openrouter":
            # The server fixes OpenRouter's endpoint; the session's key goes nowhere else.
            values.update(endpoint=openrouter.ENDPOINT,
                          tokenizer=body.tokenizer or openrouter.model_settings(body.model)["tokenizer"])
        owner = session_owner(request)
        updated = g.update(owner, values, task=body.task, apply_to_all=body.apply_to_all)
        return g.config_view(updated, owner)

    @api.post("/api/models/check")
    async def check_model(body: EndpointCheck, request: Request):
        selected = g.current_settings(session_owner(request))
        if body.task:
            selected = selected.for_task(body.task)
        backend = body.llm_backend or selected.llm_backend
        # --local-server-only: no request goes to any endpoint but the app's own local server.
        reason = g.refusal({"llm_backend": backend, "endpoint": body.endpoint or selected.endpoint,
                            "model": body.model if body.model is not None else selected.model})
        if reason:
            raise InputError(reason)
        if backend == "openrouter":
            model = body.model if body.model is not None else selected.model
            try:
                model = openrouter.valid_model(model)
            except ValueError as exc:
                return {"available": False, "endpoint": openrouter.ENDPOINT, "models": [], "model": None,
                        "error": str(exc)}
            # The key's own record and the public model list; no prompt. Errors are fixed texts.
            result = await asyncio.to_thread(openrouter.check, selected.api_key_ref, model)
            return {"available": result["available"], "endpoint": openrouter.ENDPOINT,
                    "models": [model] if result["available"] else [],
                    "model": model if result["available"] else None, "error": result["error"]}
        if backend in CLAUDE_BACKENDS:
            from matchminer_ai.llm.anthropic_messages import check_gateway

            profile = claude_backends()[backend]
            model = body.model if body.model is not None else selected.model
            try:
                claude_endpoint_name(model)
            except ValueError as exc:
                return {"available": False, "endpoint": profile["endpoint"], "models": [], "model": None,
                        "error": str(exc)}
            # A short request with no patient data; errors are fixed texts.
            result = await asyncio.to_thread(check_gateway, profile["endpoint"], model, profile=databricks_profile(),
                                             timeout=60)
            return {"available": result["available"], "endpoint": profile["endpoint"],
                    "models": [model] if result["available"] else [],
                    "model": model if result["available"] else None, "error": result["error"]}
        if backend in VERTEX_BACKENDS:
            profile = vertex_profiles()[backend]
            missing = connections.vertex_credentials_error()  # reported at once, not waited on
            if missing:
                return {"available": False, "endpoint": profile["endpoint"], "models": [], "model": None,
                        "error": missing}
            available = await connections.vertex_available(backend, timeout=30)
            return {"available": available, "endpoint": profile["endpoint"],
                    "models": [profile["model"]] if available else [],
                    "model": profile["model"] if available else None,
                    "error": None if available else
                    f"Could not connect to {VERTEX_LABELS[backend]}. Check this server's Google Application Default "
                    f"Credentials and model access in project {vertex_project()}."}
        endpoint = body.endpoint or selected.endpoint
        model = body.model if body.model is not None else selected.model
        try:
            names = [m["id"] for m in await connections.served_models(endpoint, timeout=10,
                                                                      api_key=os.environ.get("OPENAI_API_KEY"))]
            return {"available": model in names, "models": names, "endpoint": endpoint,
                    "model": model if model in names else next(iter(names), None),
                    "error": None if names else "The endpoint returned no served models."}
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return {"available": False, "models": [], "endpoint": endpoint, "model": None,
                    "error": "Could not read the endpoint's model list. Check the address and server."}

    @api.post("/api/models/openrouter-key")
    async def set_openrouter_key(request: Request):
        # Read by hand: a validation error would echo the body (the key) back.
        try:
            payload = await request.json()
        except ValueError:
            payload = None
        key = payload.get("key") if isinstance(payload, dict) else None
        if not isinstance(key, str):
            raise InputError(openrouter.BAD_KEY)
        owner = session_owner(request)
        g.set_openrouter_key(owner, key)  # fixed texts only
        return g.config_view(g.current_settings(owner), owner)

    @api.delete("/api/models/openrouter-key")
    def forget_openrouter_key(request: Request):
        owner = session_owner(request)
        g.forget_openrouter_key(owner)
        return g.config_view(g.current_settings(owner), owner)

    # ------------------------------------------------------------------ the patient's notes

    @api.get("/api/patient/synthetic-notes")
    def example_notes(source: str = "demo"):
        try:
            return synthetic_notes(settings, source)
        except InputError:
            raise
        except Exception:
            raise InputError("Could not load the synthetic CSV. Check the sample path or HF connection.") from None

    @api.post("/api/patient/upload")
    async def upload(file: UploadFile = File(...)):
        data = await file.read(settings.max_upload + 1)
        await file.close()
        if len(data) > settings.max_upload:
            raise InputError(f"File exceeds the {settings.max_upload // 1024**2} MB upload limit.")
        if not data:
            raise InputError("The uploaded file is empty.")
        try:
            # A PDF may need OCR: off the event loop.
            result = await asyncio.to_thread(parse_upload, file.filename or "", data)
        except InputError:
            raise
        except Exception:
            raise InputError("This file could not be read. Check its format and try again.") from None
        if len(result["text"]) > 2_000_000:
            raise InputError("Extracted notes exceed the 2 million character limit. Split the record.")
        return result

    def source_notes(body):
        if not body.text.strip():
            raise InputError("Enter patient notes first.")
        notes = ([n.model_dump(exclude={"note_type"} if n.note_type is None else set()) for n in body.notes]
                 if body.notes else None)
        if notes and sum(len(n["note_text"]) for n in notes) > 2_000_000:
            raise InputError("Too much note text.")
        return notes

    @api.post("/api/patient/summarize", status_code=202)
    def summarize(body: NotesRequest, request: Request):
        owner = session_owner(request)
        notes = source_notes(body)
        worker = g.patient_inference(owner, "summarize")

        def summary_job(progress):
            result = worker.summarize(body.text, notes, progress)
            result.update(notes_input={"text": body.text, "notes": notes})
            return result

        return submit(owner, "summarize", "patient summary", summary_job,
                      restore={"notes_input": {"text": body.text, "notes": notes}})

    @api.get("/api/patient/session")
    def workspace(request: Request):
        latest = jobs.latest(session_owner(request), exclude_prefix="population-")
        return {"job": latest.describe() if latest else None}

    @api.delete("/api/patient/session", status_code=204)
    def clear(request: Request):
        g.clear(session_owner(request))
        return Response(status_code=204)

    # ------------------------------------------------------------------ guideline spaces and workup

    @api.get("/api/guidelines/catalogs")
    def library(refresh: bool = False, corpus: str | None = Query(default=None, max_length=64),
                workup: bool = False):
        """One guideline source's catalogs (``corpus``; none: the default) and every source the app offers
        (``corpora``). ``workup``: only sources and catalogs with recommended workup, and by default the first such
        source (Guideline concordance reporting)."""
        chosen = corpora.get(corpus, workup=workup)
        rows = [row for row in chosen.list(refresh) if row["workup_available"] or not workup]
        return {"corpus": chosen.corpus, "corpora": corpora.describe(workup=workup),
                "catalogs": [{k: v for k, v in row.items() if k != "path"} for row in rows],
                "spaces": sum(row["spaces"] for row in rows)}

    @api.post("/api/guidelines/retrieve", status_code=202)
    def retrieve(body: SearchRequest, request: Request):
        owner = session_owner(request)
        source = corpora.get(body.corpus)
        paths = source.resolve(body.catalogs)
        worker = g.inference
        # LLM ranking: every TrialSpace candidate is asked about, then the top N kept (llm_decisions).
        llm = search_connection(g, owner, body.candidate_k, body.confirm) if body.scorer == "llm" else None
        # The source is part of the search (saved with the job; a restored search without one used the default).
        search = {"corpus": source.corpus, "corpus_label": source.label, "catalogs": body.catalogs,
                  "top_n": body.top_n, "candidate_k": body.candidate_k, "scorer": body.scorer}

        def retrieve_job(progress):
            result = worker.retrieve(body.summary, paths, body.candidate_k if llm else body.top_n, body.candidate_k,
                                     progress)
            if llm:
                result = g.llm_decisions.rank_guideline_spaces(owner, result, body.top_n, llm, progress)
            result = mark_workup(result, source, paths)
            result["search"] = search
            return result

        return submit(owner, "retrieve", "guideline spaces", retrieve_job,
                      restore={"summary": body.summary, "search": search})

    def workup_space(owner, retrieval_job_id, space_index):
        retrieval = finished(owner, retrieval_job_id, "retrieve")
        if retrieval is None:
            raise InputError("Find guideline spaces in this browser session first.")
        spaces = retrieval.result["spaces"]
        if space_index >= len(spaces):
            raise InputError("The selected guideline space is unavailable.")
        space = spaces[space_index]
        if space.get("workup_available") is False:
            raise InputError(NO_WORKUP)
        if not space["diagnostic_workup"]:
            raise InputError("This space has no cataloged diagnostic/workup items.")
        return retrieval, space

    @api.post("/api/guidelines/workup/extraction-cost")
    def extraction_cost(body: ExtractionCostRequest, request: Request):
        """What an extraction-based review would send; makes no model calls."""
        owner = session_owner(request)
        notes = source_notes(body)
        _, space = workup_space(owner, body.retrieval_job_id, body.space_index)
        worker = g.patient_inference(owner, "workup")
        return worker.extraction_cost(body.text, notes, space, body.extraction_levels, method=body.method,
                                      patient_id=body.patient_id)

    @api.post("/api/guidelines/workup/note-cost")
    def note_cost(body: NoteCostRequest, request: Request):
        """What a note-by-note LLM review would send (requests = workup items × notes or note parts); makes no
        model calls."""
        owner = session_owner(request)
        notes = source_notes(body)
        _, space = workup_space(owner, body.retrieval_job_id, body.space_index)
        worker = g.patient_inference(owner, "workup")
        return worker.note_cost(body.text, notes, space)

    @api.post("/api/guidelines/workup", status_code=202)
    def workup(body: WorkupRequest, request: Request):
        if body.method == "decision_model" and not settings.workup_decision_enabled:
            raise InputError("The decision-model workup check is turned off on this dashboard.")
        if body.method == "note_decision_model" and not settings.workup_note_decision_enabled:
            raise InputError("The note-by-note decision-model workup check is turned off on this dashboard.")
        owner = session_owner(request)
        notes = source_notes(body)
        retrieval, space = workup_space(owner, body.retrieval_job_id, body.space_index)
        worker = g.patient_inference(owner, "workup")
        result = retrieval.result

        def review_job(progress):
            # Agentic search reads the summary for context; the decision model, for each item's applicability.
            options = {"patient_summary": result.get("summary")} if body.method in ("agentic", "decision_model") \
                else {}
            if body.method in EXTRACTION_METHODS:
                options.update(extraction_levels=body.extraction_levels, patient_id=body.patient_id)
            review = worker.review_workup(body.text, notes, space, progress, method=body.method, **options)
            return {"review": review, "space_index": body.space_index, "method": body.method,
                    "extraction_levels": body.extraction_levels,
                    "retrieval_job_id": body.retrieval_job_id, "retrieval": result,
                    "notes_input": {"text": body.text, "notes": notes}}

        return submit(owner, "workup", "workup review", review_job, restore={
            "retrieval": result, "retrieval_job_id": body.retrieval_job_id,
            "notes_input": {"text": body.text, "notes": notes}, "method": body.method,
            "space_index": body.space_index})

    @api.post("/api/guidelines/treatment-check", status_code=202)
    def treatment_check(body: TreatmentCheckRequest, request: Request):
        """Is ``proposal`` one of the retrieved space's treatment options (a job of the session: the LLM, or the
        decision model in this app)?"""
        from .. import treatment_check as check
        from ..llm import Connection

        if body.method == "decision_model" and not settings.treatment_check_decision_enabled:
            raise InputError(check.DECISION_OFF)
        owner = session_owner(request)
        retrieval = finished(owner, body.retrieval_job_id, "retrieve")
        if retrieval is None:
            raise InputError("Find guideline spaces in this browser session first.")
        spaces = retrieval.result["spaces"]
        if body.space_index >= len(spaces):
            raise InputError("The selected guideline space is unavailable.")
        space = spaces[body.space_index]
        if not space.get("treatment_options"):
            raise InputError("This guideline space lists no treatment options.")
        summary = retrieval.result.get("summary")
        result_of = {"space_index": body.space_index, "retrieval_job_id": body.retrieval_job_id}
        if body.method == "decision_model":
            # MatchEval with its treatment-check adapter on the app's decision-model device: no model connection, and
            # nothing leaves the app.
            config = settings.inference_config()

            def run_local(progress):
                progress(f"Reading the check with {check.DECISION_LABEL}")
                return {"check": check.run_decision_check(config, space, body.proposal, summary), **result_of}

            job = g.checks.submit("treatment_check", "guideline treatment check", run_local, owner=owner,
                                  device=check.decision_device(config))
            return {"job": job.describe(with_result=False)}
        if g.llm_decisions is None:
            raise InputError("LLM checks are unavailable in this app.")
        task = g.task_settings(owner, check.TASK)
        task.require_connection()
        connection = Connection.for_task(task)
        reason = check.unavailable(connection)
        if reason:
            raise InputError(reason)
        metadata = g.llm_decisions.metadata_dir  # the package's model metadata, never patient text

        def run(progress):
            progress(f"Asking {connection.label}")
            return {"check": check.run_check(connection, space, body.proposal, summary, metadata), **result_of}

        job = g.llm_decisions.jobs.submit("treatment_check", "guideline treatment check", run, owner=owner,
                                          device="endpoint")
        return {"job": job.describe(with_result=False)}

    return api
