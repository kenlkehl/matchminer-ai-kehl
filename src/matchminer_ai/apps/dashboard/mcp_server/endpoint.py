"""The MCP server: its tools and resources, served over Streamable HTTP at ``/mcp`` inside the dashboard's app (one
process, one port; ``server.create_app`` adds the route and runs the session manager in its lifespan).

Every tool runs on a worker thread under ``refuse_llm_calls``, so a package LLM backend raises if anything tried to ask
one; its result is compact JSON text. Errors go back as tool errors with the app's own messages (a library's message,
which can quote data, is reduced to its type). Logs name the tool, the outcome and the time only.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import hashlib
import json
import logging
import time
from typing import Annotated, Literal

from mcp.server.mcpserver import Context
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from ..assistant.actions import TOOLS as ASSISTANT_TOOLS
from ..core.encoder import EncoderUnavailable
from ..core.errors import ConflictError, InputError
from ..state import NotFound
from . import PATH, prompts
from .service import POLARITY, PROMPT_TOOLS_NOTE, RESEARCH_NOTE, McpService, McpToolError

MAX_SESSIONS = 500
Requirement = Literal["reasonableness", "boilerplate", "cancer_type", "burden", "treatment_history", "biomarker"]
REQUIREMENTS_ARG = Field(max_length=6, description=(
    "Match requirements: list only results meeting every one, scoring candidates with the decision model "
    "(reasonableness: a reasonable consideration; boilerplate: no likely common exclusion; cancer_type, burden, "
    "treatment_history, biomarker: the cohort requires it and the patient meets it). Default: reasonableness and "
    "boilerplate, as on the dashboard; [] for TrialSpace's candidates (scored only with rerank)."))


def _arg(tool: str, name: str, fallback: str = "") -> str:
    """An argument's description from the Assistant's tool schema (one text for both)."""
    return ASSISTANT_TOOLS.get(tool, {}).get("properties", {}).get(name, {}).get("description") or fallback


def _about(tool: str, extra: str = "") -> str:
    return " ".join(x for x in (ASSISTANT_TOOLS[tool]["description"], extra) if x)


CANCER_TYPE = "A cancer-type filter key from overview's cancer_type_filters, or '' for none."
SCREENING = " Results are screening signals for clinician review, not eligibility determinations."


class PairArg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    patient_id: str = Field(max_length=200)
    cohort_id: str = Field(max_length=200)


class LineArg(BaseModel):
    """A criteria line for edit_criteria."""

    model_config = ConfigDict(extra="forbid")
    section: Literal["inclusion", "exclusion"] = Field(description="The heading it sits under.")
    text: str = Field(min_length=1, max_length=4000)
    criterion_type: Literal["inclusion", "exclusion"] | None = Field(
        default=None, description="Its label (with common), e.g. from criteria_labels_prompt; omit both for an "
                                  "unchanged line (it keeps its labels) or to leave a new line unclassified.")
    common: bool | None = Field(default=None, description="true: a common (boilerplate) criterion; false: key.")


def owner_of(session_id: str | None) -> str:
    """The app's owner key of an MCP session (its jobs and connection choices, as a browser session's)."""
    return "mcp-" + hashlib.sha256((session_id or "stateless").encode()).hexdigest()[:32]


def instructions(state) -> str:
    data = ("real patients (protected health information) and the institution's trials: tool results that name a "
            "patient carry PHI to your model, so use only a model and harness approved for it" if state.settings.real
            else "synthetic patients and ClinicalTrials.gov cancer trials (no real patient data)")
    return (f"MatchMiner-AI clinical trial search and ranking over this dashboard's {state.settings.mode} data: {data}. "
            "Call overview first to see the counts, filters and what is available. " + PROMPT_TOOLS_NOTE + " "
            "Decision-model polarity: " + " ".join(f"{k}: {v}" for k, v in POLARITY.items()) + " " + RESEARCH_NOTE
            + " Trial management tools change one file shared by everyone using this dashboard.")


class McpEndpoint:
    """The app's MCP server, its session manager and the ASGI handler of ``/mcp``."""

    def __init__(self, state):
        from mcp.server.mcpserver import MCPServer
        from mcp.server.transport_security import TransportSecuritySettings

        self.state, self.service = state, McpService(state)
        self.names: list[str] = []
        root = logging.getLogger()
        handlers, level = list(root.handlers), root.level
        self.server = MCPServer("matchminer-ai", title="MatchMiner-AI dashboard (research use)",
                                instructions=instructions(state), log_level="WARNING")
        for handler in root.handlers[len(handlers):]:  # the SDK's logging.basicConfig: keep the app's logging
            root.removeHandler(handler)
        root.setLevel(level)
        logging.getLogger("mcp").setLevel(logging.WARNING)  # its info lines quote tool errors
        self._register()
        # Host names are the app's (TrustedHostMiddleware) and cross-origin writes are refused by its middleware.
        self.server.streamable_http_app(streamable_http_path=PATH, json_response=True, max_sessions=MAX_SESSIONS,
                                        transport_security=TransportSecuritySettings(
                                            enable_dns_rebinding_protection=False))
        self.manager = self.server.session_manager

    async def __call__(self, scope, receive, send):
        await self.manager.handle_request(scope, receive, send)

    @asynccontextmanager
    async def run(self):
        async with self.manager.run():
            yield

    def tool_names(self) -> list[str]:
        return list(self.names)

    # ------------------------------------------------------------------ running a tool

    def call(self, name: str, work) -> str:
        from matchminer_ai.llm.backends import LLMCallRefused, refuse_llm_calls
        from mcp.server.mcpserver.exceptions import ToolError

        started, outcome = time.monotonic(), "ok"
        try:
            with refuse_llm_calls("The MatchMiner-AI MCP server never asks an LLM; the client's own model does."):
                result = work()
            return json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)
        except (McpToolError, InputError, ConflictError) as exc:
            outcome = "refused"
            raise ToolError(str(exc)) from None
        except NotFound as exc:
            outcome = "refused"
            raise ToolError(f"unknown ID {exc.args[0]!r}") from None
        except EncoderUnavailable:
            outcome = "refused"
            raise ToolError("the TrialSpace query encoder is unavailable in this app") from None
        except LLMCallRefused:
            outcome = "refused"
            raise ToolError("this step would need an LLM, which this server never asks") from None
        except Exception as exc:  # its type only: a library's message may quote data
            outcome = f"failed ({type(exc).__name__})"
            raise ToolError(f"the tool failed ({type(exc).__name__})") from None
        finally:
            self.state.log(f"MCP {name}: {outcome} in {time.monotonic() - started:.1f} s")

    # ------------------------------------------------------------------ the tools

    def _register(self):
        server, service, call = self.server, self.service, self.call
        read = ToolAnnotations(read_only_hint=True, open_world_hint=False)
        write = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
        destructive = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)

        def owner(ctx) -> str:
            try:
                return owner_of((ctx.headers or {}).get("mcp-session-id"))
            except Exception:
                return owner_of(None)

        def tool(annotations, description):
            def register(fn):
                self.names.append(fn.__name__)
                return server.tool(description=description, annotations=annotations, structured_output=False)(fn)
            return register

        # ---- orientation

        @tool(read, "Start here: this dashboard's mode and data (what the patients and trials are, counts, centers, "
                    "cancer-type filter keys, the structured record store, guideline catalogs), which tools are "
                    "available now, how to read the decision model's yes/no answers, and the trial management file.")
        def overview(ctx: Context) -> str:
            return call("overview", lambda: service.overview(owner(ctx)))

        @server.resource("matchminer://overview", name="overview", mime_type="application/json",
                         description="The dashboard's data in this mode (the overview tool's result).")
        def overview_resource() -> str:
            return call("overview resource", lambda: service.overview(owner_of(None)))

        # ---- trials

        @tool(read, _about("search_trials", "Lists trials (open first) with their matching cohorts."))
        def search_trials(
            ctx: Context,
            text: Annotated[str, Field(max_length=4000, description=_arg("search_trials", "text"))] = "",
            drug: Annotated[str, Field(max_length=400, description=_arg("search_trials", "drug"))] = "",
            cancer_type: Annotated[str, Field(max_length=60, description=CANCER_TYPE)] = "",
            center: Annotated[str, Field(max_length=200, description=_arg("search_trials", "center"))] = "",
            phases: Annotated[list[Literal["1", "2", "3", "4"]], Field(max_length=4, description=_arg(
                "search_trials", "phases"))] = [],
            open_only: Annotated[bool, Field(description=_arg("search_trials", "open_only"))] = False,
            include_common_criteria: Annotated[bool, Field(description=_arg(
                "search_trials", "include_common_criteria"))] = False,
        ) -> str:
            args = {"text": text, "drug": drug, "cancer_type": cancer_type, "center": center, "phases": phases,
                    "open_only": open_only, "include_common_criteria": include_common_criteria}
            return call("search_trials", lambda: service.read(owner(ctx), "search_trials", args))

        @tool(read, _about("match_trials", "Patient-centric search for a described patient (not a stored one: use "
                                           "patient_details then pass its summary). cosine is TrialSpace similarity, a "
                                           "ranking signal." + SCREENING))
        def match_trials(
            ctx: Context,
            description: Annotated[str, Field(min_length=1, max_length=4000, description=_arg(
                "match_trials", "description"))],
            cancer_type: Annotated[str, Field(max_length=60, description=CANCER_TYPE)] = "",
            open_only: Annotated[bool, Field(description="Only trials the data marks open.")] = False,
            k: Annotated[int, Field(ge=1, le=25, description="How many trials to return.")] = 10,
            rerank: Annotated[bool, Field(description=_arg("match_trials", "rerank"))] = True,
            requirements: Annotated[list[Requirement] | None, REQUIREMENTS_ARG] = None,
        ) -> str:
            args = {"description": description, "cancer_type": cancer_type, "open_only": open_only, "k": k,
                    "rerank": rerank}
            return call("match_trials", lambda: service.read(owner(ctx), "match_trials", args,
                                                             _requirements(requirements)))

        @tool(read, _about("trial_details", "Includes slots entered on Clinical trial management and subcohorts."))
        def trial_details(
            ctx: Context,
            ids: Annotated[list[Annotated[str, Field(max_length=200)]], Field(min_length=1, max_length=5, description=(
                "Trial IDs or cohort IDs (merged, original or subcohort IDs)."))],
            show_common_criteria: Annotated[bool, Field(description=_arg("trial_details",
                                                                         "show_common_criteria"))] = False,
        ) -> str:
            args = {"ids": ids, "show_common_criteria": show_common_criteria}
            return call("trial_details", lambda: service.read(owner(ctx), "trial_details", args))

        # ---- patients

        @tool(read, _about("search_patients", "Synthetic patients in synthetic mode; real patients (PHI) in real "
                                              "mode."))
        def search_patients(
            ctx: Context,
            text: Annotated[str, Field(max_length=4000, description=_arg("search_patients", "text"))] = "",
            cancer_type: Annotated[str, Field(max_length=60, description=CANCER_TYPE)] = "",
            sex: Annotated[Literal["", "male", "female"], Field(description="'' for any.")] = "",
            with_records: Annotated[bool, Field(description=_arg("search_patients", "with_records"))] = False,
        ) -> str:
            args = {"text": text, "cancer_type": cancer_type, "sex": sex, "with_records": with_records}
            return call("search_patients", lambda: service.read(owner(ctx), "search_patients", args))

        @tool(read, _about("match_patients", "Trial-centric search (Find patients)." + SCREENING))
        def match_patients(
            ctx: Context,
            cohort_id: Annotated[str, Field(max_length=200, description=_arg("match_patients", "cohort_id"))] = "",
            criteria: Annotated[str, Field(max_length=4000, description=_arg("match_patients", "criteria"))] = "",
            cancer_type: Annotated[str, Field(max_length=60, description=CANCER_TYPE)] = "",
            sex: Annotated[Literal["", "male", "female"], Field(description="'' for any.")] = "",
            with_records: Annotated[bool, Field(description=_arg("match_patients", "with_records"))] = False,
            k: Annotated[int, Field(ge=1, le=25, description="How many patients to return.")] = 10,
            rerank: Annotated[bool, Field(description=_arg("match_patients", "rerank"))] = True,
            requirements: Annotated[list[Requirement] | None, REQUIREMENTS_ARG] = None,
        ) -> str:
            args = {"cohort_id": cohort_id, "criteria": criteria, "cancer_type": cancer_type, "sex": sex,
                    "with_records": with_records, "k": k, "rerank": rerank}
            return call("match_patients", lambda: service.read(owner(ctx), "match_patients", args,
                                                               _requirements(requirements)))

        @tool(read, _about("patient_details", "The cancer history summary is what TrialSpace and the decision model "
                                              "read."))
        def patient_details(
            ctx: Context,
            patient_id: Annotated[str, Field(min_length=1, max_length=200)],
            include_records: Annotated[bool, Field(description=_arg("patient_details", "include_records"))] = False,
        ) -> str:
            args = {"patient_id": patient_id, "include_records": include_records}
            return call("patient_details", lambda: service.read(owner(ctx), "patient_details", args))

        # ---- the decision model, structured records and guidelines

        @tool(read, _about("score_pairs", "match: P(reasonable consideration) and the match score (0-1), meets: the "
                                          "specificity questions answered yes; common_criteria: P(no common "
                                          "exclusion clearly applies)." + SCREENING))
        def score_pairs(
            ctx: Context,
            pairs: Annotated[list[PairArg], Field(min_length=1, max_length=20, description="1-20 patient-cohort "
                                                                                          "pairs.")],
            requirements: Annotated[list[Requirement] | None, REQUIREMENTS_ARG] = None,
        ) -> str:
            args = {"pairs": [p.model_dump() for p in pairs]}
            return call("score_pairs", lambda: service.read(owner(ctx), "score_pairs", args,
                                                            _requirements(requirements)))

        @tool(read, "Check a cohort's own criteria lines on the structured extraction records of the store's patients "
                    "(or the given ones): per-line counts and the patients documented to meet every checkable "
                    "inclusion line. Uses only queries already compiled and cached (this server writes none: that "
                    "needs an LLM); lines without one are listed under not_compiled. Absence never fails a line. "
                    "Records were extracted by an LLM: review them.")
        def screen_records(
            ctx: Context,
            cohort_id: Annotated[str, Field(min_length=1, max_length=200, description="The cohort whose lines to "
                                                                                      "check.")],
            patient_ids: Annotated[list[Annotated[str, Field(max_length=200)]], Field(
                max_length=1000, description="Patients to screen; [] for every patient the store holds.")] = [],
        ) -> str:
            return call("screen_records", lambda: service.screen_records(owner(ctx), cohort_id, patient_ids))

        @tool(read, _about("guideline_spaces", "Each with its treatment and workup menus (a source without "
                                               "recommended workup, such as DFCI Pathways, has none); verify against "
                                               "the source guideline."))
        def guideline_spaces(
            ctx: Context,
            description: Annotated[str, Field(min_length=1, max_length=4000, description=_arg(
                "guideline_spaces", "description"))],
            top_n: Annotated[int, Field(ge=1, le=5)] = 3,
            corpus: Annotated[str, Field(max_length=64, description=(
                "The guideline source to search: an id from overview's guideline_sources; '' for the default (the "
                "first)."))] = "",
        ) -> str:
            args = {"description": description, "top_n": top_n, "corpus": corpus}
            return call("guideline_spaces", lambda: service.read(owner(ctx), "guideline_spaces", args))

        # ---- prompt tools: for the client's own model

        @tool(read, "LLM decision checks for one patient-cohort pair, for YOUR model to answer (the server asks no "
                    "LLM): the app's own requests, filled in. match: five yes/no labels (reasonableness; cancer type, "
                    "burden, treatment history, biomarker required and met) under a JSON schema, combined into a "
                    "0-6 score; boilerplate: whether a common criterion clearly excludes the patient (ends Yes! or "
                    "No!). The LLM alternative to score_pairs.")
        def llm_decision_prompt(
            patient_id: Annotated[str, Field(min_length=1, max_length=200)],
            cohort_id: Annotated[str, Field(min_length=1, max_length=200)],
            families: Annotated[list[Literal["match", "boilerplate"]], Field(
                min_length=1, max_length=2, description="Which checks.")] = ["match", "boilerplate"],
        ) -> str:
            return call("llm_decision_prompt",
                        lambda: prompts.decision_prompts(self.state, patient_id, cohort_id, families))

        @tool(read, "Per-criterion LLM checks for one patient-cohort pair, for YOUR model to answer: one request per "
                    "tagged criteria line (the patient's complete summary, the cohort's numbered criteria, one line's "
                    f"question), up to {prompts.MAX_LINES} lines per call, with the answer's JSON schema. yes: does "
                    "not clearly fail the line; no: clearly fails it.")
        def criteria_check_prompt(
            patient_id: Annotated[str, Field(min_length=1, max_length=200)],
            cohort_id: Annotated[str, Field(min_length=1, max_length=200)],
            line_numbers: Annotated[list[int], Field(max_length=400, description=(
                "The cohort's line numbers (trial_details or trial_management lists them); [] for every checkable "
                "line (the first 10, then call again with the rest)."))] = [],
        ) -> str:
            return call("criteria_check_prompt",
                        lambda: prompts.criteria_prompts(self.state, patient_id, cohort_id, line_numbers))

        @tool(read, "Structured extraction of one patient's clinical notes, for YOUR model to answer: the app's "
                    f"on-demand extraction request for up to {prompts.MAX_NOTES} notes (default: the most recent), "
                    "with the record's JSON schema, and the list of the patient's notes. Large: the instructions and "
                    "field guide are about 30,000 characters, the schema about 17,000, sent once per call.")
        def extraction_prompt(
            patient_id: Annotated[str, Field(min_length=1, max_length=200)],
            note_numbers: Annotated[list[int], Field(max_length=50, description=(
                "Notes by number, oldest first (the result lists them); [] for the most recent."))] = [],
        ) -> str:
            return call("extraction_prompt", lambda: prompts.extraction_prompts(self.state, patient_id, note_numbers))

        @tool(read, "Classify a cohort's criteria lines (inclusion or exclusion; key or common) for YOUR model to "
                    "answer: the app's own classification request per line (default: the unclassified lines, after "
                    "an edit). Then save the labels with edit_criteria.")
        def criteria_labels_prompt(
            unit_id: Annotated[str, Field(min_length=1, max_length=200, description="A cohort, original or "
                                                                                    "subcohort ID.")],
            line_numbers: Annotated[list[int], Field(max_length=400, description=(
                "Line numbers as trial_management lists them; [] for the unclassified ones."))] = [],
        ) -> str:
            return call("criteria_labels_prompt", lambda: prompts.label_prompts(self.state, unit_id, line_numbers))

        # ---- trial management (one shared file; the same service as the dashboard's Trial management sidebar)

        @tool(read, "Trial management view of one trial: its merged cohorts, their original extracted cohorts and "
                    "user-defined subcohorts, with slots (available, consented, enrolled), criteria lines and labels, "
                    "edit and stale flags, revisions, the center's groups and recent changes.")
        def trial_management(
            trial_id: Annotated[str, Field(min_length=1, max_length=200)],
            include_lines: Annotated[bool, Field(description="Include every unit's criteria lines.")] = True,
        ) -> str:
            return call("trial_management", lambda: service.trial_management(trial_id, include_lines))

        @tool(write, "Set a cohort's (or original's or subcohort's) enrollment slots. Given numbers replace the "
                     "current ones; omitted ones stay; clear removes fields. Each unit's slots are its own.")
        def set_slots(
            unit_id: Annotated[str, Field(min_length=1, max_length=200)],
            available: Annotated[int | None, Field(ge=0, le=1_000_000)] = None,
            consented: Annotated[int | None, Field(ge=0, le=1_000_000)] = None,
            enrolled: Annotated[int | None, Field(ge=0, le=1_000_000)] = None,
            clear: Annotated[list[Literal["available", "consented", "enrolled"]], Field(max_length=3)] = [],
            revision: Annotated[int | None, Field(description="The unit's revision from trial_management; a change "
                                                              "by someone else since is refused.")] = None,
        ) -> str:
            values = {"available": available, "consented": consented, "enrolled": enrolled}
            return call("set_slots", lambda: service.set_slots(unit_id, values, clear, revision))

        @tool(write, "Replace a cohort's (original's or subcohort's) criteria with these lines, in order. The "
                     "AI-extracted criteria are kept and can be restored (revert_criteria); the edit records the AI "
                     "version it was based on. Unchanged lines keep their labels; give new or changed lines "
                     "criterion_type and common (from criteria_labels_prompt), else they stay unclassified. The "
                     "cohort is embedded again with TrialSpace, so matching reads the new criteria.")
        def edit_criteria(
            unit_id: Annotated[str, Field(min_length=1, max_length=200)],
            lines: Annotated[list[LineArg], Field(min_length=1, max_length=400)],
            revision: Annotated[int | None, Field(description="The unit's revision from trial_management.")] = None,
            propagate: Annotated[bool | None, Field(description="A cohort with subcohorts: true replaces their "
                                                                "criteria too (kept for reference), false keeps "
                                                                "theirs; required then.")] = None,
        ) -> str:
            raw = [line.model_dump() for line in lines]
            return call("edit_criteria", lambda: service.edit_criteria(unit_id, raw, revision, propagate))

        @tool(write, "Restore a merged or original cohort's current AI-extracted criteria (removing its edit).")
        def revert_criteria(
            unit_id: Annotated[str, Field(min_length=1, max_length=200)],
            revision: Annotated[int | None, Field()] = None,
            propagate: Annotated[bool | None, Field(description="With subcohorts: whether they take the restored "
                                                                "criteria too; required then.")] = None,
        ) -> str:
            return call("revert_criteria", lambda: service.revert_criteria(unit_id, revision, propagate))

        @tool(write, "Keep an edit flagged stale (its AI version, or a subcohort's parent, changed since): it is based "
                     "on the current version from now on.")
        def keep_criteria_edit(
            unit_id: Annotated[str, Field(min_length=1, max_length=200)],
            revision: Annotated[int | None, Field()] = None,
        ) -> str:
            return call("keep_criteria_edit", lambda: service.keep_criteria_edit(unit_id, revision))

        @tool(write, "Define a subcohort under a merged or original cohort (a sponsor's requirements beyond the "
                     "protocol's). It starts with its parent's current criteria; then edit them with edit_criteria.")
        def create_subcohort(
            parent_id: Annotated[str, Field(min_length=1, max_length=200)],
            name: Annotated[str, Field(min_length=1, max_length=200)],
        ) -> str:
            return call("create_subcohort", lambda: service.create_subcohort(parent_id, name))

        @tool(write, "Rename a subcohort.")
        def rename_subcohort(
            unit_id: Annotated[str, Field(min_length=1, max_length=200)],
            name: Annotated[str, Field(min_length=1, max_length=200)],
            revision: Annotated[int | None, Field()] = None,
        ) -> str:
            return call("rename_subcohort", lambda: service.rename_subcohort(unit_id, name, revision))

        @tool(write, "Reset a subcohort's criteria to its parent's current ones (its own are kept for reference).")
        def reset_subcohort_to_parent(
            unit_id: Annotated[str, Field(min_length=1, max_length=200)],
            revision: Annotated[int | None, Field()] = None,
        ) -> str:
            return call("reset_subcohort_to_parent", lambda: service.reset_subcohort(unit_id, revision))

        @tool(destructive, "Delete a subcohort (and its own subcohorts), or everything kept for an extracted cohort: "
                           "its criteria edit, slots and group pin. The AI-extracted cohort itself stays.")
        def delete_unit(unit_id: Annotated[str, Field(min_length=1, max_length=200)]) -> str:
            return call("delete_unit", lambda: service.delete_unit(unit_id))

        @tool(write, "Put a cohort into one of its center's groups (overriding the grouping rules), or back to its "
                     "rule group with group_id ''. trial_management lists the center's groups.")
        def pin_cohort(
            unit_id: Annotated[str, Field(min_length=1, max_length=200)],
            group_id: Annotated[str, Field(max_length=200)] = "",
        ) -> str:
            return call("pin_cohort", lambda: service.pin(unit_id, group_id))

        @tool(write, "Create, rename or delete a center's own group of cohorts (deleting one sends its cohorts back to "
                     "their rule groups).")
        def manage_group(
            action: Literal["create", "rename", "delete"],
            center_id: Annotated[str, Field(min_length=1, max_length=200, description="A center ID from overview.")],
            name: Annotated[str, Field(max_length=200, description="create and rename: the name.")] = "",
            group_id: Annotated[str, Field(max_length=200, description="rename and delete: the group.")] = "",
        ) -> str:
            return call("manage_group", lambda: service.manage_group(action, center_id, name, group_id))


def _requirements(value) -> tuple:
    return ("reasonableness", "boilerplate") if value is None else tuple(value)
