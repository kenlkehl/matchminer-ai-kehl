"""What the MCP tools do, over the running app's state (``endpoint`` registers them with the MCP server).

- **Read tools** are the Assistant's (``assistant.tools.Toolbox``), with the decision model as the only scorer and
  structured-record screening on queries already compiled and cached (``cache_only``): no tool asks an LLM.
- **Trial management** goes through ``trial_management.TrialManager``, as the routes of ``routes.management`` do
  (validation, the autosaved shared file, AI-version stamping, revisions), then embeds the changed cohorts with
  TrialSpace (``DashState.embed_cohorts``). The routes' one LLM step, classifying new or changed lines with the
  session's ``criteria_labels`` connection, is the client's here: ``criteria_labels_prompt`` gives its requests and
  ``edit_criteria`` takes the labels (recorded as given by the user, ``labeled_by: manual``).
"""
from __future__ import annotations

from ..assistant.actions import Limits
from ..assistant.tools import DEFAULT_REQUIREMENTS, REQUIREMENTS, SLOTS_NOTE, Toolbox
from ..core.errors import InputError
from ..trial_management import SLOT_FIELDS, label_key

RESEARCH_NOTE = ("Research use only. Rankings, scores and screening results are signals for a clinician and the trial "
                 "team to review against the complete, current protocol; they are not eligibility determinations, "
                 "diagnoses or treatment recommendations.")
POLARITY = {
    "reasonableness": "yes (P near 1): the patient is potentially eligible on the cohort's key criteria, a reasonable "
                      "consideration; no: clearly ineligible.",
    "cancer_type, burden, treatment_history, biomarker": "yes: the cohort specifically requires that dimension AND "
                                                         "the patient documentedly satisfies it (no also when the "
                                                         "cohort does not require it).",
    "boilerplate (common criteria)": "yes: potentially eligible, no common exclusion clearly applies.",
    "per-criterion": "yes: the patient does not clearly fail the line; no: clearly fails it (an inclusion line "
                     "clearly not met, or an exclusion line clearly met). Missing information is never a failure.",
}
PROMPT_TOOLS_NOTE = ("This server never calls an LLM. Tools named *_prompt return the app's own prompts and JSON "
                     "schema, filled with the patient's and cohort's text, for you to answer with your own model; "
                     "nothing is posted back. The decision model, TrialSpace retrieval and structured-record "
                     "screening run on the server.")
NOT_COMPILED = "no cached query"


class McpToolError(Exception):
    """A tool could not run as asked; the message (the app's own text) goes back to the client."""


class McpService:
    def __init__(self, state, limits: Limits | None = None):
        self.state, self.limits = state, limits or Limits()

    # ------------------------------------------------------------------ the Assistant's read tools

    def toolbox(self, owner: str, requirements=()) -> Toolbox:
        return Toolbox(self.state, owner, self.limits, {}, scorer="decision_model", requirements=requirements,
                       cache_only=True)

    def read(self, owner: str, name: str, arguments: dict, requirements=()) -> dict:
        box = self.toolbox(owner, requirements)
        missing = box.unavailable().get(name)
        if missing:
            raise McpToolError(f"{name} is unavailable in this app now: {missing}")
        result = box.run({"tool": name, **arguments}, lambda *args: None)
        if not result.ok:
            raise McpToolError(str(result.result.get("error") or result.summary))
        return result.result

    def screen_records(self, owner: str, cohort_id: str, patient_ids: list[str]) -> dict:
        result = self.read(owner, "screen_records", {"cohort_id": cohort_id, "lines": [], "patient_ids": patient_ids})
        missing = [line["number"] for line in result.get("lines", []) if NOT_COMPILED in (line.get("query") or "")]
        if missing:
            result["not_compiled"] = {
                "lines": missing,
                "note": "These lines have no compiled query yet, so they were not checked (this server writes none: "
                        "that needs an LLM). Screen with structured data on the dashboard compiles them with the "
                        "app's query-writing model; or check the lines yourself with criteria_check_prompt."}
        return result

    def overview(self, owner: str) -> dict:
        s = self.state
        view = self.toolbox(owner).overview()
        view.pop("match_requirements", None)
        try:  # guideline_spaces' corpus argument: one of these ids (guideline_catalogs lists the default's)
            view["guideline_sources"] = s.guidelines.corpora.describe()
        except Exception:
            view["guideline_sources"] = []
        managed = s.management.describe()
        view.update({
            "research_use": RESEARCH_NOTE,
            "data": ("Real patients (PHI) and the institution's trials: every tool result that names a patient "
                     "carries protected health information to your model." if s.settings.real else
                     "Synthetic patients and ClinicalTrials.gov trials only (no real patient data)."),
            "how_this_server_works": PROMPT_TOOLS_NOTE,
            "answer_polarity": POLARITY,
            "match_requirements": {
                "keys": REQUIREMENTS, "default": list(DEFAULT_REQUIREMENTS),
                "note": "match_trials, match_patients and score_pairs take requirements: with any, the candidates "
                        "are scored by the decision model and only those meeting every requirement are listed (a "
                        "specificity requirement such as biomarker means the cohort requires it and the patient "
                        "meets it). [] lists TrialSpace's candidates, scored only with rerank."},
            "trial_management": {"revision": managed["revision"], "updated_at": managed["updated_at"],
                                 "counts": managed["counts"], "readable": managed["error"] is None,
                                 "note": "One file shared by everyone using this dashboard; changes save at once. "
                                         + SLOTS_NOTE},
        })
        return view

    # ------------------------------------------------------------------ trial management

    @property
    def m(self):
        return self.state.management

    def trial_management(self, trial_id: str, include_lines: bool) -> dict:
        view = self.m.trial_view(trial_id)

        def lines(items):
            return [{"number": n, "section": (i.get("heading") or "").split(" ")[0].lower() or None,
                     "text": i["text"], "type": i.get("criterion_type") or "unclassified",
                     "common": bool(i.get("boilerplate")), "labeled_by": i.get("labeled_by")}
                    for n, i in enumerate(items, 1)]

        units = []
        for u in view["units"]:
            entry = {k: u.get(k) for k in ("id", "kind", "name", "parent", "version", "revision", "edited", "slots",
                                             "unclassified", "children", "originals", "key_count", "line_count")}
            entry["stale"] = (u.get("stale") or {}).get("reason")
            entry["group"] = u.get("group")
            if u.get("classification_error"):
                entry["classification_error"] = u["classification_error"]
            if include_lines:
                entry["lines"] = lines(u.get("lines") or [])
                if u.get("edited") and u.get("ai_lines") is not None:
                    entry["ai_line_count"] = len(u["ai_lines"])
            units.append(entry)
        trial = view["trial"]
        return {"trial_id": trial["id"], "title": trial.get("short_title"), "status": trial.get("status"),
                "center_id": view["center_id"], "version": view["version"], "file_revision": view["revision"],
                "units": units, "orphans": view["orphans"], "groups": view["groups"],
                "recent_changes": view["log"][:10],
                "note": "Units: merged cohorts (the dashboard's), their original extracted cohorts and user-defined "
                        "subcohorts. Pass a unit's revision to a change so a change by someone else since is refused. "
                        "Lines are numbered as criteria_labels_prompt numbers them. " + SLOTS_NOTE}

    def _unit_summary(self, unit_id: str) -> dict:
        cohort = self.state.cohort(unit_id)
        managed = cohort.get("management") or {}
        unit = self.m.units().get(unit_id) or {}
        return {"unit_id": unit_id, "name": cohort.get("name"), "kind": managed.get("kind") or "merged",
                "revision": unit.get("revision", 0), "edited": bool(managed.get("edited")),
                "slots": managed.get("slots"), "unclassified": managed.get("unclassified") or 0}

    def _after(self, unit_ids: list[str]) -> dict:
        """As the routes after a change, without classification (an LLM step): embed the cohorts with TrialSpace."""
        self.state.embed_cohorts()
        units = [self._unit_summary(u) for u in dict.fromkeys(unit_ids) if self.m.effective(u) is not None]
        out = {"units": units}
        if any(u["unclassified"] for u in units):
            out["unclassified_note"] = ("Unclassified lines count as key criteria and are skipped by per-criterion "
                                        "checks. Label them: criteria_labels_prompt, then edit_criteria with each "
                                        "line's criterion_type and common.")
        return out

    def set_slots(self, unit_id: str, values: dict, clear: list[str], revision: int | None) -> dict:
        unknown = set(clear) - set(SLOT_FIELDS)
        if unknown:
            raise InputError(f"clear takes {', '.join(SLOT_FIELDS)}")
        cohort = self.state.cohort(unit_id)
        current = dict((cohort.get("management") or {}).get("slots") or {})
        slots = {f: current.get(f) for f in SLOT_FIELDS}
        slots.update({f: v for f, v in values.items() if v is not None})
        slots.update({f: None for f in clear})
        self.m.set_slots(unit_id, slots, revision)
        self.state.embed_cohorts()  # a cohort with slots is searched on its own criteria (open-slots search)
        return self._unit_summary(unit_id)

    def edit_criteria(self, unit_id: str, lines: list[dict], revision: int | None, propagate: bool | None) -> dict:
        found = self.m.lines(unit_id)
        if found is None:
            self.state.cohort(unit_id)  # NotFound for an unknown ID
            raise InputError("This cohort is not among the trial's extracted cohorts.")
        known = {label_key(i): i for i in found[0] if i.get("criterion_type")}
        raw = []
        for line in lines:
            item = {"heading": f"{line['section'].capitalize()} criteria:", "text": line["text"]}
            kind, common = line.get("criterion_type"), line.get("common")
            if (kind is None) != (common is None):
                raise InputError("give a line both criterion_type and common, or neither")
            same = known.get(label_key(item))
            if kind is not None and not (same and same["criterion_type"] == kind and bool(same["boilerplate"]) == common):
                item.update(criterion_type=kind, boilerplate=common, labeled_by="manual")
            raw.append(item)
        changed = self.m.set_criteria(unit_id, raw, revision=revision, propagate=propagate)
        return {"changed": changed, **self._after(changed)}

    def revert_criteria(self, unit_id: str, revision: int | None, propagate: bool | None) -> dict:
        self.state.cohort(unit_id)
        changed = self.m.revert(unit_id, revision=revision, propagate=propagate)
        return {"changed": changed, **self._after(changed or [unit_id])}

    def keep_criteria_edit(self, unit_id: str, revision: int | None) -> dict:
        self.state.cohort(unit_id)
        self.m.keep(unit_id, revision=revision)
        return self._unit_summary(unit_id)

    def reset_subcohort(self, unit_id: str, revision: int | None) -> dict:
        self.state.cohort(unit_id)
        self.m.reset_to_parent(unit_id, revision=revision)
        return {"changed": [unit_id], **self._after([unit_id])}

    def create_subcohort(self, parent_id: str, name: str) -> dict:
        self.state.cohort(parent_id)
        unit_id = self.m.create_subcohort(parent_id, name)
        return {"id": unit_id, **self._after([unit_id])}

    def rename_subcohort(self, unit_id: str, name: str, revision: int | None) -> dict:
        self.state.cohort(unit_id)
        self.m.rename_subcohort(unit_id, name, revision)
        return self._unit_summary(unit_id)

    def delete_unit(self, unit_id: str) -> dict:
        self.m.delete_unit(unit_id)
        self.state.embed_cohorts()
        return {"deleted": unit_id}

    def pin(self, unit_id: str, group_id: str | None) -> dict:
        self.m.pin(unit_id, group_id or None)
        return {"unit_id": unit_id, "pinned_to": group_id or None}

    def manage_group(self, action: str, center_id: str, name: str, group_id: str) -> dict:
        if action == "create":
            return {"created": self.m.create_group(center_id, name), "center_id": center_id}
        if not group_id:
            raise InputError("give the group_id")
        if action == "rename":
            self.m.rename_group(center_id, group_id, name)
            return {"renamed": group_id}
        if action == "delete":
            self.m.delete_group(center_id, group_id)
            return {"deleted": group_id}
        raise InputError("action: create, rename or delete")
