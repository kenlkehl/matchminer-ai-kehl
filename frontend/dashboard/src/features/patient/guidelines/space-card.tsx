import { useQuery } from "@tanstack/react-query";
import { cn } from "cn";
import { useEffect, useState } from "react";

import { GuidelineCheckToggle } from "@/components/guideline-check-toggle";
import { AccordionContent, AccordionItem, AccordionTrigger } from "@/components/ui/accordion";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Label } from "@/components/ui/label";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/lib/api";
import {
  engineFor,
  followEngine,
  isNoteMethod,
  NOTE_METHODS,
  type NoteMethod,
  useCheckEngine,
} from "@/lib/guideline-checks";
import { metaOptions } from "@/lib/queries";

import { type LLMAnswer, LLMAnswerDialog, LLMMatchBadge } from "../../matching/llm-score-view";
import { reviewWorkup } from "../actions";
import { EndpointNotice } from "../fields";
import { JobProgress } from "../job-progress";
import { MAX_NOTE_CHARACTERS } from "../notes";
import { getPatient, isBusy, recordsBody, setPatient, usePatient, usesExtraction } from "../store";
import type { ExtractionCost, GuidelineSpace, NoteCost, WorkupMethod } from "../types";
import { Considerations, PopulationTab, SourceTab } from "./considerations";
import { Findings } from "./findings";
import { costLine, noteCostLine } from "./report";
import { TreatmentCheckPanel } from "./treatment-check";

/** The workup methods besides the note-by-note check (which the "Checks with" toggle chooses). */
const METHODS: { id: WorkupMethod; label: string; help: string }[] = [
  {
    id: "full_notes",
    label: "Full-note question answering",
    help: "Reviews every supplied note chunk for each item.",
  },
  {
    id: "agentic",
    label: "Agentic note search",
    help: "Searches each item in parallel, checks coverage, and reviews more notes when needed. May miss evidence.",
  },
  {
    id: "extractions",
    label: "Structured extraction queries",
    help: "Extracts each original note into structured items (one LLM request per note), compiles each workup item once into a cached query, and checks the queries in code. Each result cites its notes.",
  },
  {
    id: "extraction_sql",
    label: "SQL agent over extractions",
    help: "Extracts each original note into structured items, then an LLM agent explores the extraction record store with read-only SQL and writes one cached query per workup item; code runs it over this patient's items. Each result cites its notes. The agent's query results (extracted values, without patient ids or note text) go to the SQL agent's connection.",
  },
  {
    id: "decision_model",
    label: "Decision model (local, no LLM)",
    help: "A small decision model (LiquidAI d1-2B, not the match model) runs in this app and answers yes/no questions about every item over excerpts of the notes: was it done, was it only ordered or planned, and which words document it. Applicability comes from the patient summary. No patient text leaves the app. Its probabilities are zero-shot and uncalibrated.",
  },
];

/** The note-by-note check with each engine of the "Checks with" toggle. */
const NOTE_HELP: Record<NoteMethod, string> = {
  note_decision_model:
    "Note by note with MatchEval + adapter (local, no LLM): MatchEval runs in this app and reads each note on its own, giving every item's probability that the note documents it as done; the result is the highest probability over the notes, with their distribution. Its adapter was trained on an LLM's note-level answers (synthetic notes); its cutoff is not calibrated on real records. No patient text leaves the app.",
  note_llm:
    "Note by note with the LLM: asks about each workup item in each note on its own (a long note in parts), one request per item per note to the guideline concordance connection, so the cost grows with notes × items. Each answer gives an explanation and done yes/no; code counts the notes that say done. Every note goes to that connection.",
};

/** One ranked guideline space: its rank and scores, and its workup, treatment, population and source. */
export function SpaceCard({ space, index }: { space: GuidelineSpace; index: number }) {
  const job = usePatient().job;
  const reviewing = job?.kind === "workup" && job.space === index ? job : null;
  const caveats = space.uncertainties.length;
  // A source without recommended workup (DFCI Pathways): its treatment options only, no workup review.
  const noWorkup = space.workup_available === false;
  const [answer, setAnswer] = useState<LLMAnswer | null>(null);
  return (
    <AccordionItem
      value={index}
      className="rounded-lg border border-gray-200 bg-white not-last:border-b"
    >
      <AccordionTrigger className="px-4 py-3">
        <span className="flex items-start gap-3">
          <span className="flex size-8 shrink-0 items-center justify-center rounded-full bg-brand-blue text-sm font-semibold text-white">
            {space.rank}
          </span>
          <span className="flex min-w-0 flex-col gap-1">
            <span className="text-base leading-snug font-semibold text-gray-900">{space.name}</span>
            <span className="text-xs font-normal text-gray-600">
              {space.source.label || space.source.title} · {space.source.version}
            </span>
            <span className="flex flex-wrap items-center gap-2 text-xs font-normal">
              {space.llm_match !== undefined ? (
                // In the accordion's trigger (a button): a plain badge; its answers open from the content.
                <LLMMatchBadge answer={space.llm_match} scoring={false} />
              ) : (
                <span
                  className={cn(
                    "rounded-md px-2 py-0.5 font-semibold",
                    space.match_quality_pass
                      ? "bg-brand-blue/10 text-brand-midnight"
                      : "bg-amber-100 text-amber-900",
                  )}
                >
                  Match quality {Number(space.match_quality_score).toFixed(3)}
                  {space.match_quality_pass ? "" : " · Below cutoff"}
                </span>
              )}
              <span className="text-gray-600">
                {noWorkup
                  ? "No recommended workup"
                  : `${String(space.diagnostic_workup.length)} workup`}{" "}
                · {space.treatment_options.length} treatment
                {caveats ? ` · ${String(caveats)} ${caveats === 1 ? "caveat" : "caveats"}` : ""}
              </span>
            </span>
          </span>
        </span>
      </AccordionTrigger>
      <AccordionContent className="flex flex-col gap-3 px-4">
        {reviewing ? <JobProgress job={reviewing} /> : null}
        {space.llm_match ? (
          <p className="flex flex-wrap items-center gap-2 text-xs text-gray-600">
            Ranked by the LLM's match answers ({space.llm_match.connection.label}).
            <Button
              size="xs"
              variant="outline"
              onClick={() => {
                setAnswer(space.llm_match ?? null);
              }}
            >
              LLM answers and reasoning
            </Button>
          </p>
        ) : null}
        <Tabs defaultValue={noWorkup ? "treatment" : "workup"}>
          <TabsList variant="line" className="w-full justify-start border-b">
            <TabsTrigger value="workup" className="flex-none">
              Workup
            </TabsTrigger>
            <TabsTrigger value="treatment" className="flex-none">
              Treatment
            </TabsTrigger>
            <TabsTrigger value="population" className="flex-none">
              Population
            </TabsTrigger>
            <TabsTrigger value="source" className="flex-none">
              Source &amp; caveats
            </TabsTrigger>
          </TabsList>
          <TabsContent value="workup" className="flex flex-col gap-3 pt-2">
            {noWorkup ? (
              <p className="text-sm text-gray-500 italic">
                This source has no recommended workup. See the Treatment tab for its options.
              </p>
            ) : (
              <>
                {space.diagnostic_workup.length ? (
                  <WorkupReviewPanel index={index} space={space} />
                ) : null}
                <Considerations items={space.diagnostic_workup} />
              </>
            )}
          </TabsContent>
          <TabsContent value="treatment" className="flex flex-col gap-3 pt-2">
            {space.treatment_options.length ? <TreatmentCheckPanel index={index} /> : null}
            <Considerations items={space.treatment_options} />
          </TabsContent>
          <TabsContent value="population" className="pt-2">
            <PopulationTab space={space} />
          </TabsContent>
          <TabsContent value="source" className="pt-2">
            <SourceTab space={space} />
          </TabsContent>
        </Tabs>
        {answer ? (
          <LLMAnswerDialog
            answer={answer}
            onClose={() => {
              setAnswer(null);
            }}
          />
        ) : null}
      </AccordionContent>
    </AccordionItem>
  );
}

/** "Was this workup done?": the review method, the review's cost, and its findings. */
function WorkupReviewPanel({ index, space }: { index: number; space: GuidelineSpace }) {
  const s = usePatient();
  const busy = isBusy(s);
  // The decision models only where the site offers them (site config workup_decision_model.enabled,
  // workup_note_decision_model.enabled).
  const meta = useQuery(metaOptions()).data;
  const offered = meta?.workup_decision_model !== false;
  const noteOffered = meta?.workup_note_decision_model !== false;
  const methods = METHODS.filter((m) => offered || m.id !== "decision_model");
  useEffect(() => {
    if (!offered && s.workupMethod === "decision_model") setPatient({ workupMethod: "full_notes" });
  }, [offered, s.workupMethod]);
  // The note-by-note check follows the session's "Checks with" choice (the LLM where MatchEval is turned off).
  const choice = useCheckEngine();
  const method = followEngine(s.workupMethod, choice, noteOffered);
  const noteMethod = isNoteMethod(method) ? method : null;
  const extraction = usesExtraction(method);
  const hasNotes = !!s.notesText.trim();
  const tooLong = s.notesText.length > MAX_NOTE_CHARACTERS;
  const review = s.reviews[index];
  const action =
    method === "extraction_sql"
      ? "Check workup with the SQL agent"
      : method === "extractions"
        ? "Check workup with extraction queries"
        : method === "decision_model"
          ? "Check workup with the decision model"
          : method === "note_llm"
            ? "Ask the LLM about each note"
            : method === "note_decision_model"
              ? "Read each note with MatchEval + adapter"
              : "Review workup in the notes";
  const local = method === "decision_model" || method === "note_decision_model";
  return (
    <section className="flex flex-col gap-3 rounded-md border border-gray-200 bg-slate-50 p-3">
      <div>
        <h4 className="text-sm font-semibold">Was this workup done?</h4>
        <p className="text-xs text-gray-600">
          Choose how to review the listed items in the clinical notes. The LLM methods use the
          guideline concordance connection (full-note review and agentic search also its enabled
          backup); the decision models run in this app. The patient summary is not used as evidence
          of what was done.
        </p>
      </div>
      <fieldset className="flex flex-col gap-2" disabled={busy}>
        <legend className="mb-1 text-xs font-medium text-gray-600">Review method</legend>
        <div className="flex flex-col gap-1">
          <GuidelineCheckToggle
            check="workup"
            active={noteMethod ? engineFor(choice, noteOffered) : null}
            disabled={busy}
            onChoose={(engine) => {
              setPatient({ workupMethod: NOTE_METHODS[engine] });
            }}
          />
          <small className="text-xs leading-snug text-gray-600">
            {noteMethod
              ? NOTE_HELP[noteMethod]
              : "Note by note: each note is asked about each item, by MatchEval with its guideline adapter in this app or by the LLM. Choose one, or another method below."}
          </small>
        </div>
        <p className="mt-1 text-xs font-medium text-gray-600">Other methods</p>
        <RadioGroup<WorkupMethod | null>
          // Null (none of these chosen) while the toggle's note-by-note check is.
          value={noteMethod ? null : method}
          disabled={busy}
          onValueChange={(value) => {
            if (value) setPatient({ workupMethod: value });
          }}
        >
          {methods.map((m) => (
            <Label key={m.id} className="items-start gap-2 font-normal">
              <RadioGroupItem value={m.id} className="mt-0.5" />
              <span className="flex flex-col gap-0.5 leading-snug">
                <strong className="text-sm font-medium">{m.label}</strong>
                <small className="text-xs text-gray-600">{m.help}</small>
              </span>
            </Label>
          ))}
        </RadioGroup>
      </fieldset>
      {extraction ? (
        <div className="flex flex-col gap-1.5">
          <Label className="gap-2 font-normal">
            <Checkbox
              checked={s.extractionLevels === "document_and_patient"}
              disabled={busy}
              onCheckedChange={(checked) => {
                setPatient({ extractionLevels: checked ? "document_and_patient" : "document" });
              }}
            />
            Also build a patient-level record from all notes (more requests)
          </Label>
          <CostEstimate index={index} />
        </div>
      ) : method === "note_llm" ? (
        <NoteCostEstimate index={index} />
      ) : null}
      <div className="flex flex-wrap items-end gap-2">
        <Button
          disabled={busy || !hasNotes || tooLong || !s.retrievalJobId}
          onClick={() => {
            // The note-by-note check runs on the engine the toggle shows.
            if (method !== s.workupMethod) setPatient({ workupMethod: method });
            reviewWorkup(index);
          }}
        >
          {action}
        </Button>
      </div>
      <p className="text-xs text-gray-600">
        {hasNotes
          ? "Conditional items may not apply. Missing documentation does not mean “not done.”"
          : "Add notes under Patient → Clinical notes, or choose a patient with notes, to review the workup."}
        {extraction ? " Structured extraction quotes the original notes." : ""}
        {method === "decision_model"
          ? " The decision model cites passages of the original notes; check each one in its note."
          : ""}
        {noteMethod ? " Note-by-note results cite whole notes; read each cited note." : ""}
      </p>
      {local ? null : (
        <EndpointNotice
          tasks={method === "extraction_sql" ? ["workup", "workup_sql"] : ["workup"]}
        />
      )}
      {review ? <Findings review={review} space={space} /> : null}
    </section>
  );
}

/** What a note-by-note LLM review of this space would send (the server counts it; no model calls). */
function NoteCostEstimate({ index }: { index: number }) {
  const s = usePatient();
  const ready = !!s.retrievalJobId && !!s.notesText.trim();
  // Counted once typing in the notes pauses, not at each keystroke.
  const [version, setVersion] = useState(s.notesVersion);
  useEffect(() => {
    const timer = setTimeout(() => {
      setVersion(s.notesVersion);
    }, 600);
    return () => {
      clearTimeout(timer);
    };
  }, [s.notesVersion]);
  const cost = useQuery({
    queryKey: ["note-cost", s.retrievalJobId, index, version],
    queryFn: () => {
      const now = getPatient();
      return api.post<NoteCost>("/api/guidelines/workup/note-cost", {
        text: now.notesText,
        notes: now.notes,
        retrieval_job_id: now.retrievalJobId,
        space_index: index,
      });
    },
    enabled: ready && version === s.notesVersion,
    staleTime: 60_000,
    retry: false,
  });
  const text = !ready
    ? "Add clinical notes to count the requests this sends."
    : cost.data
      ? `${noteCostLine(cost.data)} Every note goes to the guideline concordance connection; use only an endpoint authorized for them.`
      : cost.isError
        ? cost.error.message
        : "Counting the requests this sends…";
  return (
    <p role="status" className={cn("text-xs", cost.isError ? "text-red-700" : "text-gray-700")}>
      {text}
    </p>
  );
}

/** What an extraction review of this space would send (the server estimates it; no model calls). */
function CostEstimate({ index }: { index: number }) {
  const s = usePatient();
  const method = s.workupMethod === "extraction_sql" ? "extraction_sql" : "extractions";
  const ready = !!s.retrievalJobId && !!s.notesText.trim();
  // Estimated once typing in the notes pauses, not at each keystroke.
  const [version, setVersion] = useState(s.notesVersion);
  useEffect(() => {
    const timer = setTimeout(() => {
      setVersion(s.notesVersion);
    }, 600);
    return () => {
      clearTimeout(timer);
    };
  }, [s.notesVersion]);
  const cost = useQuery({
    queryKey: [
      "extraction-cost",
      s.retrievalJobId,
      index,
      s.extractionLevels,
      method,
      version,
      recordsBody(s).patient_id,
    ],
    queryFn: () => {
      const now = getPatient();
      return api.post<ExtractionCost>("/api/guidelines/workup/extraction-cost", {
        text: now.notesText,
        notes: now.notes,
        retrieval_job_id: now.retrievalJobId,
        space_index: index,
        extraction_levels: now.extractionLevels,
        method,
        patient_id: recordsBody(now).patient_id,
      });
    },
    enabled: ready && version === s.notesVersion,
    staleTime: 60_000,
    retry: false,
  });
  const text = !ready
    ? "Add clinical notes to estimate what extraction sends."
    : cost.data
      ? `${costLine(cost.data)}${
          cost.data.reused_extraction
            ? ""
            : " Notes go to the guideline concordance connection; use only an endpoint authorized for them."
        }`
      : cost.isError
        ? cost.error.message
        : "Estimating what this sends…";
  return (
    <p role="status" className={cn("text-xs", cost.isError ? "text-red-700" : "text-gray-700")}>
      {text}
    </p>
  );
}
