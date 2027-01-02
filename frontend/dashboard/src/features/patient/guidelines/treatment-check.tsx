import { cn } from "cn";
import { useState } from "react";

import { GuidelineCheckToggle, useCheckEngineFor } from "@/components/guideline-check-toggle";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { api, type JobStart, waitForJob } from "@/lib/api";
import { CHECK_ENGINE_LABELS, type CheckEngine } from "@/lib/guideline-checks";

import { EndpointNotice } from "../fields";
import { getPatient, setPatient, usePatient } from "../store";
import type {
  DecisionTreatmentCheck,
  TreatmentCheck,
  TreatmentCheckEntry,
  TreatmentMatch,
  TreatmentVerdict,
} from "../types";

const MAX_PROPOSAL = 2000;
const KEEP = 10;

const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** Is `proposal` one of the space's treatment options? A job of the session with `engine` (MatchEval and its
 * adapter in the app, or the LLM); the checks are kept per search and space, newest first, in this tab only. */
async function checkTreatment(spaceIndex: number, proposal: string, engine: CheckEngine) {
  const s = getPatient();
  if (!s.retrievalJobId) return;
  const key = `${s.retrievalJobId}:${String(spaceIndex)}`;
  const id = `${String(Date.now())}-${Math.random().toString(36).slice(2, 8)}`;
  const update = (patch: Partial<TreatmentCheckEntry>) => {
    setPatient((p) => ({
      treatmentChecks: {
        ...p.treatmentChecks,
        [key]: (p.treatmentChecks[key] ?? []).map((e) => (e.id === id ? { ...e, ...patch } : e)),
      },
    }));
  };
  setPatient((p) => ({
    treatmentChecks: {
      ...p.treatmentChecks,
      [key]: [
        { id, proposal, engine, status: "running" as const },
        ...(p.treatmentChecks[key] ?? []),
      ].slice(0, KEEP),
    },
  }));
  try {
    const start = await api.post<JobStart>("/api/guidelines/treatment-check", {
      retrieval_job_id: s.retrievalJobId,
      space_index: spaceIndex,
      proposal,
      method: engine,
    });
    const result = await waitForJob<{ check: TreatmentCheck }>(start.job.id);
    update({ status: "done", result: result.check });
  } catch (e) {
    update({ status: "error", error: errorText(e) });
  }
}

/** "Is this treatment one of the options?": the Treatment tab's check of a proposed treatment. */
export function TreatmentCheckPanel({ index }: { index: number }) {
  const s = usePatient();
  const { engine } = useCheckEngineFor("treatment_check");
  const [proposal, setProposal] = useState("");
  const key = `${s.retrievalJobId ?? ""}:${String(index)}`;
  const checks = s.treatmentChecks[key] ?? [];
  const running = checks.some((c) => c.status === "running");
  const text = proposal.trim();
  const submit = () => {
    if (!text || running || !s.retrievalJobId) return;
    void checkTreatment(index, text, engine);
  };
  return (
    <section className="flex flex-col gap-3 rounded-md border border-gray-200 bg-slate-50 p-3">
      <div>
        <h4 className="text-sm font-semibold">Is a proposed treatment one of these options?</h4>
        <p className="text-xs text-gray-600">
          {engine === "decision_model"
            ? "MatchEval with its treatment-check adapter runs in this app and gives the probability that the treatment you enter is, or partly is, each of this space's listed options, and that the matched options' own conditions hold or do not hold from the patient summary. No patient text leaves the app. Its cutoffs are not calibrated."
            : "An LLM compares the treatment you enter with this space's listed options, and checks the matched options' own conditions against the patient summary."}{" "}
          The verdict comes from the same rules either way. It does not judge whether the treatment
          is appropriate.
        </p>
      </div>
      <GuidelineCheckToggle check="treatment_check" />
      <form
        className="flex flex-wrap items-center gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <Input
          aria-label="Proposed treatment"
          className="min-w-64 flex-1 bg-white"
          placeholder="For example: carboplatin, pemetrexed and pembrolizumab"
          value={proposal}
          maxLength={MAX_PROPOSAL}
          onChange={(e) => {
            setProposal(e.target.value);
          }}
        />
        <Button type="submit" disabled={!text || running || !s.retrievalJobId}>
          Check treatment
        </Button>
      </form>
      {engine === "llm" ? <EndpointNotice tasks={["treatment_check"]} /> : null}
      {checks.map((c) => (
        <CheckResult key={c.id} entry={c} />
      ))}
    </section>
  );
}

const TONE: Record<TreatmentVerdict, string> = {
  listed: "bg-emerald-100 text-emerald-900",
  listed_conditions_unclear: "bg-amber-100 text-amber-900",
  listed_conditions_not_met: "bg-amber-100 text-amber-900",
  off_pathway_only: "bg-amber-100 text-amber-900",
  partly_listed: "bg-amber-100 text-amber-900",
  not_listed: "bg-slate-200 text-slate-900",
  too_vague: "bg-slate-200 text-slate-900",
};

const CONDITIONS: Record<TreatmentMatch["conditions"], string> = {
  met: "Its conditions hold",
  not_met: "Its conditions do not hold",
  unclear: "The summary does not settle its conditions",
  none: "No conditions of its own",
};

function CheckResult({ entry }: { entry: TreatmentCheckEntry }) {
  if (entry.status === "running") {
    return (
      <div className="flex items-center gap-2 rounded-md border border-gray-200 bg-white p-3 text-sm">
        <Spinner className="size-3.5" /> Checking “{entry.proposal}”
        {entry.engine ? ` with ${CHECK_ENGINE_LABELS[entry.engine]}` : ""}…
      </div>
    );
  }
  if (entry.status === "error" || !entry.result) {
    return (
      <div className="rounded-md border border-red-200 bg-white p-3 text-sm text-red-800">
        “{entry.proposal}”: {entry.error ?? "The check failed."}
      </div>
    );
  }
  const r = entry.result;
  const decision = r.engine === "decision_model" ? r : null;
  return (
    <article className="flex flex-col gap-2 rounded-md border border-gray-200 bg-white p-3 text-sm">
      <p className="text-gray-700">
        <span className="font-medium text-gray-900">“{r.proposal}”</span>
        {r.engine !== "decision_model" && r.proposal_components.length ? (
          <span className="text-gray-500"> · read as {r.proposal_components.join(", ")}</span>
        ) : null}
      </p>
      <p>
        <span
          className={cn(
            "rounded-md px-2 py-0.5 text-sm font-semibold",
            r.verdict ? TONE[r.verdict] : "bg-red-100 text-red-900",
          )}
        >
          {r.headline}
        </span>
      </p>
      {r.matches.length ? (
        <ul className="flex flex-col gap-1.5">
          {r.matches.map((m) => (
            <li key={m.index} className="rounded border border-gray-100 bg-slate-50 px-2 py-1.5">
              <p>
                <span className="font-medium">{m.fit === "same" ? "Same as" : "Partly"}</span>{" "}
                option {m.index}: {m.option.name}
                {m.option.category ? (
                  <span className="text-gray-500"> · {m.option.category}</span>
                ) : null}
              </p>
              {m.differences ? (
                <p className="text-xs text-gray-700">Differs: {m.differences}</p>
              ) : null}
              <p className="text-xs text-gray-700">
                {CONDITIONS[m.conditions]}
                {m.conditions_note ? `: ${m.conditions_note}` : "."}
              </p>
              {decision ? <p className="text-xs text-gray-500">{matchProbabilities(m)}</p> : null}
            </li>
          ))}
        </ul>
      ) : null}
      {decision ? (
        <>
          <p className="text-xs text-gray-500">
            {decision.label} ({modelName(decision)})
            {decision.summary_used
              ? ""
              : " · No patient summary was read, so conditions could not be checked."}
          </p>
          <DecisionDetails check={decision} />
        </>
      ) : null}
      {r.engine !== "decision_model" && r.reason ? (
        <p className="text-gray-800">{r.reason}</p>
      ) : null}
      {r.engine !== "decision_model" ? (
        <p className="text-xs text-gray-500">
          {r.connection.label}
          {r.summary_used
            ? ""
            : " · No patient summary was sent, so conditions could not be checked."}
          {r.parse_status === "parsed" ? "" : ` · ${r.parse_status}`}
        </p>
      ) : null}
      {r.engine !== "decision_model" && (r.answer_text || r.reasoning_text) ? (
        <details className="text-xs">
          <summary className="cursor-pointer text-gray-600">
            The LLM&apos;s answer and reasoning
          </summary>
          <p className="mt-1 text-gray-500">{r.reasoning_note}</p>
          {r.reasoning_text ? (
            <pre className="mt-1 max-h-64 overflow-auto rounded bg-slate-50 p-2 whitespace-pre-wrap">
              {r.reasoning_text}
            </pre>
          ) : null}
          {r.answer_text ? (
            <pre className="mt-1 max-h-64 overflow-auto rounded bg-slate-50 p-2 whitespace-pre-wrap">
              {r.answer_text}
            </pre>
          ) : null}
        </details>
      ) : null}
    </article>
  );
}

const probability = (p: number | undefined) => (p === undefined ? "–" : p.toFixed(2));

/** "P(same) 0.91 · P(conditions hold) 0.80 · P(a condition does not hold) 0.05": MatchEval's answers behind a match. */
function matchProbabilities(m: TreatmentMatch) {
  return [
    m.fit === "same" ? `P(same) ${probability(m.p_same)}` : `P(partly) ${probability(m.p_partial)}`,
    `P(conditions hold) ${probability(m.p_conditions_met)}`,
    `P(a condition does not hold) ${probability(m.p_conditions_not_met)}`,
  ].join(" · ");
}

/** "MatchEval-1226 with MatchEval-TreatmentCheck-LoRA-1226". */
function modelName(check: DecisionTreatmentCheck) {
  const name = (value: string) => value.split("/").pop() ?? value;
  const { model_name: model, adapter } = check.model;
  return adapter ? `${name(model)} with ${name(adapter)}` : name(model);
}

/** MatchEval's probabilities and cutoffs, in place of an LLM's answer and reasoning. */
function DecisionDetails({ check }: { check: DecisionTreatmentCheck }) {
  const cutoffs = Object.entries(check.model.cutoffs);
  return (
    <details className="text-xs">
      <summary className="cursor-pointer text-gray-600">MatchEval&apos;s probabilities</summary>
      <ul className="mt-1 flex flex-col gap-0.5 text-gray-700">
        <li>P(too vague to compare) {probability(check.p_too_vague)}</li>
        <li>P(given on a clinical trial) {probability(check.p_on_clinical_trial)}</li>
        {check.matches.map((m) => (
          <li key={m.index}>
            Option {m.index}: {matchProbabilities(m)}
          </li>
        ))}
        {cutoffs.length ? (
          <li className="text-gray-500">
            Cutoffs (not calibrated):{" "}
            {cutoffs
              .map(([family, cut]) => `${family.replace("_", " ")} ${String(cut)}`)
              .join(", ")}
          </li>
        ) : null}
        <li className="text-gray-500">
          {check.model.model_name}
          {check.model.revision ? ` @ ${check.model.revision.slice(0, 8)}` : ""}
          {check.model.adapter ? ` + ${check.model.adapter}` : ""}
          {check.model.adapter_fingerprint
            ? ` @ ${check.model.adapter_fingerprint.slice(0, 8)}`
            : ""}
        </li>
      </ul>
    </details>
  );
}
