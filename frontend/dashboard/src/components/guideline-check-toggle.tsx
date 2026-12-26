import { useQuery } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { cn } from "cn";
import { useId } from "react";

import type { Meta } from "@/lib/api";
import {
  CHECK_ENGINE_LABELS,
  type CheckEngine,
  engineFor,
  setCheckEngine,
  useCheckEngine,
} from "@/lib/guideline-checks";
import { llmOptions, metaOptions } from "@/lib/queries";

/** A guideline check with both engines: the note-by-note workup check, or the Treatment tab's treatment check. */
export type GuidelineCheck = "workup" | "treatment_check";

const ENGINES: CheckEngine[] = ["decision_model", "llm"];

/** Whether the site offers the check's decision model (meta's switches; an older server: offered). */
export const decisionOffered = (meta: Meta | undefined, check: GuidelineCheck) =>
  (check === "workup" ? meta?.workup_note_decision_model : meta?.treatment_check_decision_model) !==
  false;

/** The engine `check` uses in this session (the LLM where the site turns its decision model off). */
export function useCheckEngineFor(check: GuidelineCheck): {
  engine: CheckEngine;
  offered: boolean;
} {
  const choice = useCheckEngine();
  const offered = decisionOffered(useQuery(metaOptions()).data, check);
  return { engine: engineFor(choice, offered), offered };
}

/**
 * "Checks with: MatchEval + adapter | LLM", the same control wherever a guideline check has both engines. The choice
 * is the browser session's (changing it here changes it in every view). `active` is the engine shown chosen (null:
 * neither, as when another workup method is chosen; default: the check's engine). An option the site turns off, or
 * an LLM whose connection cannot send, is disabled with the reason.
 */
export function GuidelineCheckToggle({
  check,
  active,
  onChoose,
  disabled = false,
  className,
}: {
  check: GuidelineCheck;
  active?: CheckEngine | null;
  onChoose?: (engine: CheckEngine) => void;
  disabled?: boolean;
  className?: string;
}) {
  const label = useId();
  const { engine, offered } = useCheckEngineFor(check);
  const llm = useQuery(llmOptions());
  const status = llm.data?.guideline_checks?.[check];
  const shown = active === undefined ? engine : active;
  const reasons: Record<CheckEngine, string | null> = {
    decision_model: offered ? null : "MatchEval is turned off for this check on this dashboard.",
    // An older server reports no status: the check itself says what is missing.
    llm: !llm.data
      ? "Checking the LLM connection…"
      : status && !status.available
        ? status.reason
        : null,
  };
  return (
    <div className={cn("inline-flex flex-wrap items-center gap-2 text-xs", className)}>
      <span className="text-gray-500" id={label}>
        Checks with
      </span>
      <div
        role="radiogroup"
        aria-labelledby={label}
        className="inline-flex rounded-md border border-gray-300 bg-white p-0.5"
      >
        {ENGINES.map((value) => {
          const reason = reasons[value];
          const off = disabled || (reason !== null && shown !== value);
          return (
            <button
              key={value}
              type="button"
              role="radio"
              aria-checked={shown === value}
              disabled={off}
              title={reason !== null && shown !== value ? reason : undefined}
              className={cn(
                "rounded px-2 py-0.5 font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50",
                shown === value ? "bg-brand-blue text-white" : "text-gray-600 hover:bg-gray-100",
              )}
              onClick={() => {
                setCheckEngine(value);
                onChoose?.(value);
              }}
            >
              {CHECK_ENGINE_LABELS[value]}
            </button>
          );
        })}
      </div>
      {shown === "llm" && status ? (
        <span className="text-gray-500">
          {status.connection.label} ·{" "}
          <Link to="/status" className="link">
            change in Data and Models
          </Link>
        </span>
      ) : null}
      {shown === "llm" && status && !status.available && status.reason ? (
        <span className="text-red-700">{status.reason}</span>
      ) : null}
      {!offered && shown !== "decision_model" ? (
        <span className="text-gray-500">{reasons.decision_model}</span>
      ) : null}
    </div>
  );
}
