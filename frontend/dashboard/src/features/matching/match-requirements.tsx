import { useEffect, useRef, useSyncExternalStore } from "react";

import { Checkbox } from "@/components/ui/checkbox";
import { Label } from "@/components/ui/label";
import type { PairScores } from "@/lib/api";
import type { LLMPairResult, Scorer } from "@/lib/llm-decisions";

/**
 * Match requirements (user, 2026-12-02): the result lists (Patient-centric Trials, Find patients) show only the
 * pairs that meet every requirement checked. By default a pair must be a reasonable consideration and show no likely
 * common exclusion; each of the four specificity questions can be required too.
 *
 * - Decision model: reasonableness passes at the package's cutoff (`match.pass`, P(reasonable) >= 0.5 by default),
 *   each specificity question at P(yes) >= 0.5 (as "Matches based on"), and the common-exclusion question on its own
 *   pass (`boilerplate.pass`).
 * - LLM: the yes answers; the common-exclusion check passes unless the LLM answered "clearly excluded".
 * - A cohort without common exclusion criteria passes that requirement.
 */
export type Requirement =
  "reasonableness" | "boilerplate" | "cancer_type" | "burden" | "treatment_history" | "biomarker";
export type Requirements = Record<Requirement, boolean>;

const SPECIFIC = ["cancer_type", "burden", "treatment_history", "biomarker"] as const;

export const DEFAULT_REQUIREMENTS: Requirements = {
  reasonableness: true,
  boilerplate: true,
  cancer_type: false,
  burden: false,
  treatment_history: false,
  biomarker: false,
};

const SPECIFIC_NOTE =
  "the cohort specifically requires it and the patient's summary documents that the patient meets it (the decision model's P(yes) at least 0.5, or the LLM's yes). Cohorts open on this dimension are left out too.";

const OPTIONS: { key: Requirement; label: string; title: string }[] = [
  {
    key: "reasonableness",
    label: "Reasonable consideration",
    title:
      "Potentially eligible on the key criteria: the decision model's P(reasonable) at least the pass cutoff (0.5), or the LLM's yes.",
  },
  {
    key: "boilerplate",
    label: "No likely common exclusion",
    title:
      "The common-exclusion check did not find the patient likely excluded. Cohorts without common exclusion criteria pass.",
  },
  { key: "cancer_type", label: "Cancer type", title: `Cancer type: ${SPECIFIC_NOTE}` },
  { key: "burden", label: "Disease extent", title: `Disease extent: ${SPECIFIC_NOTE}` },
  {
    key: "treatment_history",
    label: "Treatment history",
    title: `Treatment history: ${SPECIFIC_NOTE}`,
  },
  { key: "biomarker", label: "Biomarker", title: `Biomarker: ${SPECIFIC_NOTE}` },
];

// One choice for the browser tab, shared by both lists; in memory only.
let current: Requirements = DEFAULT_REQUIREMENTS;
const listeners = new Set<() => void>();

export function setRequirements(patch: Partial<Requirements>) {
  current = { ...current, ...patch };
  for (const listener of listeners) listener();
}

export function useRequirements(): Requirements {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => current,
  );
}

export function anyRequired(requirements: Requirements): boolean {
  return Object.values(requirements).some(Boolean);
}

/** The requirements checked, in the toggles' order (as the Assistant's messages carry them). */
export function requiredKeys(requirements: Requirements): Requirement[] {
  return OPTIONS.map((o) => o.key).filter((key) => requirements[key]);
}

/** pass: meets every requirement checked; fail: misses one; unscored: not known yet (not scored, or partly). */
export type Verdict = "pass" | "fail" | "unscored";

function combine(checks: (boolean | null)[]): Verdict {
  if (checks.includes(false)) return "fail";
  if (checks.includes(null)) return "unscored";
  return "pass";
}

/** A pair's verdict from the decision model's answers. */
export function modelVerdict(scores: PairScores | undefined, req: Requirements): Verdict {
  const match = scores?.match ?? null;
  const boilerplate = scores?.boilerplate ?? null;
  const checks: (boolean | null)[] = [];
  if (req.reasonableness) checks.push(match ? match.pass : null);
  for (const key of SPECIFIC) if (req[key]) checks.push(match ? match[key] >= 0.5 : null);
  if (req.boilerplate)
    checks.push(boilerplate ? "skipped" in boilerplate || boilerplate.pass : null);
  return combine(checks);
}

/** A pair's verdict from the LLM's answers (an answer the LLM did not give validly does not meet a requirement). */
export function llmVerdict(result: LLMPairResult | undefined, req: Requirements): Verdict {
  const match = result?.match ?? null;
  const boilerplate = result?.boilerplate ?? null;
  const checks: (boolean | null)[] = [];
  if (req.reasonableness) checks.push(match ? match.reasonable === true : null);
  for (const key of SPECIFIC)
    if (req[key]) checks.push(match ? match.answers?.[key]?.answer === "yes" : null);
  if (req.boilerplate)
    checks.push(boilerplate ? "skipped" in boilerplate || boilerplate.excluded !== true : null);
  return combine(checks);
}

/** The session scorer's verdict for one result id. */
export function useVerdict(
  scorer: Scorer,
  scores: Record<string, PairScores>,
  llm: Record<string, LLMPairResult>,
): (id: string) => Verdict {
  const req = useRequirements();
  return scorer === "llm"
    ? (id) => llmVerdict(llm[id], req)
    : (id) => modelVerdict(scores[id], req);
}

/**
 * Split a list's rows (already narrowed by the view's other filters) by the requirements: the rows to show, how
 * many were hidden because they miss a requirement, and the ids still to score (in list order). With no
 * requirement checked every row shows and the ids to score are those without a match answer.
 */
export function applyRequirements<T extends { id: string }>(
  rows: T[],
  verdict: (id: string) => Verdict,
  hasMatch: (id: string) => boolean,
  req: Requirements,
): { shown: T[]; hidden: number; unscored: string[] } {
  if (!anyRequired(req))
    return {
      shown: rows,
      hidden: 0,
      unscored: rows.filter((r) => !hasMatch(r.id)).map((r) => r.id),
    };
  const shown: T[] = [];
  const unscored: string[] = [];
  let hidden = 0;
  for (const row of rows) {
    const v = verdict(row.id);
    if (v === "pass") shown.push(row);
    else if (v === "fail") hidden += 1;
    else unscored.push(row.id);
  }
  return { shown, hidden, unscored };
}

/**
 * With requirements checked and the decision model scoring, keep scoring the next `batch` unscored results until
 * `batch` results show or none is left unscored (user, 2026-12-02). Each id is asked for at most once per search;
 * a failed job stops it. The LLM scorer does not top up (its requests cost tokens); its button scores more.
 */
export function useTopUp({
  active,
  search,
  shown,
  unscored,
  busy,
  failed,
  score,
  batch,
}: {
  active: boolean;
  search: unknown;
  shown: number;
  unscored: string[];
  busy: () => boolean;
  failed: boolean;
  score: (ids: string[]) => void;
  batch: number;
}) {
  const asked = useRef<{ search: unknown; ids: Set<string> }>({ search: null, ids: new Set() });
  useEffect(() => {
    if (asked.current.search !== search) asked.current = { search, ids: new Set() };
    if (!active || failed || busy() || shown >= batch) return;
    const next = unscored.filter((id) => !asked.current.ids.has(id)).slice(0, batch);
    if (!next.length) return;
    for (const id of next) asked.current.ids.add(id);
    score(next);
  });
}

/** The requirement toggles, for a dark sidebar. */
export function MatchRequirementsFilter() {
  const req = useRequirements();
  return (
    <fieldset className="flex flex-col gap-1.5">
      <legend className="mb-1.5 text-xs font-semibold tracking-wider text-sidebar-foreground/60 uppercase">
        Match requirements
      </legend>
      {OPTIONS.map((option) => (
        <Label
          key={option.key}
          title={option.title}
          className="items-start gap-1.5 text-xs leading-snug font-normal text-gray-200"
        >
          <Checkbox
            className="mt-px size-3.5 shrink-0"
            checked={req[option.key]}
            onCheckedChange={(checked) => {
              setRequirements({ [option.key]: checked });
            }}
          />
          {option.label}
        </Label>
      ))}
      <p className="text-[11px] leading-snug text-gray-400">
        Cancer type through biomarker: the cohort requires it and the patient meets it.
      </p>
    </fieldset>
  );
}

/** How many results the requirements hide and how many are still to score, beside a list. */
export function RequirementsNote({
  hidden,
  unscored,
  noun,
}: {
  hidden: number;
  unscored: number;
  noun: string;
}) {
  if (!hidden && !unscored) return null;
  const parts = [];
  if (hidden) parts.push(`${String(hidden)} ${noun} hidden by the match requirements`);
  if (unscored) parts.push(`${String(unscored)} not scored yet`);
  return <p className="text-sm text-gray-600">{parts.join("; ")}.</p>;
}
