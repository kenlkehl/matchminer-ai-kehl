/**
 * "Checks with: MatchEval + adapter | LLM": the browser session's engine for the guideline checks that have both,
 * the note-by-note workup check (Patient-centric Guidelines, Guideline concordance reporting) and the Treatment
 * tab's treatment check. MatchEval runs in the app with the check's adapter (no LLM); the LLM is the session's
 * connection for the check's task (Data and Models).
 *
 * The choice is one per browser session (sessionStorage), shown as the same toggle in every such view; changing it
 * in one view changes it in all. Where the site turns a check's decision model off, that check uses the LLM.
 */
import { useSyncExternalStore } from "react";

export type CheckEngine = "decision_model" | "llm";

export const CHECK_ENGINE_LABELS: Record<CheckEngine, string> = {
  decision_model: "MatchEval + adapter",
  llm: "LLM",
};

export type NoteMethod = "note_llm" | "note_decision_model";

/** The note-by-note workup method of each engine. */
export const NOTE_METHODS: Record<CheckEngine, NoteMethod> = {
  decision_model: "note_decision_model",
  llm: "note_llm",
};

export const isNoteMethod = (method: string | null | undefined): method is NoteMethod =>
  method === "note_llm" || method === "note_decision_model";

const KEY = "mmai.guidelineChecks";
const listeners = new Set<() => void>();

function read(): CheckEngine {
  try {
    return sessionStorage.getItem(KEY) === "llm" ? "llm" : "decision_model";
  } catch {
    return "decision_model";
  }
}

let current: CheckEngine = read();

export function setCheckEngine(next: CheckEngine): void {
  current = next;
  try {
    sessionStorage.setItem(KEY, next);
  } catch {
    // storage unavailable: the choice lasts until the page reloads
  }
  for (const listener of listeners) listener();
}

/** The session's choice now (outside React). */
export const currentCheckEngine = (): CheckEngine => current;

/** The session's choice; every view re-renders when it changes. */
export function useCheckEngine(): CheckEngine {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => current,
  );
}

/** The engine a check uses: the session's choice, except the LLM where the site turns its decision model off. */
export const engineFor = (choice: CheckEngine, decisionOffered: boolean): CheckEngine =>
  choice === "decision_model" && !decisionOffered ? "llm" : choice;

/** A workup method with its note-by-note check on the session's engine (other methods unchanged). */
export function followEngine<M extends string>(
  method: M,
  choice: CheckEngine,
  decisionOffered: boolean,
): M | NoteMethod {
  return isNoteMethod(method) ? NOTE_METHODS[engineFor(choice, decisionOffered)] : method;
}
