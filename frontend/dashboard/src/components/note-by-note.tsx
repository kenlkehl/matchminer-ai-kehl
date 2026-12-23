/**
 * The note-by-note workup checks' per-item block (`patients.workup_notes`): each note was asked about the
 * item on its own, by the LLM (method note_llm) or the decision model (note_decision_model), and the
 * patient-level answer was combined in code. Shared by the Patient-centric Guidelines findings and the
 * Guideline concordance reporting dialogs; each passes its own way of naming (and opening) a note.
 */
import type { ReactNode } from "react";

/** One note as a note-by-note result names it (numbered in the order supplied). */
export interface NoteRef {
  note_number: number;
  note_id?: string | null;
  note_date?: string | null;
  note_type?: string | null;
}

/** The LLM's combined answer: the notes that say the item was done, among the notes answered. */
export interface NoteByNoteLLM {
  engine: "llm";
  answer: "yes" | "no" | "unknown";
  notes: number;
  notes_answered: number;
  notes_yes: number;
  notes_failed: number;
  proportion_yes: number | null;
  min_yes_notes: number;
  /** Absent from the population item view (fetched per patient). */
  yes_notes?: (NoteRef & { explanation: string })[];
  per_note?: { note_number: number; done: "yes" | "no" | "unknown" }[];
}

/** The decision model's combined answer: the highest P(done) over the notes, and their distribution. */
export interface NoteByNoteDecision {
  engine: "decision_model";
  answer: "yes" | "no" | "unknown";
  notes: number;
  max_p_done: number;
  max_note?: NoteRef & { p_done: number };
  mean_p_done: number;
  median_p_done: number;
  p90_p_done: number;
  notes_at_or_above_cutoff: number;
  cutoffs: { done: number; not_done: number };
  histogram: { bins: number; counts: number[] };
  /** Absent from the population item view (fetched per patient). */
  top_notes?: (NoteRef & { p_done: number })[];
  /** Each note's P(done); population reviews keep only the five highest (top_notes). */
  per_note?: { note_number: number; p_done: number }[];
}

export type NoteByNote = NoteByNoteLLM | NoteByNoteDecision;

/** How a view names a note: a label, or a button that opens the note. */
export type RenderNote = (note: NoteRef) => ReactNode;

const P = (p: number) => p.toFixed(2);
const notes = (n: number) => `${String(n)} note${n === 1 ? "" : "s"}`;

/** "Note 3 · 2024-01-05 · Imaging": a note's number, date and type. */
export function noteRefLabel(note: NoteRef): string {
  return [
    `Note ${String(note.note_number)}`,
    note.note_date ? note.note_date.slice(0, 10) : "undated",
    note.note_type,
  ]
    .filter(Boolean)
    .join(" · ");
}

/** The block's answer in one line ("Done in 2 of 5 notes (40%)", "Highest P(done) 0.91 · note 3 ..."). */
export function noteByNoteLine(block: NoteByNote): string {
  if (block.engine === "llm") {
    const unread = block.notes_failed ? ` · ${notes(block.notes_failed)} unread` : "";
    const share =
      block.proportion_yes === null ? "" : ` (${String(Math.round(block.proportion_yes * 100))}%)`;
    return `Done in ${String(block.notes_yes)} of ${notes(block.notes_answered)}${share}${unread}`;
  }
  const where = block.max_note ? ` · ${noteRefLabel(block.max_note)}` : "";
  return (
    `Highest P(done) ${P(block.max_p_done)}${where} · ${String(block.notes_at_or_above_cutoff)} of ` +
    `${notes(block.notes)} at or above ${P(block.cutoffs.done)}`
  );
}

/** The block in a line (a table cell): the answer and, for the decision model, its distribution. */
export function NoteByNoteCompact({ block }: { block: NoteByNote }) {
  return (
    <span className="block text-xs text-gray-500">
      {noteByNoteLine(block)}
      {block.engine === "decision_model"
        ? ` · mean ${P(block.mean_p_done)} · median ${P(block.median_p_done)} · 90th percentile ${P(block.p90_p_done)}`
        : ""}
    </span>
  );
}

/** A 10-bin histogram of the notes' P(done), as small inline bars (bins at or above the cutoff in blue). */
export function PDoneHistogram({ counts, cutoff }: { counts: number[]; cutoff: number }) {
  const most = Math.max(1, ...counts);
  const bins = counts.length || 1;
  return (
    <figure className="flex flex-col gap-1">
      <div
        className="flex h-12 items-end gap-0.5"
        role="img"
        aria-label={`Notes by P(done): ${counts
          .map((n, i) => `${P(i / bins)}–${P((i + 1) / bins)}: ${String(n)}`)
          .join(", ")}`}
      >
        {counts.map((n, i) => (
          <div
            key={i}
            title={`P(done) ${P(i / bins)}–${P((i + 1) / bins)}: ${notes(n)}`}
            className={
              (i + 1) / bins > cutoff
                ? "w-4 rounded-t-sm bg-brand-blue"
                : "w-4 rounded-t-sm bg-gray-300"
            }
            style={{ height: `${String(n ? Math.max(8, (n / most) * 100) : 0)}%` }}
          />
        ))}
      </div>
      <figcaption className="flex w-[calc(10*1.125rem)] justify-between text-[0.65rem] text-gray-500">
        <span>0</span>
        <span>P(done)</span>
        <span>1</span>
      </figcaption>
    </figure>
  );
}

/**
 * The block in full: the LLM's yes notes with their explanations (and how many notes went unread), or
 * the decision model's highest note, its distribution, a histogram and (when kept) each note's score.
 */
export function NoteByNoteDetail({
  block,
  renderNote,
}: {
  block: NoteByNote;
  renderNote: RenderNote;
}) {
  if (block.engine === "llm") return <LLMDetail block={block} renderNote={renderNote} />;
  return <DecisionDetail block={block} renderNote={renderNote} />;
}

function LLMDetail({ block, renderNote }: { block: NoteByNoteLLM; renderNote: RenderNote }) {
  const yes = block.yes_notes ?? [];
  return (
    <div className="flex flex-col gap-1.5 text-sm">
      <p className="font-medium">{noteByNoteLine(block)}</p>
      {block.notes_failed ? (
        <p className="text-xs text-amber-800">
          {notes(block.notes_failed)} of {String(block.notes)} could not be read by the LLM (no
          valid answer after retries).
        </p>
      ) : null}
      {block.min_yes_notes > 1 ? (
        <p className="text-xs text-gray-600">
          Counted as done when at least {notes(block.min_yes_notes)} say so.
        </p>
      ) : null}
      {yes.length ? (
        <ul className="flex flex-col gap-1.5">
          {yes.map((note) => (
            <li key={note.note_number} className="border-l-2 border-emerald-300 pl-3">
              <span className="block text-xs text-gray-600">{renderNote(note)}</span>
              <span className="whitespace-pre-wrap text-gray-800">{note.explanation}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-xs text-gray-600">No note says it was done.</p>
      )}
    </div>
  );
}

function DecisionDetail({
  block,
  renderNote,
}: {
  block: NoteByNoteDecision;
  renderNote: RenderNote;
}) {
  const perNote = block.per_note;
  const top = block.top_notes ?? [];
  return (
    <div className="flex flex-col gap-1.5 text-sm">
      <p>
        <span className="font-medium">Highest P(done) {P(block.max_p_done)}</span>
        {block.max_note ? (
          <span className="text-xs text-gray-600"> · {renderNote(block.max_note)}</span>
        ) : null}
      </p>
      <p className="text-xs text-gray-700">
        {String(block.notes_at_or_above_cutoff)} of {notes(block.notes)} at or above the cutoff{" "}
        {P(block.cutoffs.done)}
        {block.cutoffs.not_done < block.cutoffs.done
          ? ` (unknown from ${P(block.cutoffs.not_done)})`
          : ""}{" "}
        · mean {P(block.mean_p_done)} · median {P(block.median_p_done)} · 90th percentile{" "}
        {P(block.p90_p_done)}
      </p>
      <PDoneHistogram counts={block.histogram.counts} cutoff={block.cutoffs.done} />
      {perNote?.length ? (
        <details className="text-xs">
          <summary className="cursor-pointer text-brand-blue hover:underline">
            Each note's P(done) · {notes(perNote.length)}
          </summary>
          <ul className="mt-1 grid grid-cols-[repeat(auto-fill,minmax(7rem,1fr))] gap-x-3 gap-y-0.5">
            {perNote.map((n) => (
              <li
                key={n.note_number}
                className={n.p_done >= block.cutoffs.done ? "font-semibold" : "text-gray-700"}
              >
                Note {String(n.note_number)}: {P(n.p_done)}
              </li>
            ))}
          </ul>
        </details>
      ) : top.length ? (
        <details className="text-xs">
          <summary className="cursor-pointer text-brand-blue hover:underline">
            Highest-scoring notes · {String(top.length)}
          </summary>
          <ul className="mt-1 flex flex-col gap-0.5">
            {top.map((n) => (
              <li key={n.note_number}>
                {renderNote(n)} · P(done) {P(n.p_done)}
              </li>
            ))}
          </ul>
        </details>
      ) : null}
    </div>
  );
}
