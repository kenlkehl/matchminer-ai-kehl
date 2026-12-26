import { useQuery } from "@tanstack/react-query";
import { getRouteApi } from "@tanstack/react-router";
import { Fragment, type ReactNode, useState } from "react";

import { PageHeader } from "@/components/page-header";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import {
  Table,
  TableBody,
  TableCell,
  TableFooter,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

import { LegendItem, Meter, ThinSegmentedBar } from "./charts";
import { BackToRuns, Section } from "./common";
import { num, stamp } from "./format";
import { concordanceOptions } from "./queries";
import type {
  Cell,
  ConcordanceRun,
  DecisionModelEngine,
  GuidelinesStage,
  StageCounts,
  TreatmentAgreement,
  TreatmentStage,
  WorkupAgreement,
  WorkupItemRow,
  WorkupMetricBlock,
  WorkupStage,
  WorkupView,
} from "./types";

const route = getRouteApi("/_app/benchmarking/concordance/$runId");

/** Workup item states: done and not done are the validated categorical pair; unknown is the context grey. */
const ITEM_STATES: { key: "done" | "not_done" | "unknown"; label: string; color: string }[] = [
  { key: "done", label: "Done", color: "#257de0" },
  { key: "not_done", label: "Not done", color: "#f47230" },
  { key: "unknown", label: "Unknown", color: "#d1d5db" },
];
const SHOWN_ROWS = 15;

// --------------------------------------------------------------------------- formatting

/** A suppressed count: its number, or "<11" / "*". */
function cellCount(cell: Cell | null | undefined): string {
  if (!cell) return "–";
  if (cell.text) return cell.text;
  return cell.n === null ? "–" : cell.n.toLocaleString();
}

/** A suppressed count's percentage, or its suppression text. */
function cellPct(cell: Cell | null | undefined): string {
  if (!cell) return "–";
  if (cell.pct !== null) return `${cell.pct.toFixed(1)}%`;
  return cell.text ?? "–";
}

/** A fraction (0–1) as a percentage. */
function share(value: number | null | undefined): string {
  return value === null || value === undefined || !Number.isFinite(value)
    ? "–"
    : `${(value * 100).toFixed(1)}%`;
}

/** A counts.json value: a count, a suppressed count's text, or a fraction / median. */
function countValue(value: number | string | null | undefined, fraction = false): string {
  if (value === null || value === undefined) return "–";
  if (typeof value === "string") return value;
  if (fraction) return share(value);
  return Number.isInteger(value) ? value.toLocaleString() : num(value, 2);
}

function asNumber(value: number | string | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

// --------------------------------------------------------------------------- page

/** A grand retrospective run's guideline stages: spaces at the timepoints, workup completion and treatment concordance. */
export function ConcordanceRunPage() {
  const { runId } = route.useParams();
  const query = useQuery(concordanceOptions(runId));
  const run = query.data;
  return (
    <div className="flex flex-col gap-8">
      <div className="flex flex-col gap-3">
        <BackToRuns />
        <PageHeader title={`Guideline concordance: ${run ? `${run.folder} / ${run.name}` : ""}`}>
          <p>
            The grand retrospective&apos;s guideline stages on real patients. Each timepoint gets
            its top NCCN guideline space (TrialSpace retrieval, reranked by MatchEval&apos;s
            composite match score; no match below P(reasonable) 0.5). At each decision point (the
            last timepoint before a new treatment that starts within 30 days), the space&apos;s
            recommended workup is checked against the notes of the 60 days before it, and the
            treatment started is compared with the space&apos;s treatment options.
          </p>
          <p>Aggregates only: small cells are suppressed (see the note at the end).</p>
        </PageHeader>
      </div>
      {query.isPending ? (
        <Spinner className="size-6" />
      ) : query.isError ? (
        <p className="text-sm text-red-700">{query.error.message}</p>
      ) : run ? (
        <ConcordanceBody run={run} />
      ) : null}
    </div>
  );
}

type Engine = "llm" | "decision_model";

const ENGINE_LABELS: Record<Engine, string> = {
  llm: "LLM",
  decision_model: "MatchEval + adapter",
};

/** "Checks by: LLM | MatchEval + adapter": which engine's workup and treatment checks the page shows. */
function EngineToggle({ engine, onChange }: { engine: Engine; onChange: (e: Engine) => void }) {
  return (
    <div className="inline-flex flex-wrap items-center gap-2 text-xs">
      <span className="text-gray-500" id="concordance-engine-label">
        Workup and treatment checks by
      </span>
      <div
        role="radiogroup"
        aria-labelledby="concordance-engine-label"
        className="inline-flex rounded-md border border-gray-300 bg-white p-0.5"
      >
        {(["llm", "decision_model"] as const).map((value) => (
          <button
            key={value}
            type="button"
            role="radio"
            aria-checked={engine === value}
            className={
              engine === value
                ? "rounded bg-brand-blue px-2 py-0.5 font-medium text-white"
                : "rounded px-2 py-0.5 font-medium text-gray-600 hover:bg-gray-100"
            }
            onClick={() => {
              onChange(value);
            }}
          >
            {ENGINE_LABELS[value]}
          </button>
        ))}
      </div>
    </div>
  );
}

const shortName = (name: string | null | undefined) => (name ? name.split("/").pop() : null);

function engineText(e: DecisionModelEngine | null | undefined): string | null {
  if (!e) return null;
  const model = shortName(e.model) ?? "MatchEval";
  const adapter = shortName(e.adapter);
  const revision = e.adapter_revision ? ` @ ${e.adapter_revision.slice(0, 8)}` : "";
  return adapter ? `${model} + ${adapter}${revision}` : `${model} (no adapter)`;
}

function EngineLine({ run, engine }: { run: ConcordanceRun; engine: Engine }) {
  if (engine === "llm") {
    const model = shortName(run.llm_models?.workup ?? run.llm_models?.treatment);
    return (
      <p className="text-xs text-gray-500">
        The LLM labels{model ? ` (${model})` : ""}: the reference the adapters were compared with.
      </p>
    );
  }
  const workup = engineText(run.workup_decision_model?.engine);
  const treatment = engineText(run.treatment_decision_model?.engine);
  return (
    <p className="text-xs text-gray-500">
      MatchEval with its LoRA adapters, no LLM, on the same notes and treatments
      {workup ? `; workup: ${workup}` : ""}
      {treatment ? `; treatment: ${treatment}` : ""}. Cutoffs 0.5, not calibrated.
    </p>
  );
}

function NotComputed({ stage }: { stage: string }) {
  return (
    <p className="text-sm text-gray-600">
      MatchEval + adapter results for this stage have not been computed for this run: run the grand
      retrospective with <code>--stages {stage}</code>.
    </p>
  );
}

function ConcordanceBody({ run }: { run: ConcordanceRun }) {
  const dmAvailable = Boolean(run.workup_decision_model ?? run.treatment_decision_model);
  const [engine, setEngine] = useState<Engine>("llm");
  const dm = engine === "decision_model";
  const workup: WorkupView | null | undefined = dm ? run.workup_decision_model : run.workup;
  const treatment = dm ? run.treatment_decision_model : run.treatment;
  return (
    <>
      {run.guidelines ? <GuidelinesSection stage={run.guidelines} /> : null}
      {dmAvailable ? (
        <div className="flex flex-col gap-1">
          <EngineToggle engine={engine} onChange={setEngine} />
          <EngineLine run={run} engine={engine} />
        </div>
      ) : null}
      {workup ? (
        <WorkupSection
          stage={workup}
          engine={engine}
          agreement={dm ? (run.workup_decision_model?.agreement ?? null) : null}
        />
      ) : dm && run.workup ? (
        <NotComputed stage="workup_decision_model" />
      ) : null}
      {run.workup && !dm ? (
        <LoraSection stage={run.workup} folder={`${run.folder}/${run.name}`} />
      ) : null}
      {treatment ? (
        <TreatmentSection
          stage={treatment}
          concordant={run.concordant_verdicts}
          engine={engine}
          agreement={dm ? (run.treatment_decision_model?.agreement ?? null) : null}
        />
      ) : dm && run.treatment ? (
        <NotComputed stage="treatment_decision_model" />
      ) : null}
      {!run.guidelines && !run.workup && !run.treatment ? (
        <p className="text-sm text-gray-600">No guideline stage has written its counts yet.</p>
      ) : null}
      <p className="max-w-4xl text-xs text-gray-500">
        <span className="font-medium">Small cells.</span> {run.rule} Here a row with fewer than{" "}
        {run.small} decision points shows no metrics, and a row whose count is hidden (*) keeps its
        rates but not its other counts. The stages&apos; own report.md files are not shown (their
        breakdowns are not suppressed).
      </p>
    </>
  );
}

// --------------------------------------------------------------------------- shared pieces

function Stat({ label, value, note }: { label: string; value: string; note?: ReactNode }) {
  return (
    <div className="flex min-w-40 flex-col gap-0.5 rounded-lg border px-3 py-2">
      <span className="text-xs text-gray-600">{label}</span>
      <span className="text-lg font-semibold tabular-nums">{value}</span>
      {note ? <span className="text-xs text-gray-500">{note}</span> : null}
    </div>
  );
}

function Stats({ children }: { children: ReactNode }) {
  return <div className="flex flex-wrap gap-3">{children}</div>;
}

/** A share's meter and figure: the percentage of a suppressed cell (nothing drawn when it is hidden). */
function ShareBar({ pct, label }: { pct: number | null; label: string }) {
  if (pct === null) return null;
  return (
    <div className="w-32">
      <Meter value={pct} total={100} label={label} />
    </div>
  );
}

function Finished({ at }: { at: string | null }) {
  return at ? <span className="text-xs text-gray-500">Stage finished {stamp(at)}.</span> : null;
}

function ShowAll({
  total,
  all,
  onChange,
}: {
  total: number;
  all: boolean;
  onChange: (all: boolean) => void;
}) {
  if (total <= SHOWN_ROWS) return null;
  return (
    <Button
      variant="outline"
      size="xs"
      className="self-start"
      onClick={() => {
        onChange(!all);
      }}
    >
      {all ? `Show the first ${String(SHOWN_ROWS)}` : `Show all ${String(total)}`}
    </Button>
  );
}

// --------------------------------------------------------------------------- guidelines stage

function GuidelinesSection({ stage }: { stage: GuidelinesStage }) {
  const c: StageCounts = stage.counts ?? {};
  const [all, setAll] = useState(false);
  const diseases = all ? stage.diseases : stage.diseases.slice(0, SHOWN_ROWS);
  return (
    <Section
      title="Guideline spaces at the timepoints"
      description={
        <>
          The share of timepoints whose top guideline space is a match, and the diseases of the
          matched spaces. <Finished at={stage.finished_at} />
        </>
      }
    >
      <Stats>
        <Stat label="Timepoints" value={countValue(c.timepoints)} />
        <Stat
          label="With a matched space"
          value={cellPct(stage.matched)}
          note={`${countValue(c.timepoints_matched)} timepoints`}
        />
        <Stat
          label="Before a new treatment, matched"
          value={cellPct(stage.new_treatment_matched)}
          note={`${countValue(c.new_tx_timepoints_matched)} of ${countValue(c.new_tx_timepoints)}`}
        />
        <Stat
          label="Median top P(reasonable)"
          value={countValue(asNumber(c.median_top_reasonableness), false)}
        />
        <Stat
          label="Catalog"
          value={`${countValue(c.spaces)} spaces`}
          note={`${countValue(c.catalogs)} catalogs; ${countValue(c.matched_spaces)} spaces matched`}
        />
      </Stats>
      {stage.diseases.length ? (
        <div className="flex max-w-3xl flex-col gap-2">
          <h3 className="text-base font-semibold">Matched timepoints by disease</h3>
          <Table variant="list">
            <TableHeader>
              <TableRow>
                <TableHead>Disease</TableHead>
                <TableHead className="text-right">Timepoints</TableHead>
                <TableHead className="text-right">Share of matched</TableHead>
                <TableHead />
              </TableRow>
            </TableHeader>
            <TableBody>
              {diseases.map((d) => (
                <TableRow key={d.disease}>
                  <TableCell>{d.disease}</TableCell>
                  <TableCell className="text-right tabular-nums">
                    {cellCount(d.timepoints)}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{cellPct(d.timepoints)}</TableCell>
                  <TableCell>
                    <ShareBar pct={d.timepoints.pct} label={`${d.disease}: share of matched`} />
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          <ShowAll total={stage.diseases.length} all={all} onChange={setAll} />
        </div>
      ) : null}
    </Section>
  );
}

// --------------------------------------------------------------------------- workup stage

type ItemOrder = "checks" | "documented";

function WorkupSection({
  stage,
  engine = "llm",
  agreement = null,
}: {
  stage: WorkupView;
  engine?: Engine;
  agreement?: WorkupAgreement | null;
}) {
  const c: StageCounts = stage.counts ?? {};
  const checked = asNumber(c.decision_points_checked);
  return (
    <Section
      title={`Workup completion before treatment decisions${engine === "decision_model" ? " (MatchEval + adapter)" : ""}`}
      description={
        engine === "decision_model" ? (
          <>
            The same decision points, items and note units as the LLM&apos;s check, answered by
            MatchEval with the workup LoRA: an item is done when its highest probability over the
            note units reaches the cutoff, else not done. Completion is a decision point&apos;s
            share of items done. <Finished at={stage.finished_at} />
          </>
        ) : (
          <>
            For each decision point with a matched space, every recommended workup item (history and
            physical items left out) is checked note by note by the LLM: done when any note
            documents it, not done when every note was answered and none does, unknown when an
            answer failed and none says done. Completion is a decision point&apos;s share of items
            done. <Finished at={stage.finished_at} />
          </>
        )
      }
    >
      {agreement ? <WorkupAgreementTable agreement={agreement} /> : null}
      <Stats>
        <Stat
          label="Decision points"
          value={countValue(c.decision_points)}
          note={`${countValue(c.patients)} patients`}
        />
        <Stat
          label="With a matched space"
          value={countValue(c.decision_points_matched)}
          note={`${countValue(c.decision_points_checked)} checked (with notes)`}
        />
        <Stat
          label="Item checks"
          value={countValue(c.items)}
          note={`${countValue(c.fraction_items_done, true)} done`}
        />
        <Stat
          label="Mean completion"
          value={countValue(c.mean_completion, true)}
          note={`median ${countValue(c.median_completion, true)}`}
        />
        <Stat
          label="Every item done"
          value={countValue(c.decision_points_all_done)}
          note={`${countValue(c.decision_points_with_unknown)} with an unknown item`}
        />
      </Stats>
      {stage.completion.length ? (
        <div className="flex max-w-xl flex-col gap-2">
          <h3 className="text-base font-semibold">Completion per decision point</h3>
          <Table variant="list">
            <TableHeader>
              <TableRow>
                <TableHead>Items done</TableHead>
                <TableHead className="text-right">Decision points</TableHead>
                <TableHead className="text-right">Share</TableHead>
                <TableHead />
              </TableRow>
            </TableHeader>
            <TableBody>
              {stage.completion.map((b) => (
                <TableRow key={b.key}>
                  <TableCell>{b.label}</TableCell>
                  <TableCell className="text-right tabular-nums">
                    {cellCount(b.decision_points)}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">
                    {cellPct(b.decision_points)}
                  </TableCell>
                  <TableCell>
                    <ShareBar pct={b.decision_points.pct} label={`${b.label}: decision points`} />
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          {checked !== null ? (
            <p className="text-xs text-gray-500">
              Of {checked.toLocaleString()} checked decision points.
            </p>
          ) : null}
        </div>
      ) : null}
      {stage.by_guideline ? <WorkupByGuideline table={stage.by_guideline} /> : null}
      <WorkupByItem rows={stage.by_item} minimum={stage.min_item_checks} />
    </Section>
  );
}

function WorkupAgreementTable({ agreement }: { agreement: WorkupAgreement }) {
  const rows: { key: keyof WorkupAgreement["cells"]; label: string }[] = [
    { key: "both_done", label: "Both: done" },
    { key: "neither_done", label: "Both: not done" },
    { key: "llm_done_only", label: "LLM done, MatchEval not done" },
    { key: "dm_done_only", label: "MatchEval done, LLM not done" },
  ];
  return (
    <div className="flex max-w-xl flex-col gap-2">
      <h3 className="text-base font-semibold">Agreement with the LLM</h3>
      <Table variant="list">
        <TableHeader>
          <TableRow>
            <TableHead>Item checks</TableHead>
            <TableHead className="text-right">Items</TableHead>
            <TableHead className="text-right">Share</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((r) => (
            <TableRow key={r.key}>
              <TableCell>{r.label}</TableCell>
              <TableCell className="text-right tabular-nums">
                {cellCount(agreement.cells[r.key])}
              </TableCell>
              <TableCell className="text-right tabular-nums">
                {cellPct(agreement.cells[r.key])}
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      <p className="text-xs text-gray-500">
        Agreement {share(agreement.agreement)} over {cellCount(agreement.items_compared)} items both
        settled (done or not done); {cellCount(agreement.items_unsettled)} items the LLM left
        unknown are not compared.
      </p>
    </div>
  );
}

function TreatmentAgreementTable({ agreement }: { agreement: TreatmentAgreement }) {
  return (
    <div className="flex flex-col gap-2">
      <h3 className="text-base font-semibold">Agreement with the LLM</h3>
      <Stats>
        <Stat label="Same verdict" value={share(agreement.verdict_agreement)} />
        <Stat label="Listed or not" value={share(agreement.listed_agreement)} />
        <Stat label="Concordant or not" value={share(agreement.concordant_agreement)} />
        <Stat label="Checks compared" value={cellCount(agreement.checks_compared)} />
      </Stats>
      <Table variant="list">
        <TableHeader>
          <TableRow>
            <TableHead>LLM verdict \ MatchEval verdict</TableHead>
            {agreement.verdicts.map((v) => (
              <TableHead key={v.verdict} className="text-right whitespace-normal">
                {v.label}
              </TableHead>
            ))}
            <TableHead className="text-right">Total</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {agreement.confusion.map((row) => (
            <TableRow key={row.verdict}>
              <TableCell className="min-w-56 whitespace-normal">{row.label}</TableCell>
              {row.cells.map((cell, i) => (
                <TableCell
                  key={agreement.verdicts[i]?.verdict ?? i}
                  className="text-right tabular-nums"
                >
                  {cellCount(cell)}
                </TableCell>
              ))}
              <TableCell className="text-right tabular-nums">{cellCount(row.total)}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
}

function WorkupByGuideline({ table }: { table: NonNullable<WorkupStage["by_guideline"]> }) {
  const [all, setAll] = useState(false);
  const rows = all ? table.rows : table.rows.slice(0, SHOWN_ROWS);
  if (!table.rows.length) return null;
  return (
    <div className="flex flex-col gap-2">
      <h3 className="text-base font-semibold">By guideline</h3>
      <Table variant="list">
        <TableHeader>
          <TableRow>
            <TableHead>Guideline</TableHead>
            <TableHead className="text-right">Decision points</TableHead>
            <TableHead className="text-right">Item checks</TableHead>
            <TableHead className="text-right">Items done</TableHead>
            <TableHead />
            <TableHead className="text-right">Mean completion</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((r) => (
            <TableRow key={r.guideline}>
              <TableCell className="min-w-56 whitespace-normal">{r.guideline}</TableCell>
              <TableCell className="text-right tabular-nums">
                {cellCount(r.decision_points)}
              </TableCell>
              <TableCell className="text-right tabular-nums">{cellCount(r.items)}</TableCell>
              <TableCell className="text-right tabular-nums">{share(r.done_share)}</TableCell>
              <TableCell>
                <ShareBar
                  pct={r.done_share === null ? null : r.done_share * 100}
                  label={`${r.guideline}: items done`}
                />
              </TableCell>
              <TableCell className="text-right tabular-nums">{share(r.mean_completion)}</TableCell>
            </TableRow>
          ))}
        </TableBody>
        <TableFooter>
          <TableRow>
            <TableCell className="font-medium">{table.total.guideline}</TableCell>
            <TableCell className="text-right tabular-nums">
              {cellCount(table.total.decision_points)}
            </TableCell>
            <TableCell className="text-right tabular-nums">
              {cellCount(table.total.items)}
            </TableCell>
            <TableCell className="text-right tabular-nums">
              {share(table.total.done_share)}
            </TableCell>
            <TableCell />
            <TableCell className="text-right tabular-nums">
              {share(table.total.mean_completion)}
            </TableCell>
          </TableRow>
        </TableFooter>
      </Table>
      <ShowAll total={table.rows.length} all={all} onChange={setAll} />
    </div>
  );
}

/** The share done of an item's checks (hidden cells sort last). */
function doneShare(row: WorkupItemRow): number {
  return row.done.pct ?? Number.POSITIVE_INFINITY;
}

function WorkupByItem({ rows, minimum }: { rows: WorkupItemRow[]; minimum: number }) {
  const [order, setOrder] = useState<ItemOrder>("checks");
  const [all, setAll] = useState(false);
  if (!rows.length) return null;
  const sorted = order === "checks" ? rows : [...rows].sort((a, b) => doneShare(a) - doneShare(b));
  const shown = all ? sorted : sorted.slice(0, SHOWN_ROWS);
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-3">
        <h3 className="text-base font-semibold">By item (at least {minimum} checks)</h3>
        <Button
          variant="outline"
          size="xs"
          onClick={() => {
            setOrder(order === "checks" ? "documented" : "checks");
          }}
        >
          {order === "checks" ? "Least often documented first" : "Most checked first"}
        </Button>
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-1">
        {ITEM_STATES.map((s) => (
          <LegendItem key={s.key} color={s.color}>
            {s.label}
          </LegendItem>
        ))}
      </div>
      <Table variant="list">
        <TableHeader>
          <TableRow>
            <TableHead>Item</TableHead>
            <TableHead className="text-right">Checks</TableHead>
            {ITEM_STATES.map((s) => (
              <TableHead key={s.key} className="text-right">
                {s.label}
              </TableHead>
            ))}
            <TableHead className="w-48" />
          </TableRow>
        </TableHeader>
        <TableBody>
          {shown.map((r) => {
            const hidden = ITEM_STATES.some((s) => r[s.key].text !== null);
            return (
              <TableRow key={r.item}>
                <TableCell className="min-w-56 whitespace-normal">{r.item}</TableCell>
                <TableCell className="text-right tabular-nums">
                  {r.checks.toLocaleString()}
                </TableCell>
                {ITEM_STATES.map((s) => (
                  <TableCell key={s.key} className="text-right tabular-nums">
                    {cellPct(r[s.key])}
                  </TableCell>
                ))}
                <TableCell>
                  {hidden ? null : (
                    <ThinSegmentedBar
                      label={`${r.item}: item states`}
                      parts={ITEM_STATES.map((s) => ({
                        key: s.key,
                        label: s.label.toLowerCase(),
                        value: r[s.key].n ?? 0,
                        color: s.color,
                      }))}
                    />
                  )}
                </TableCell>
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
      <ShowAll total={rows.length} all={all} onChange={setAll} />
    </div>
  );
}

// --------------------------------------------------------------------------- workup LoRA

const LEVELS: ["per_question" | "per_patient_item", string][] = [
  ["per_question", "Per question (note unit × item)"],
  ["per_patient_item", "Per patient item (any note)"],
];

function MetricCells({ m }: { m: WorkupMetricBlock | null }) {
  return (
    <>
      <TableCell className="text-right tabular-nums">{cellCount(m?.n)}</TableCell>
      <TableCell className="text-right tabular-nums">{cellCount(m?.positives)}</TableCell>
      {(["auroc", "average_precision", "agreement", "precision", "recall"] as const).map((k) => (
        <TableCell key={k} className="text-right tabular-nums">
          {num(m?.[k])}
        </TableCell>
      ))}
    </>
  );
}

function LoraSection({ stage, folder }: { stage: WorkupStage; folder: string }) {
  const { label_data: data, evaluations } = stage.lora;
  return (
    <Section
      title="Workup LoRA distillation fidelity"
      description={
        <>
          How closely the decision model, with or without the workup LoRA, reproduces the
          teacher&apos;s (Nemotron&apos;s) note-by-note workup labels of these decision points
          (training.workup_notes evaluate on the label data): per question (one note unit and one
          item) and per patient item (an item done in any of the decision point&apos;s notes; the
          model&apos;s maximum P(done) over the notes). Agreement, precision and recall are at the
          model&apos;s done cutoff.
        </>
      }
    >
      {data ? (
        <p className="text-sm text-gray-600">
          Label data: {cellCount(data.decision_points)} decision points, {cellCount(data.items)}{" "}
          item checks, {cellCount(data.note_rows)} notes
          {data.lookback_days ? ` (the ${String(data.lookback_days)} days before each)` : ""};{" "}
          {data.labeled ? "labeled." : "not labeled yet."}
        </p>
      ) : null}
      {evaluations.length ? (
        <Table variant="list" className="[&_td]:px-2 [&_th]:px-2">
          <TableHeader>
            <TableRow>
              <TableHead>Evaluation</TableHead>
              <TableHead>Level</TableHead>
              <TableHead className="text-right">n</TableHead>
              <TableHead className="text-right">Done (teacher)</TableHead>
              <TableHead className="text-right">AUROC</TableHead>
              <TableHead className="text-right">AP</TableHead>
              <TableHead className="text-right">Agreement</TableHead>
              <TableHead className="text-right">Precision</TableHead>
              <TableHead className="text-right">Recall</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {evaluations.map((e) => (
              <Fragment key={e.tag}>
                {LEVELS.map(([level, label], i) => (
                  <TableRow key={level}>
                    {i === 0 ? (
                      <TableCell rowSpan={LEVELS.length} className="align-top">
                        <p className="font-medium">{e.tag}</p>
                        <p className="text-xs text-gray-600">
                          {e.adapter ? (
                            <>
                              <Badge variant="secondary">LoRA</Badge> {e.adapter}
                            </>
                          ) : (
                            <Badge variant="outline">no LoRA</Badge>
                          )}
                        </p>
                        <p className="text-xs text-gray-500">
                          {e.model ?? "default model"}
                          {e.split ? ` · ${e.split} split` : ""}
                          {e.cutoff !== null ? ` · cutoff ${num(e.cutoff, 2)}` : ""}
                        </p>
                        <p className="text-xs text-gray-500">evaluated {stamp(e.written)}</p>
                      </TableCell>
                    ) : null}
                    <TableCell className="whitespace-nowrap">{label}</TableCell>
                    <MetricCells m={e[level]} />
                  </TableRow>
                ))}
              </Fragment>
            ))}
          </TableBody>
        </Table>
      ) : (
        <div className="flex max-w-4xl flex-col gap-1 text-sm text-gray-600">
          <p className="font-medium text-gray-900">Not yet evaluated.</p>
          <p>
            Evaluate a decision model against the labels (once they are prepared), for example with
            and without the workup LoRA:
          </p>
          <pre className="overflow-x-auto rounded-md bg-gray-50 p-2 text-xs">
            {`python -m matchminer_ai.training.workup_notes evaluate \\\n` +
              `  --data-dir <benchmark root>/${folder}/workup/label_data \\\n` +
              "  --split test --tag <tag> [--adapter <workup LoRA>]"}
          </pre>
          <p>Each run writes metrics_&lt;tag&gt;.json there, and it appears here.</p>
        </div>
      )}
    </Section>
  );
}

// --------------------------------------------------------------------------- treatment stage

function TreatmentSection({
  stage,
  concordant,
  engine = "llm",
  agreement = null,
}: {
  stage: TreatmentStage;
  concordant: string[];
  engine?: Engine;
  agreement?: TreatmentAgreement | null;
}) {
  const c: StageCounts = stage.counts ?? {};
  const k = stage.concordance;
  const [all, setAll] = useState(false);
  const rows = all ? stage.by_guideline : stage.by_guideline.slice(0, SHOWN_ROWS);
  return (
    <Section
      title={`Treatment concordance with the matched guideline space${engine === "decision_model" ? " (MatchEval + adapter)" : ""}`}
      description={
        <>
          For each timepoint followed by a new treatment within 30 days whose top space is a match
          and lists treatment options, the treatment started (the agents first given then, and
          &quot;clinical trial&quot; for a trial start) is compared with the space&apos;s options
          {engine === "decision_model"
            ? " by MatchEval with the treatment-check LoRA (the same checks the LLM answered; verdicts by the LLM check's rules)."
            : " by the LLM."}
          Concordant: {concordant.map((v) => v.replace(/_/g, " ")).join(" or ")} (a listed option
          whose conditions hold or are not settled by the summary), among checks with a verdict
          other than too vague. <Finished at={stage.finished_at} />
        </>
      }
    >
      <Stats>
        <Stat
          label="Timepoints before a new treatment"
          value={countValue(c.timepoints)}
          note={`${countValue(c.patients)} patients`}
        />
        <Stat
          label="Checked"
          value={countValue(c.timepoints_checked)}
          note={`${countValue(c.decision_points_checked)} decision points`}
        />
        <Stat
          label="Concordant (timepoints)"
          value={cellPct(k?.timepoints.concordant)}
          note={`strictly listed ${cellPct(k?.timepoints.listed)}`}
        />
        <Stat
          label="Concordant (decision points)"
          value={cellPct(k?.decision_points.concordant)}
          note={`of ${cellCount(k?.decision_points.decided)} with a verdict`}
        />
        {c.timepoints_space_without_options !== undefined ? (
          <Stat
            label="Space without options"
            value={countValue(c.timepoints_space_without_options)}
            note="matched, not checked"
          />
        ) : null}
      </Stats>
      {agreement ? <TreatmentAgreementTable agreement={agreement} /> : null}
      {stage.verdicts.length ? (
        <div className="flex flex-col gap-2">
          <h3 className="text-base font-semibold">Verdicts</h3>
          <Table variant="list">
            <TableHeader>
              <TableRow>
                <TableHead>Verdict</TableHead>
                <TableHead className="text-right">Timepoints</TableHead>
                <TableHead className="text-right">Share</TableHead>
                <TableHead />
                <TableHead className="text-right">Decision points</TableHead>
                <TableHead className="text-right">Share</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {stage.verdicts.map((v) => (
                <TableRow key={v.verdict}>
                  <TableCell className="min-w-72 whitespace-normal">
                    {v.label} {v.concordant ? <Badge variant="secondary">concordant</Badge> : null}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">
                    {cellCount(v.timepoints)}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{cellPct(v.timepoints)}</TableCell>
                  <TableCell>
                    <ShareBar pct={v.timepoints.pct} label={`${v.label}: timepoints`} />
                  </TableCell>
                  <TableCell className="text-right tabular-nums">
                    {cellCount(v.decision_points)}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">
                    {cellPct(v.decision_points)}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      ) : null}
      {stage.by_guideline.length ? (
        <div className="flex flex-col gap-2">
          <h3 className="text-base font-semibold">Concordance by guideline (decision points)</h3>
          <Table variant="list">
            <TableHeader>
              <TableRow>
                <TableHead>Guideline</TableHead>
                <TableHead className="text-right">Decision points with a verdict</TableHead>
                <TableHead className="text-right">Concordant</TableHead>
                <TableHead />
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.map((r) => (
                <TableRow key={r.guideline}>
                  <TableCell className="min-w-56 whitespace-normal">{r.guideline}</TableCell>
                  <TableCell className="text-right tabular-nums">
                    {cellCount(r.decision_points)}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{cellPct(r.concordant)}</TableCell>
                  <TableCell>
                    <ShareBar
                      pct={r.concordant?.pct ?? null}
                      label={`${r.guideline}: concordant`}
                    />
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          <ShowAll total={stage.by_guideline.length} all={all} onChange={setAll} />
        </div>
      ) : null}
      {stage.options.length ? <Options options={stage.options} /> : null}
    </Section>
  );
}

function Options({ options }: { options: TreatmentStage["options"] }) {
  const [all, setAll] = useState(false);
  const shown = all ? options : options.slice(0, SHOWN_ROWS);
  return (
    <div className="flex flex-col gap-2">
      <h3 className="text-base font-semibold">Options most often matched</h3>
      <p className="max-w-4xl text-sm text-gray-600">
        The space&apos;s treatment options (catalog names) the check matched the treatment started
        to, among a guideline&apos;s decision points with a verdict other than too vague (any
        verdict, so an option can be matched under conditions that do not hold); guidelines with at
        least 11 such decision points.
      </p>
      <Table variant="list">
        <TableHeader>
          <TableRow>
            <TableHead>Guideline</TableHead>
            <TableHead>Option</TableHead>
            <TableHead className="text-right">Decision points</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {shown.map((g) => (
            <Fragment key={g.guideline}>
              {g.options.map((o, i) => (
                <TableRow key={o.name} className={i === 0 ? "border-t border-gray-200" : undefined}>
                  {i === 0 ? (
                    <TableCell
                      rowSpan={g.options.length}
                      className="min-w-56 align-top whitespace-normal"
                    >
                      {g.guideline}
                    </TableCell>
                  ) : null}
                  <TableCell className="whitespace-normal">{o.name}</TableCell>
                  <TableCell className="text-right tabular-nums">
                    {cellCount(o.decision_points)}
                  </TableCell>
                </TableRow>
              ))}
            </Fragment>
          ))}
        </TableBody>
      </Table>
      <ShowAll total={options.length} all={all} onChange={setAll} />
    </div>
  );
}
