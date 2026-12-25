import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { getRouteApi } from "@tanstack/react-router";
import { cn } from "cn";
import { DownloadIcon } from "lucide-react";
import { Fragment, type ReactNode, useEffect, useRef, useState } from "react";

import { PageHeader } from "@/components/page-header";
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
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api, download, isActive, type Job, waitForJob } from "@/lib/api";

import {
  type Domain,
  domainOf,
  IntervalAxis,
  IntervalMark,
  LegendItem,
  ReliabilityPlot,
  STATE_COLORS,
  ThinSegmentedBar,
} from "./charts";
import { BackToRuns, Section, StateBar } from "./common";
import { count, duration, interval, num, signed, stamp, words } from "./format";
import { fidelityOptions, table1Options } from "./queries";
import type {
  CriteriaSample,
  DecisionScope,
  DecisionTables,
  ExportResult,
  FamilyMetrics,
  FidelityJob,
  FidelityMetrics,
  FidelityRun,
  GrandRetro,
  MeanInterval,
  PipelineRow,
  RankerDecision,
  RetrievalMetrics,
  Share,
  StageReceipt,
  Table1Cell,
  ValueInterval,
} from "./types";

const route = getRouteApi("/_app/benchmarking/fidelity/$runId");

const RANKERS: [string, string][] = [
  ["embeddinggemma2", "(a) EmbeddingGemma 2 (base)"],
  ["trialspace_round2", "(b) TrialSpace round 2"],
  ["trialspace_round2_decision", "(c) TrialSpace round 2 top K + decision reasonableness"],
  [
    "trialspace_round2_composite",
    "(d) TrialSpace round 2 top K + composite match score (as in the app)",
  ],
];
const SHORT: Record<string, string> = {
  embeddinggemma2: "(a)",
  trialspace_round2: "(b)",
  trialspace_round2_decision: "(c)",
  trialspace_round2_composite: "(d)",
};
const WORKFLOWS: [string, string][] = [
  ["patient_centric", "Trials for a patient (patient-centric)"],
  ["trial_centric", "Patients for a trial (trial-centric)"],
];
const DIFFERENCES: [string, string][] = [
  ["trialspace_round2", "embeddinggemma2"],
  ["trialspace_round2_decision", "trialspace_round2"],
  ["trialspace_round2_decision", "embeddinggemma2"],
  ["trialspace_round2_composite", "trialspace_round2_decision"],
  ["trialspace_round2_composite", "trialspace_round2"],
  ["trialspace_round2_composite", "embeddinggemma2"],
];
const FAMILY_LABELS: Record<string, string> = {
  reasonableness: "Reasonableness",
  cancer_type: "Cancer type",
  burden: "Burden",
  treatment_history: "Treatment history",
  biomarker: "Biomarker",
  boilerplate: "Boilerplate",
  "criterion (all lines)": "Criteria: all",
  "criterion (inclusion lines)": "Criteria: inclusion",
  "criterion (exclusion lines)": "Criteria: exclusion",
};
/** The rankers' own top-20 denominators (metrics.py ranker_label); ``k`` is (c)'s retriever depth. */
function denominatorLabel(ranker: string, k: number | null): string {
  if (ranker === "embeddinggemma2") return "A: EmbeddingGemma 2 top 20";
  if (ranker === "trialspace_round2") return "B: TrialSpace top 20";
  if (ranker === "trialspace_round2_decision")
    return `C: TrialSpace top ${k === null ? "K" : String(k)} reranked by the decision model`;
  if (ranker === "trialspace_round2_composite")
    return `D: TrialSpace top ${k === null ? "K" : String(k)} reranked by the composite match score (as in the app)`;
  return ranker;
}

/** Per-criterion rows restricted to the lines of MatchEval-reasonable pairs (grand retrospective). */
const REASONABLE_SUFFIX = " - MatchEval-reasonable pairs";

/** A question family's label; unknown families keep their own name. */
function familyLabel(family: string): string {
  if (family.endsWith(REASONABLE_SUFFIX)) {
    const base = family.slice(0, -REASONABLE_SUFFIX.length);
    return `${FAMILY_LABELS[base] ?? base} (MatchEval-reasonable pairs)`;
  }
  return FAMILY_LABELS[family] ?? family;
}

/** How a run names its rankers, workflows and decision scopes: the retro_fidelity runs' names, or the grand
 * retrospective's (evaluation/grand_retro/fidelity.py: B = TrialSpace order, D = MatchEval's composite rerank). */
interface Naming {
  rankers: [string, string][];
  short: Record<string, string>;
  workflows: [string, string][];
  scopes: [DecisionScope, string][];
  denominator: (ranker: string, k: number | null) => string;
  grand: GrandRetro | null;
}

const SCOPES: [DecisionScope, string][] = [
  ["pooled", "Both workflows pooled"],
  ["patient_centric", "Trials for a patient"],
  ["trial_centric", "Patients for a trial"],
];

const RETRO_NAMING: Naming = {
  rankers: RANKERS,
  short: SHORT,
  workflows: WORKFLOWS,
  scopes: SCOPES,
  denominator: denominatorLabel,
  grand: null,
};

/** A grand retrospective stage: from the server, or from metrics that name their source. */
function grandOf(run: FidelityRun): GrandRetro | null {
  if (run.grand_retro) return run.grand_retro;
  if (run.metrics?.source !== "grand_retro") return null;
  return {
    kind: run.metrics.retrieval_top1 ? "guidelines" : "trials",
    folder: "",
    top: 20,
    candidates: null,
  };
}

function namingOf(run: FidelityRun): Naming {
  const grand = grandOf(run);
  if (!grand) return RETRO_NAMING;
  const depth = grand.candidates === null ? "K" : String(grand.candidates);
  const top = String(grand.top);
  const short = { trialspace_round2: "B", trialspace_round2_composite: "D" };
  if (grand.kind === "guidelines") {
    return {
      rankers: [
        ["trialspace_round2", `B: TrialSpace order of the top ${depth} guideline spaces`],
        [
          "trialspace_round2_composite",
          "D: the same spaces reranked by MatchEval's composite match score (rank 1 = the top space)",
        ],
      ],
      short,
      workflows: [["patient_centric", "Guideline spaces for a timepoint"]],
      scopes: [
        ["pooled", "Pooled (clustered by patient)"],
        ["patient_centric", "Per timepoint"],
      ],
      denominator: (r) =>
        r === "trialspace_round2"
          ? `B: TrialSpace top ${depth} spaces`
          : r === "trialspace_round2_composite"
            ? `D: top ${depth} spaces reranked by the composite match score`
            : r,
      grand,
    };
  }
  return {
    rankers: [
      ["trialspace_round2", `B: TrialSpace order (top ${top} of ${depth})`],
      [
        "trialspace_round2_composite",
        `D: TrialSpace top ${depth} reranked by MatchEval's composite match score (as in the app)`,
      ],
    ],
    short,
    workflows: WORKFLOWS,
    scopes: SCOPES,
    denominator: (r) =>
      r === "trialspace_round2"
        ? `B: TrialSpace top ${top}`
        : r === "trialspace_round2_composite"
          ? `D: TrialSpace top ${depth} reranked by the composite match score (as in the app)`
          : r,
    grand,
  };
}

const BANDS = ["1-20", "21-50", "51-80", "81-100"];
/** Rank bands of the retriever's list: an ordinal blue ramp, nearest ranks darkest (validated --ordinal). */
const BAND_COLORS = ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef"];

/** A distillation-fidelity run: its stages, then retrieval and the decision model against the teacher. */
export function FidelityRunPage() {
  const { runId } = route.useParams();
  const query = useQuery(fidelityOptions(runId));
  const run = query.data;
  const naming = run ? namingOf(run) : RETRO_NAMING;
  const grand = naming.grand;
  const title = grand
    ? `Distillation fidelity: grand retrospective, ${grand.kind === "trials" ? "trial matching" : "NCCN guideline spaces"}${grand.folder ? ` (${grand.folder})` : ""}`
    : `Distillation fidelity: ${run?.name ?? ""}`;
  return (
    <div className="flex flex-col gap-8">
      <div className="flex flex-col gap-3">
        <BackToRuns />
        <PageHeader title={title}>
          {grand ? (
            <p>
              How closely MatchEval (the decision model) and TrialSpace retrieval reproduce the
              teacher&apos;s (Nemotron&apos;s) labels on the grand retrospective&apos;s own
              candidates: real patients, one sampled timepoint each,{" "}
              {grand.kind === "trials"
                ? "against the trial cohorts open that day and, trial-centric, the patients for sampled cohort-years"
                : "against the NCCN guideline spaces the workup and treatment checks use"}
              . The reference is the teacher&apos;s labels, not a clinician&apos;s review.
            </p>
          ) : (
            <p>
              How closely the distilled models (TrialSpace retrieval, its rerank by the decision
              model, and the decision model's questions) reproduce the teacher model's labels on
              real patients. The reference is the teacher's labels, not a clinician's review.
            </p>
          )}
          {run ? (
            <p>
              {run.updated ? `Status updated ${stamp(run.updated)}.` : null}
              {run.released ? " Teacher labeling has finished." : null}
            </p>
          ) : null}
        </PageHeader>
        {run?.metrics && !grand ? <ExportResults run={run} /> : null}
      </div>
      {query.isPending ? (
        <Spinner className="size-6" />
      ) : query.isError ? (
        <p className="text-sm text-red-700">{query.error.message}</p>
      ) : run ? (
        <>
          <Stages run={run} grand={grand !== null} />
          {run.metrics ? (
            <Results
              metrics={run.metrics}
              kBinding={run.k_binding}
              k={grand ? grand.candidates : retrieverDepth(run)}
              naming={naming}
            />
          ) : (
            <p className="text-sm text-gray-600">
              The results appear here when the metrics stage has run.
            </p>
          )}
          {run.metrics && !grand ? <Table1Section runId={run.id} /> : null}
          <Notes run={run} />
        </>
      ) : null}
    </div>
  );
}

// --------------------------------------------------------------------------- export

const enc = encodeURIComponent;

/**
 * Export results: the server draws the page's results as a PDF (in real mode with Table 1 and the metrics by
 * demographic group, small cells suppressed), then the browser downloads it.
 */
function ExportResults({ run }: { run: FidelityRun }) {
  const client = useQueryClient();
  const [job, setJob] = useState<Job<ExportResult> | null>(null);
  const polling = useRef<string | null>(null);
  const latest = job ?? run.exports.at(-1) ?? null;
  const save = () =>
    download(`/api/benchmarks/fidelity/${enc(run.id)}/report.pdf`, "fidelity-report.pdf");

  const follow = async (id: string) => {
    if (polling.current === id) return;
    polling.current = id;
    try {
      await waitForJob<ExportResult>(id, setJob, 1000);
    } finally {
      polling.current = null;
      void client.invalidateQueries({ queryKey: ["benchmarks", "fidelity", run.id] });
    }
  };
  const start = useMutation({
    mutationFn: async () => {
      const started = await api.post<{ job: Job<ExportResult> }>(
        `/api/benchmarks/fidelity/${enc(run.id)}/report`,
        {},
      );
      setJob(started.job);
      await follow(started.job.id);
      await save();
    },
  });
  const again = useMutation({ mutationFn: save });
  // An export started earlier (or in another tab) is still running: follow it.
  const serverActive = run.exports.findLast((j) => isActive(j));
  useEffect(() => {
    if (serverActive && !job) void follow(serverActive.id).catch(() => undefined);
  }, [serverActive?.id]);

  const active = isActive(latest) || start.isPending;
  const error = start.error ?? again.error;
  return (
    <div className="flex flex-wrap items-center gap-3">
      <Button
        disabled={active}
        onClick={() => {
          start.mutate();
        }}
      >
        {active ? <Spinner /> : <DownloadIcon />}
        Export results
      </Button>
      <span className="text-sm text-gray-600">
        {latest && isActive(latest) ? (
          <>
            {latest.message || "waiting for the worker"}
            {latest.total
              ? ` (step ${String(Math.min(latest.done + 1, latest.total))} of ${String(latest.total)})`
              : ""}
          </>
        ) : error ? (
          <span className="text-red-700">{error.message}</span>
        ) : run.report ? (
          <>
            PDF built {stamp(run.report.built)}.{" "}
            <button
              type="button"
              className="link"
              disabled={again.isPending}
              onClick={() => {
                again.mutate();
              }}
            >
              Download it again
            </button>
            {latest?.status === "done" && latest.result?.note ? (
              <span className="block text-xs text-gray-500">{latest.result.note}</span>
            ) : null}
          </>
        ) : (
          "A PDF of the results below, for sharing."
        )}
      </span>
    </div>
  );
}

// --------------------------------------------------------------------------- Table 1

function cellText(cell: Table1Cell | undefined): string {
  if (!cell) return "–";
  if (cell.text) return cell.text;
  if (!cell.n) return "0";
  return `${cell.n.toLocaleString()} (${(cell.pct ?? 0).toFixed(1)}%)`;
}

function shareText(value: Share | number | null | undefined): string {
  if (value === null || value === undefined || typeof value === "number") return "–";
  if (value.text) return value.text;
  return value.pct === null ? "–" : `${value.pct.toFixed(1)}%`;
}

/**
 * Table 1 of a real run: its patients and treatment starts, small cells suppressed as in the PDF. It comes from the
 * cache Export results writes (linking the run's patients to the EHR extract takes minutes), so before the first
 * export the section says to export.
 */
function Table1Section({ runId }: { runId: string }) {
  const query = useQuery(table1Options(runId));
  const data = query.data;
  const title = "Table 1: patients and treatment starts";
  if (query.isPending) return null;
  if (query.isError)
    return (
      <Section title={title}>
        <p className="text-sm text-red-700">{query.error.message}</p>
      </Section>
    );
  if (!data) return null;
  if (data.status === "unavailable")
    return (
      <Section title={title}>
        <p className="text-sm text-gray-600">{data.note}</p>
      </Section>
    );
  if (data.status === "not_built")
    return (
      <Section title={title}>
        <p className="text-sm text-gray-600">
          Table 1 is built with <span className="font-medium">Export results</span> (above): it
          links the run&apos;s patients to the EHR extract, which takes a few minutes, and then
          appears here.
        </p>
      </Section>
    );
  const { columns, age, sections } = data.table1;
  const link = data.linkage;
  return (
    <Section title={title} description={data.intro}>
      <Table variant="list" className="max-w-3xl">
        <TableHeader>
          <TableRow>
            <TableHead>Characteristic</TableHead>
            {columns.map((c) => (
              <TableHead key={c.key} className="text-right">
                {c.label} (N = {c.n.toLocaleString()})
              </TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          <TableRow>
            <TableCell>Age at treatment start, years, median (IQR)</TableCell>
            {columns.map((c) => {
              const a = age[c.key];
              return (
                <TableCell key={c.key} className="text-right tabular-nums">
                  {a?.median == null || a.q1 == null || a.q3 == null
                    ? "–"
                    : `${a.median.toFixed(0)} (${a.q1.toFixed(0)}–${a.q3.toFixed(0)})`}
                </TableCell>
              );
            })}
          </TableRow>
          {sections.map((section) => (
            <Fragment key={section.key}>
              <TableRow className="bg-gray-50">
                <TableCell colSpan={columns.length + 1} className="font-medium">
                  {section.label}, n (%)
                </TableCell>
              </TableRow>
              {section.rows.map((row) => (
                <TableRow key={row.category}>
                  <TableCell className="pl-6">{row.category}</TableCell>
                  {columns.map((c) => (
                    <TableCell key={c.key} className="text-right tabular-nums">
                      {cellText(row.cells[c.key])}
                    </TableCell>
                  ))}
                </TableRow>
              ))}
            </Fragment>
          ))}
        </TableBody>
      </Table>
      <div className="flex max-w-3xl flex-col gap-1 text-xs text-gray-500">
        <p>{data.method}</p>
        <p>
          Linkage to the registration records: {shareText(link.registration)} of treatment starts;
          recorded birth date {shareText(link.birth_date)}; index plan diagnosis code{" "}
          {shareText(link.plan_diagnosis)}.
        </p>
        <p>
          <span className="font-medium">Small cells.</span> {data.rule}
        </p>
        <p>Built {stamp(data.built_at)} with the last export.</p>
      </div>
    </Section>
  );
}

// --------------------------------------------------------------------------- stages

/** The stage receipt a job writes (benchmarking.py FIDELITY_STAGES); the embedding jobs have none here. A grand
 * retrospective stage's criteria sample is in candidates_criteria/, and its own receipt ("run") stands for metrics. */
function receiptOf(run: FidelityRun, job: string, grand: boolean): StageReceipt | undefined {
  if (grand && job === "criteria_sample") return run.stages.candidates_criteria;
  if (grand && job === "metrics") return run.stages.metrics ?? run.stages.run;
  return run.stages[receiptKey(job)];
}

function receiptKey(job: string): string {
  if (job === "retrieve") return "retrieval";
  const m = /^(decide|label)_(.+)$/.exec(job);
  if (m?.[1] && m[2]) return `${m[1] === "label" ? "labels" : "decide"}/${m[2]}`;
  return job;
}

function stageLabel(job: string): string {
  const fixed: Record<string, string> = {
    extraction: "Cohort extraction",
    patients: "Patients",
    cohort_table: "Cohort table",
    corpus: "Corpus and query samples",
    retrieve: "Retrieval",
    lists_ab: "Lists (a) and (b)",
    lists_c: "Lists (c): decision rerank",
    lists_d: "Lists (d): composite rerank",
    metrics: "Metrics",
    lists: "Candidate lists",
    criteria_sample: "Criteria line sample",
    label_match: "Teacher labels: match questions",
    label_criteria: "Teacher labels: criteria lines",
  };
  if (fixed[job]) return fixed[job];
  let m = /^embed_(.+)_(patients|cohorts)$/.exec(job);
  if (m?.[1] && m[2]) {
    const embedder = m[1] === "embeddinggemma2" ? "EmbeddingGemma 2" : words(m[1]);
    return `Embed ${m[2]}: ${embedder.replace("trialspace round2", "TrialSpace round 2")}`;
  }
  m = /^decide_(.+)$/.exec(job);
  if (m?.[1]) return `Decision model: ${words(m[1])}`;
  m = /^label_(.+)_(ab|c|d)$/.exec(job);
  if (m?.[1] && m[2])
    return `Teacher labels: ${words(m[1])}, lists ${m[2] === "ab" ? "(a)(b)" : `(${m[2]})`}`;
  return words(job);
}

/** A receipt's counts, nested objects flattened one level ("strata.x: 3"). */
function flatten(content: Record<string, unknown> | null): [string, string][] {
  const out: [string, string][] = [];
  const show = (v: unknown): string | null =>
    typeof v === "number"
      ? v.toLocaleString()
      : typeof v === "string" || typeof v === "boolean"
        ? String(v)
        : null;
  for (const [key, value] of Object.entries(content ?? {})) {
    const text = show(value);
    if (text !== null) out.push([words(key), text]);
    else if (value && typeof value === "object" && !Array.isArray(value)) {
      for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
        const t = show(v);
        if (t !== null) out.push([`${words(key)} · ${words(k)}`, t]);
      }
    }
  }
  return out;
}

function took(job: FidelityJob, now: number): string {
  if (!job.started) return "";
  if (job.state === "running") return `${duration(now - job.started)} so far`;
  return job.finished ? duration(job.finished - job.started) : "";
}

function Stages({ run, grand }: { run: FidelityRun; grand: boolean }) {
  const jobs = Object.entries(run.jobs);
  const counts: Record<string, number> = {};
  for (const [, job] of jobs) counts[job.state] = (counts[job.state] ?? 0) + 1;
  const allDone = jobs.length > 0 && jobs.every(([, j]) => j.state === "done");
  const [open, setOpen] = useState<boolean | null>(null);
  const shown = open ?? !allDone;
  const now = Date.now() / 1000;
  return (
    <Section
      title="Stages"
      action={
        jobs.length ? (
          <Button
            variant="outline"
            size="xs"
            onClick={() => {
              setOpen(!shown);
            }}
          >
            {shown ? "Hide stages" : "Show stages"}
          </Button>
        ) : null
      }
    >
      {jobs.length ? (
        <div className="max-w-2xl">
          <StateBar counts={counts} />
        </div>
      ) : (
        <p className="text-sm text-gray-600">The orchestrator has not written its status yet.</p>
      )}
      {shown && jobs.length ? (
        <Table variant="list">
          <TableHeader>
            <TableRow>
              <TableHead>Stage</TableHead>
              <TableHead>State</TableHead>
              <TableHead>Tries</TableHead>
              <TableHead>Started</TableHead>
              <TableHead>Took</TableHead>
              <TableHead>Receipt</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {jobs.map(([name, job]) => (
              <TableRow key={name}>
                <TableCell>
                  <p className="font-medium">{stageLabel(name)}</p>
                  <p className="font-mono text-xs text-gray-500">{name}</p>
                </TableCell>
                <TableCell>
                  <StateLabel state={job.state} exit={job.exit} />
                </TableCell>
                <TableCell className="tabular-nums">{job.tries || ""}</TableCell>
                <TableCell className="whitespace-nowrap text-gray-600">
                  {stamp(job.started)}
                </TableCell>
                <TableCell className="whitespace-nowrap text-gray-600">{took(job, now)}</TableCell>
                <TableCell>
                  <Receipt receipt={receiptOf(run, name, grand)} />
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      ) : null}
    </Section>
  );
}

function StateLabel({ state, exit }: { state: string; exit: number | null }) {
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
      <span
        aria-hidden
        className="size-2.5 rounded-full"
        style={{ background: STATE_COLORS[state] ?? "#d1d5db" }}
      />
      {state}
      {state === "failed" && exit !== null ? (
        <span className="text-xs text-gray-500">exit {exit}</span>
      ) : null}
    </span>
  );
}

function Receipt({ receipt }: { receipt: StageReceipt | undefined }) {
  const [all, setAll] = useState(false);
  if (!receipt) return null;
  const rows = flatten(receipt.content);
  const shown = all ? rows : rows.slice(0, 4);
  return (
    <div className="flex flex-col gap-0.5 text-xs text-gray-600">
      <div className="flex flex-wrap gap-x-3">
        {shown.map(([k, v]) => (
          <span key={k} className="whitespace-nowrap">
            {k} <span className="font-medium text-gray-900 tabular-nums">{v}</span>
          </span>
        ))}
        {rows.length > 4 ? (
          <button
            type="button"
            className="link"
            onClick={() => {
              setAll(!all);
            }}
          >
            {all ? "fewer" : `+${String(rows.length - 4)} more`}
          </button>
        ) : null}
      </div>
      <span className="text-gray-500">
        {receipt.finished_at ? `finished ${stamp(receipt.finished_at)}` : ""}
        {receipt.commit ? ` · commit ${receipt.commit.slice(0, 7)}` : ""}
      </span>
    </div>
  );
}

// --------------------------------------------------------------------------- results

/** Ranker (c)'s retriever depth K, from the lists (c) stage receipt. */
function retrieverDepth(run: FidelityRun): number | null {
  const k = run.stages.lists_c?.content?.k;
  return typeof k === "number" ? k : null;
}

/** Retrieval at other depths (``retrieval_top<k>``, the grand retrospective's guideline run), deepest first. */
function otherRetrievals(metrics: FidelityMetrics): RetrievalMetrics[] {
  const out: RetrievalMetrics[] = [];
  for (const [key, value] of Object.entries(metrics)) {
    if (/^retrieval_top\d+$/.test(key) && value && typeof value === "object" && "table" in value) {
      out.push(value as RetrievalMetrics);
    }
  }
  return out.sort((a, b) => b.top - a.top);
}

function Results({
  metrics,
  kBinding,
  k,
  naming,
}: {
  metrics: FidelityMetrics;
  kBinding: FidelityRun["k_binding"];
  k: number | null;
  naming: Naming;
}) {
  const byRanker = metrics.decision?.by_ranker;
  return (
    <>
      {metrics.retrieval ? (
        <Retrieval
          retrieval={metrics.retrieval}
          full={metrics.full_pipeline}
          kBinding={kBinding}
          k={k}
          naming={naming}
        />
      ) : null}
      {otherRetrievals(metrics).map((retrieval) => (
        <Retrieval
          key={retrieval.top}
          retrieval={retrieval}
          full={undefined}
          kBinding={null}
          k={k}
          naming={naming}
          rankers={false}
        />
      ))}
      {metrics.decision ? (
        <Decision
          decision={metrics.decision}
          criteriaSample={metrics.criteria_sample}
          naming={naming}
        />
      ) : null}
      {byRanker && Object.keys(byRanker).length ? (
        <DecisionByRanker
          byRanker={byRanker}
          k={k}
          criteriaSample={metrics.criteria_sample}
          naming={naming}
        />
      ) : null}
    </>
  );
}

/** "persons (trials for a patient) or trials (patients for a trial)": a cluster-bootstrap run's clusters. */
function clusterText(clusters: Record<string, string>, naming: Naming): string {
  return naming.workflows
    .filter(([w]) => clusters[w])
    .map(([w, title]) => `${clusters[w] ?? ""}s (${title.replace(/ \(.*\)$/, "").toLowerCase()})`)
    .join(" or ");
}

function Retrieval({
  retrieval,
  full,
  kBinding,
  k,
  naming,
  rankers = true,
}: {
  retrieval: RetrievalMetrics;
  full: FidelityMetrics["full_pipeline"];
  kBinding: FidelityRun["k_binding"];
  k: number | null;
  naming: Naming;
  /** Define the rankers (once a page: a second retrieval section at another depth does not repeat them). */
  rankers?: boolean;
}) {
  // A grand retrospective run shows only the workflows it has (the guideline run has no trial-centric queries).
  const workflows = naming.grand
    ? naming.workflows.filter(([w]) =>
        Object.keys(retrieval.table).some((key) => key.startsWith(`${w}/`)),
      )
    : naming.workflows;
  const clusters =
    naming.grand && retrieval.clusters ? clusterText(retrieval.clusters, naming) : "";
  const top = retrieval.top;
  const rows = Object.values(retrieval.table);
  const scoreDomain = domainOf(
    rows.flatMap((r) => [r.mean_score.low, r.mean_score.high]),
    [0],
  );
  const diffs = Object.entries(retrieval.paired_differences);
  const diffDomain = (metric: string) =>
    domainOf(
      diffs.filter(([k]) => k.includes(`/${metric}/`)).flatMap(([, d]) => [d.low, d.high]),
      [0],
    );
  const domains = { precision: diffDomain("precision"), mean_score: diffDomain("mean_score") };
  return (
    <Section
      title={`Retrieval against the teacher: P@${String(top)}`}
      description={
        <>
          P@{top}: the share of each query's top {top} that the teacher judged a reasonable match,
          over the list's labeled pairs (unlabeled pairs are counted beside it). Mean score: the
          teacher's 0–6 match score of the list, from its yes/no answers: 0 unless the pair is
          reasonable, else 1 + cancer type + burden + treatment history + 2 × biomarker.{" "}
          {clusters
            ? `95% intervals bootstrap clusters of queries, ${clusters}; paired differences resample the same clusters.`
            : "95% intervals bootstrap the queries; paired differences resample the same queries."}
          {naming.grand?.kind === "guidelines" && top === 1
            ? " At the top 1, P@1 is the share of timepoints whose first space the teacher judged reasonable."
            : ""}
          {full
            ? " These ranker comparisons cover the seeded comparison queries; the full pipeline's table covers every query."
            : ""}
        </>
      }
    >
      {rankers ? <RankerDefinitions retrieval={retrieval} k={k} naming={naming} /> : null}
      <div className="flex flex-col gap-8">
        {workflows.map(([workflow, title]) => (
          <div key={workflow} className="flex flex-col gap-4">
            <h3 className="text-base font-semibold">{title}</h3>
            <RetrievalTable
              retrieval={retrieval}
              workflow={workflow}
              scoreDomain={scoreDomain}
              naming={naming}
            />
            <Differences
              retrieval={retrieval}
              workflow={workflow}
              domains={domains}
              naming={naming}
            />
            {full?.table[`${workflow}/${full.ranker}`] ? (
              <FullPipeline
                row={full.table[`${workflow}/${full.ranker}`]}
                cluster={full.clusters[workflow] ?? "cluster"}
                top={top}
                scoreDomain={scoreDomain}
              />
            ) : null}
            {kBinding?.[workflow] ? <KBinding values={kBinding[workflow]} top={top} /> : null}
          </div>
        ))}
      </div>
    </Section>
  );
}

/** What each ranker in the run's retrieval table is, with (d)'s composite formula (lists.py ``composite``). */
const COMPOSITE = (
  <span className="font-medium whitespace-nowrap text-gray-900">
    P(reasonable) × (1 + P(cancer type) + P(burden) + P(treatment history) + 2 × P(biomarker)) / 6
  </span>
);

function RankerDefinitions({
  retrieval,
  k,
  naming,
}: {
  retrieval: RetrievalMetrics;
  k: number | null;
  naming: Naming;
}) {
  const top = retrieval.top;
  const depth = k === null ? "K" : String(k);
  const present = new Set(Object.keys(retrieval.table).map((key) => key.split("/").pop()));
  const grand = naming.grand;
  const grandDefinitions: [string, ReactNode][] = grand
    ? [
        [
          "trialspace_round2",
          grand.kind === "trials" ? (
            <>
              TrialSpace-1226 cosine order of each query&apos;s top {depth} candidates
              (patient-centric: the cohorts open at DFCI that day; trial-centric: the matching
              stage&apos;s qualifying patients); top {top}.
            </>
          ) : (
            <>
              TrialSpace-1226 cosine order of the timepoint&apos;s top {depth} NCCN guideline
              spaces; top {top}.
            </>
          ),
        ],
        [
          "trialspace_round2_composite",
          <>
            the app&apos;s ordering: the same {depth} candidates reranked by MatchEval&apos;s
            composite match score; top {top}
            {grand.kind === "guidelines"
              ? " (rank 1 is the top space the workup and treatment stages use)"
              : ""}
            . Composite = {COMPOSITE}, where each P is MatchEval&apos;s P(yes) for that question.
            Ties go by TrialSpace similarity.
          </>,
        ],
      ]
    : [];
  const definitions: [string, ReactNode][] = grand
    ? grandDefinitions
    : [
        ["embeddinggemma2", <>base EmbeddingGemma 2: cosine top {top}.</>],
        ["trialspace_round2", <>TrialSpace round 2: cosine top {top}.</>],
        [
          "trialspace_round2_decision",
          <>
            TrialSpace's top {depth}, reranked by the decision model's P(reasonable); top {top}.
          </>,
        ],
        [
          "trialspace_round2_composite",
          <>
            the app's ordering: TrialSpace's top {depth}, reranked by the composite match score; top{" "}
            {top}. Composite ={" "}
            <span className="font-medium whitespace-nowrap text-gray-900">
              P(reasonable) × (1 + P(cancer type) + P(burden) + P(treatment history) + 2 ×
              P(biomarker)) / 6
            </span>
            , where each P is the decision model's P(yes) for that question. A yes on cancer type,
            burden, treatment history or biomarker means the cohort specifically requires that
            dimension and the patient documentedly meets it. This is the teacher's 0–6 score scaled
            to 0–1, with the decision model's probabilities in place of the teacher's yes/no
            answers, so it moves up pairs that meet a cohort's specific requirements, not only
            reasonable ones. Ties go by TrialSpace rank.
          </>,
        ],
      ];
  const shown = definitions.filter(([ranker]) => present.has(ranker));
  if (!shown.length) return null;
  const short = naming.short;
  return (
    <div className="max-w-4xl text-sm text-gray-600">
      <p className="font-medium text-gray-900">Rankers</p>
      <ul className="mt-1 flex list-none flex-col gap-1">
        {shown.map(([ranker, text]) => (
          <li key={ranker}>
            <span className="font-medium text-gray-900">{short[ranker] ?? ranker}</span> {text}
          </li>
        ))}
      </ul>
    </div>
  );
}

function Estimate({
  value,
  low,
  high,
  digits = 3,
  sign = false,
}: {
  value: number | null | undefined;
  low?: number | null;
  high?: number | null;
  digits?: number;
  sign?: boolean;
}) {
  const fmt = sign ? signed : num;
  return (
    <span className="whitespace-nowrap tabular-nums">
      <span className="font-medium text-gray-900">{fmt(value, digits)}</span>{" "}
      <span className="text-xs text-gray-500">
        {interval(low, high, digits, sign ? (v, d) => signed(v, d) : undefined)}
      </span>
    </span>
  );
}

const MARK_WIDTH = 150;

function RetrievalTable({
  retrieval,
  workflow,
  scoreDomain,
  naming,
}: {
  retrieval: RetrievalMetrics;
  workflow: string;
  scoreDomain: Domain;
  naming: Naming;
}) {
  // the run's known rankers in order, then any other ranker its table has
  const known = naming.rankers.filter(([r]) => retrieval.table[`${workflow}/${r}`]);
  const others: [string, string][] = Object.keys(retrieval.table)
    .filter((key) => key.startsWith(`${workflow}/`))
    .map((key) => key.slice(workflow.length + 1))
    .filter((r) => !naming.rankers.some(([n]) => n === r))
    .map((r) => [r, r]);
  const present = [...known, ...others];
  if (!present.length) return <p className="text-sm text-gray-500">No queries.</p>;
  const pDomain: Domain = [0, 1];
  return (
    <Table variant="list">
      <TableHeader>
        <TableRow>
          <TableHead>Ranker</TableHead>
          <TableHead className="text-right">Queries</TableHead>
          <TableHead>P@{retrieval.top} [95% CI]</TableHead>
          <TableHead />
          <TableHead>Mean 0–6 score [95% CI]</TableHead>
          <TableHead />
          <TableHead className="text-right">Lists &lt; {retrieval.top}</TableHead>
          <TableHead className="text-right">Unlabeled pairs</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {present.map(([ranker, label]) => {
          const row = retrieval.table[`${workflow}/${ranker}`];
          if (!row) return null;
          const p = row.precision_at_top;
          const s = row.mean_score;
          return (
            <TableRow key={ranker}>
              <TableCell className="min-w-56">{label}</TableCell>
              <TableCell className="text-right tabular-nums">{count(row.queries)}</TableCell>
              <TableCell>
                <Estimate value={p.mean} low={p.low} high={p.high} />
              </TableCell>
              <TableCell>
                <IntervalMark
                  value={p.mean}
                  low={p.low}
                  high={p.high}
                  domain={pDomain}
                  width={MARK_WIDTH}
                  label={`P@${String(retrieval.top)}, ${label}`}
                />
              </TableCell>
              <TableCell>
                <Estimate value={s.mean} low={s.low} high={s.high} digits={2} />
              </TableCell>
              <TableCell>
                <IntervalMark
                  value={s.mean}
                  low={s.low}
                  high={s.high}
                  domain={scoreDomain}
                  width={MARK_WIDTH}
                  digits={2}
                  label={`Mean score, ${label}`}
                />
              </TableCell>
              <TableCell className="text-right tabular-nums">
                {count(row.queries_with_fewer_than_top)}
              </TableCell>
              <TableCell className="text-right tabular-nums">
                {count(row.unlabeled_pairs)}
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
      <TableFooter className="border-t-0 bg-transparent font-normal">
        <TableRow>
          <TableCell colSpan={3} />
          <TableCell className="pt-0">
            <IntervalAxis domain={pDomain} width={MARK_WIDTH} />
          </TableCell>
          <TableCell />
          <TableCell className="pt-0">
            <IntervalAxis domain={scoreDomain} width={MARK_WIDTH} />
          </TableCell>
          <TableCell colSpan={2} />
        </TableRow>
      </TableFooter>
    </Table>
  );
}

function Differences({
  retrieval,
  workflow,
  domains,
  naming,
}: {
  retrieval: RetrievalMetrics;
  workflow: string;
  domains: { precision: Domain; mean_score: Domain };
  naming: Naming;
}) {
  const get = (metric: string, first: string, second: string): MeanInterval | undefined =>
    retrieval.paired_differences[`${workflow}/${metric}/${first}-minus-${second}`];
  const rows = DIFFERENCES.filter(
    ([a, b]) => get("precision", a, b)?.mean != null || get("mean_score", a, b)?.mean != null,
  );
  if (!rows.length) return null;
  return (
    <div className="flex flex-col gap-1">
      <h4 className="text-sm font-semibold text-gray-700">Paired differences</h4>
      <Table variant="list">
        <TableHeader>
          <TableRow>
            <TableHead>Difference</TableHead>
            <TableHead>P@{retrieval.top} [95% CI]</TableHead>
            <TableHead />
            <TableHead>Mean score [95% CI]</TableHead>
            <TableHead />
            <TableHead className="text-right">Queries</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map(([a, b]) => {
            const p = get("precision", a, b);
            const s = get("mean_score", a, b);
            const label = `${naming.short[a] ?? a} − ${naming.short[b] ?? b}`;
            return (
              <TableRow key={`${a}-${b}`}>
                <TableCell className="min-w-56">{label}</TableCell>
                <TableCell>
                  <Estimate value={p?.mean} low={p?.low} high={p?.high} sign />
                </TableCell>
                <TableCell>
                  <IntervalMark
                    value={p?.mean}
                    low={p?.low}
                    high={p?.high}
                    domain={domains.precision}
                    reference={0}
                    width={MARK_WIDTH}
                    label={`P@${String(retrieval.top)} difference ${label}`}
                  />
                </TableCell>
                <TableCell>
                  <Estimate value={s?.mean} low={s?.low} high={s?.high} digits={2} sign />
                </TableCell>
                <TableCell>
                  <IntervalMark
                    value={s?.mean}
                    low={s?.low}
                    high={s?.high}
                    domain={domains.mean_score}
                    reference={0}
                    width={MARK_WIDTH}
                    digits={2}
                    label={`Mean score difference ${label}`}
                  />
                </TableCell>
                <TableCell className="text-right tabular-nums">{count(p?.n ?? s?.n)}</TableCell>
              </TableRow>
            );
          })}
        </TableBody>
        <TableFooter className="border-t-0 bg-transparent font-normal">
          <TableRow>
            <TableCell colSpan={2} />
            <TableCell className="pt-0">
              <IntervalAxis domain={domains.precision} width={MARK_WIDTH} />
            </TableCell>
            <TableCell />
            <TableCell className="pt-0">
              <IntervalAxis domain={domains.mean_score} width={MARK_WIDTH} />
            </TableCell>
            <TableCell />
          </TableRow>
        </TableFooter>
      </Table>
    </div>
  );
}

/** Ranker (c) over every query of a full-denominator run, with intervals from bootstrapping clusters. */
function FullPipeline({
  row,
  cluster,
  top,
  scoreDomain,
}: {
  row: PipelineRow | undefined;
  cluster: string;
  top: number;
  scoreDomain: Domain;
}) {
  if (!row || row.precision_at_top.mean === null) return null;
  const p = row.precision_at_top;
  const s = row.mean_score;
  const pDomain: Domain = [0, 1];
  return (
    <div className="flex flex-col gap-1">
      <h4 className="text-sm font-semibold text-gray-700">
        Full pipeline over every query: P@{top} of (c)
      </h4>
      <p className="text-xs text-gray-600">
        Every query of this workflow; 95% intervals bootstrap {cluster}s (all of a {cluster}'s
        queries together).
      </p>
      <Table variant="list">
        <TableHeader>
          <TableRow>
            <TableHead className="text-right">Queries</TableHead>
            <TableHead className="text-right">{capitalizeFirst(cluster)}s</TableHead>
            <TableHead>P@{top} [95% CI]</TableHead>
            <TableHead />
            <TableHead>Mean 0–6 score [95% CI]</TableHead>
            <TableHead />
            <TableHead className="text-right">Lists &lt; {top}</TableHead>
            <TableHead className="text-right">Unlabeled pairs</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          <TableRow>
            <TableCell className="text-right tabular-nums">{count(row.queries)}</TableCell>
            <TableCell className="text-right tabular-nums">{count(row.clusters)}</TableCell>
            <TableCell>
              <Estimate value={p.mean} low={p.low} high={p.high} />
            </TableCell>
            <TableCell>
              <IntervalMark
                value={p.mean}
                low={p.low}
                high={p.high}
                domain={pDomain}
                width={MARK_WIDTH}
                label={`P@${String(top)}, full pipeline`}
              />
            </TableCell>
            <TableCell>
              <Estimate value={s.mean} low={s.low} high={s.high} digits={2} />
            </TableCell>
            <TableCell>
              <IntervalMark
                value={s.mean}
                low={s.low}
                high={s.high}
                domain={scoreDomain}
                width={MARK_WIDTH}
                digits={2}
                label="Mean score, full pipeline"
              />
            </TableCell>
            <TableCell className="text-right tabular-nums">
              {count(row.queries_with_fewer_than_top)}
            </TableCell>
            <TableCell className="text-right tabular-nums">{count(row.unlabeled_pairs)}</TableCell>
          </TableRow>
        </TableBody>
        <TableFooter className="border-t-0 bg-transparent font-normal">
          <TableRow>
            <TableCell colSpan={3} />
            <TableCell className="pt-0">
              <IntervalAxis domain={pDomain} width={MARK_WIDTH} />
            </TableCell>
            <TableCell />
            <TableCell className="pt-0">
              <IntervalAxis domain={scoreDomain} width={MARK_WIDTH} />
            </TableCell>
            <TableCell colSpan={2} />
          </TableRow>
        </TableFooter>
      </Table>
    </div>
  );
}

/** Where (c)'s picks sit in the retriever's top K (lists.py k_binding). */
function KBinding({ values, top }: { values: Record<string, number>; top: number }) {
  const bands = Object.keys(values).filter((k) => /^\d+-\d+$/.test(k));
  const ordered = [
    ...BANDS.filter((b) => bands.includes(b)),
    ...bands.filter((b) => !BANDS.includes(b)),
  ];
  const beyond = values.queries_with_a_pick_beyond_80;
  return (
    <div className="flex max-w-2xl flex-col gap-1.5">
      <h4 className="text-sm font-semibold text-gray-700">
        Where (c)'s top {top} sit in TrialSpace's ranking
      </h4>
      <ThinSegmentedBar
        label={`Share of (c)'s top ${String(top)} by TrialSpace rank`}
        parts={ordered.map((band, i) => ({
          key: band,
          label: `ranks ${band}`,
          value: values[band] ?? 0,
          color: BAND_COLORS[Math.min(i, BAND_COLORS.length - 1)] ?? "#86b6ef",
        }))}
      />
      <div className="flex flex-wrap gap-x-4 gap-y-1">
        {ordered.map((band, i) => (
          <LegendItem key={band} color={BAND_COLORS[Math.min(i, BAND_COLORS.length - 1)] ?? ""}>
            ranks {band.replace("-", "–")}{" "}
            <span className="font-medium text-gray-900 tabular-nums">
              {num((values[band] ?? 0) * 100, 1)}%
            </span>
          </LegendItem>
        ))}
        {beyond !== undefined ? (
          <span className="text-xs text-gray-600">
            {count(beyond)} queries with a pick beyond rank 80
          </span>
        ) : null}
      </div>
    </div>
  );
}

// --------------------------------------------------------------------------- decision model

/** How the per-criterion lines were drawn (metrics v6 ``criteria_sample``; older runs: the stratified sample). */
function criteriaSampleText(sample: CriteriaSample | undefined, grand = false): string {
  if (grand && sample?.kind === "stratified" && sample.lines) {
    return (
      `a stratified sample of ${sample.lines.toLocaleString()} lines from ranker D's top-20 pairs, ` +
      `up to ${(sample.per_stratum ?? 0).toLocaleString()} per workflow in a seeded order (every checkable line of a pair)`
    );
  }
  if (sample?.kind === "query_sample" && sample.query_fraction && sample.lines_per_pair) {
    return (
      `${String(sample.lines_per_pair)} seeded lines per pair of ranker D's top 20 for a seeded ` +
      `${String(Math.round(sample.query_fraction * 100))}% of the queries (patients for trials for a patient, ` +
      "cohorts for patients for a cohort)"
    );
  }
  return "a stratified sample";
}

function Decision({
  decision,
  criteriaSample,
  naming,
}: {
  decision: NonNullable<FidelityMetrics["decision"]>;
  criteriaSample?: CriteriaSample;
  naming: Naming;
}) {
  const grand = naming.grand;
  const scopes = naming.scopes.filter(([s]) => decision[s]);
  const [scope, setScope] = useState<DecisionScope>(scopes[0]?.[0] ?? "pooled");
  const tables = decision[scope] ?? {};
  const families = Object.entries(tables);
  const draws = families.find(([, m]) => m.bootstrap_draws)?.[1].bootstrap_draws;
  const aurocDomain = domainOf(
    families.flatMap(([, m]) => [m.auroc?.low, m.auroc?.high]),
    [1],
  );
  return (
    <Section
      title="Decision model against the teacher"
      description={
        grand ? (
          <>
            On every candidate pair of the run (each query&apos;s top {grand.candidates ?? "K"}{" "}
            {grand.kind === "trials" ? "candidates" : "guideline spaces"}): one row per unique pair
            {grand.kind === "trials" ? (
              <>
                {" "}
                (criteria: {criteriaSampleText(criteriaSample, true)}; the rows marked
                MatchEval-reasonable pairs keep the lines of pairs MatchEval calls reasonable, the
                pairs the matching stage checks line by line)
              </>
            ) : null}
            . There is no boilerplate question: the grand retrospective checks every criteria line.
            Yes means potentially eligible or not clearly failing; for the cancer type, burden,
            treatment history and biomarker questions, yes means the cohort specifically requires it
            and the patient is documented to meet it. AUPRC (no) scores 1 − P(yes) against the no
            class; its chance level is the no prevalence. 95% intervals
            {draws ? ` from ${draws.toLocaleString()} draws` : ""} resample{" "}
            {scope === "pooled" ? "patients" : "queries"}.
          </>
        ) : (
          <>
            On the merged top {20} pairs of the rankers: one row per unique pair (boilerplate: per
            unique combination of the two boilerplate texts; criteria:{" "}
            {criteriaSampleText(criteriaSample)}). Yes means potentially eligible or not clearly
            failing; for the cancer type, burden, treatment history and biomarker questions, yes
            means the cohort specifically requires it and the patient is documented to meet it.
            AUPRC (no) scores 1 − P(yes) against the no class; its chance level is the no
            prevalence. 95% intervals
            {draws ? ` from ${draws.toLocaleString()} draws` : ""} resample{" "}
            {scope === "pooled" ? "patients" : "queries"}.
          </>
        )
      }
    >
      <ScopeTabs scopes={scopes} scope={scope} onChange={setScope} />
      <Table variant="list" className="[&_td]:px-2 [&_th]:px-2">
        <TableHeader>
          <TableRow>
            <TableHead>Question</TableHead>
            <TableHead className="text-right whitespace-normal">n (clusters)</TableHead>
            <TableHead>AUROC</TableHead>
            <TableHead />
            <TableHead>AUPRC (yes)</TableHead>
            <TableHead>AUPRC (no)</TableHead>
            <TableHead>Brier</TableHead>
            <TableHead>ECE</TableHead>
            <TableHead className="whitespace-normal">Cal. intercept</TableHead>
            <TableHead>Cal. slope</TableHead>
            <TableHead className="w-24 text-right whitespace-normal">
              Mean P(yes) / observed
            </TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {families.map(([family, m]) => (
            <TableRow key={family}>
              <TableCell className="font-medium whitespace-nowrap">{familyLabel(family)}</TableCell>
              <TableCell className="text-right tabular-nums">
                <div>{count(m.n)}</div>
                {m.n ? <div className="text-xs text-gray-500">({count(m.clusters)})</div> : null}
              </TableCell>
              {m.n ? (
                <>
                  <MetricCell m={m.auroc} />
                  <TableCell>
                    <IntervalMark
                      value={m.auroc?.value}
                      low={m.auroc?.low}
                      high={m.auroc?.high}
                      domain={aurocDomain}
                      width={96}
                      label={`AUROC, ${familyLabel(family)}`}
                    />
                  </TableCell>
                  <MetricCell m={m.auprc_yes} base={m.prevalence_yes} />
                  <MetricCell m={m.auprc_no} base={m.prevalence_no} />
                  <MetricCell m={m.brier} />
                  <MetricCell m={m.ece} />
                  <MetricCell m={m.calibration_intercept} sign />
                  <MetricCell m={m.calibration_slope} />
                  <TableCell className="text-right tabular-nums">
                    <div>{num(m.mean_predicted)}</div>
                    <div className="text-xs text-gray-500">{num(m.observed_rate)}</div>
                  </TableCell>
                </>
              ) : (
                <TableCell colSpan={9} className="text-gray-500">
                  no rows
                </TableCell>
              )}
            </TableRow>
          ))}
        </TableBody>
        <TableFooter className="border-t-0 bg-transparent font-normal">
          <TableRow>
            <TableCell colSpan={3} />
            <TableCell className="pt-0">
              <IntervalAxis domain={aurocDomain} width={96} />
            </TableCell>
            <TableCell colSpan={7} />
          </TableRow>
        </TableFooter>
      </Table>
      <Reliability tables={tables} />
    </Section>
  );
}

function ScopeTabs({
  scopes,
  scope,
  onChange,
}: {
  scopes: [DecisionScope, string][];
  scope: DecisionScope;
  onChange: (scope: DecisionScope) => void;
}) {
  return (
    <Tabs
      value={scope}
      onValueChange={(value) => {
        const found = scopes.find(([s]) => s === value);
        if (found) onChange(found[0]);
      }}
    >
      <TabsList>
        {scopes.map(([s, label]) => (
          <TabsTrigger key={s} value={s} className="px-3">
            {label}
          </TabsTrigger>
        ))}
      </TabsList>
    </Tabs>
  );
}

/**
 * The decision model against the teacher on each ranker's own top-20 lists (metrics v4 decision.by_ranker): per
 * question, one row per denominator, A, B and C, and each ranker's boilerplate coverage.
 */
function DecisionByRanker({
  byRanker,
  k,
  criteriaSample,
  naming,
}: {
  byRanker: Record<string, RankerDecision>;
  k: number | null;
  criteriaSample?: CriteriaSample;
  naming: Naming;
}) {
  const grand = naming.grand;
  const labelOf = naming.denominator;
  const rankers = [
    ...naming.rankers.map(([r]) => r).filter((r) => byRanker[r]),
    ...Object.keys(byRanker).filter((r) => !naming.rankers.some(([known]) => known === r)),
  ];
  const scopes = naming.scopes.filter(([s]) => rankers.some((r) => byRanker[r]?.[s]));
  // No boilerplate question (the grand retrospective): no coverage to report
  const boilerplate = rankers.some((r) => (byRanker[r]?.counts.boilerplate_combinations ?? 0) > 0);
  const [scope, setScope] = useState<DecisionScope>(scopes[0]?.[0] ?? "pooled");
  const tablesOf = (ranker: string): DecisionTables => byRanker[ranker]?.[scope] ?? {};
  const families = [...new Set(rankers.flatMap((r) => Object.keys(tablesOf(r))))];
  const cells = rankers.flatMap((r) => Object.values(tablesOf(r)));
  const draws = cells.find((m) => m.bootstrap_draws)?.bootstrap_draws;
  const aurocDomain = domainOf(
    cells.flatMap((m) => [m.auroc?.low, m.auroc?.high]),
    [1],
  );
  const partial = rankers.filter((r) => {
    const c = byRanker[r]?.counts;
    return c && c.boilerplate_combinations_labeled < c.boilerplate_combinations;
  });
  return (
    <Section
      title="Decision model by ranker denominator"
      description={
        <>
          The decision model against the teacher on each ranker's own top {20} lists (the rankers
          are defined under Retrieval, D with its composite formula) instead of{" "}
          {grand ? "every candidate pair" : "their merged union"}: one row per unique pair of the
          ranker's lists (criteria: only for the rankers the lines were sampled from,{" "}
          {criteriaSampleText(criteriaSample, grand !== null)}
          {grand ? "" : "; boilerplate: per unique combination of the two boilerplate texts"}).
          Prevalence is the teacher's yes rate. 95% intervals
          {draws ? ` from ${draws.toLocaleString()} draws` : ""} resample{" "}
          {scope === "pooled" ? "patients" : "queries"}.
        </>
      }
    >
      <ScopeTabs scopes={scopes} scope={scope} onChange={setScope} />
      <Table variant="list" className="[&_td]:px-2 [&_th]:px-2">
        <TableHeader>
          <TableRow>
            <TableHead>Question</TableHead>
            <TableHead>Denominator</TableHead>
            <TableHead className="text-right whitespace-normal">n (clusters)</TableHead>
            <TableHead className="text-right">Prevalence</TableHead>
            <TableHead>AUROC</TableHead>
            <TableHead />
            <TableHead>AUPRC (yes)</TableHead>
            <TableHead>Brier</TableHead>
            <TableHead>ECE</TableHead>
            <TableHead className="whitespace-normal">Cal. intercept</TableHead>
            <TableHead>Cal. slope</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {families.map((family, f) => {
            // criterion rows exist only for the rankers whose lists the lines were sampled from
            const shown = family.startsWith("criterion")
              ? rankers.filter((r) => tablesOf(r)[family])
              : rankers;
            return (
              <Fragment key={family}>
                {shown.map((ranker, i) => {
                  const m = tablesOf(ranker)[family];
                  const label = labelOf(ranker, k);
                  return (
                    <TableRow
                      key={ranker}
                      className={cn(
                        f % 2 ? "bg-gray-50 even:bg-gray-50" : "even:bg-transparent",
                        i === 0 && f > 0 && "border-t border-gray-200",
                      )}
                    >
                      {i === 0 ? (
                        <TableCell
                          rowSpan={shown.length}
                          className="align-top font-medium whitespace-nowrap"
                        >
                          {familyLabel(family)}
                        </TableCell>
                      ) : null}
                      <TableCell className="min-w-60 whitespace-normal">{label}</TableCell>
                      <TableCell className="text-right tabular-nums">
                        <div>{count(m?.n ?? 0)}</div>
                        {m?.n ? (
                          <div className="text-xs text-gray-500">({count(m.clusters)})</div>
                        ) : null}
                      </TableCell>
                      {m?.n ? (
                        <>
                          <TableCell className="text-right tabular-nums">
                            {num(m.prevalence_yes)}
                          </TableCell>
                          <MetricCell m={m.auroc} />
                          <TableCell>
                            <IntervalMark
                              value={m.auroc?.value}
                              low={m.auroc?.low}
                              high={m.auroc?.high}
                              domain={aurocDomain}
                              width={96}
                              label={`AUROC, ${familyLabel(family)}, ${label}`}
                            />
                          </TableCell>
                          <MetricCell m={m.auprc_yes} />
                          <MetricCell m={m.brier} />
                          <MetricCell m={m.ece} />
                          <MetricCell m={m.calibration_intercept} sign />
                          <MetricCell m={m.calibration_slope} />
                        </>
                      ) : (
                        <TableCell colSpan={8} className="text-gray-500">
                          no rows
                        </TableCell>
                      )}
                    </TableRow>
                  );
                })}
              </Fragment>
            );
          })}
        </TableBody>
        <TableFooter className="border-t-0 bg-transparent font-normal">
          <TableRow>
            <TableCell colSpan={5} />
            <TableCell className="pt-0">
              <IntervalAxis domain={aurocDomain} width={96} />
            </TableCell>
            <TableCell colSpan={5} />
          </TableRow>
        </TableFooter>
      </Table>
      {boilerplate ? (
        <div className="flex max-w-4xl flex-col gap-1 text-sm text-gray-600">
          <p>
            <span className="font-medium text-gray-900">Boilerplate coverage.</span>{" "}
            {rankers
              .map((r) => {
                const c = byRanker[r]?.counts;
                if (!c) return null;
                const share = c.boilerplate_combinations
                  ? ` (${num((100 * c.boilerplate_combinations_labeled) / c.boilerplate_combinations, 1)}%)`
                  : "";
                return `${labelOf(r, k)}: ${count(c.boilerplate_combinations_labeled)} of ${count(c.boilerplate_combinations)} combinations labeled${share}`;
              })
              .filter(Boolean)
              .join("; ")}
            .
          </p>
          {partial.length ? (
            <p>
              Boilerplate rows cover only the combinations with a teacher label. Where that is fewer
              than all of a ranker's combinations (a run that labels no new boilerplate and reuses
              an earlier run's labels), its boilerplate metrics describe that labeled subset, not
              all of its pairs.
            </p>
          ) : null}
        </div>
      ) : null}
    </Section>
  );
}

function MetricCell({
  m,
  base,
  sign = false,
}: {
  m: ValueInterval | undefined;
  base?: number | null;
  sign?: boolean;
}) {
  const fmt = sign ? signed : num;
  return (
    <TableCell className="whitespace-nowrap tabular-nums">
      <div className="font-medium text-gray-900">{fmt(m?.value)}</div>
      <div className="text-xs text-gray-500">
        {interval(m?.low, m?.high, 3, sign ? (v, d) => signed(v, d) : undefined)}
      </div>
      {base !== undefined && base !== null ? (
        <div className="text-xs text-gray-500">base {num(base)}</div>
      ) : null}
    </TableCell>
  );
}

function Reliability({ tables }: { tables: Record<string, FamilyMetrics> }) {
  const [asTables, setAsTables] = useState(false);
  const families = Object.entries(tables).filter(([, m]) => m.n && m.reliability?.length);
  if (!families.length) return null;
  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center gap-3">
        <h3 className="text-base font-semibold">Reliability</h3>
        <Button
          variant="outline"
          size="xs"
          onClick={() => {
            setAsTables(!asTables);
          }}
        >
          {asTables ? "Show plots" : "Show as tables"}
        </Button>
      </div>
      <p className="text-sm text-gray-600">
        Observed yes rate against the mean P(yes) in equal-mass bins of P(yes); the diagonal is
        perfect calibration.
      </p>
      <div className="grid grid-cols-[repeat(auto-fill,minmax(16rem,1fr))] gap-4">
        {families.map(([family, m]) => {
          const title = familyLabel(family);
          return (
            <figure key={family} className="flex flex-col gap-1 rounded-lg border p-3">
              <figcaption>
                <p className="text-sm font-semibold">{title}</p>
                <p className="text-xs text-gray-500 tabular-nums">
                  ECE {num(m.ece?.value)} · n {count(m.n)}
                </p>
              </figcaption>
              {asTables ? (
                <BinTable bins={m.reliability ?? []} />
              ) : (
                <ReliabilityPlot bins={m.reliability ?? []} title={title} />
              )}
            </figure>
          );
        })}
      </div>
    </div>
  );
}

function BinTable({ bins }: { bins: NonNullable<FamilyMetrics["reliability"]> }) {
  return (
    <table className="w-full text-xs tabular-nums">
      <thead className="text-gray-500">
        <tr>
          <th className="py-1 text-left font-medium">Bin</th>
          <th className="py-1 text-right font-medium">n</th>
          <th className="py-1 text-right font-medium">P(yes) range</th>
          <th className="py-1 text-right font-medium">Mean</th>
          <th className="py-1 text-right font-medium">Observed</th>
        </tr>
      </thead>
      <tbody>
        {bins.map((b, i) => (
          <tr key={i} className="even:bg-gray-50">
            <td className="py-0.5">{i + 1}</td>
            <td className="py-0.5 text-right">{b.n.toLocaleString()}</td>
            <td className="py-0.5 text-right whitespace-nowrap">
              {num(b.p_min)}–{num(b.p_max)}
            </td>
            <td className="py-0.5 text-right">{num(b.mean_predicted)}</td>
            <td className="py-0.5 text-right">{num(b.observed)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

// --------------------------------------------------------------------------- counts and design

function Notes({ run }: { run: FidelityRun }) {
  const counts = Object.entries(run.metrics?.counts ?? {});
  const notes = run.design_notes.map((n) => (typeof n === "string" ? n : JSON.stringify(n)));
  if (!counts.length && !notes.length) return null;
  return (
    <Section title="Counts and design">
      {counts.length ? (
        <dl className="grid max-w-3xl grid-cols-[1fr_auto] gap-x-6 gap-y-1 text-sm">
          {counts.map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="text-gray-600">{capitalizeFirst(words(k))}</dt>
              <dd className="text-right tabular-nums">{count(v)}</dd>
            </div>
          ))}
        </dl>
      ) : null}
      {notes.length ? (
        <ul className="list-disc space-y-1 pl-5 text-sm text-gray-700">
          {notes.map((n, i) => (
            <li key={i} className="whitespace-pre-wrap">
              {n}
            </li>
          ))}
        </ul>
      ) : null}
    </Section>
  );
}

function capitalizeFirst(s: string): string {
  return s.charAt(0).toUpperCase() + s.slice(1);
}
