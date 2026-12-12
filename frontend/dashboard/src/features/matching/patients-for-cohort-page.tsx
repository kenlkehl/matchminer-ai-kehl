import { useMutation, useQuery } from "@tanstack/react-query";
import { getRouteApi, Link, useRouter } from "@tanstack/react-router";
import { ArrowLeftIcon, DatabaseIcon, PanelRightCloseIcon, PanelRightOpenIcon } from "lucide-react";
import { Fragment, useMemo, useRef, useState } from "react";
import type { PanelImperativeHandle } from "react-resizable-panels";

import { CriteriaList } from "@/components/criteria-list";
import { PageHeader } from "@/components/page-header";
import { SidebarSlot } from "@/components/shell/sidebar-slot";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Label } from "@/components/ui/label";
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable";
import { Spinner } from "@/components/ui/spinner";
import {
  api,
  type CohortDetail,
  type Job,
  type PatientHit,
  type PatientsForCohortResult,
  VERSION_LABELS,
  waitForJob,
} from "@/lib/api";
import { patientLine } from "@/lib/format";
import { type LLMPairResult, type Scorer, useScorer } from "@/lib/llm-decisions";
import { metaOptions, recordsStatusOptions } from "@/lib/queries";
import { ENGINE_LABELS, type Engine, type ScreenResult } from "@/lib/records";

import { CriteriaCheck } from "./criteria-check";
import { type ExportBody, ExportButtons, exportScorer, filterLabels } from "./export-buttons";
import {
  byLLMScore,
  type LLMAnswer,
  LLMAnswerDialog,
  LLMExclusionLine,
  LLMMatchBadge,
  LLMPairAnswers,
  LLMRankingNote,
  LLMRequirements,
  LLMRunStatus,
} from "./llm-score-view";
import {
  anyRequired,
  applyRequirements,
  MatchRequirementsFilter,
  RequirementsNote,
  useRequirements,
  useTopUp,
  useVerdict,
} from "./match-requirements";
import { PatientDialog } from "./patient-dialog";
import { ScorerToggle } from "./scorer-toggle";
import { byScore, ExclusionLine, MatchBadge, Requirements } from "./score-view";
import { useLLMScoring } from "./use-llm-scoring";
import { useScoring } from "./use-scoring";

const route = getRouteApi("/_app/cohorts/$cohortId/patients");
const SELECT = "h-8 w-full rounded-md border border-white/20 bg-white/10 px-2 text-xs text-white";

/**
 * "Patients for this cohort": the synthetic patients nearest the cohort's key criteria in TrialSpace, the
 * first scored as the page opens by the session's scorer (the decision model, or the LLM: the toggle), with
 * the cohort's criteria in a resizable panel.
 */
export function PatientsForCohortPage() {
  const { cohortId } = route.useParams();
  const search = route.useSearch();
  const navigate = route.useNavigate();
  const meta = useQuery(metaOptions()).data;
  const k = search.k ?? meta?.default_k ?? 50;
  const result = useQuery({
    queryKey: [
      "patients-for-cohort",
      cohortId,
      search.cancer_type ?? "",
      search.sex ?? "",
      k,
      Boolean(search.records),
    ],
    queryFn: () =>
      api.post<PatientsForCohortResult>("/api/match/patients-for-cohort", {
        cohort_id: cohortId,
        k,
        cancer_type: search.cancer_type ?? "",
        sex: search.sex ?? "",
        with_records: Boolean(search.records),
      }),
    staleTime: Infinity,
    retry: (count, error) => count < 30 && (error as { status?: number }).status === 409,
    retryDelay: 5_000,
  });
  const data = result.data;
  const rows = useMemo(
    () => (data ? data.results.map((r) => ({ ...r, id: r.patient.id })) : null),
    [data],
  );
  const scorer = useScorer();
  const usingLLM = scorer === "llm";
  const autoN = meta?.auto_score_n ?? 10;
  const queryId = data?.query.cohort_id ?? null;
  const scoring = useScoring("patients_for_cohort", queryId, rows, usingLLM ? 0 : autoN);
  const llm = useLLMScoring("patients_for_cohort", queryId, rows, autoN, usingLLM);
  const [answer, setAnswer] = useState<{ answer: LLMAnswer; id: string } | null>(null);
  const store = useQuery(recordsStatusOptions()).data?.store;
  const [engine, setEngine] = useState<Engine>("queries");
  const [screenProgress, setScreenProgress] = useState("");
  const [hideFailing, setHideFailing] = useState(false);
  const screen = useMutation({
    mutationFn: async (which: Engine) => {
      const { job } = await api.post<{ job: Job }>(`/api/cohorts/${cohortId}/screen-records`, {
        patient_ids: (rows ?? []).map((r) => r.id),
        engine: which,
      });
      return waitForJob<ScreenResult>(job.id, (j) => {
        setScreenProgress(j.message);
      });
    },
  });
  const screened = screen.data?.cohort_id === data?.query.cohort_id ? screen.data : undefined;
  const [open, setOpen] = useState<{ id: string; tab: "pair" | "summary" } | null>(null);
  const router = useRouter();

  // The match requirements (shared with Patient-centric Trials): only patients meeting every requirement checked
  // show; unscored patients wait, and the decision model keeps scoring until autoN show.
  const requirements = useRequirements();
  const required = anyRequired(requirements);
  const verdict = useVerdict(scorer, scoring.scores, llm.results);
  const met = applyRequirements(
    (rows ?? []).filter(
      (r) => !(hideFailing && screened?.patients[r.id]?.counts.clearly_failed_lines.length),
    ),
    verdict,
    (id) => Boolean(usingLLM ? llm.results[id]?.match : scoring.scores[id]?.match),
    requirements,
  );
  const shown = usingLLM ? byLLMScore(met.shown, llm.results) : byScore(met.shown, scoring.scores);
  const unscored = met.unscored;
  const busyScoring = usingLLM
    ? llm.running.length > 0 || !!llm.pending
    : scoring.running.length > 0;
  useTopUp({
    active: required && !usingLLM,
    search: data,
    shown: shown.length,
    unscored,
    busy: scoring.busy,
    failed: Boolean(scoring.error),
    score: scoring.score,
    batch: autoN,
  });
  const cohort = data?.query;
  // The downloads: the patients shown, in order, with the search's settings (the server adds every text).
  const exportBody = (): ExportBody & Record<string, unknown> => {
    const typeLabel = meta?.cancer_types.find((t) => t.key === search.cancer_type)?.label;
    return {
      cohort_id: cohortId,
      rows: shown.map((r) => ({ id: r.id, cosine: r.cosine })),
      scorer: exportScorer(scorer),
      requirements,
      filters: filterLabels(
        [
          search.cancer_type ? `Cancer type: ${typeLabel ?? search.cancer_type}` : "",
          search.sex ? `Sex: ${search.sex === "female" ? "Female" : "Male"}` : "",
          `Patients retrieved: ${String(k)}`,
          search.records ? "Only patients with structured records" : "",
          screened && hideFailing ? "Hide patients failing a criterion by records" : "",
        ].filter(Boolean),
      ),
      counts: {
        retrieved: rows?.length ?? 0,
        searched: data?.searched ?? 0,
        hidden: met.hidden,
        unscored: unscored.length,
      },
      records: screened
        ? {
            engine: ENGINE_LABELS[screened.engine],
            store: screened.store.name ?? (screened.store.kind === "session" ? "this session" : ""),
            patients: Object.fromEntries(
              shown.flatMap((r) => {
                const found = screened.patients[r.id];
                return found
                  ? [
                      [
                        r.id,
                        {
                          checked: found.counts.checked,
                          lines: found.counts.lines,
                          failed: found.failed.map((f) => f.number),
                        },
                      ],
                    ]
                  : [];
              }),
            ),
          }
        : null,
    };
  };

  return (
    <div className="flex flex-col gap-4">
      <SidebarSlot>
        <div className="mt-2 flex flex-col gap-4 border-t border-white/20 pt-4 pb-4">
          <h2 className="text-sm font-semibold">Patients</h2>
          <label className="flex flex-col gap-1 text-xs text-gray-200">
            Cancer type
            <select
              className={SELECT}
              value={search.cancer_type ?? ""}
              onChange={(e) => {
                void navigate({
                  search: (prev) => ({ ...prev, cancer_type: e.target.value || undefined }),
                });
              }}
            >
              <option value="">Any</option>
              {meta?.cancer_types
                .filter((t) => t.group !== "Basket")
                .map((t) => (
                  <option key={t.key} value={t.key}>
                    {t.label}
                  </option>
                ))}
            </select>
          </label>
          <label className="flex flex-col gap-1 text-xs text-gray-200">
            Sex
            <select
              className={SELECT}
              value={search.sex ?? ""}
              onChange={(e) => {
                void navigate({
                  search: (prev) => ({ ...prev, sex: e.target.value || undefined }),
                });
              }}
            >
              <option value="">Any</option>
              <option value="female">Female</option>
              <option value="male">Male</option>
            </select>
          </label>
          <label className="flex flex-col gap-1 text-xs text-gray-200">
            Patients retrieved
            <select
              className={SELECT}
              value={k}
              onChange={(e) => {
                void navigate({ search: (prev) => ({ ...prev, k: Number(e.target.value) }) });
              }}
            >
              {[25, 50, 100, 200].map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </label>
          <MatchRequirementsFilter />
          {store?.available ? (
            <Label className="gap-1.5 text-xs font-normal text-gray-200">
              <Checkbox
                className="size-3.5"
                checked={Boolean(search.records)}
                onCheckedChange={(checked) => {
                  void navigate({
                    search: (prev) => ({ ...prev, records: checked ? true : undefined }),
                  });
                }}
              />
              Only patients with structured records ({store.patients?.toLocaleString()})
            </Label>
          ) : null}
          {screened ? (
            <Label className="gap-1.5 text-xs font-normal text-gray-200">
              <Checkbox
                className="size-3.5"
                checked={hideFailing}
                onCheckedChange={setHideFailing}
              />
              Hide patients failing a criterion by records
            </Label>
          ) : null}
        </div>
      </SidebarSlot>
      <PageHeader title="Find Patients for a Cohort">
        <p>
          The synthetic patients whose summaries are nearest this cohort's key criteria
          (TrialSpace), ranked by{" "}
          {usingLLM ? "the LLM's answers" : "the MatchMiner-AI decision model"} as they are scored.
          Matches are screening signals for review, not eligibility determinations.
        </p>
      </PageHeader>
      <ResizablePanelGroup
        orientation="horizontal"
        className="-mr-6"
        style={{ width: "calc(100% + 1.5rem)", height: "auto", overflow: "visible" }}
      >
        <ResizablePanel id="results" minSize="40%" style={{ overflow: "visible" }}>
          <div className="flex flex-col gap-4 pr-6">
            <div className="flex items-center gap-2">
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  router.history.back();
                }}
              >
                <ArrowLeftIcon />
                Back
              </Button>
              {cohort ? (
                <Button
                  variant="outline"
                  size="sm"
                  nativeButton={false}
                  render={
                    <Link
                      to="/"
                      search={{ center: cohort.trial.center_id, cohort: cohort.cohort_id }}
                    />
                  }
                >
                  {cohort.trial.center_short_name || cohort.trial.center} dashboard
                </Button>
              ) : null}
            </div>
            {result.isPending ||
            (result.isError && (result.error as { status?: number }).status === 409) ? (
              <p className="flex items-center gap-2 text-sm text-gray-600">
                <Spinner />
                {result.isError ? result.error.message : "Finding patients…"}
              </p>
            ) : result.isError ? (
              <p className="text-sm text-red-700">{result.error.message}</p>
            ) : data ? (
              <section className="flex flex-col gap-3">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-xl font-bold">Matched Patients</h2>
                  <Badge variant="secondary">
                    {shown.length} of {data.searched.toLocaleString()} synthetic patients
                  </Badge>
                  {usingLLM ? (
                    <LLMRunStatus scoring={llm} noun="patients" />
                  ) : (
                    <ScoringStatus scoring={scoring} />
                  )}
                  <ExportButtons
                    className="ml-auto"
                    path="/api/export/patients-for-cohort"
                    fallbackName="patients"
                    buildBody={exportBody}
                    disabled={shown.length === 0}
                  />
                </div>
                <ScorerToggle />
                {usingLLM ? <LLMRankingNote /> : null}
                {store?.available ? (
                  <div className="flex flex-wrap items-center gap-2">
                    <select
                      aria-label="Structured data engine"
                      className="h-8 rounded-md border border-gray-300 bg-white px-2 text-sm"
                      value={engine}
                      disabled={screen.isPending}
                      onChange={(e) => {
                        setEngine(e.target.value as Engine);
                      }}
                    >
                      {(Object.keys(ENGINE_LABELS) as Engine[]).map((key) => (
                        <option key={key} value={key}>
                          {ENGINE_LABELS[key]}
                        </option>
                      ))}
                    </select>
                    <Button
                      size="sm"
                      variant="outline"
                      disabled={screen.isPending || !rows?.length}
                      onClick={() => {
                        screen.mutate(engine);
                      }}
                    >
                      {screen.isPending ? <Spinner /> : <DatabaseIcon />}
                      Screen with structured data
                    </Button>
                    {screen.isPending ? (
                      <span className="text-sm text-gray-500">
                        {screenProgress || "Compiling the criteria queries…"}
                      </span>
                    ) : null}
                    {screen.isError ? (
                      <span className="text-sm text-red-700">{screen.error.message}</span>
                    ) : null}
                    {screened ? <ScreenSummary result={screened} /> : null}
                  </div>
                ) : null}
                {required ? (
                  <RequirementsNote
                    hidden={met.hidden}
                    unscored={unscored.length}
                    noun="patients"
                  />
                ) : null}
                {shown.length === 0 && rows?.length ? (
                  <p className="py-6 text-center text-sm text-gray-500">
                    {required && busyScoring
                      ? "Scoring… the patients who meet the match requirements appear here."
                      : required && unscored.length
                        ? "None of the patients scored so far meets the match requirements. Score more below, or turn off a requirement."
                        : required && met.hidden
                          ? "No retrieved patients meet the match requirements. Turn off a requirement, or retrieve more patients."
                          : "No patients match these filters."}
                  </p>
                ) : null}
                <ol className="flex flex-col gap-3">
                  {shown.map((row) => (
                    <PatientCard
                      key={row.id}
                      row={row}
                      screened={screened}
                      scorer={scorer}
                      scores={scoring.scores[row.id]}
                      llm={llm.results[row.id]}
                      scoring={(usingLLM ? llm.running : scoring.running).includes(row.id)}
                      onOpen={(tab) => {
                        setOpen({ id: row.id, tab });
                      }}
                      onAnswer={(a) => {
                        setAnswer({ answer: a, id: row.id });
                      }}
                    />
                  ))}
                </ol>
                {unscored.length ? (
                  <Button
                    variant="outline"
                    className="self-start"
                    disabled={busyScoring}
                    onClick={() => {
                      (usingLLM ? llm : scoring).score(unscored.slice(0, 10));
                    }}
                  >
                    Score the next {Math.min(10, unscored.length)} patients
                    {usingLLM ? " with the LLM" : ""}
                  </Button>
                ) : null}
              </section>
            ) : null}
          </div>
        </ResizablePanel>
        {cohort ? <CohortPanel cohort={cohort} screened={screened} /> : null}
      </ResizablePanelGroup>
      {open && cohort ? (
        <PatientDialog
          patientId={open.id}
          defaultTab={open.tab}
          onClose={() => {
            setOpen(null);
          }}
          pairTab={{
            label: "Criteria check",
            content: (
              <div className="flex flex-col gap-4">
                <PairScoresView
                  scorer={scorer}
                  scores={scoring.scores[open.id]}
                  llm={llm.results[open.id]}
                  scoring={(usingLLM ? llm.running : scoring.running).includes(open.id)}
                  onScoreLLM={() => {
                    llm.score([open.id]);
                  }}
                  onAnswer={(a) => {
                    setAnswer({ answer: a, id: open.id });
                  }}
                />
                <CriteriaCheck
                  patientId={open.id}
                  cohortId={cohort.cohort_id}
                  items={cohort.items}
                  autoStart
                />
              </div>
            ),
          }}
        />
      ) : null}
      {answer ? (
        <LLMAnswerDialog
          answer={answer.answer}
          onClose={() => {
            setAnswer(null);
          }}
          onRerun={() => {
            llm.score([answer.id], { rerun: true });
          }}
        />
      ) : null}
    </div>
  );
}

/** A pair's answers in its dialog, from the session's scorer. */
export function PairScoresView({
  scorer,
  scores,
  llm,
  scoring,
  onScoreLLM,
  onAnswer,
}: {
  scorer: Scorer;
  scores: PatientHit["scores"] | undefined;
  llm: LLMPairResult | undefined;
  scoring: boolean;
  onScoreLLM: () => void;
  onAnswer: (answer: LLMAnswer) => void;
}) {
  return scorer === "llm" ? (
    <LLMPairAnswers result={llm} scoring={scoring} onScore={onScoreLLM} onOpen={onAnswer} />
  ) : (
    <div className="flex flex-col gap-2">
      <MatchBadge scores={scores} scoring={scoring} />
      <Requirements match={scores?.match} />
      <ExclusionLine boilerplate={scores?.boilerplate} scoring={scoring} />
    </div>
  );
}

export function ScoringStatus({ scoring }: { scoring: ReturnType<typeof useScoring> }) {
  if (scoring.error)
    return <span className="text-sm text-red-700">Scoring failed: {scoring.error}</span>;
  if (!scoring.progress) return null;
  return (
    <span className="flex items-center gap-1.5 text-sm text-gray-500">
      <Spinner className="size-3.5" />
      Scoring {scoring.running.length} with the decision model
      {scoring.progress.total
        ? ` (${String(Math.round((100 * scoring.progress.done) / scoring.progress.total))}%)`
        : ""}
    </span>
  );
}

function PatientCard({
  row,
  screened,
  scorer,
  scores,
  llm,
  scoring,
  onOpen,
  onAnswer,
}: {
  row: PatientHit & { id: string };
  screened: ScreenResult | undefined;
  scorer: Scorer;
  scores: PatientHit["scores"] | undefined;
  llm: LLMPairResult | undefined;
  scoring: boolean;
  onOpen: (tab: "pair" | "summary") => void;
  onAnswer: (answer: LLMAnswer) => void;
}) {
  const p = row.patient;
  return (
    <li className="flex gap-4 rounded-lg border border-gray-200 bg-white p-4">
      <div className="flex min-w-0 flex-1 flex-col gap-2">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <h3 className="text-base leading-snug font-semibold text-gray-900">
            {patientLine(p) || p.id}
          </h3>
          {scorer === "llm" ? (
            <LLMMatchBadge answer={llm?.match} scoring={scoring} onOpen={onAnswer} />
          ) : (
            <MatchBadge scores={scores} scoring={scoring} />
          )}
          {screened ? <RecordsPill result={screened} patientId={row.id} /> : null}
        </div>
        <p className="flex flex-wrap gap-x-4 text-xs text-gray-500">
          <span className="font-mono">{p.id}</span>
          <span className="tabular-nums" title="TrialSpace cosine similarity">
            similarity {row.cosine.toFixed(3)}
          </span>
        </p>
        {scorer === "llm" ? (
          <>
            <LLMRequirements answer={llm?.match} />
            <LLMExclusionLine answer={llm?.boilerplate} scoring={scoring} onOpen={onAnswer} />
          </>
        ) : (
          <>
            <Requirements match={scores?.match} />
            <ExclusionLine boilerplate={scores?.boilerplate} scoring={scoring} />
          </>
        )}
      </div>
      <div className="flex shrink-0 flex-col gap-2">
        <Button
          size="sm"
          onClick={() => {
            onOpen("summary");
          }}
        >
          Patient Details
        </Button>
        <Button
          size="sm"
          variant="outline"
          onClick={() => {
            onOpen("pair");
          }}
        >
          Check criteria
        </Button>
      </div>
    </li>
  );
}

/** The right panel: the cohort searched for, its criteria, collapsible as mm-dash's patient panel. */
function CohortPanel({
  cohort,
  screened,
}: {
  cohort: CohortDetail;
  screened: ScreenResult | undefined;
}) {
  const panel = useRef<PanelImperativeHandle>(null);
  const [hidden, setHidden] = useState(false);
  return (
    <Fragment>
      <ResizableHandle className={hidden ? "hidden" : "hover:bg-gray-400"} />
      <ResizablePanel
        id="cohort"
        panelRef={panel}
        defaultSize="38%"
        minSize="20%"
        maxSize="60%"
        collapsible
        className="bg-slate-50"
        style={{ overflow: "visible" }}
        onResize={(size) => {
          setHidden(size.asPercentage === 0);
        }}
      >
        {hidden ? null : (
          <aside className="sticky top-[var(--app-tabs-h,3rem)] flex max-h-[calc(100svh_-_var(--app-tabs-h,3rem))] flex-col gap-3 overflow-y-auto p-4">
            <div className="flex items-center gap-2">
              <h2 className="text-xs font-semibold tracking-wider text-gray-500 uppercase">
                Searched for
              </h2>
              <span className="text-xs text-gray-600">
                {cohort.trial.protocol_no} · {VERSION_LABELS[cohort.version]}
              </span>
              <Button
                variant="ghost"
                size="icon-sm"
                aria-label="Hide the cohort"
                className="ml-auto text-gray-500"
                onClick={() => {
                  panel.current?.collapse();
                }}
              >
                <PanelRightCloseIcon />
              </Button>
            </div>
            <div>
              <p className="font-semibold text-gray-900">{cohort.name}</p>
              {cohort.unit?.kind === "subcohort" ? (
                <p className="text-xs text-teal-800">
                  Subcohort of {cohort.unit.parent_name ?? "a cohort"}
                </p>
              ) : cohort.unit?.kind === "original" ? (
                <p className="text-xs text-gray-600">
                  Original cohort, part of {cohort.unit.parent_name ?? "a merged cohort"}
                </p>
              ) : null}
              {cohort.unit?.edited ? (
                <p className="text-xs text-blue-800">Criteria edited on Trial management</p>
              ) : null}
              <p className="text-sm text-gray-600">{cohort.trial.short_title}</p>
              <p className="text-xs text-gray-500">
                {[cohort.trial.phase, cohort.trial.nct_id, cohort.trial.site_pi]
                  .filter(Boolean)
                  .join(" · ")}
              </p>
            </div>
            <CriteriaList items={cohort.items} />
            {screened ? <LineFailures result={screened} /> : null}
          </aside>
        )}
      </ResizablePanel>
      {hidden ? (
        <Button
          variant="outline"
          size="sm"
          className="fixed top-20 right-4 z-10"
          onClick={() => {
            panel.current?.expand();
          }}
        >
          <PanelRightOpenIcon />
          Show cohort
        </Button>
      ) : null}
    </Fragment>
  );
}

/** The structured-record screen of the candidates in one line. */
function ScreenSummary({ result }: { result: ScreenResult }) {
  const patients = Object.values(result.patients);
  const failing = patients.filter((p) => p.counts.clearly_failed_lines.length).length;
  return (
    <span className="text-sm text-gray-700">
      <strong>Records:</strong> {failing} of {patients.length} candidates with records fail a
      criterion
      {result.without_records.length
        ? ` · ${String(result.without_records.length)} without records`
        : ""}
      <span className="text-xs text-gray-500">
        {" · "}
        {ENGINE_LABELS[result.engine]} · {result.store.name}
        {result.compile.requests
          ? ` · ${String(result.compile.requests)} compile requests`
          : " · cached queries"}
      </span>
    </span>
  );
}

function RecordsPill({ result, patientId }: { result: ScreenResult; patientId: string }) {
  const found = result.patients[patientId];
  if (!found) {
    return (
      <span className="rounded bg-gray-100 px-1.5 py-0.5 text-[11px] text-gray-500">
        no records
      </span>
    );
  }
  const failed = found.failed;
  return failed.length ? (
    <span
      title={failed.map((f) => `${String(f.number)}. ${f.bottom_line}`).join("\n")}
      className="rounded bg-red-50 px-1.5 py-0.5 text-[11px] font-medium text-red-800 ring-1 ring-red-200"
    >
      Records: {failed.length} {failed.length === 1 ? "criterion fails" : "criteria fail"}
    </span>
  ) : (
    <span className="rounded bg-green-50 px-1.5 py-0.5 text-[11px] text-green-800 ring-1 ring-green-200">
      Records: no criterion fails ({found.counts.checked} checkable)
    </span>
  );
}

/** Lines the candidates' records fail, with how many candidates fail each. */
function LineFailures({ result }: { result: ScreenResult }) {
  const lines = result.aggregate.filter((row) => row.clearly_fail > 0);
  return (
    <section className="flex flex-col gap-1 border-t border-gray-200 pt-3">
      <h3 className="text-xs font-semibold tracking-wider text-gray-500 uppercase">
        Failed by records
      </h3>
      {lines.length ? (
        <ul className="flex flex-col gap-1 text-sm">
          {lines.map((row) => (
            <li key={row.number} className="flex gap-2">
              <span className="w-16 shrink-0 text-right font-medium text-red-700 tabular-nums">
                {row.clearly_fail} / {row.patient_count}
              </span>
              <span className="text-gray-700">{row.text}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-sm text-gray-600">No criterion is failed by any candidate's records.</p>
      )}
      <p className="text-xs text-gray-500">{result.notice}</p>
    </section>
  );
}
