import { queryOptions } from "@tanstack/react-query";

import { api } from "@/lib/api";

import type {
  AdjudicationItem,
  AdjudicationState,
  ConcordanceRun,
  FidelityRun,
  JudgeRun,
  RunList,
  Table1,
} from "./types";

const enc = encodeURIComponent;

/** The runs under the mode's benchmark roots (the server rescans them every 60 s). */
export const runsOptions = () =>
  queryOptions({
    queryKey: ["benchmarks"],
    queryFn: () => api.get<RunList>("/api/benchmarks"),
    refetchInterval: 30_000,
  });

/** A fidelity run's Table 1; under the run's key, so an export (which invalidates it) refreshes it too. */
export const table1Options = (runId: string) =>
  queryOptions({
    queryKey: ["benchmarks", "fidelity", runId, "table1"],
    queryFn: () => api.get<Table1>(`/api/benchmarks/fidelity/${enc(runId)}/table1`),
  });

/** A fidelity run; polled while any of its stages is still to run. */
export const fidelityOptions = (runId: string) =>
  queryOptions({
    queryKey: ["benchmarks", "fidelity", runId],
    queryFn: () => api.get<FidelityRun>(`/api/benchmarks/fidelity/${enc(runId)}`),
    refetchInterval: (query) => {
      const jobs = Object.values(query.state.data?.jobs ?? {});
      return jobs.some((j) => j.state === "running" || j.state === "pending") ? 15_000 : false;
    },
  });

/** A grand retrospective run's guideline concordance (aggregates; the server caches them by the files' times). */
export const concordanceOptions = (runId: string) =>
  queryOptions({
    queryKey: ["benchmarks", "concordance", runId],
    queryFn: () => api.get<ConcordanceRun>(`/api/benchmarks/concordance/${enc(runId)}`),
    refetchInterval: 120_000,
  });

export const judgeOptions = (runId: string) =>
  queryOptions({
    queryKey: ["benchmarks", "judge", runId],
    queryFn: () => api.get<JudgeRun>(`/api/benchmarks/judge/${enc(runId)}`),
    refetchInterval: 60_000,
  });

/** Every item of a judge run with its queued and decided counts (a 400 until compare has run). */
export const adjudicationStateOptions = (runId: string, enabled = true) =>
  queryOptions({
    queryKey: ["benchmarks", "judge", runId, "adjudication"],
    queryFn: () => api.get<AdjudicationState>(`/api/benchmarks/judge/${enc(runId)}/adjudication`),
    enabled,
    retry: false,
  });

export const adjudicationItemOptions = (
  runId: string,
  component: string,
  itemId: string,
  reference: boolean,
) =>
  queryOptions({
    queryKey: ["benchmarks", "judge", runId, "adjudication", "item", component, itemId, reference],
    queryFn: () =>
      api.get<AdjudicationItem>(
        `/api/benchmarks/judge/${enc(runId)}/adjudication/item?component=${enc(component)}` +
          `&item_id=${enc(itemId)}&reference=${String(reference)}`,
      ),
    placeholderData: (previous) => previous,
    retry: false,
  });
