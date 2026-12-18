import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { RefreshCwIcon } from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { api, ApiError } from "@/lib/api";
import { useScorer } from "@/lib/llm-decisions";
import { llmOptions } from "@/lib/queries";

import { ScorerToggle } from "../matching/scorer-toggle";
import { Helper, LabeledField, SELECT, Step } from "./controls";
import { useRemembered } from "./remember";
import type { CatalogInfo, CorpusInfo, GuidelineSpace } from "./types";
import { errorMessage, type PopulationController } from "./use-population";

/** An older server sends neither `corpus` nor `corpora` (one library, no source to choose). */
type Catalogs = {
  catalogs: CatalogInfo[];
  spaces: number;
  corpus?: string;
  corpora?: CorpusInfo[];
};

const CATALOGS_KEY = ["population", "catalogs"] as const;

/** The catalogs of a guideline source with recommended workup ("": the server's first such source). An older server
 * ignores `workup` and `corpus`, and the page names no source to it. */
const catalogsPath = (corpus: string, refresh: boolean) =>
  `/api/guidelines/catalogs?refresh=${String(refresh)}&workup=true` +
  (corpus ? `&corpus=${encodeURIComponent(corpus)}` : "");

const spaceText = (s: GuidelineSpace) => s.cohort_key_criteria || s.clinical_space_summary || "";

/** 02: choose a finalized guideline space and fetch the loaded population's matching patients. */
export function GuidelinePanel({ pop }: { pop: PopulationController }) {
  const client = useQueryClient();
  const [corpus, setCorpus] = useRemembered("population.corpus", "");
  const catalogs = useQuery({
    queryKey: [...CATALOGS_KEY, corpus],
    queryFn: () => api.get<Catalogs>(catalogsPath(corpus, false)),
    staleTime: 60_000,
    placeholderData: keepPreviousData,
  });
  const [catalogId, setCatalogId] = useRemembered("population.catalog", "");
  const [filter, setFilter] = useRemembered("population.filter", "");
  const [spaceId, setSpaceId] = useRemembered("population.space", "");
  const [candidates, setCandidates] = useRemembered("population.candidates", "50");
  const [threshold, setThreshold] = useRemembered("population.threshold", "0.75");
  const [refreshing, setRefreshing] = useState(false);

  // Workup review needs recommended workup: only those sources and catalogs (the server lists no others).
  const corpora = catalogs.data?.corpora ?? [];
  const listed = catalogs.isPlaceholderData
    ? []
    : (catalogs.data?.catalogs ?? []).filter((c) => c.workup_available !== false);
  const catalog = listed.some((c) => c.id === catalogId) ? catalogId : "";
  const failed = catalogs.error;
  useEffect(() => {
    // A source this server no longer offers (it restarted with other sources): back to its default.
    if (corpus && failed instanceof ApiError && failed.status === 400) setCorpus("");
  }, [corpus, failed, setCorpus]);
  const spaces = useQuery({
    queryKey: ["population", "spaces", catalog],
    queryFn: () =>
      api.get<{ spaces: GuidelineSpace[] }>(
        `/api/population/spaces?catalog_id=${encodeURIComponent(catalog)}`,
      ),
    enabled: !!catalog,
    staleTime: 5 * 60_000,
  });
  const visible = useMemo(() => {
    const query = filter.toLocaleLowerCase();
    return (spaces.data?.spaces ?? []).filter((s) =>
      `${s.name ?? ""} ${s.space_trial_id} ${spaceText(s)}`.toLocaleLowerCase().includes(query),
    );
  }, [spaces.data, filter]);
  // A space the filter hides is not selected (as in the fetcher); clearing the filter brings it back.
  const space = visible.find((s) => s.space_trial_id === spaceId) ?? null;

  const refresh = async () => {
    setRefreshing(true);
    try {
      const fresh = await api.get<Catalogs>(catalogsPath(corpus, true));
      client.setQueryData([...CATALOGS_KEY, corpus], fresh);
      await client.invalidateQueries({ queryKey: ["population", "spaces"] });
    } catch (err) {
      pop.setError(errorMessage(err));
    } finally {
      setRefreshing(false);
    }
  };

  const scorer = useScorer();
  const usingLLM = scorer === "llm";
  const decisions = useQuery(llmOptions()).data?.decisions;
  // The LLM is asked about every candidate TrialSpace finds (answers this session has are reused).
  const llmRequests = Math.min(Number(candidates) || 0, pop.population?.source_count ?? 0);
  const tooMany = usingLLM && !!decisions && llmRequests > decisions.max_candidates;
  const large = usingLLM && !!decisions && llmRequests > decisions.large_run;
  const [confirming, setConfirming] = useState(false);
  const ready = !!pop.population && !!space && (!usingLLM || (!!decisions?.available && !tooMany));
  return (
    <Step number="02" eyebrow="Guideline population" title="Find matching patients">
      <form
        className="flex flex-col gap-3"
        onSubmit={(e) => {
          e.preventDefault();
          if (!pop.population || !space) return;
          if (large && !confirming) {
            setConfirming(true);
            return;
          }
          setConfirming(false);
          void pop.start("/api/population/retrieve", {
            version: pop.population.version,
            catalog_id: catalog,
            space_trial_id: space.space_trial_id,
            candidate_k: Number(candidates),
            min_reasonableness: Number(threshold),
            scorer,
            confirm: large,
          });
        }}
      >
        {corpora.length > 1 ? (
          <LabeledField label="Guideline source" htmlFor="pop-corpus">
            <select
              id="pop-corpus"
              className={SELECT}
              value={corpus || catalogs.data?.corpus || ""}
              onChange={(e) => {
                // Another source's catalogs: the catalog and space choices start over.
                setCorpus(e.target.value);
                setCatalogId("");
                setSpaceId("");
              }}
            >
              {corpora.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.label}
                </option>
              ))}
            </select>
          </LabeledField>
        ) : null}
        <LabeledField label="Finalized guideline catalog" htmlFor="pop-catalog">
          <div className="flex gap-1.5">
            <select
              id="pop-catalog"
              className={SELECT}
              value={catalog}
              onChange={(e) => {
                setCatalogId(e.target.value);
                setSpaceId("");
              }}
            >
              <option value="">
                {catalogs.isPending || catalogs.isPlaceholderData
                  ? "Loading catalogs…"
                  : "Choose a catalog"}
              </option>
              {listed.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.label || c.title} · {c.version} · {c.spaces} spaces
                </option>
              ))}
            </select>
            <Button
              type="button"
              variant="outline"
              size="icon-sm"
              title="Refresh catalogs"
              aria-label="Refresh catalogs"
              disabled={refreshing}
              onClick={() => void refresh()}
            >
              {refreshing ? <Spinner /> : <RefreshCwIcon />}
            </Button>
          </div>
        </LabeledField>
        {catalogs.isError ? (
          <Helper className="text-red-700">{errorMessage(catalogs.error)}</Helper>
        ) : null}
        <LabeledField label="Filter trial spaces" htmlFor="pop-filter">
          <Input
            id="pop-filter"
            type="search"
            placeholder="Cancer, stage, biomarker…"
            value={filter}
            onChange={(e) => {
              setFilter(e.target.value);
            }}
          />
        </LabeledField>
        <LabeledField label="Guideline trial space" htmlFor="pop-space">
          <select
            id="pop-space"
            className={SELECT}
            value={space?.space_trial_id ?? ""}
            onChange={(e) => {
              setSpaceId(e.target.value);
            }}
          >
            <option value="">
              {!catalog
                ? "Choose a catalog first"
                : spaces.isPending
                  ? "Loading spaces…"
                  : `${String(visible.length)} spaces · choose one`}
            </option>
            {visible.map((s) => (
              <option key={s.space_trial_id} value={s.space_trial_id}>
                {s.name || (s.clinical_space_summary ?? s.space_trial_id).slice(0, 180)}
              </option>
            ))}
          </select>
        </LabeledField>
        {spaces.isError ? (
          <Helper className="text-red-700">{errorMessage(spaces.error)}</Helper>
        ) : null}
        <div className="flex flex-col gap-1">
          <p className="text-xs font-medium text-gray-700">Selected population key criteria</p>
          <p className="max-h-40 overflow-y-auto rounded-md border border-gray-200 bg-gray-50 p-2 text-xs break-words whitespace-pre-wrap text-gray-800">
            {space ? spaceText(space) || "No key criteria recorded." : "No space selected."}
          </p>
        </div>
        <ScorerToggle />
        <div className="grid grid-cols-2 gap-2">
          <LabeledField label="Candidates to score" htmlFor="pop-candidates">
            <Input
              id="pop-candidates"
              type="number"
              required
              min={1}
              max={100000}
              step={1}
              value={candidates}
              onChange={(e) => {
                setCandidates(e.target.value);
              }}
            />
          </LabeledField>
          {usingLLM ? null : (
            <LabeledField label="Minimum reasonableness" htmlFor="pop-threshold">
              <Input
                id="pop-threshold"
                type="number"
                required
                min={0}
                max={1}
                step={0.01}
                value={threshold}
                onChange={(e) => {
                  setThreshold(e.target.value);
                }}
              />
            </LabeledField>
          )}
        </div>
        {usingLLM ? (
          <Helper>
            TrialSpace searches the full loaded population. The LLM ({decisions?.connection.label})
            answers the decision model's five match questions (the teacher prompt) for up to this
            many candidates: {llmRequests.toLocaleString()} requests, at most{" "}
            {decisions?.max_candidates ?? "?"}. A patient is kept when the LLM answers that the
            patient is a reasonable candidate; kept patients are ranked by its 0–6 match score, then
            TrialSpace similarity. The decision model's threshold does not apply. Each candidate's
            summary and the space's key criteria go to the LLM connection.
            {tooMany ? (
              <span className="block text-red-700">Lower the candidate count for the LLM.</span>
            ) : null}
          </Helper>
        ) : (
          <Helper>
            TrialSpace searches the full loaded population. The decision model's match questions
            score up to this many candidates. A patient is kept when the decision model's
            reasonableness answer (its probability that the patient is potentially eligible) is at
            least this value; 0 keeps all candidates. Kept patients are ranked by match quality.
          </Helper>
        )}
        {confirming ? (
          <div className="flex flex-col gap-2 rounded-md bg-amber-50 p-2 text-sm text-amber-950">
            This sends up to {llmRequests.toLocaleString()} requests to{" "}
            {decisions?.connection.label}.
            <div className="flex gap-2">
              <Button type="submit" size="xs">
                Ask the LLM
              </Button>
              <Button
                type="button"
                size="xs"
                variant="outline"
                onClick={() => {
                  setConfirming(false);
                }}
              >
                Cancel
              </Button>
            </div>
          </div>
        ) : null}
        <Button type="submit" className="w-full" disabled={!ready || confirming}>
          Fetch matching patients
        </Button>
      </form>
    </Step>
  );
}
