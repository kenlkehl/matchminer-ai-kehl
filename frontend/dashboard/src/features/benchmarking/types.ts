/**
 * The Benchmarking tab's API (apps/dashboard/benchmarking.py, routes/benchmarking.py). Fields keep the server's
 * snake_case; metrics follow evaluation/retro_fidelity/metrics.py and evaluation/dual_judge/metrics.py.
 */
import type { Job } from "@/lib/api";

export type RunKind = "fidelity" | "judge" | "concordance";

/** The grand retrospective's fidelity stages (evaluation/grand_retro/fidelity.py). */
export type GrandRetroKind = "trials" | "guidelines";

export interface RunRow {
  id: string;
  kind: RunKind;
  name: string;
  folder: string;
  updated: number | null;
  has_metrics?: boolean;
  /** Fidelity: job counts by state. */
  jobs?: Record<string, number>;
  /** Judge: items per component. */
  components?: Record<string, number | null>;
  /** The two judges compared (the judges with answers, before a comparison). */
  judges?: string[];
  /** Judges whose earlier answers the run keeps, outside the comparison. */
  other_judges?: string[];
  compared?: boolean;
  adjudications?: number;
  /** Fidelity: a grand retrospective fidelity stage. */
  grand_retro?: GrandRetroKind;
  /** Concordance: which guideline stages have written their counts. */
  stages?: Record<string, boolean>;
  /** Concordance: workup label-data evaluations (metrics_<tag>.json). */
  evaluations?: number;
}

export interface RunList {
  runs: RunRow[];
  roots: number;
}

// --------------------------------------------------------------------------- distillation fidelity

/** run.py's job states. */
export type JobState = "pending" | "running" | "done" | "failed" | "blocked";

export interface FidelityJob {
  state: string;
  tries: number;
  exit: number | null;
  started: number | null;
  finished: number | null;
}

export interface StageReceipt {
  content: Record<string, unknown> | null;
  finished_at: string | null;
  commit: string | null;
}

/** A bootstrap mean with its percentile interval (retrieval). */
export interface MeanInterval {
  mean: number | null;
  low: number | null;
  high: number | null;
  n: number;
}

export interface RetrievalRow {
  queries: number;
  queries_with_fewer_than_top: number;
  queries_without_labels: number;
  unlabeled_pairs: number;
  precision_at_top: MeanInterval;
  mean_score: MeanInterval;
}

/** A point metric with its cluster-bootstrap interval (decision model). */
export interface ValueInterval {
  value: number | null;
  low: number | null;
  high: number | null;
}

export interface ReliabilityBin {
  n: number;
  p_min: number;
  p_max: number;
  mean_predicted: number;
  observed: number;
}

export interface FamilyMetrics {
  n: number;
  clusters?: number;
  prevalence_yes?: number | null;
  prevalence_no?: number | null;
  mean_predicted?: number | null;
  observed_rate?: number | null;
  bootstrap_draws?: number;
  degenerate_draws?: number;
  ece_bins?: string;
  reliability?: ReliabilityBin[];
  auroc?: ValueInterval;
  auprc_yes?: ValueInterval;
  auprc_no?: ValueInterval;
  brier?: ValueInterval;
  ece?: ValueInterval;
  calibration_intercept?: ValueInterval;
  calibration_slope?: ValueInterval;
}

/** A ranker's P@20 over every query with cluster-bootstrap intervals (full-denominator runs). */
export interface PipelineRow extends RetrievalRow {
  clusters: number;
}

export interface RetrievalMetrics {
  top: number;
  table: Record<string, RetrievalRow>;
  paired_differences: Record<string, MeanInterval>;
  /** Cluster-bootstrap runs: what a cluster is per workflow (person, trial). */
  clusters?: Record<string, string> | null;
}

export interface FidelityMetrics {
  retrieval?: RetrievalMetrics;
  /** The grand retrospective's guideline run: retrieval at the top space too (``retrieval`` is its top 5). */
  retrieval_top1?: RetrievalMetrics;
  /** The grand retrospective's runs: the decision tables' clusters per workflow. */
  clusters?: Record<string, string>;
  /** A producer may name its source ("grand_retro"). */
  source?: string;
  /** Full-denominator runs: ranker (c) over every query; clusters are persons or trials per workflow. */
  full_pipeline?: {
    top: number;
    ranker: string;
    clusters: Record<string, string>;
    table: Record<string, PipelineRow>;
  };
  decision?: DecisionMetrics;
  counts?: Record<string, number>;
  /** metrics v6: how the per-criterion lines were drawn (lists.py criteria_sample.json; counts only). */
  criteria_sample?: CriteriaSample;
}

/** A lists stage's per-criterion sample design; ``query_sample``: lists.py criteria-d. */
export interface CriteriaSample {
  kind?: string;
  ranker?: string;
  query_fraction?: number;
  lines_per_pair?: number;
  seed?: number;
  lines?: number;
  /** The grand retrospective's stratified sample: lines per workflow and the lines drawn per stratum. */
  per_stratum?: number;
  strata?: Record<string, number>;
}

export type DecisionScope = "pooled" | "patient_centric" | "trial_centric";

/** Question family -> metrics. */
export type DecisionTables = Record<string, FamilyMetrics>;

/** The decision model against the teacher: on the merged top 20 per scope, and on each ranker's own lists. */
export interface DecisionMetrics {
  pooled?: DecisionTables;
  patient_centric?: DecisionTables;
  trial_centric?: DecisionTables;
  /** metrics v4: ranker -> the same tables over that ranker's own top-20 lists (absent in older runs). */
  by_ranker?: Record<string, RankerDecision>;
}

export interface RankerDecision {
  counts: {
    list_rows: number;
    pairs: number;
    pairs_with_match_labels: number;
    /** Boilerplate combinations among the ranker's pairs (cohorts with boilerplate criteria). */
    boilerplate_combinations: number;
    boilerplate_combinations_scored: number;
    /** The boilerplate rows' n. */
    boilerplate_combinations_labeled: number;
  };
  pooled?: DecisionTables;
  patient_centric?: DecisionTables;
  trial_centric?: DecisionTables;
}

export interface FidelityRun {
  id: string;
  name: string;
  jobs: Record<string, FidelityJob>;
  updated: string | null;
  released: boolean | null;
  design_notes: unknown[];
  stages: Record<string, StageReceipt>;
  k_binding: Record<string, Record<string, number>> | null;
  metrics: FidelityMetrics | null;
  /** The last exported PDF in the run's reports/ (benchmarking.py export). */
  report: { built: number; bytes: number } | null;
  /** The latest export jobs of this run. */
  exports: Job<ExportResult>[];
  /** A grand retrospective fidelity stage (absent from older servers). */
  grand_retro?: GrandRetro | null;
}

export interface GrandRetro {
  kind: GrandRetroKind;
  /** The grand retrospective run's folder (e.g. sample_1). */
  folder: string;
  /** Each ranker's list length (20). */
  top: number;
  /** Candidates per query (30 trial cohorts or patients; 20 guideline spaces). */
  candidates: number | null;
}

// --------------------------------------------------------------------------- guideline concordance

/** A suppressed count (evaluation/demographics.py suppress): n with its percentage, or the text "<11" or "*". */
export interface Cell {
  n: number | null;
  pct: number | null;
  text: string | null;
}

/** counts.json of a stage: numbers, small counts as "<11" (or "*"), fractions and medians as numbers. */
export type StageCounts = Record<string, number | string | null>;

export interface GuidelinesStage {
  counts: StageCounts | null;
  finished_at: string | null;
  matched: Cell | null;
  new_treatment_matched: Cell | null;
  diseases: { disease: string; timepoints: Cell }[];
}

export interface WorkupGuidelineRow {
  guideline: string;
  decision_points: Cell | null;
  /** Item checks; null when the row's count is hidden. */
  items: Cell | null;
  done_share: number | null;
  mean_completion: number | null;
}

export interface WorkupItemRow {
  item: string;
  checks: number;
  done: Cell;
  not_done: Cell;
  unknown: Cell;
}

/** training/workup_notes.py _metrics, suppressed: no metrics under 11. */
export interface WorkupMetricBlock {
  n: Cell | null;
  positives: Cell | null;
  auroc: number | null;
  average_precision: number | null;
  agreement: number | null;
  precision: number | null;
  recall: number | null;
}

export interface WorkupEvaluation {
  tag: string;
  split: string | null;
  model: string | null;
  revision: string | null;
  /** The LoRA adapter's folder name; null: the base decision model. */
  adapter: string | null;
  cutoff: number | null;
  states: Cell | null;
  seconds: number | null;
  written: number;
  per_question: WorkupMetricBlock | null;
  per_patient_item: WorkupMetricBlock | null;
}

export interface WorkupStage {
  counts: StageCounts | null;
  finished_at: string | null;
  by_guideline: { rows: WorkupGuidelineRow[]; total: WorkupGuidelineRow } | null;
  completion: { key: string; label: string; decision_points: Cell }[];
  by_item: WorkupItemRow[];
  min_item_checks: number;
  lora: {
    label_data: {
      decision_points: Cell | null;
      items: Cell | null;
      note_rows: Cell | null;
      lookback_days: number | null;
      labeled: boolean;
    } | null;
    evaluations: WorkupEvaluation[];
  };
}

export interface TreatmentStage {
  counts: StageCounts | null;
  finished_at: string | null;
  verdicts: {
    verdict: string;
    label: string;
    concordant: boolean;
    timepoints: Cell;
    decision_points: Cell;
  }[];
  concordance: {
    timepoints: { decided: Cell | null; concordant: Cell; listed: Cell };
    decision_points: { decided: Cell | null; concordant: Cell };
  } | null;
  by_guideline: { guideline: string; decision_points: Cell; concordant: Cell | null }[];
  options: { guideline: string; options: { name: string; decision_points: Cell | null }[] }[];
}

/** A grand retrospective run's guideline stages as aggregates (apps/dashboard/concordance.py). */
/** The model and adapter a decision-model stage used (names and revisions). */
export interface DecisionModelEngine {
  model: string | null;
  revision: string | null;
  adapter: string | null;
  adapter_revision: string | null;
  cutoffs: Record<string, number> | null;
}

/** Item states of the decision model against the LLM's (items both settled). */
export interface WorkupAgreement {
  items_compared: Cell | null;
  items_unsettled: Cell | null;
  cells: Partial<Record<"both_done" | "llm_done_only" | "dm_done_only" | "neither_done", Cell>>;
  agreement: number | null;
}

/** Verdicts of the decision model against the LLM's (checks where both gave one). */
export interface TreatmentAgreement {
  checks_compared: Cell | null;
  verdicts: { verdict: string; label: string }[];
  /** Rows: the LLM's verdict; cells: the decision model's, in `verdicts` order. */
  confusion: { verdict: string; label: string; total: Cell | null; cells: Cell[] }[];
  verdict_agreement: number | null;
  listed_agreement: number | null;
  concordant_agreement: number | null;
}

export type WorkupView = Omit<WorkupStage, "lora">;

export type WorkupDecisionModelStage = WorkupView & {
  engine: DecisionModelEngine | null;
  agreement: WorkupAgreement | null;
};

export type TreatmentDecisionModelStage = TreatmentStage & {
  engine: DecisionModelEngine | null;
  agreement: TreatmentAgreement | null;
};

export interface ConcordanceRun {
  id: string;
  name: string;
  folder: string;
  /** The small-cell rule, as Table 1 states it. */
  rule: string;
  small: number;
  concordant_verdicts: string[];
  /** The LLM each LLM stage asked. */
  llm_models?: { workup: string | null; treatment: string | null };
  guidelines: GuidelinesStage | null;
  workup: WorkupStage | null;
  treatment: TreatmentStage | null;
  /** The same checks by MatchEval with its LoRA adapters (when those stages have run). */
  workup_decision_model?: WorkupDecisionModelStage | null;
  treatment_decision_model?: TreatmentDecisionModelStage | null;
}

/** An export job's result: the PDF's size, whether it has Table 1, and why not. */
export interface ExportResult {
  bytes: number;
  demographics: boolean;
  note: string | null;
}

/** A Table 1 cell: a count with its percentage, or a suppressed count's text ("<11" or "*"). */
export interface Table1Cell {
  n: number | null;
  pct: number | null;
  text: string | null;
}

export interface AgeSummary {
  median: number | null;
  q1: number | null;
  q3: number | null;
  known: number;
}

/** A linkage share: the percentage of treatment starts reached, or "all but <11". */
export interface Share {
  pct: number | null;
  text: string | null;
}

/** A real fidelity run's Table 1 (small cells suppressed), from the cache Export results writes. */
export type Table1 =
  | { status: "unavailable"; note: string }
  | { status: "not_built"; eval: { kind: string; label: string } }
  | {
      status: "ready";
      eval: { kind: string; label: string };
      built_at: string;
      intro: string;
      method: string;
      rule: string;
      linkage: Record<string, Share | null | number>;
      table1: {
        columns: { key: string; label: string; n: number }[];
        age: Record<string, AgeSummary>;
        sections: {
          key: string;
          label: string;
          rows: { category: string; cells: Record<string, Table1Cell> }[];
        }[];
      };
    };

// --------------------------------------------------------------------------- LLM as judge

export type UnitStatus = "agreed" | "disputed" | "single" | "awaiting" | "missing";

export interface JudgeComponentBuild {
  items: number | null;
  requests: number | null;
  request_chars: number | null;
  max_request_chars: number | null;
  built_at: string | null;
  seconds: number | null;
}

export interface CompareComponent {
  items: number;
  judge_status: Record<string, Record<string, number>>;
  units: Partial<Record<UnitStatus, number>>;
  queued: Partial<Record<"disputed" | "single" | "audit", number>>;
  queued_items: number;
}

export interface CompareSummary {
  components: Record<string, CompareComponent>;
  judges?: string[];
  audit_fraction?: number;
  seed?: number;
  units?: number;
  queued?: number;
}

export interface JudgeCost {
  ran: boolean;
  superseded_cost_usd: number;
  final?: Record<string, number>;
  attempts?: number;
  cost_usd?: number;
  cost_per_item_usd?: number;
  median_seconds?: number | null;
  retried?: number;
  input_tokens?: number;
  output_tokens?: number;
}

export interface JudgeAccuracy {
  accuracy: number | null;
  n: number;
  accuracy_adjudicated: number | null;
  n_adjudicated: number;
}

export interface KindAgreement {
  units: number;
  agreed: number;
  disputed: number;
  single: number;
  awaiting: number;
  missing: number;
  queued: number;
  adjudicated: number;
  pending: number;
  agreement: number | null;
  kappa: number | null;
  judges: Record<string, JudgeAccuracy>;
  distribution: Record<string, Record<string, number>>;
  audit: { decided: number; both_wrong: number };
}

export type Interval95 = [number, number] | null;

/** A weighted rate (extraction and summary results, the teacher's accuracy). */
export interface Rate {
  n: number;
  items: number;
  rate: number | null;
  ci95: Interval95;
}

export interface Scored {
  value: number | null;
  ci95: Interval95;
}

export interface DecisionResult {
  n: number;
  reference_yes: number;
  teacher_accuracy: Rate;
  model_auroc: Scored;
  model_auprc_yes: Scored;
  model_auprc_no: Scored;
  model_brier: Scored;
}

export interface JudgeComponentMetrics {
  items: number;
  judges: Record<string, JudgeCost>;
  agreement: Record<string, KindAgreement>;
  /** Extraction and summary: measure -> Rate (or, "major omissions by section", section -> Rate);
   * decision: question family -> DecisionResult. */
  results: Record<string, unknown>;
}

export interface JudgeMetrics {
  units: number;
  with_reference: number;
  adjudications: number;
  /** Absent from metrics written by older code: take the judges from each component's `judges` keys. */
  judges?: string[];
  components: Record<string, JudgeComponentMetrics>;
}

export interface RecomputeResult {
  [step: string]: { returncode: number; log: string[] };
}

export interface JudgeRun {
  id: string;
  name: string;
  version: string | null;
  components: Record<string, JudgeComponentBuild>;
  /** judge -> component -> answer rows in its journal. */
  responses: Record<string, Record<string, number>>;
  compare: CompareSummary | null;
  metrics: JudgeMetrics | null;
  adjudications: number;
  recompute: Job<RecomputeResult>[];
}

// --------------------------------------------------------------------------- adjudication

export interface AdjudicationItemRow {
  item_id: string;
  title: string;
  stratum: string | null;
  units: number;
  queued: number;
  decided: number;
}

export interface AdjudicationState {
  components: Record<
    string,
    { items: AdjudicationItemRow[]; queued: number; decided: number } | undefined
  >;
  compared_at: number | null;
}

export interface ItemSource {
  kind: "listing" | "notes" | "task";
  text: string;
}

export interface CohortLine {
  number: number;
  text: string;
  /** Absent in a judge run's view: the line tags are judged and adjudicated blind. */
  criterion_type?: string;
  boilerplate?: boolean;
  heading?: string | null;
}

export interface ExtractionCohort {
  number: number;
  name: string;
  merged_from_names?: string[];
  items: CohortLine[];
}

export interface Statement {
  n: number;
  section: string;
  text: string;
}

export type ItemView =
  | {
      kind: "extraction";
      title: string;
      source: ItemSource;
      screen: string;
      cohort_names: string[];
      cohorts: ExtractionCohort[];
    }
  | { kind: "summary"; title: string; source: ItemSource; statements: Statement[] }
  | {
      kind: "new_treatment";
      title: string;
      source: ItemSource;
      as_of: string;
      first_shown?: string | null;
    }
  | {
      kind: "workup";
      title: string;
      source: ItemSource;
      as_of: string;
      space: string;
      items: { index: number; name: string; about: string }[];
    }
  | {
      kind: "decision";
      title: string;
      source: ItemSource;
      task: string;
      criterion_number: number | null;
      criterion_type: string | null;
    };

export interface JudgePanel {
  slot: number;
  value: string | null;
  compared: string | null;
  detail: Record<string, unknown> | null;
}

export interface Question {
  text: string;
  answers: Record<string, string>;
  status_field: string | null;
  statuses: Record<string, string>;
  note: string;
}

export interface Reference {
  teacher: {
    answer: string | null;
    status?: string | null;
    reason?: string | null;
    raw?: string | null;
  };
  model: { p_yes: number | null; answer: string | null; threshold: number };
}

export interface UnitDecision {
  value: string;
  note: string;
  at: string;
  stale: boolean;
  /** Not one of the unit's choices (it asks for the tag the line already has); decide again. */
  invalid?: boolean;
}

export interface UnitView {
  unit_id: string;
  key: string;
  kind: string;
  label: string;
  choices: string[];
  /** Labels of values decided in absolute terms (the extraction's screen and line tags), judges' values too. */
  choice_labels?: Record<string, string>;
  target: string;
  status: UnitStatus;
  queued: boolean;
  queue_reason: string | null;
  judges: JudgePanel[];
  decision: UnitDecision | null;
  question: Question | null;
  reference?: Reference;
  /** After a decision: the judges' names and, for a unit judged blind, the pipeline's own answer. */
  reveal?: {
    judges: Record<string, string>;
    pipeline?: { label: string; value: string; text?: string } | null;
  };
}

export interface AdjudicationItem {
  component: string;
  item_id: string;
  view: ItemView;
  units: UnitView[];
}

export type Choice = "judge1" | "judge2" | "other" | "skip";

export interface DecideBody {
  unit_id: string;
  choice: Choice;
  value: string | null;
  note: string;
  show_reference: boolean;
}
