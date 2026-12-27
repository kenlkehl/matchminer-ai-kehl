"""Run the grand retrospective's stages in order (each resumable and skipped once complete).

Example (the 100-patient development sample; the LLM server is any OpenAI-compatible endpoint authorized for PHI,
its model read from /v1/models unless --llm-model names it):

  export MMAI_SITE_CONFIG=<site config>  HF_HUB_CACHE=<hub cache>  HF_HUB_OFFLINE=1
  python -m matchminer_ai.evaluation.grand_retro.run --root <data root>/phi/grand_retro_v23/pilot100 \\
      --sample-patients 100 --llm-url http://<server>:8000/v1 --device cuda:1

Without --sample-patients every patient with a clinical note in the window is included. --stages picks a subset
(comma-separated, in pipeline order); --until stops after one.
"""

from __future__ import annotations

import argparse
import sys

from .common import (
    ANALYSIS,
    COHORT,
    ENROLLED_RERANK,
    EXTRACTION,
    FIDELITY_GUIDELINES,
    FIDELITY_RANKERS,
    FIDELITY_TRIALS,
    GUIDELINES,
    LABEL_BUILDS,
    LLM_STAGES,
    MATCHING,
    OUTCOMES,
    STAGES,
    SUMMARIES,
    TREATMENT,
    TREATMENT_DM,
    TRIAL_COHORTS,
    TRIALS,
    WORKUP,
    WORKUP_DM,
    log,
    private,
    run_root,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="run folder (under a PHI root)")
    p.add_argument("--stages", default="all", help=f"comma-separated subset of {','.join(STAGES)}, or all")
    p.add_argument("--until", choices=STAGES, help="stop after this stage")
    # cohort
    p.add_argument("--sample-patients", type=int, help="a seeded random sample of this many patients")
    p.add_argument("--sample-part", type=int,
                   help="with --sample-patients N: part k (0, 1, ...) of one seeded random order, cut into blocks of "
                        "N, so different parts never share a patient")
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--batch-patients", type=int, default=500)
    p.add_argument("--batch-order", choices=["random", "longest_first"], default="random",
                   help="longest_first: patients with the most timepoints in the first batches (large runs)")
    p.add_argument("--threads", type=int, default=12)
    # LLM stages
    p.add_argument("--llm-url", help="OpenAI-compatible /v1 URL for summaries, extraction and trial cohorts")
    p.add_argument("--llm-model", help="the served model id (default: the server's first /v1/models entry)")
    p.add_argument("--llm-tokenizer", help="the local tokenizer for prompt budgets (default: the model id)")
    p.add_argument("--llm-servers", help="a live server registry (JSON: {\"servers\": [{\"url\": ..., "
                   "\"upstream_concurrency\": N, \"model\": optional}]}) to spread requests over instead of "
                   "--llm-url alone; reread every second, so servers can be added or dropped during a run. Each "
                   "server's upstream_concurrency limits each batch's requests to it. --llm-url still names the "
                   "model the stages record; a row's model sends that server's requests to its own build")
    p.add_argument("--concurrency", type=int, default=256,
                   help="requests in flight to the LLM server (shared by --parallel-batches workers)")
    p.add_argument("--timeout", type=float, default=3600.0, help="seconds per LLM request")
    p.add_argument("--parallel-batches", type=int, default=1,
                   help="summary and extraction batches run at once (worker processes sharing --concurrency); "
                        "summaries then use continuous batching across batches")
    p.add_argument("--llm-floor", type=float, default=0.125,
                   help="under server pressure (vLLM /metrics) a client's limit falls to no less than this fraction "
                        "of its own (1 turns the backoff off)")
    p.add_argument("--batch-concurrency", type=int,
                   help="summaries with --parallel-batches: requests one batch may have in flight (default "
                        "max(concurrency / parallel batches, concurrency / 4))")
    p.add_argument("--extraction-levels", default="patient,document",
                   help="patient (per-timepoint records), document (study-window note records), or both")
    p.add_argument("--reuse-trials-from", help="another run folder whose trials and trial_cohorts stages (which do "
                   "not depend on the patients) to link instead of rebuilding")
    # GPU stages
    p.add_argument("--device", default="auto", help="torch device for TrialSpace and MatchEval (such as cuda:1; "
                   "also the workup_decision_model and treatment_decision_model stages')")
    p.add_argument("--rerank-top", type=int, default=50,
                   help="enrolled_rerank: TrialSpace candidates per timepoint re-ranked by the MatchEval composite")
    p.add_argument("--trial-centric", choices=["cutoff", "exhaustive", "both", "off"], default="cutoff",
                   help="trial-side candidate scoring for the trial-centric view")
    # Guideline, workup, treatment and fidelity stages
    p.add_argument("--catalogs", help="guideline catalog root (such as the NCCN catalogs) for the guidelines stage")
    p.add_argument("--guideline-scope", choices=["treatment", "all"], default="treatment",
                   help="timepoints matched to guideline spaces: before a new treatment plus the fidelity sample, "
                        "or all")
    p.add_argument("--fidelity-patients", type=int, default=2000,
                   help="the fidelity sample: patients, one timepoint each")
    p.add_argument("--label-servers", help="a live server registry for the LLM labels (workup, treatment, fidelity "
                   "stages); each server's upstream_concurrency is this client's ceiling there")
    p.add_argument("--label-model", default="nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4")
    p.add_argument("--label-max-in-flight", type=int, default=512, help="LLM label requests in flight")
    p.add_argument("--label-caps", help="fidelity stages: the teacher pool's per-server caps file (default: "
                   "<label servers stem>_caps.json beside the registry)")
    p.add_argument("--training-trials", help="fidelity_trials: CSV (nct_id) of the synthetic-training trial sample, "
                   "left out of the evaluation's cohort table")
    return p.parse_args(argv)


def selected(args) -> list[str]:
    names = list(STAGES) if args.stages == "all" else [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = sorted(set(names) - set(STAGES))
    if unknown:
        raise SystemExit(f"Unknown stages: {unknown}")
    if args.until:
        names = [s for s in names if STAGES.index(s) <= STAGES.index(args.until)]
    return [s for s in STAGES if s in names]


def link_trial_stages(root, source) -> None:
    """Link ``source``'s complete trials and trial_cohorts stages into ``root`` (where it has none yet)."""
    from matchminer_ai.population.prepare import completed_receipt

    from .common import KIND

    for name in (TRIALS, TRIAL_COHORTS):
        target, origin = root / name, source / name
        if target.exists() or target.is_symlink():
            continue
        completed_receipt(origin, KIND.format(name))       # refuses an incomplete stage
        target.symlink_to(origin.resolve(), target_is_directory=True)
        log(f"Linked stage {name} from another run folder")


def main(argv=None) -> int:
    args = parse_args(argv)
    private()
    root = run_root(args.root)
    if args.reuse_trials_from:
        link_trial_stages(root, run_root(args.reuse_trials_from))
    connection = None
    for name in selected(args):
        log(f"=== stage {name}")
        if name in LLM_STAGES and connection is None:
            if not args.llm_url:
                raise SystemExit(f"--llm-url is needed for {name}")
            from .common import llm_connection

            connection = llm_connection(args.llm_url, args.llm_model, args.llm_tokenizer)
            log(f"LLM: {connection.model}")
        if name == COHORT:
            from .cohort import build_cohort

            receipt = build_cohort(root, sample=args.sample_patients, seed=args.seed,
                                   batch_patients=args.batch_patients, threads=args.threads,
                                   batch_order=args.batch_order, sample_part=args.sample_part)
        elif name == SUMMARIES:
            from .summaries import build_summaries

            receipt = build_summaries(root, connection, concurrency=args.concurrency, timeout=args.timeout,
                                      parallel=args.parallel_batches, batch_concurrency=args.batch_concurrency,
                                      floor=args.llm_floor, servers=args.llm_servers)
        elif name == EXTRACTION:
            from .extraction import build_extraction

            receipt = build_extraction(root, connection, levels=tuple(args.extraction_levels.split(",")),
                                       concurrency=args.concurrency, timeout=args.timeout,
                                       parallel=args.parallel_batches, floor=args.llm_floor,
                                       servers=args.llm_servers)
        elif name == OUTCOMES:
            from .outcomes import build_outcomes

            receipt = build_outcomes(root)
        elif name == TRIALS:
            from .trials import build_trials

            receipt = build_trials(root)
        elif name == TRIAL_COHORTS:
            from .trials import build_trial_cohorts

            receipt = build_trial_cohorts(root, connection, concurrency=args.concurrency, timeout=args.timeout,
                                          floor=args.llm_floor, servers=args.llm_servers)
        elif name == MATCHING:
            from .matching import build_matching

            receipt = build_matching(root, device=args.device, trial_centric=args.trial_centric)
        elif name == ANALYSIS:
            from .analysis import build_analysis

            receipt = build_analysis(root)
        elif name == GUIDELINES:
            from .guidelines import build_guidelines

            if not args.catalogs:
                raise SystemExit("--catalogs is needed for guidelines")
            receipt = build_guidelines(root, catalogs=args.catalogs, device=args.device, scope=args.guideline_scope,
                                       fidelity_patients=args.fidelity_patients, fidelity_seed=args.seed)
        elif name == WORKUP_DM:
            from .guidelines import build_workup_decision_model

            receipt = build_workup_decision_model(root, device=args.device)
        elif name == TREATMENT_DM:
            from .guidelines import build_treatment_decision_model

            receipt = build_treatment_decision_model(root, device=args.device)
        elif name in (WORKUP, TREATMENT, FIDELITY_TRIALS, FIDELITY_GUIDELINES):
            if not args.label_servers:
                raise SystemExit(f"--label-servers is needed for {name}")
            if name == WORKUP:
                from .guidelines import build_workup

                receipt = build_workup(root, servers=args.label_servers, model=args.label_model,
                                       max_in_flight=args.label_max_in_flight)
            elif name == TREATMENT:
                from .guidelines import build_treatment

                receipt = build_treatment(root, servers=args.label_servers, model=args.label_model,
                                          max_in_flight=args.label_max_in_flight)
            else:
                from .fidelity import build_fidelity

                receipt = build_fidelity(root, name, servers=args.label_servers, caps=args.label_caps,
                                         model=args.label_model, max_in_flight=args.label_max_in_flight,
                                         patients=args.fidelity_patients, seed=args.seed, device=args.device,
                                         training_trials=args.training_trials, catalogs=args.catalogs)
        elif name == FIDELITY_RANKERS:
            if not (args.label_servers and args.training_trials):
                raise SystemExit(f"--label-servers and --training-trials are needed for {name}")
            from .fidelity_rankers import build_fidelity_rankers

            receipt = build_fidelity_rankers(root, servers=args.label_servers, caps=args.label_caps,
                                             model=args.label_model, training_trials=args.training_trials,
                                             device=args.device, seed=args.seed)
        elif name == LABEL_BUILDS:
            from .label_builds import build_label_builds

            receipt = build_label_builds(root)
        elif name == ENROLLED_RERANK:
            from .enrolled_rerank import build_enrolled_rerank

            receipt = build_enrolled_rerank(root, device=args.device, top_n=args.rerank_top)
        log(f"stage {name} complete: {receipt.get('content', {}) if isinstance(receipt, dict) else ''}"[:2000])
    return 0


def _masked_main() -> int:
    """``main``, with a failure's traceback printed with digit runs masked (no record numbers in logs)."""
    import traceback

    from .common import mask

    try:
        return main()
    except SystemExit:
        raise
    except BaseException:
        text = "\n".join(line for line in traceback.format_exc().splitlines()
                          if not line.lstrip().startswith("Original Line"))
        print(mask(text), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(_masked_main())
