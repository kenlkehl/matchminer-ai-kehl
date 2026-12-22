#!/usr/bin/env python3
"""Sample and freeze the items of a dual-judge run and render one request per item (where the data lives, with the package installed).

Reads the fidelity evaluation's outputs (``--fidelity-dir``: extraction, corpus sample, teacher labels, decision
scores), the validation SOC notes and summaries (``--denominators``) and the extraction's prompts, and writes
``items/<component>.jsonl``, ``requests/<component>.jsonl`` and ``build.json`` into ``--run-dir``. A component
already built with the same settings is skipped; one built under other settings is refused (use a new run
directory). Counts only in the log.

Options for a run on newer outputs (user, 2026-12-05):
- ``--extraction-prompts``: the prompt folder of the code snapshot that extracted the cohorts (a fidelity run made
  with ``--extraction-source``); default training's frozen prompts.
- ``--list-summary-events FILE``: write the drawn summary events (``--summary-events``, ``--seed``) and stop, so
  they can be summarized again (``summarize_retro_cohorts --events FILE``); then ``--summaries`` names the folder of
  those summaries, whose text is judged.
- ``--oa-trials``: the OA trial folder; the extraction component is then a seeded sample of OA trials judged on
  their protocol extraction and their ClinicalTrials.gov listing extraction (``rubric_extraction.build_oa``; needs
  ``--extraction-prompts``, and no ``--fidelity-dir`` or ``--denominators``).
- ``--decision-pairs``: a ``dual_judge.pairs`` stage; the decision component is then every task of its pairs
  (``rubric_decision.build_pairs``) instead of the per-task sample (``--match-pairs``, ``--boilerplate-pairs``,
  ``--criteria-lines``).

The ``new_treatment`` component (user, 2026-12-08: the summaries' New treatment reasonable calls, judged blind) is
built only when named, alone: ``--components new_treatment`` with the OA summarization's outputs (``--oa-summaries``,
``--oa-patients``, ``--oa-notes``, ``--summarizer-prompts``; ``rubric_new_treatment.build_oa``), or with the
``--synthetic-*`` sources and ``--fidelity-dir`` for a pilot. ``--new-treatment-yes`` and ``--new-treatment-no`` set
the patients drawn per summary call, ``--recent-days`` the window before the snapshot's latest note. ``--judges``
names the two judges the dry run prices (default Databricks Opus and Gemini).

The ``workup`` component (user, 2026-12-22: adjudicating the guideline concordance methods) is also built alone:
``--components workup --concordance-dir <concordance run folder> --workup-patients N`` (``rubric_workup``).
"""
import argparse
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
from matchminer_ai.evaluation.dual_judge.judging import (COMPONENTS, DEFAULT_COMPONENTS, DEFAULT_PAIR, component_module, log, make_request, private, private_dir,  # noqa: E402
                     sha256, write_json, write_jsonl)
from matchminer_ai.evaluation.dual_judge import judge_worker
from matchminer_ai.training.paths import PACKAGE, no_phi



def frozen_prompts():
    """The prompt directories of the code snapshots that extracted the evaluation's cohorts (under no_phi)."""
    return dict(
        step1=no_phi('training_run_screened_sample5000_20261104/source_cohorts_fast/matchminer-ai-inference-kehl'
                     '/src/matchminer_ai/prompts'),
        step2=no_phi('synthetic_dataset_n5000_screened_20261106/source/matchminer-ai-inference-kehl/src'
                     '/matchminer_ai/prompts'))


VERSION = 'dual-judge-build-v1'


def code_digest(name):
    """The component's own code: its rubric, its judge prompt and the shared request builder."""
    files = [HERE / f'rubric_{name}.py', PACKAGE / 'prompts' / f'judge.{name}.txt', HERE / 'judging.py']
    return sha256({f.name: f.read_text() for f in files})


def build_component(name, args):
    module = component_module(name)
    if name == 'extraction' and args.oa_trials:
        items, instructions, design = module.build_oa(args.oa_trials, args.extraction_prompts, args.extraction_trials,
                                                      args.seed)
    elif name == 'extraction':
        items, instructions, design = module.build(args.fidelity_dir, args.extraction_prompts or frozen_prompts(),
                                                   args.extraction_trials, args.seed)
    elif name == 'summary' and args.synthetic_notes:
        items, instructions, design = module.build_synthetic(
            args.fidelity_dir, dict(notes=args.synthetic_notes, summaries=args.synthetic_summaries,
                                    prompts=args.synthetic_prompts), args.summary_events, args.seed)
    elif name == 'summary':
        items, instructions, design = module.build(args.fidelity_dir, args.denominators, args.summary_events, args.seed,
                                                   summaries_folder=args.summaries)
    elif name == 'new_treatment':
        sizes = dict(yes=args.new_treatment_yes, no=args.new_treatment_no)
        if args.synthetic_notes:
            items, instructions, design = module.build_synthetic(
                args.fidelity_dir, dict(notes=args.synthetic_notes, summaries=args.synthetic_summaries,
                                        prompts=args.synthetic_prompts), sizes, args.seed)
        else:
            items, instructions, design = module.build_oa(args.oa_summaries, args.oa_patients, args.oa_notes,
                                                          args.summarizer_prompts, sizes, args.seed, args.recent_days)
    elif name == 'workup':
        items, instructions, design = module.build_concordance(args.concordance_dir, args.workup_patients, args.seed)
    elif args.decision_pairs:
        items, instructions, design = module.build_pairs(args.fidelity_dir, args.decision_pairs)
    else:
        items, instructions, design = module.build(
            args.fidelity_dir, dict(match=args.match_pairs, boilerplate=args.boilerplate_pairs,
                                    criteria=args.criteria_lines), args.seed)
    requests = []
    for item in items:
        system, user = module.render(item, instructions)
        schema = module.schema(item) if hasattr(module, 'schema') else module.SCHEMA
        requests.append(make_request(name, item['item_id'], system, user, schema,
                                     max_output_tokens=module.MAX_OUTPUT_TOKENS, expect=module.expect(item)))
    return items, requests, design


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', required=True, type=Path)
    p.add_argument('--fidelity-dir', type=Path, help='the retro_fidelity run (E); not for --oa-trials')
    p.add_argument('--oa-trials', type=Path, help='the OA trial folder: judge its protocol and listing extractions')
    p.add_argument('--denominators', type=Path, help='real_eval_denominators_20261114 (R), for a real run')
    p.add_argument('--synthetic-notes', type=Path, help="a synthetic run: the n=5000 run's all_synthetic_notes.parquet")
    p.add_argument('--synthetic-summaries', type=Path,
                   help="a synthetic run: the n=5000 run's patient_summaries_with_spaces.parquet")
    p.add_argument('--synthetic-prompts', type=Path,
                   help="a synthetic run: the prompts folder of the code snapshot that wrote those summaries")
    p.add_argument('--components', nargs='+', default=list(DEFAULT_COMPONENTS), choices=COMPONENTS)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--extraction-trials', type=int, default=10)
    p.add_argument('--summary-events', type=int, default=8)
    p.add_argument('--match-pairs', type=int, default=16)
    p.add_argument('--boilerplate-pairs', type=int, default=12)
    p.add_argument('--criteria-lines', type=int, default=24)
    p.add_argument('--extraction-prompts', type=Path,
                   help="the prompt folder of the code snapshot that extracted the fidelity run's cohorts")
    p.add_argument('--summaries', type=Path, help='a folder of newer summaries of the drawn events, judged instead')
    p.add_argument('--list-summary-events', type=Path, help='write the drawn summary events to this file and stop')
    p.add_argument('--decision-pairs', type=Path, help='a dual_judge.pairs stage: judge every task of its pairs')
    p.add_argument('--oa-summaries', type=Path, help="new_treatment: the OA summarization's summaries folder")
    p.add_argument('--oa-patients', type=Path, help="new_treatment: the OA summarization's patients.parquet")
    p.add_argument('--oa-notes', type=Path, help="new_treatment: the OA summarization's local notes folder")
    p.add_argument('--summarizer-prompts', type=Path,
                   help='new_treatment: the prompts folder of the code snapshot that wrote the OA summaries')
    p.add_argument('--new-treatment-yes', type=int, default=100, help='new_treatment: patients drawn with a Yes call')
    p.add_argument('--new-treatment-no', type=int, default=100, help='new_treatment: patients drawn with a No call')
    p.add_argument('--recent-days', type=int, default=90,
                   help="new_treatment: a patient's latest note within this many days of the snapshot's latest note")
    p.add_argument('--concordance-dir', type=Path,
                   help='workup: a concordance run folder (prepared/ and the three methods\' item results)')
    p.add_argument('--workup-patients', type=int, default=60, help='workup: patients drawn (equal per stratum)')
    p.add_argument('--judges', nargs=2, default=list(DEFAULT_PAIR), help='the two judges the dry run prices')
    p.add_argument('--rebuild', nargs='+', default=[], choices=COMPONENTS,
                   help='rebuild these components: their items and requests move to superseded/<time>/, and answers to '
                        'requests that did not change still count (answers are matched by request id)')
    args = p.parse_args(argv)
    synthetic = bool(args.synthetic_notes)
    oa_summaries = 'new_treatment' in args.components and not synthetic
    if 'new_treatment' in args.components and args.components != ['new_treatment']:
        p.error('new_treatment has its own sample: build it alone (--components new_treatment)')
    if 'workup' in args.components:
        if args.components != ['workup'] or not args.concordance_dir:
            p.error('workup has its own sample: build it alone (--components workup) with --concordance-dir')
        args.denominators = Path('concordance')  # no denominators: names the source in the build settings
    elif oa_summaries:
        if not (args.oa_summaries and args.oa_patients and args.oa_notes and args.summarizer_prompts):
            p.error('new_treatment needs --oa-summaries, --oa-patients, --oa-notes and --summarizer-prompts (or the '
                    '--synthetic-* sources and --fidelity-dir for a pilot)')
        args.denominators = Path('oa')  # no denominators: names the source in the build settings
    elif args.oa_trials:
        if args.components != ['extraction'] or not args.extraction_prompts or args.fidelity_dir:
            p.error('--oa-trials judges the extraction component only (--components extraction), with '
                    '--extraction-prompts and no --fidelity-dir')
        args.denominators = Path('oa')  # no denominators: names the source in the build settings
    elif not args.fidelity_dir:
        p.error('--fidelity-dir is required (except with --oa-trials)')
    if synthetic and not (args.synthetic_summaries and args.synthetic_prompts):
        p.error('a synthetic run needs --synthetic-notes, --synthetic-summaries and --synthetic-prompts')
    if not synthetic and not args.denominators:
        p.error('a real run needs --denominators (or give the --synthetic-* sources)')
    if synthetic and 'extraction' in args.components:
        # The n=5000 run kept no per-trial extraction checkpoints, which the extraction rubric reads.
        p.error('a synthetic run judges the summary and decision components only (--components summary decision)')
    private()
    private_dir(args.run_dir)
    if args.list_summary_events:
        if synthetic:
            p.error('--list-summary-events is for a real run')
        events = component_module('summary').build(args.fidelity_dir, args.denominators, args.summary_events, args.seed,
                                                   events_only=True)
        write_json(args.list_summary_events, dict(seed=args.seed, summary_events=args.summary_events, events=events))
        log(f'{len(events)} summary events written')
        return 0
    manifest_path = args.run_dir / 'build.json'
    manifest = __import__('json').loads(manifest_path.read_text()) if manifest_path.exists() else dict(
        version=VERSION, components={})
    source = (f'synthetic:{args.synthetic_notes.name}+{args.synthetic_summaries.name}' if synthetic
              else args.denominators.name)
    settings = dict(seed=args.seed, fidelity_dir=args.fidelity_dir.name if args.fidelity_dir else
                    f'concordance:{args.concordance_dir.name}' if args.concordance_dir else
                    f'oa:{(args.oa_trials or args.oa_summaries).name}', denominators=source,
                    sizes=dict(extraction=args.extraction_trials, summary=args.summary_events,
                               decision=dict(match=args.match_pairs, boilerplate=args.boilerplate_pairs,
                                             criteria=args.criteria_lines)))
    if args.extraction_prompts:
        settings['sizes']['extraction'] = dict(trials=args.extraction_trials, prompts=sha256(
            {f.name: f.read_text() for f in sorted(args.extraction_prompts.glob('trial.cohorts.*.user.txt'))}))
    if args.summaries:
        settings['sizes']['summary'] = dict(events=args.summary_events, summaries=args.summaries.name)
    if 'new_treatment' in args.components:
        prompts = args.synthetic_prompts if synthetic else args.summarizer_prompts
        settings['sizes']['new_treatment'] = dict(
            yes=args.new_treatment_yes, no=args.new_treatment_no, recent_days=None if synthetic else args.recent_days,
            summaries=(args.synthetic_summaries if synthetic else args.oa_summaries).name,
            prompts=sha256((prompts / 'patient.serial.user.primer.txt').read_text()))
    if 'workup' in args.components:
        settings['sizes']['workup'] = dict(patients=args.workup_patients, folder=args.concordance_dir.name)
    if args.decision_pairs:
        from matchminer_ai.training.trialspace import stage
        settings['sizes']['decision'] = dict(pairs=stage.receipt_id(args.decision_pairs))
    for name in args.components:
        identity = dict(version=VERSION, seed=args.seed, fidelity_dir=settings['fidelity_dir'],
                        denominators=settings['denominators'], size=settings['sizes'][name], code=code_digest(name))
        previous = manifest['components'].get(name)
        if previous and previous['identity'] == identity and (args.run_dir / 'requests' / f'{name}.jsonl').exists():
            log(f'[skip] {name} already built')
            continue
        if previous and name not in args.rebuild:
            raise SystemExit(f'{name} was built under other settings or code; pass --rebuild {name} or use a new run '
                             'directory')
        old_ids = set()
        if previous:
            archive = private_dir(args.run_dir / 'superseded' / time.strftime('%Y%m%dT%H%M%S') / name)
            for folder in ('items', 'requests'):
                path = args.run_dir / folder / f'{name}.jsonl'
                if path.exists():
                    if folder == 'requests':
                        old_ids = {r['request_id'] for r in map(__import__('json').loads, path.open())}
                    path.replace(archive / f'{folder}.jsonl')
            write_json(archive / 'build.json', previous)
        started = time.time()
        items, requests, design = build_component(name, args)
        write_jsonl(args.run_dir / 'items' / f'{name}.jsonl', items)
        write_jsonl(args.run_dir / 'requests' / f'{name}.jsonl', requests)
        chars = sum(len(r['system']) + len(r['user']) for r in requests)
        manifest['components'][name] = dict(
            identity=identity, design=design, items=len(items), requests=len(requests), request_chars=chars,
            max_request_chars=max((len(r['system']) + len(r['user']) for r in requests), default=0),
            built_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), seconds=round(time.time() - started))
        write_json(manifest_path, manifest)
        kept = sum(r['request_id'] in old_ids for r in requests)
        log(f'{name}: {len(items)} items, {len(requests)} requests ({kept} unchanged from the previous build), '
            f'{chars / 1e6:.2f}M characters (largest {manifest["components"][name]["max_request_chars"] / 1e6:.2f}M)')
    for judge in args.judges:
        judge_worker.main(['--run-dir', str(args.run_dir), '--judge', judge, '--dry-run',
                           '--components', *[c for c in COMPONENTS if (args.run_dir / 'requests' / f'{c}.jsonl').exists()]])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
