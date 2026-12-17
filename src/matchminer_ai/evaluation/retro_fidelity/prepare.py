#!/usr/bin/env python3
"""Stages patients, cohorts and corpus: the evaluation's patients, cohorts and query samples, in the labeler's format.

``patients``: one row per summarized validation index event (``patient_id`` is the event's pseudo_mrn) with its key
section (cancer history) as ``text``, its boilerplate section (``general_exclusion_criteria_evidence``) as
``boilerplate`` and an opaque ``person`` index (one per patient, from processed_soc_treatments.csv; no MRN is
written), the sections split exactly as training's corpus splits summaries (trialspace.data.patient_sections).

``cohorts``: the ctgov cohorts of the extraction stage (cohorts.py), as training's corpus holds ctgov cohorts:
IDs ``<NCT>-ctgov-cohort-<n>``, ``text`` the key criteria, ``boilerplate`` the boilerplate criteria and ``items``
every tagged criteria line (trialspace.data.prepare, retrieval_cohorts.build).

``synthetic-patients`` / ``synthetic-cohorts`` (a synthetic run, ``run.py --synthetic-corpus``): the same two outputs
from the n=5000 run's TrialSpace corpus (``trialspace/trialspace_corpus``): the patients of one generator split
(``test``: the decision model never trained on them), each its own person, and the ctgov cohorts, as training's
corpus holds them. No PHI.

``corpus``: the labeler's corpus directory (patients.jsonl hard-linked from the patients stage, cohorts.jsonl) and
``sample.json``: the seeded query samples, ``--patient-queries`` index events (patient-centric) and
``--cohort-queries`` cohorts (trial-centric), with the seed and every sampled ID. Full-denominator mode
(``--all-queries``): every index event and every cohort is a query (in corpus order), and ``sample.json`` also holds
the seeded comparison subset rankers (a) and (b) run for, ``comparison_patient_queries`` (``--comparison-patient-
queries``) and ``comparison_cohort_queries`` (``--comparison-cohort-queries``): the very draw a default corpus with the
same seed and counts makes.
"""
import argparse
import json
import os
from pathlib import Path
import random

from matchminer_ai.evaluation.retro_fidelity.common import SPLIT, digest, log, private, read_jsonl, run_stage, stage, stamp_inputs, write_json, write_jsonl  # noqa: E402

VERSION = 'retro-fidelity-prepare-v1'


def patients(args):
    import pandas as pd
    from matchminer_ai.training.cohort_format import read_clinical_csv
    from matchminer_ai.training.trialspace.data import patient_sections
    files = sorted(Path(args.summaries).glob('*.parquet'))
    if not files:
        raise ValueError('No summary batches found')
    identity = dict(version=VERSION, stage='patients', split=SPLIT,
                    inputs=stamp_inputs([*files, args.denominator]))

    def work():
        soc = read_clinical_csv(args.denominator, usecols=['pseudo_mrn', 'dfci_mrn'], dtype=str)
        pairs = soc.drop_duplicates()
        if pairs.pseudo_mrn.duplicated().any():
            raise ValueError('An index event (pseudo_mrn) maps to more than one patient')
        person_of = pairs.set_index('pseudo_mrn').dfci_mrn
        index = {mrn: i for i, mrn in enumerate(sorted(person_of.unique()))}
        rows = []
        for path in files:
            frame = pd.read_parquet(path, columns=['patient_id', 'cancer_history_summary',
                                                   'general_exclusion_criteria_evidence'])
            for record in frame.to_dict('records'):
                event = str(record['patient_id'])
                key, boilerplate = patient_sections(record)
                rows.append(dict(id=event, text=key, boilerplate=boilerplate, split=SPLIT,
                                 person=index[person_of[event]], batch=path.stem))
        rows.sort(key=lambda row: int(row['id']))
        if len({row['id'] for row in rows}) != len(rows):
            raise ValueError('Duplicate index events across summary batches')
        write_jsonl(Path(args.output) / 'patients.jsonl', rows)
        summary = dict(events=len(rows), persons=len({row['person'] for row in rows}), batches=len(files),
                       empty_boilerplate=sum(not row['boilerplate'].strip() for row in rows),
                       patient_sha256=digest(rows))
        write_json(Path(args.output) / 'patients.json', summary)
        log(f'patients: {summary["events"]} events of {summary["persons"]} patients')
        return summary

    return run_stage(args.output, 'retro-patients', identity, ['patients.jsonl', 'patients.json'], work,
                     check=args.check)


def cohort_rows(table):
    """Training's corpus rows for a ctgov cohort table (retrieval_cohorts.build, trialspace.data.prepare)."""
    from matchminer_ai.labeling.corpus import text
    from matchminer_ai.trials.cohort_boilerplate import ITEMS_COLUMN, load_criteria_items
    from matchminer_ai.training.cohort_format import cohort_version, read_clinical_csv, training_rows
    frame = read_clinical_csv(table)
    if not frame.cohort_criteria_source.isin(['ctgov', 'registry']).all():
        raise ValueError('Expected ctgov cohort rows')
    # The frozen extraction programs predate the registry -> ctgov rename (training 38cee5c). The training's v4 tables
    # were renamed the same way; without it complete_cohort_criteria would replace a sole cohort's own extracted
    # criteria with the listing's whole eligibility text (it trusts extracted text only for 'protocol' and 'ctgov').
    frame = frame.assign(cohort_criteria_source=frame.cohort_criteria_source.replace({'registry': 'ctgov'}))
    frame = frame.assign(cohort_trial_id=frame.trial_id + '-ctgov-cohort-' + frame.cohort_number.astype(int).astype(str),
                         nct_id=frame.trial_id, split=SPLIT)
    frame = frame.sort_values(['trial_id', 'cohort_number']).reset_index(drop=True)
    normalized = training_rows(frame)
    if not normalized.cohort_eligibility_criteria.eq(frame.cohort_eligibility_criteria).all():
        raise ValueError('Rebuilt cohort criteria differ from the extracted criteria')
    rows, empty = [], 0
    for row, version in zip(normalized.to_dict('records'), cohort_version(normalized), strict=True):
        if not text(row['cohort_key_criteria']):
            empty += 1
            continue
        rows.append(dict(id=row['cohort_trial_id'], trial_id=row['nct_id'], source=version,
                         text=row['cohort_key_criteria'], boilerplate=text(row.get('cohort_boilerplate_criteria')),
                         items=load_criteria_items(row[ITEMS_COLUMN]) if text(row.get(ITEMS_COLUMN)) else [],
                         split=SPLIT, cohort_name=row['cohort_name'] if isinstance(row.get('cohort_name'), str) else None))
    return rows, empty


def cohorts(args):
    """The ctgov cohort table; ``--exclude-trials`` (a CSV with ``nct_id``, a real run's synthetic-training sample)
    drops every cohort of those trials, so no trial the models were trained on is a candidate or a query."""
    table = Path(args.extraction) / 'trial_cohort_lineitems_deboilerplated.csv'
    identity = dict(version=VERSION, stage='cohorts', split=SPLIT, extraction=stage.receipt_id(args.extraction))
    excluded = set()
    if args.exclude_trials:
        from matchminer_ai.evaluation.retro_cohorts.trials import load_training_nct_ids
        excluded = load_training_nct_ids(args.exclude_trials)
        identity['excluded_trials'] = digest(sorted(excluded))

    def work():
        rows, empty = cohort_rows(table)
        dropped = [r for r in rows if r['trial_id'].strip().upper() in excluded]
        rows = [r for r in rows if r['trial_id'].strip().upper() not in excluded]
        write_jsonl(Path(args.output) / 'cohorts.jsonl', rows)
        summary = dict(cohorts=len(rows), trials=len({r['trial_id'] for r in rows}), dropped_without_key_criteria=empty,
                       excluded_trials=len({r['trial_id'] for r in dropped}), excluded_cohorts=len(dropped),
                       without_boilerplate=sum(not r['boilerplate'] for r in rows),
                       criteria_lines=sum(len(r['items']) for r in rows),
                       exclusion_lines=sum(i.get('criterion_type') == 'exclusion' for r in rows for i in r['items']),
                       untyped_lines=sum(i.get('criterion_type') not in ('inclusion', 'exclusion')
                                         for r in rows for i in r['items']),
                       cohort_sha256=digest(rows))
        write_json(Path(args.output) / 'cohorts.json', summary)
        log(f'cohorts: {summary["cohorts"]} cohorts of {summary["trials"]} trials, {summary["criteria_lines"]} lines')
        return summary

    return run_stage(args.output, 'retro-cohorts', identity, ['cohorts.jsonl', 'cohorts.json'], work,
                     check=args.check, upstream=dict(extraction=identity['extraction']))


def synthetic_patients(args):
    source = Path(args.corpus) / 'patients.jsonl'
    identity = dict(version=VERSION, stage='synthetic_patients', split=SPLIT, source_split=args.split,
                    inputs=stamp_inputs([source]))

    def work():
        rows = [dict(id=str(r['id']), text=r['text'], boilerplate=r.get('boilerplate') or '', split=SPLIT, batch=None)
                for r in read_jsonl(source) if r.get('source_split') == args.split]
        if not rows:
            raise ValueError(f'No {args.split} patients in {source.name}')
        rows.sort(key=lambda row: row['id'])
        for person, row in enumerate(rows):
            row['person'] = person  # each synthetic patient is one person with one summary
        write_jsonl(Path(args.output) / 'patients.jsonl', rows)
        summary = dict(events=len(rows), persons=len(rows), source_split=args.split,
                       empty_boilerplate=sum(not row['boilerplate'].strip() for row in rows),
                       patient_sha256=digest(rows))
        write_json(Path(args.output) / 'patients.json', summary)
        log(f'synthetic patients: {summary["events"]} of the {args.split} split')
        return summary

    return run_stage(args.output, 'retro-patients', identity, ['patients.jsonl', 'patients.json'], work,
                     check=args.check)


def synthetic_cohorts(args):
    source = Path(args.corpus) / 'cohorts.jsonl'
    identity = dict(version=VERSION, stage='synthetic_cohorts', split=SPLIT, inputs=stamp_inputs([source]))

    def work():
        rows = [dict(id=r['id'], trial_id=r['trial_id'], source=r['source'], text=r['text'],
                     boilerplate=r.get('boilerplate') or '', items=r.get('items') or [], split=SPLIT,
                     cohort_name=r.get('cohort_name'))
                for r in read_jsonl(source) if r.get('source') == 'ctgov' and (r.get('text') or '').strip()]
        rows.sort(key=lambda row: row['id'])
        write_jsonl(Path(args.output) / 'cohorts.jsonl', rows)
        summary = dict(cohorts=len(rows), trials=len({r['trial_id'] for r in rows}),
                       without_boilerplate=sum(not r['boilerplate'] for r in rows),
                       criteria_lines=sum(len(r['items']) for r in rows),
                       exclusion_lines=sum(i.get('criterion_type') == 'exclusion' for r in rows for i in r['items']),
                       untyped_lines=sum(i.get('criterion_type') not in ('inclusion', 'exclusion')
                                         for r in rows for i in r['items']),
                       cohort_sha256=digest(rows))
        write_json(Path(args.output) / 'cohorts.json', summary)
        log(f'synthetic cohorts: {summary["cohorts"]} ctgov cohorts of {summary["trials"]} trials')
        return summary

    return run_stage(args.output, 'retro-cohorts', identity, ['cohorts.jsonl', 'cohorts.json'], work,
                     check=args.check)


def guideline_rows(frame):
    """Corpus rows for guideline spaces framed as trial cohorts (``load_guideline_catalog``): the space's cohort-style
    key criteria as the cohort text, its typed key-criteria lines as the items, its guideline edition
    (``guideline:<disease>:<version>``) as the trial, and no boilerplate unless the space states general exclusions."""
    rows = []
    for row in frame.itertuples(index=False):
        text = (row.cohort_key_criteria or '').strip() if isinstance(row.cohort_key_criteria, str) else ''
        if not text:
            continue
        general = row.general_exclusion_criteria if isinstance(row.general_exclusion_criteria, str) else ''
        items = [dict(number=n, heading='', text=item.get('text') or '', criterion_type=item.get('type'),
                      boilerplate=False) for n, item in enumerate(row.key_criteria_items or [], 1)]
        rows.append(dict(id=row.space_trial_id, trial_id=row.trial_id, source='guideline', text=text,
                         boilerplate='' if general.strip().upper() in ('', 'NA', 'N/A') else general.strip(),
                         items=items, split=SPLIT, cohort_name=row.name if isinstance(row.name, str) else None))
    rows.sort(key=lambda r: (r['trial_id'], r['id']))
    return rows


def guideline_cohorts(args):
    """Guideline spaces as the cohort table (user, 2026-12-16: distillation fidelity for NCCN guideline space
    matches): the latest complete, audited catalog of each disease under ``--catalogs``."""
    from matchminer_ai.trials import latest_guideline_catalogs, load_guideline_catalog
    catalogs = latest_guideline_catalogs(args.catalogs)
    if not catalogs:
        raise ValueError(f'No complete guideline catalog under {args.catalogs}')
    frame, metadata = load_guideline_catalog([c['path'] for c in catalogs], return_metadata=True)
    identity = dict(version=VERSION, stage='guideline_cohorts', split=SPLIT, catalog_sha256=metadata['catalog_sha256'],
                    catalogs=sorted(f"{c['disease']}:{c['version']}" for c in catalogs))

    def work():
        rows = guideline_rows(frame)
        write_jsonl(Path(args.output) / 'cohorts.jsonl', rows)
        summary = dict(cohorts=len(rows), trials=len({r['trial_id'] for r in rows}), catalogs=len(catalogs),
                       catalog_sha256=metadata['catalog_sha256'], dropped_without_key_criteria=len(frame) - len(rows),
                       without_boilerplate=sum(not r['boilerplate'] for r in rows),
                       criteria_lines=sum(len(r['items']) for r in rows),
                       exclusion_lines=sum(i.get('criterion_type') == 'exclusion' for r in rows for i in r['items']),
                       untyped_lines=sum(i.get('criterion_type') not in ('inclusion', 'exclusion')
                                         for r in rows for i in r['items']),
                       cohort_sha256=digest(rows))
        write_json(Path(args.output) / 'cohorts.json', summary)
        log(f'guideline cohorts: {summary["cohorts"]} spaces of {summary["catalogs"]} catalogs')
        return summary

    return run_stage(args.output, 'retro-cohorts', identity, ['cohorts.jsonl', 'cohorts.json'], work,
                     check=args.check)


def draw(ids, count, seed, name):
    if count > len(ids):
        raise ValueError(f'Cannot draw {count} {name} from {len(ids)}')
    return random.Random(f'{seed}:{name}').sample(list(ids), count)


def corpus_identity(args):
    identity = dict(version=VERSION, stage='corpus', patients=stage.receipt_id(args.patients),
                    cohorts=stage.receipt_id(args.cohorts), seed=args.seed)
    if args.all_queries:  # full denominator: the query counts are the corpus's, the comparison counts are settings
        identity.update(all_queries=True, comparison_patient_queries=args.comparison_patient_queries,
                        comparison_cohort_queries=args.comparison_cohort_queries)
        if args.comparison_from:
            identity['comparison_from'] = stage.receipt_id(args.comparison_from)
        if args.compare_all:
            identity['compare_all'] = True
    else:
        identity.update(patient_queries=args.patient_queries, cohort_queries=args.cohort_queries)
    return identity


def corpus_options(args):
    """Resolve and check the query options (defaults 500 patient and 200 cohort queries)."""
    comparison = (args.comparison_patient_queries, args.comparison_cohort_queries)
    if args.compare_all and (not args.all_queries or comparison != (None, None) or args.comparison_from):
        raise SystemExit('--compare-all needs --all-queries and no other comparison option')
    if args.all_queries:
        if args.patient_queries is not None or args.cohort_queries is not None:
            raise SystemExit('--all-queries takes every patient and cohort; give no --patient-queries/--cohort-queries')
        if args.compare_all:
            return args
        if None in comparison or min(comparison) < 0:
            raise SystemExit('--all-queries needs --comparison-patient-queries and --comparison-cohort-queries (>= 0)')
    elif comparison != (None, None) or args.comparison_from or args.compare_all:
        raise SystemExit('--comparison-patient-queries/--comparison-cohort-queries/--comparison-from need --all-queries')
    else:
        args.patient_queries = 500 if args.patient_queries is None else args.patient_queries
        args.cohort_queries = 200 if args.cohort_queries is None else args.cohort_queries
    return args


def corpus(args):
    from matchminer_ai.labeling.corpus import validate_corpus
    corpus_options(args)
    identity = corpus_identity(args)
    output = Path(args.output)

    def work():
        target = output / 'patients.jsonl'
        if not target.exists():
            os.link(Path(args.patients) / 'patients.jsonl', target)  # the same file: no copy, the same stamp
        patient_rows = read_jsonl(target)
        cohort_rows_ = read_jsonl(Path(args.cohorts) / 'cohorts.jsonl')
        validate_corpus(patient_rows, cohort_rows_)
        write_jsonl(output / 'cohorts.jsonl', cohort_rows_)
        events = [row['id'] for row in patient_rows]  # sorted by event number
        spaces = [row['id'] for row in cohort_rows_]  # sorted by trial and cohort number
        method = 'random.Random(f"{seed}:{name}").sample(IDs in corpus order, n)'
        if args.all_queries:
            sample = dict(seed=args.seed, method='every ID in corpus order (--all-queries)', patient_queries=events,
                          cohort_queries=spaces, patient_pool=len(events), cohort_pool=len(spaces),
                          comparison_method=method + ' with name patient_queries / cohort_queries (the sample a '
                          'default corpus with the same seed and counts draws)',
                          comparison_patient_queries=(events if args.compare_all else
                                                      draw(events, args.comparison_patient_queries, args.seed,
                                                           'patient_queries')),
                          comparison_cohort_queries=(spaces if args.compare_all else
                                                     draw(spaces, args.comparison_cohort_queries, args.seed,
                                                          'cohort_queries')))
            if args.compare_all:
                sample['comparison_method'] = 'every query (--compare-all): rankers (a) and (b) run for all of them'
            if args.comparison_from:  # an earlier corpus's comparison samples, without the IDs this one lacks
                earlier = json.loads((Path(args.comparison_from) / 'sample.json').read_text())
                kept = dict(comparison_patient_queries=set(events), comparison_cohort_queries=set(spaces))
                sample.update(comparison_method=f'the comparison samples of an earlier corpus (seed {earlier["seed"]}), '
                              'without its IDs this corpus does not have',
                              **{key: [i for i in earlier[key] if i in ids] for key, ids in kept.items()})
        else:
            sample = dict(seed=args.seed, method=method,
                          patient_queries=draw(events, args.patient_queries, args.seed, 'patient_queries'),
                          cohort_queries=draw(spaces, args.cohort_queries, args.seed, 'cohort_queries'),
                          patient_pool=len(events), cohort_pool=len(spaces))
        write_json(output / 'sample.json', sample)
        person_of = {r['id']: r['person'] for r in patient_rows}
        summary = dict(patients=len(patient_rows), cohorts=len(cohort_rows_),
                       patient_queries=len(sample['patient_queries']), cohort_queries=len(sample['cohort_queries']),
                       query_persons=len({person_of[i] for i in sample['patient_queries']}))
        if args.all_queries:
            summary.update(all_queries=True, comparison_patient_queries=len(sample['comparison_patient_queries']),
                           comparison_cohort_queries=len(sample['comparison_cohort_queries']),
                           comparison_query_persons=len({person_of[i] for i in sample['comparison_patient_queries']}))
        write_json(output / 'corpus.json', summary)
        log(f'corpus: {summary}')
        return summary

    return run_stage(output, 'retro-corpus', identity, ['patients.jsonl', 'cohorts.jsonl', 'sample.json', 'corpus.json'],
                     work, check=args.check, upstream=dict(patients=identity['patients'], cohorts=identity['cohorts']))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('patients')
    a.add_argument('--summaries', required=True, help='Directory of summary batch parquets')
    a.add_argument('--denominator', required=True, help='processed_soc_treatments.csv of the same pull')
    b = sub.add_parser('cohorts')
    b.add_argument('--extraction', required=True, help='The cohorts.py stage directory')
    b.add_argument('--exclude-trials', help="CSV with nct_id: trials whose cohorts are dropped (a real run: the "
                   "synthetic-training trial sample)")
    d = sub.add_parser('synthetic-patients')
    d.add_argument('--corpus', required=True, help="The n=5000 run's trialspace_corpus directory")
    d.add_argument('--split', default='test', help="The generator split (patients.jsonl source_split)")
    f = sub.add_parser('synthetic-cohorts')
    f.add_argument('--corpus', required=True, help="The n=5000 run's trialspace_corpus directory")
    g = sub.add_parser('guideline-cohorts')
    g.add_argument('--catalogs', required=True, help='Guideline catalog root (latest_guideline_catalogs): its spaces, '
                   'framed as trial cohorts, are the cohort table')
    c = sub.add_parser('corpus')
    c.add_argument('--patients', required=True)
    c.add_argument('--cohorts', required=True)
    c.add_argument('--seed', type=int, default=42)
    c.add_argument('--patient-queries', type=int, help='Sampled patient-centric queries (default 500)')
    c.add_argument('--cohort-queries', type=int, help='Sampled trial-centric queries (default 200)')
    c.add_argument('--all-queries', action='store_true',
                   help='Full denominator: every index event and every cohort is a query (ranker (c) for all)')
    c.add_argument('--comparison-patient-queries', type=int,
                   help='With --all-queries: seeded patient-centric queries that rankers (a) and (b) also run for')
    c.add_argument('--comparison-cohort-queries', type=int,
                   help='With --all-queries: seeded trial-centric queries that rankers (a) and (b) also run for')
    c.add_argument('--compare-all', action='store_true', help='With --all-queries: rankers (a) and (b) run for every '
                   'query too (no comparison subset)')
    c.add_argument('--comparison-from', help='With --all-queries: an earlier corpus directory whose comparison samples '
                   'are kept (without the IDs this corpus lacks) instead of drawn, so its labels stay comparable')
    for q in (a, b, c, d, f, g):
        q.add_argument('--output', required=True)
        stage.add_check_arg(q)
    args = p.parse_args(argv)
    private()
    dict(patients=patients, cohorts=cohorts, corpus=corpus, **{'synthetic-patients': synthetic_patients,
         'synthetic-cohorts': synthetic_cohorts, 'guideline-cohorts': guideline_cohorts})[args.command](args)


if __name__ == '__main__':
    main()
