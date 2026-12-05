#!/usr/bin/env python3
"""Pairs for the decision component: a seeded sample of candidate patient-cohort pairs from a fidelity evaluation's
four rankers' top-20 lists, each judged on every decision-model task (user, 2026-12-05: "100 candidate patient trial
matches, sampled stratified-wise from matches that would be pulled using [rankers A to D] ... have judges score all
the decision model tasks"; 5 criteria lines per pair).

**Strata:** workflow x ranker, eight in all; a lists d stage's ``lists.parquet`` holds all four rankers' lists.
- Each stratum takes an equal share of ``--pairs``, from the unique patient-cohort pairs of that ranker's lists in
  that workflow.
- Pairs are taken in a seeded order (sha256 of seed, stratum and pair), skipping pairs an earlier stratum took.

**What each pair is judged on:**
- its match request (the five match questions);
- its boilerplate request, when the cohort has boilerplate criteria;
- ``--lines-per-pair`` seeded checkable criteria lines, or all of them when it has fewer. The lines are drawn as
  ``lists.py criteria-d`` draws them: sha256 of seed, patient, criteria digest and number.

**Weights** (for estimates over the pairs of the four rankers' lists):
- A pair's inclusion probability is 1 - prod(1 - sampled / pairs) over the strata whose lists hold it. This treats
  the strata as independent draws; skipping pairs an earlier stratum took makes it approximate. Weight = 1 / that.
- A criteria line's weight is its pair's x checkable lines / lines taken.

**Outputs** (a stage directory with a receipt, so label.py and decide.py can name its files):
- ``pairs.jsonl``: candidate-pair rows (the union's format plus ``pair_id``, ``stratum``, ``rankers`` and
  ``weight``);
- ``criteria_lines.jsonl``: lists.py's line rows plus ``pair_id``, ``checkable`` and ``weight``;
- ``missing_criteria.jsonl``: the lines the fidelity run has no teacher label for;
- ``sample.json``: the design and counts.

**Then, in the judge run (``<pairs>`` is this stage, ``E`` the fidelity run):**

```
label.py --task match --candidates <pairs>/pairs.jsonl --skip-labeled E/labels/match_* --output RUN/teacher/match
label.py --task boilerplate --candidates <pairs>/pairs.jsonl --skip-labeled E/labels/boilerplate_* --output RUN/teacher/boilerplate
label.py --task criteria --candidates <pairs>/missing_criteria.jsonl --output RUN/teacher/criteria
decide.py match --pairs <pairs>/pairs.jsonl --reuse E/decide/match/scores.parquet --output RUN/decide/match
decide.py boilerplate --pairs <pairs>/pairs.jsonl --reuse E/decide/boilerplate/scores.parquet --output RUN/decide/boilerplate
decide.py criteria --lines <pairs>/criteria_lines.jsonl --output RUN/decide/criteria
build_items --decision-pairs <pairs> ...
```

Counts only in the log.
"""
import argparse
from pathlib import Path

from matchminer_ai.evaluation.retro_fidelity.common import (RANKERS, SPLIT, WORKFLOWS, digest, log, private,  # noqa: E402
                                                           read_jsonl, run_stage, stage, write_json, write_jsonl)

VERSION = 'dual-judge-pairs-v1'
STRATA = [(workflow, ranker) for ranker in RANKERS for workflow in WORKFLOWS]


def allocate(n, strata):
    """An equal share of ``n`` per stratum, the remainder to the first strata."""
    return {name: n // len(strata) + (1 if i < n % len(strata) else 0) for i, name in enumerate(strata)}


def sample_pairs(lists, n, seed):
    """(chosen, pools): ``chosen`` is a list of dicts (pair_id, patient_id, cohort_id, stratum, rankers, weight) and
    ``pools`` the unique pairs of each stratum."""
    pools = {}
    for workflow, ranker in STRATA:
        group = lists[(lists.workflow == workflow) & (lists.ranker == ranker)]
        pools[f'{workflow}/{ranker}'] = sorted({(p, c) for p, c in zip(group.patient_id, group.cohort_id)})
    take = allocate(n, list(pools))
    taken, chosen = set(), []
    sampled = dict.fromkeys(pools, 0)
    for name, pool in pools.items():
        for pair in sorted(pool, key=lambda pair: digest([seed, name, *pair])):
            if sampled[name] >= take[name]:
                break
            if pair in taken:
                continue
            taken.add(pair)
            sampled[name] += 1
            chosen.append(dict(patient_id=pair[0], cohort_id=pair[1], stratum=name))
    member = {name: set(pool) for name, pool in pools.items()}
    for i, row in enumerate(chosen):
        pair = (row['patient_id'], row['cohort_id'])
        strata = [name for name in pools if pair in member[name]]
        missed = 1.0
        for name in strata:
            missed *= 1 - sampled[name] / len(pools[name])
        row.update(pair_id=f'P{i + 1:03d}', strata=strata,
                   rankers=sorted({name.split('/')[1] for name in strata}, key=RANKERS.index),
                   weight=1 / (1 - missed))
    return chosen, {name: dict(pairs=len(pool), sampled=sampled[name]) for name, pool in pools.items()}


def sample_lines(chosen, cohorts, lines_per_pair, seed):
    """Seeded checkable lines of each chosen pair (all when fewer), once per (patient, criteria digest, number)."""
    from matchminer_ai.matching.decision_model import checkable_items
    from matchminer_ai.training.trialspace.candidates import criteria_digest
    taken, rows = set(), []
    for pair in chosen:
        entity = cohorts[pair['cohort_id']]
        items = checkable_items(entity.get('items') or [])
        pair['checkable_lines'] = len(items)
        if not items:
            continue
        digest_ = criteria_digest(entity['items'])
        picked = sorted(items, key=lambda i: digest([seed, pair['patient_id'], digest_, int(i['number'])]))
        picked = picked[:lines_per_pair]
        for item in picked:
            key = digest([pair['patient_id'], digest_, int(item['number'])])
            if key in taken:  # a sibling cohort with the same criteria brought this line already
                continue
            taken.add(key)
            rows.append(dict(patient_id=pair['patient_id'], cohort_id=pair['cohort_id'], trial_id=entity['trial_id'],
                             split=SPLIT, criteria_digest=digest_, number=int(item['number']),
                             criterion_type=item['criterion_type'], boilerplate=bool(item.get('boilerplate')),
                             line_key=key, stratum=pair['stratum'], pair_id=pair['pair_id'], checkable=len(items),
                             weight=pair['weight'] * len(items) / len(picked)))
    return rows


def labeled_line_keys(fidelity_dir):
    """The line keys of the fidelity run's per-criterion teacher labels (its candidates files)."""
    keys = set()
    for directory in sorted((Path(fidelity_dir) / 'labels').glob('criteria_*')):
        path = directory / 'candidates.jsonl'
        if path.exists() and stage.read_receipt(directory):
            keys.update(row['line_key'] for row in read_jsonl(path))
    return keys


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--fidelity-dir', required=True, type=Path, help='the retro_fidelity run (E)')
    p.add_argument('--lists', required=True, type=Path, help="a lists d stage directory of E (all four rankers' lists)")
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--pairs', type=int, default=100)
    p.add_argument('--lines-per-pair', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    stage.add_check_arg(p)
    args = p.parse_args(argv)
    if args.pairs < len(STRATA) or args.lines_per_pair < 1:
        p.error(f'--pairs must be at least {len(STRATA)} and --lines-per-pair at least 1')
    private()
    corpus = args.fidelity_dir / 'corpus'
    identity = dict(version=VERSION, lists=stage.receipt_id(args.lists), corpus=stage.receipt_id(corpus),
                    pairs=args.pairs, lines_per_pair=args.lines_per_pair, seed=args.seed)

    def work():
        import pandas as pd
        lists = pd.read_parquet(args.lists / 'lists.parquet', columns=['workflow', 'query_id', 'ranker', 'rank',
                                                                       'patient_id', 'cohort_id'])
        missing = [r for r in RANKERS if not (lists.ranker == r).any()]
        if missing:
            raise ValueError(f'{args.lists} has no lists for {missing}; give a lists d stage')
        cohorts = {row['id']: row for row in read_jsonl(corpus / 'cohorts.jsonl')}
        chosen, pools = sample_pairs(lists, args.pairs, args.seed)
        lines = sample_lines(chosen, cohorts, args.lines_per_pair, args.seed)
        wanted = {(row['patient_id'], row['cohort_id']) for row in chosen}
        sources = {}
        for row in lists.itertuples():
            if (row.patient_id, row.cohort_id) in wanted:
                sources.setdefault((row.patient_id, row.cohort_id), []).append(dict(
                    direction='patient_to_cohort' if row.workflow == 'patient_centric' else 'cohort_to_patient',
                    workflow=row.workflow, query_id=row.query_id, ranker=row.ranker, rank=int(row.rank)))
        rows = [dict(patient_id=pair['patient_id'], cohort_id=pair['cohort_id'],
                     trial_id=cohorts[pair['cohort_id']]['trial_id'], split=SPLIT,
                     sources=sources[(pair['patient_id'], pair['cohort_id'])], **{k: pair[k] for k in (
                         'pair_id', 'stratum', 'strata', 'rankers', 'weight', 'checkable_lines')})
                for pair in chosen]
        labeled = labeled_line_keys(args.fidelity_dir)
        absent = [row for row in lines if row['line_key'] not in labeled]
        write_jsonl(args.output / 'pairs.jsonl', rows)
        write_jsonl(args.output / 'criteria_lines.jsonl', lines)
        write_jsonl(args.output / 'missing_criteria.jsonl', absent)
        design = dict(
            strata=pools, pairs=len(rows), lines=len(lines), lines_labeled_by_the_fidelity_run=len(lines) - len(absent),
            lines_per_pair=args.lines_per_pair, seed=args.seed,
            pair_order='sha256([seed, "<workflow>/<ranker>", patient_id, cohort_id]); pairs an earlier stratum took '
                       'are skipped',
            line_order='sha256([seed, patient_id, criteria_digest, number])',
            weights='pair: 1 / (1 - prod over the strata whose lists hold it of (1 - sampled / pairs)); line: pair '
                    'weight x checkable lines / lines taken',
            pairs_without_checkable_lines=sum(1 for row in rows if not row['checkable_lines']),
            pairs_by_ranker_membership={r: sum(r in row['rankers'] for row in rows) for r in RANKERS})
        write_json(args.output / 'sample.json', design)
        log(f'pairs: {len(rows)} pairs in {len(pools)} strata, {len(lines)} criteria lines '
            f'({len(absent)} without a teacher label)')
        return dict(pairs=len(rows), lines=len(lines), missing_lines=len(absent))

    run_stage(args.output, 'dual-judge-pairs', identity,
              ['pairs.jsonl', 'criteria_lines.jsonl', 'missing_criteria.jsonl', 'sample.json'], work, check=args.check,
              upstream={k: identity[k] for k in ('lists', 'corpus')})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
