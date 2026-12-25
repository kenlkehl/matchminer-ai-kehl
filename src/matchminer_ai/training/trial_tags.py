#!/usr/bin/env python3
"""A LoRA adapter for trial screening and criteria-line tags (``trials.decision_tags``).

``python -m matchminer_ai.training.trial_tags prepare|external|train|evaluate``

The labels are the synthetic training run's own LLM answers (no new labeling), with the run's trial-level split
(``screened_trials.csv``'s ``split``: train, val, test, seed 42; the decision model's own split):

- the cancer-treatment screen of every ClinicalTrials.gov listing the ctgov rule kept (``upstream/screen/screen.jsonl``:
  yes = a cancer treatment trial), on the listing as the screen read it (``ctgov_trial_text``; each listing's
  SHA-256 must equal the one the screen recorded, else it is left out and counted);
- the per-line criteria tags of every merged cohort of the sampled trials, from their synthetic protocols and their
  ClinicalTrials.gov listings (``trials_deboilerplate_v4``'s ``deboilerplate.json`` files: ``criterion_type``
  inclusion or exclusion, ``boilerplate`` true or false).

- ``prepare``: ``examples.jsonl``, one row per trial (screen) or cohort (criteria tags) with the state and questions
  rendered by ``trials.decision_tags`` (the decision model's own text), the answers, the split and token counts.
  States whose state with one question exceeds ``--max-length`` tokens are dropped and counted.
- ``external``: an external test split from the all-ClinicalTrials.gov cohort extraction (same screen and per-line
  prompts), on trials neither MatchEval-1226 nor the adapter saw: the screen of the DFCI 2025-2026 holdout listings
  and the per-line tags of a seeded sample of trials outside the 5,000 and the train split (``examples_external.jsonl``).
- ``train``: the shared LoRA training (``training.decision_lora``) on the train split's examples, on MatchEval-1226
  by default (its match families stay in its weights; the adapter is merged into a private copy when loaded).
- ``evaluate``: the decision model (with or without an adapter) on a split: per question family (screen, exclusion,
  boilerplate) and per source AUROC, average precision and agreement at the cutoff, and for exclusion the agreement
  of the items' own headings with the labels; writes ``metrics_<tag>.json`` and ``scores_<tag>.parquet``.

Synthetic and public data only: ClinicalTrials.gov listings, synthetic protocols, and labels from an LLM.
"""
from __future__ import annotations

import argparse
from collections import Counter
import glob
import hashlib
import json
from pathlib import Path
import random
import time

from matchminer_ai.labeling.files import read_jsonl, write_json, write_jsonl
from matchminer_ai.training.decision_lora import (BASE_MODEL, BASE_REVISION, add_train_arguments, binary_metrics,
                                                  train_adapter)

SPLITS = ('train', 'validation', 'test')
EXTERNAL = 'external'  # examples_external.jsonl (the external step)
RUN_SPLITS = {'train': 'train', 'val': 'validation', 'test': 'test'}
FAMILIES = ('screen', 'exclusion', 'boilerplate')
SOURCES = {'protocol': 'trials_deboilerplate_v4/synthetic_protocols/cohort_extraction/trials/*/deboilerplate.json',
           'ctgov': 'trials_deboilerplate_v4/upstream/ctgov_deboilerplate/*/deboilerplate.json'}


def _family(name: str) -> str:
    return name.split('_', 1)[0]


def _trial_text(row) -> str:
    """The listing as the screen read it: title, brief summary and eligibility criteria (``ctgov_trial_text``; the
    table's own ``trial_text`` column is another rendering)."""
    from matchminer_ai.trials.cohort_workflow import ctgov_trial_text
    return ctgov_trial_text(row.get('title'), row.get('brief_summary'), row.get('eligibility_criteria'))


def prepare(args):
    import pandas as pd
    from matchminer_ai.trials import decision_tags as tags

    run = Path(args.run_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    screened = pd.read_csv(run / 'as_generated/screened_trials.csv', usecols=['nct_id', 'split'])
    split = {t: RUN_SPLITS[s] for t, s in zip(screened.nct_id, screened.split)}
    examples, counts, teachers = [], Counter(), Counter()

    # The screen: one state per listing.
    listings = pd.read_csv(args.ctgov, dtype=str, keep_default_na=False)
    listings = {r['nct_id']: r for r in listings.to_dict('records')}
    question = tags.screen_question()
    for entry in read_jsonl(run / 'as_generated/upstream/screen/screen.jsonl'):
        trial = entry['trial_id']
        if entry.get('decision') not in ('yes', 'no'):
            counts['screen:unanswered'] += 1
            continue
        if trial not in listings or trial not in split:
            counts['screen:missing_listing_or_split'] += 1
            continue
        text = _trial_text(listings[trial])
        if hashlib.sha256(text.encode()).hexdigest() != entry['input_sha256']:
            counts['screen:listing_changed'] += 1
            continue
        for a in entry.get('attempts') or []:
            teachers[(a.get('response_metadata') or {}).get('request_model')] += 1
        examples.append(dict(task='screen', source='ctgov', trial_id=trial, cohort=None, split=split[trial],
                             state=tags.screen_state(text), questions={'screen': question},
                             answers={'screen': entry['decision']}))

    # The criteria tags: one state per cohort, two questions per labeled line.
    for source, pattern in SOURCES.items():
        for path in sorted(glob.glob(str(run / pattern))):
            record = json.loads(Path(path).read_text())
            trial = record['trial_id']
            if trial not in split:
                counts[f'{source}:missing_split'] += 1
                continue
            for cohort in record.get('cohorts', []):
                for item in cohort.get('items', []):
                    for a in item.get('attempts') or []:
                        teachers[(a.get('response_metadata') or {}).get('request_model')] += 1
                e = _criteria_example(tags, source=source, trial=trial, cohort_number=cohort['cohort_number'],
                                      cohort_name=cohort.get('cohort_name'), items=cohort.get('items', []),
                                      split=split[trial], counts=counts)
                if e is not None:
                    examples.append(e)

    kept, dropped, answers_n, tokens = _count_tokens(examples, args)
    write_jsonl(out / 'examples.jsonl', kept)
    manifest = dict(base_model=args.base_model, base_revision=args.base_revision, max_length=args.max_length,
                    prompts_sha256=tags.prompts_digest(), run=run.name,
                    labels=sum(len(e['answers']) for e in kept),
                    states={s: sum(e['split'] == s for e in kept) for s in SPLITS},
                    states_by_task={f"{t}:{s}": sum(e['split'] == s and e['task'] == t for e in kept)
                                    for t in ('screen', 'criteria') for s in SPLITS},
                    answers=dict(sorted(answers_n.items())), dropped_over_max_length=dict(dropped),
                    skipped=dict(counts), teacher_requests={str(k): v for k, v in teachers.items()}, tokens=tokens)
    write_json(out / 'prepared.json', manifest)
    print(json.dumps(manifest, indent=1), flush=True)


def _count_tokens(examples, args):
    """(kept examples with their ``tokens``, dropped counts, answer counts, token totals): a state whose state with
    its longest question exceeds ``--max-length`` is dropped."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.base_revision)

    def lengths(texts):
        return [len(ids) for ids in tokenizer(list(texts), add_special_tokens=False)['input_ids']]

    states = lengths(e['state'] for e in examples)
    texts = sorted({q for e in examples for q in e['questions'].values()})
    q_tokens = dict(zip(texts, (n + 16 for n in lengths(texts))))
    kept, dropped, answers_n = [], Counter(), Counter()
    for e, n in zip(examples, states):
        q = [q_tokens[t] for t in e['questions'].values()]
        if n + max(q) > args.max_length - 64:
            dropped[f"{e['task']}:{e['split']}"] += 1
            continue
        e['tokens'] = n + sum(q)
        for name, value in e['answers'].items():
            answers_n[f"{e['split']}:{_family(name)}:{value}"] += 1
        kept.append(e)
    return kept, dropped, answers_n, dict(total=sum(e['tokens'] for e in kept),
                                          max=max((e['tokens'] for e in kept), default=0))


def _criteria_example(tags, *, source, trial, cohort_number, cohort_name, items, split, counts):
    """One cohort's example from its tagged items (number, heading or label, text, criterion_type, boilerplate), or
    None without a labeled item (or with a gap in the numbering)."""
    items = sorted(items, key=lambda i: i['number'])
    if not items:
        return None
    if [i['number'] for i in items] != list(range(1, len(items) + 1)):
        counts[f'{source}:numbering_gap'] += 1
        return None
    pairs = [(i.get('heading', i.get('label')) or '', i['text']) for i in items]
    questions, answers = {}, {}
    for n, item in enumerate(items, 1):
        if item.get('criterion_type') not in ('inclusion', 'exclusion') or not isinstance(item.get('boilerplate'), bool):
            counts[f'{source}:unlabeled_item'] += 1
            continue
        questions[f'exclusion_{n}'] = tags.exclusion_question(n, item['text'])
        questions[f'boilerplate_{n}'] = tags.boilerplate_question(n, item['text'])
        answers[f'exclusion_{n}'] = 'yes' if item['criterion_type'] == 'exclusion' else 'no'
        answers[f'boilerplate_{n}'] = 'yes' if item['boilerplate'] else 'no'
    if not questions:
        return None
    return dict(task='criteria', source=source, trial_id=trial, cohort=int(cohort_number), split=split,
                state=tags.criteria_state(cohort_name or '', pairs), questions=questions, answers=answers,
                headings={str(n): h for n, (h, _) in enumerate(pairs, 1)})


def external(args):
    """An external test split from the all-ClinicalTrials.gov cohort extraction (``trials.extract_ctgov_cohorts`` on
    every listing the screen accepted, same screen and per-line prompts as the training run): trials neither
    MatchEval-1226 nor this adapter saw. The screen of the DFCI 2025-2026 holdout listings (never in the training
    pool), and the per-line tags of a seeded sample of ``--trials`` trials outside the 5,000 training trials and the
    train split (the run's validation or test split, or the DFCI holdout). Writes ``examples_external.jsonl`` and
    ``prepared_external.json``."""
    import pandas as pd
    from matchminer_ai.trials import decision_tags as tags

    src = Path(args.ctgov_all_dir)
    out = Path(args.data_dir)
    counts, examples = Counter(), []
    listings = pd.read_csv(args.ctgov, dtype=str, keep_default_na=False)
    listings = {r['nct_id']: r for r in listings.to_dict('records')}
    question = tags.screen_question()
    for entry in read_jsonl(src / 'upstream/screen_holdout/screen.jsonl'):
        trial = entry['trial_id']
        if entry.get('decision') not in ('yes', 'no') or trial not in listings:
            counts['screen:unanswered_or_missing'] += 1
            continue
        text = _trial_text(listings[trial])
        if hashlib.sha256(text.encode()).hexdigest() != entry['input_sha256']:
            counts['screen:listing_changed'] += 1
            continue
        examples.append(dict(task='screen', source='ctgov_dfci_holdout', trial_id=trial, cohort=None, split=EXTERNAL,
                             state=tags.screen_state(text), questions={'screen': question},
                             answers={'screen': entry['decision']}))
    trials = pd.read_csv(src / 'inputs/denominator_trials.csv', usecols=['nct_id', 'split', 'dfci_holdout',
                                                                         'in_training_sample'])
    truth = lambda v: str(v).strip().lower() == 'true'  # noqa: E731
    clean = sorted(t for t, s, h, i in zip(trials.nct_id, trials.split, trials.dfci_holdout, trials.in_training_sample)
                   if not truth(i) and (s in ('val', 'test') or truth(h)))
    cohorts = pd.read_csv(src / 'ctgov_cohorts/trial_cohort_lineitems_deboilerplated.csv',
                          usecols=['trial_id', 'cohort_number', 'cohort_name', 'cohort_criteria_items'], dtype=str,
                          keep_default_na=False)
    cohorts = cohorts[cohorts.trial_id.isin(set(clean))]
    with_cohorts = sorted(set(cohorts.trial_id))
    sample = set(random.Random(args.seed).sample(with_cohorts, min(args.trials, len(with_cohorts))))
    for row in cohorts[cohorts.trial_id.isin(sample)].itertuples(index=False):
        if not row.cohort_criteria_items:
            counts['ctgov_all:no_items'] += 1
            continue
        e = _criteria_example(tags, source='ctgov_all', trial=row.trial_id, cohort_number=row.cohort_number,
                              cohort_name=row.cohort_name, items=json.loads(row.cohort_criteria_items),
                              split=EXTERNAL, counts=counts)
        if e is not None:
            examples.append(e)
    kept, dropped, answers_n, tokens = _count_tokens(examples, args)
    write_jsonl(out / 'examples_external.jsonl', kept)
    manifest = dict(base_model=args.base_model, base_revision=args.base_revision, max_length=args.max_length,
                    prompts_sha256=tags.prompts_digest(), source=src.name, clean_trials=len(clean),
                    clean_trials_with_cohorts=len(with_cohorts), sampled_trials=len(sample), seed=args.seed,
                    labels=sum(len(e['answers']) for e in kept),
                    states_by_task={t: sum(e['task'] == t for e in kept) for t in ('screen', 'criteria')},
                    answers=dict(sorted(answers_n.items())), dropped_over_max_length=dict(dropped),
                    skipped=dict(counts), tokens=tokens)
    write_json(out / 'prepared_external.json', manifest)
    print(json.dumps(manifest, indent=1), flush=True)


def train(args):
    from matchminer_ai.trials.decision_tags import prompts_digest

    data = Path(args.data_dir)
    prepared = json.loads((data / 'prepared.json').read_text())
    if prepared['prompts_sha256'] != prompts_digest():
        raise ValueError('The trial-tags decision-model prompts changed since prepare; prepare again')
    rows = [r for r in read_jsonl(data / 'examples.jsonl') if r['split'] == 'train']
    notice = (
        f"# Modification notice\n\nA LoRA adapter trained by MatchMiner-AI (`matchminer_ai.training.trial_tags`) on "
        f"[{args.base_model}](https://huggingface.co/{args.base_model}) at revision {args.base_revision}, itself a "
        "fine-tune of LiquidAI/d1-2B, for trial screening (does a trial evaluate a cancer treatment?) and criteria-line "
        "tags (is a line an exclusion criterion; is it boilerplate?). Trained on ClinicalTrials.gov listings and "
        "synthetic protocols with labels from an LLM. The LFM Open License v1.0 (`LICENSE`) applies, including its "
        "commercial-use limitation.\n\nResearch use only: its answers are screening signals for human review.\n")
    train_adapter(args, rows, prepared, notice=notice, contract_extra=dict(
        task='trial screening and criteria-line tags',
        polarity=('screen: yes = the trial evaluates a cancer treatment; exclusion: yes = an exclusion criterion '
                  '(no = inclusion); boilerplate: yes = boilerplate (no = a key criterion)')))


def evaluate(args):
    import pandas as pd
    from matchminer_ai import load_default_preset
    from matchminer_ai.trials.cohort_boilerplate import heading_type
    from matchminer_ai.trials.decision_tags import SECTION, answer_states, trial_tags_settings

    data = Path(args.data_dir)
    path = data / ('examples_external.jsonl' if args.split == EXTERNAL else 'examples.jsonl')
    examples = [e for e in read_jsonl(path) if e['split'] == args.split]
    if args.limit:
        examples = random.Random(args.seed).sample(examples, min(args.limit, len(examples)))
    config = load_default_preset()
    config.raw.setdefault(SECTION, {}).update(model_name=args.model, revision=args.revision, adapter=args.adapter,
                                              adapter_revision=args.adapter_revision, device=args.device,
                                              batch_size=args.batch_size, token_budget=args.token_budget)
    settings = trial_tags_settings(config)
    started = time.time()
    scores, metadata = answer_states(
        [(e['state'], e['questions']) for e in examples], config=config,
        progress_callback=lambda d, t: print(f'{d}/{t} states', flush=True) if d % 640 == 0 or d == t else None)
    records = []
    for e, s in zip(examples, scores):
        for name, value in e['answers'].items():
            family = _family(name)
            heading = heading_type(e.get('headings', {}).get(name.split('_', 1)[1], '')) if family != 'screen' else None
            records.append(dict(task=e['task'], source=e['source'], trial_id=e['trial_id'], cohort=e['cohort'],
                                question=name, family=family, p_yes=s[name], label=int(value == 'yes'),
                                heading=heading))
    frame = pd.DataFrame(records)
    cut = settings['cutoffs']
    cutoff = {'screen': cut['cancer_treatment_trial'], 'exclusion': cut['exclusion'], 'boilerplate': cut['boilerplate']}
    result = dict(tag=args.tag, split=args.split, model=args.model, revision=args.revision, adapter=args.adapter,
                  seconds=round(time.time() - started, 1), states=len(examples), cutoffs=cutoff,
                  model_metadata={k: v for k, v in metadata.items() if k != 'self_check'})
    for family in FAMILIES:
        part = frame[frame.family == family]
        if part.empty:
            continue
        result[family] = binary_metrics(part.p_yes.tolist(), part.label.tolist(), cutoff[family])
        for source, sub in part.groupby('source'):
            result[f'{family}:{source}'] = binary_metrics(sub.p_yes.tolist(), sub.label.tolist(), cutoff[family])
    ex = frame[(frame.family == 'exclusion') & frame.heading.notna()]
    if not ex.empty:
        result['exclusion_heading_rule'] = dict(
            n=len(ex), share_of_items=len(ex) / int((frame.family == 'exclusion').sum()),
            heading_agreement=float(((ex.heading == 'exclusion').astype(int) == ex.label).mean()),
            model_agreement=float(((ex.p_yes >= cutoff['exclusion']).astype(int) == ex.label).mean()))
    frame.to_parquet(data / f'scores_{args.tag}.parquet', index=False)
    write_json(data / f'metrics_{args.tag}.json', result)
    print(json.dumps(result, indent=1), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('prepare')
    c.add_argument('--run-dir', required=True, help='The synthetic training run folder (as_generated/, '
                                                    'trials_deboilerplate_v4/)')
    c.add_argument('--ctgov', required=True, help='The ClinicalTrials.gov listings table the screen read '
                                                  '(nct_id, title, brief_summary, eligibility_criteria)')
    c.add_argument('--output-dir', required=True)
    c.add_argument('--base-model', default=BASE_MODEL)
    c.add_argument('--base-revision', default=BASE_REVISION)
    c.add_argument('--max-length', type=int, default=10000)
    x = sub.add_parser('external')
    x.add_argument('--ctgov-all-dir', required=True, help='The all-ClinicalTrials.gov cohort extraction folder '
                                                          '(inputs/, ctgov_cohorts/, upstream/screen_holdout/)')
    x.add_argument('--ctgov', required=True, help='The ClinicalTrials.gov listings table the screen read')
    x.add_argument('--data-dir', required=True)
    x.add_argument('--trials', type=int, default=1000, help='Trials sampled for the per-line tags')
    x.add_argument('--seed', type=int, default=23)
    x.add_argument('--base-model', default=BASE_MODEL)
    x.add_argument('--base-revision', default=BASE_REVISION)
    x.add_argument('--max-length', type=int, default=10000)
    d = sub.add_parser('train')
    add_train_arguments(d)
    e = sub.add_parser('evaluate')
    e.add_argument('--data-dir', required=True)
    e.add_argument('--tag', required=True)
    e.add_argument('--split', default='validation', choices=SPLITS + (EXTERNAL,))
    e.add_argument('--model', default=BASE_MODEL)
    e.add_argument('--revision', default=BASE_REVISION)
    e.add_argument('--adapter')
    e.add_argument('--adapter-revision')
    e.add_argument('--device', default='auto')
    e.add_argument('--batch-size', type=int, default=32)
    e.add_argument('--token-budget', type=int, default=16384, help='Padded tokens per forward pass')
    e.add_argument('--limit', type=int, help='A seeded sample of this many states')
    e.add_argument('--seed', type=int, default=42)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    {'prepare': prepare, 'external': external, 'train': train, 'evaluate': evaluate}[args.command](args)


if __name__ == '__main__':
    main()
