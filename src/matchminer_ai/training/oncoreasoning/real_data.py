#!/usr/bin/env python3
"""An evaluation set from a real-patient run's teacher answers (user, 2026-12-26). PHI: never training data.

Reads a grand retro run (``evaluation.grand_retro``) and writes ``parts/<task>/examples.jsonl`` as ``build_data.py
--save-text`` does, so ``evaluate.py generate`` and ``score`` run on it unchanged: each request as the run sent it,
with the teacher's reasoning and answer.

    label_match       trial pairs (source ``trials``) and guideline spaces (source ``guidelines``)
    label_criteria    one criteria line of a trial for one patient
    workup_note       one note and one guideline workup item (source: the teacher's answer)
    treatment_check   the treatment a patient started, against their guideline space (the run kept no reasoning)
    patient_summary   one step of a record's serial summary (source ``first`` or ``later`` chunk)

``--output-dir`` must be inside a folder for patient data: the files hold patient text, are readable by the owner
only, and nothing is copied to a local cache. Only counts are printed.

    python -m matchminer_ai.training.oncoreasoning.real_data --run RUN --teacher-tokenizer TOK \
        --output-dir DIR --base-model MODEL
"""
import argparse
import collections
import json
import os
from pathlib import Path
import random
import sys

TASKS = ('label_match', 'label_criteria', 'workup_note', 'treatment_check', 'patient_summary')


def _seek_labels(task, path, source, rng):
    """Accepted label records from random places of a large labels.jsonl."""
    from sources import example, valid_label
    size, seen = path.stat().st_size, set()
    with path.open('rb') as f:
        for _ in range(100_000):
            f.seek(rng.randrange(size))
            f.readline()
            start, line = f.tell(), f.readline()
            if not line or start in seen:
                continue
            seen.add(start)
            record = json.loads(line)
            if valid_label(task, record):
                yield example(task, source, f'{source}:{start}', record['messages'], record['reasoning'],
                              record['raw_answer'])


def iter_match(run, rng, stats):
    streams = [_seek_labels('label_match', run / f / 'labels' / 'match' / 'labels.jsonl', s, rng)
               for f, s in (('fidelity_trials', 'trials'), ('fidelity_guidelines', 'guidelines'))]
    while True:
        for stream in streams:
            yield next(stream)


def iter_criteria(run, rng, stats):
    return _seek_labels('label_criteria', run / 'fidelity_trials' / 'labels' / 'criteria' / 'labels.jsonl', 'trials', rng)


def iter_workup(run, rng, stats):
    """Yes and no answers in turn, so both are measured (their natural mix is mostly no)."""
    import sources_runs

    class InPlace(sources_runs.Context):
        def local(self, path):  # patient notes are not copied to a cache
            return path

    ctx = InPlace('workup_note', {'workup_notes': str(run / 'workup' / 'label_data')}, rng, lambda n: None, stats,
                  split='test')
    waiting = {'yes': collections.deque(), 'no': collections.deque()}
    want = 'yes'
    for ex in sources_runs.iter_workup_note(ctx):
        waiting[ex['source']].append(ex)
        while waiting[want]:
            yield waiting[want].popleft()
            want = 'no' if want == 'yes' else 'yes'


def iter_treatment(run, rng, stats):
    import pandas as pd
    from matchminer_ai.evaluation.grand_retro.guidelines import read_spaces
    from matchminer_ai.evaluation.grand_retro.matching import timepoint_summaries
    from matchminer_ai.matching.treatment_check import ANSWER_SCHEMA, treatment_check_messages
    from sources import example
    rows = pd.read_parquet(run / 'treatment' / 'treatment_checks.parquet').set_index('timepoint_id')
    spaces = read_spaces(run)
    summaries = timepoint_summaries(run).drop_duplicates('summary_key').set_index('summary_key').cancer_history_summary
    checks = [json.loads(x) for x in (run / 'treatment' / 'checks.jsonl').open()]
    rng.shuffle(checks)
    required = ANSWER_SCHEMA['required']
    for check in checks:
        r = check['result']
        if not r.get('verdict') or r.get('attempts') != 1 or r.get('finish_reason') != 'stop':
            stats['not_accepted'] = stats.get('not_accepted', 0) + 1
            continue
        missing = [k for k in required if k not in r]
        if missing:
            raise ValueError(f"real treatment-check answers lack {', '.join(missing)}; regenerate the evaluation "
                             "answers with the current prompt (real data remains evaluation-only)")
        row = rows.loc[check['timepoint_id']]
        keys = ANSWER_SCHEMA['properties']['matches']['items']['required']
        answer = {k: [{q: m[q] for q in keys} for m in r[k]] if k == 'matches' else r[k] for k in required}
        yield example('treatment_check', r['verdict'], check['timepoint_id'], treatment_check_messages(
            spaces[check['space_trial_id']], row.proposal, summaries[row.summary_key]), '', json.dumps(answer))


def iter_summary(run, rng, stats):
    """First and later chunks in turn, from random batches of the run's checkpoints."""
    from transformers import AutoTokenizer
    from matchminer_ai.config import load_default_preset
    from matchminer_ai.patients.checkpoints import load_prepared_chunks
    from matchminer_ai.patients.prompt_builder import get_serial_patient_prompt
    from matchminer_ai.patients.summarize import serial_trace
    from sources import example
    settings = load_default_preset().patient
    tokenizer = AutoTokenizer.from_pretrained(os.environ['ONCOREASONING_TEACHER_TOKENIZER'])
    batches = sorted(p.parent for p in (run / 'summaries' / 'checkpoints').glob('*/*/chunk_journal.jsonl'))
    rng.shuffle(batches)
    for batch in batches:
        trace = serial_trace(batch)
        chunks = load_prepared_chunks(batch)
        text = {(str(p), int(i)): t for p, i, t in zip(chunks.patient_id, chunks.chunk_index, chunks.chunk_text)}
        good = trace[(trace.finish_reason == 'stop') & trace.reasoning.fillna('').str.strip().ne('')
                     & trace.summary.fillna('').str.strip().ne('')]
        later = good.prior_summary.fillna('').str.strip().ne('')
        picks = [good[~later], good[later]]
        picks = [p.sample(min(20, len(p)), random_state=rng.randrange(2**31)) for p in picks]
        for pair in zip(*(p.itertuples() for p in picks)):
            for source, r in zip(('first', 'later'), pair):
                messages = get_serial_patient_prompt(
                    prior_summary=r.prior_summary if source == 'later' else None, first_date=str(r.first_date),
                    last_date=str(r.last_date), chunk_text=text[str(r.patient_id), int(r.chunk_index)],
                    tokenizer=tokenizer, max_model_len=200000, margin_tokens=int(settings['prompt_margin_tokens']),
                    primer_filename=settings['prompt_files']['primer'],
                    question_filename=settings['prompt_files']['question'])
                yield example('patient_summary', source, f'{r.patient_id}:{r.chunk_index}', messages, r.reasoning, r.summary)


SOURCES = dict(label_match=iter_match, label_criteria=iter_criteria, workup_note=iter_workup,
               treatment_check=iter_treatment, patient_summary=iter_summary)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, required=True, help='A grand retro run folder')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--base-model', required=True)
    p.add_argument('--base-revision')
    p.add_argument('--teacher-tokenizer', required=True, help='The tokenizer the summaries were chunked with')
    p.add_argument('--per-task', type=int, default=40)
    p.add_argument('--max-length', type=int, default=75000)
    p.add_argument('--tasks', nargs='*', default=list(TASKS), choices=TASKS)
    p.add_argument('--seed', type=int, default=26)
    args = p.parse_args()
    if 'phi' not in args.output_dir.resolve().parts:
        raise SystemExit('--output-dir must be inside a phi folder: the examples hold patient text')
    os.umask(0o077)
    os.environ['ONCOREASONING_TEACHER_TOKENIZER'] = args.teacher_tokenizer
    from transformers import AutoTokenizer
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # sources.py and sources_runs.py, as build_data.py imports them
    import sources_runs
    from matchminer_ai.training.oncoreasoning import chat_formats
    tok = AutoTokenizer.from_pretrained(args.base_model, revision=args.base_revision)
    kind = chat_formats.name(tok)
    for task in args.tasks:
        part = args.output_dir / 'parts' / task
        if (part / 'stats.json').exists():
            continue
        part.mkdir(parents=True, exist_ok=True)
        stats, n, longest = {}, 0, 0
        with (part / 'examples.jsonl').open('w') as out:
            for ex in SOURCES[task](args.run, random.Random(f'{args.seed}:{task}'), stats):
                prompt, completion = chat_formats.render(kind, tok, sources_runs.without_empty_system(ex['messages']),
                                                         ex['reasoning'], ex['answer'])
                extra = {}
                if task == 'treatment_check':  # reasoned, but the run kept only the answer: ask for reasoning as in training
                    prompt = chat_formats.render(kind, tok, sources_runs.without_empty_system(ex['messages']), '-', '-')[0]
                    extra = dict(max_new_tokens=16384)
                a, b = (len(tok(t, add_special_tokens=False)['input_ids']) for t in (prompt, completion))
                if a + b > args.max_length:
                    stats['too_long'] = stats.get('too_long', 0) + 1
                    continue
                out.write(json.dumps(dict(task=task, source=ex['source'], id=ex['id'], prompt=prompt, reasoning=ex[
                    'reasoning'], answer=ex['answer'], prompt_tokens=a, completion_tokens=b, **extra)) + '\n')
                n, longest = n + 1, max(longest, a + b)
                if n >= args.per_task:
                    break
        stats.update(examples=n, longest=longest)
        (part / 'stats.json').write_text(json.dumps(stats, indent=2) + '\n')
        print(json.dumps(dict(task=task, **stats)), flush=True)


if __name__ == '__main__':
    main()
