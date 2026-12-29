#!/usr/bin/env python3
"""Build OncoReasoning's training set: teacher requests, reasoning and answers rendered in the student's chat format.

OncoReasoning is a text-generation distillation of every teacher task, with the teacher's reasoning wherever a run
kept it. Since 2026-12-26 (user) the student is MedGemma 2 E4B, text only, and the tasks include every later run:
``sources.py`` reads the n=5000 training run's own artifacts and ``sources_runs.py`` everything since. Each example
becomes ``prompt`` (no loss) + ``completion`` (loss) in the student's own chat format (``chat_formats.py``).

Every task runs in its own process (each imports the package code that sent its requests) and samples in a seeded
random order until its example or token budget is met. ``--split test`` builds an evaluation set from the held-out
patients, trials, PDQ summaries and drugs, which ``--split train`` never uses. Output:

    parts/<task>-<shard>/tokens.bin   int32 token ids, examples back to back
    parts/<task>-<shard>/index.parquet  one row per example: task, source, id, offset, n_tokens, prompt_tokens
    manifest.json   counts, tokens, supervised tokens and length percentiles per task; dropped and skipped counts
    preview.jsonl   the first two rendered examples per task (synthetic text), for review
    stage_receipt.json (trialspace/stage.py; kind oncoreasoning-data)

Synthetic (no_phi) data only.

    python -m matchminer_ai.training.oncoreasoning.build_data --output-dir DIR --split train --runs runs.json \\
        --examples patient_summary=12000 label_match=25000 ... [--check]
"""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import random
import re
import sys
import time

HERE = Path(__file__).resolve().parent
DATASET = 'synthetic_dataset_n5000_screened_20261106'  # under <data root>/no_phi
BASE_MODEL, BASE_REVISION = 'google/medgemma-2-E4B-it', '394ee9f08c07a240872abc64a7b63e0bb8cbc13b'
FORMAT = 'oncoreasoning-chat-v2'
MAX_LENGTH = 75000  # tokens (user, 2026-12-26)


def budgets(pairs, cast=int):
    out = {}
    for pair in pairs or []:
        task, value = pair.split('=', 1)
        out[task] = value if cast is str else cast(float(value))
    return out


def held_out(ctx):
    """The split of an example of ``sources.py``, from the patient and the trial its id names: train, test, or
    ``mixed`` for a held-out patient or trial paired with a training one (and any trial outside the corpus)."""
    by_patient, by_number = ctx.patient_splits()
    trials = ctx.trial_splits()

    def split(ex):
        ids = re.findall(r'NCT\d{8}', ex['id'])
        found = {trials.get(i, 'mixed') for i in ids}
        patient = re.search(r'patient_[0-9a-f-]{36}', ex['id'])
        if patient:
            found.add(by_patient.get(patient.group(), 'mixed'))
        elif not ids:
            found.add(by_number.get(ex['id'], 'mixed'))
        return found.pop() if len(found) == 1 else 'mixed'

    return split


def run_task(task, shard, shards, args, out_dir, queue):
    """One task's sampling, rendering and tokenization, in a fresh process whose matchminer_ai is the task's snapshot.

    The spawned process imported this package to unpickle the task; it is dropped from sys.modules so that the
    task's frozen snapshot (put first on sys.path) is the matchminer_ai that ``sources`` imports."""
    import threading

    def watch(parent=os.getppid()):  # a killed build must not leave its workers reading
        while os.getppid() == parent:
            time.sleep(5)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()
    for name in [m for m in sys.modules if m == 'matchminer_ai' or m.startswith('matchminer_ai.')]:
        del sys.modules[name]
    sys.path.insert(0, str(HERE))
    import chat_formats
    import sources
    import sources_runs
    if task in sources_runs.ADAPTERS:
        sources_runs.prepare(task, args.cache)
    elif sources.SNAPSHOTS[task]:
        sys.path.insert(0, str(Path(args.dataset) / sources.SNAPSHOTS[task]))
    import numpy as np
    import pandas as pd
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base_model, revision=args.base_revision, trust_remote_code=True)
    kind = chat_formats.name(tok)
    end = tok.convert_tokens_to_ids(chat_formats.end_token(kind))
    stats = dict(task=task, shard=shard, examples=0, tokens=0, supervised=0, too_long=0, rendered=0)
    # the label samplers read the big shared files; everything else reads little (summaries read a local cache)
    weight = 4 if task in sources.LABEL_DIRS else 1
    pacer = sources.Pacer(args.mb_per_s * weight / args.weight_total)
    want_examples = args.examples.get(task)
    want_tokens = args.tokens.get(task)
    if want_examples is not None:
        want_examples = -(-want_examples // shards)
    if want_tokens is not None:
        want_tokens = -(-want_tokens // shards)
    excluded = set()
    for previous in args.exclude_from:
        for index in sorted(Path(previous).glob(f'parts/{task}-*/index.parquet')):
            excluded.update(pd.read_parquet(index, columns=['id']).id)
    part = out_dir / 'parts' / f'{task}-{shard:03d}'
    part.mkdir(parents=True, exist_ok=True)
    rows, preview, started = [], [], time.time()
    # summary shards split one seeded patient order; the other samplers draw independently per shard
    n_hint = None if task not in args.examples else int(args.examples[task] * 1.3) + 20
    # seek-sampled label shards draw independently; every other sampler's shards split one seeded order
    seed = f'{args.seed}:{shard}' if task in sources.LABEL_DIRS and not args.label_block_mb else str(args.seed)
    try:
        text_out = (part / 'examples.jsonl').open('w') if args.save_text else None
        with (part / 'tokens.bin').open('wb') as tokens_out:
            blocks = args.label_block_mb if task in sources.LABEL_DIRS else None
            if task in sources_runs.ADAPTERS:
                ctx = sources_runs.Context(task, args.runs, random.Random(f'{args.seed}:{task}'), pacer, stats,
                                           split=args.split, shard=shard, shards=shards, cache=args.cache, skip=excluded,
                                           per_group=args.deboilerplate_lines)
                stream = sources_runs.ADAPTERS[task](ctx)
            else:
                stream = sources.iterate(task, args.dataset, seed, pacer, stats, n=n_hint, shard=shard, shards=shards,
                                         block_mb=blocks, lines_per_cohort=args.deboilerplate_lines, skip=excluded,
                                         partitions=args.label_partitions, earliest_round=args.match_earliest_round)
                split_of = held_out(sources_runs.Context(task, args.runs, None, pacer, stats, cache=args.cache))
                stream = (ex for ex in stream if split_of(ex) == args.split)
                if task in args.versions:
                    stream = (ex for ex in stream if ex['source'] == args.versions[task])
            for ex in stream:
                if ex['id'] in excluded:
                    stats['excluded'] = stats.get('excluded', 0) + 1
                    continue
                prompt, completion = chat_formats.render(
                    kind, tok, sources_runs.without_empty_system(ex['messages']), ex['reasoning'], ex['answer'])
                p = tok(prompt, add_special_tokens=False)['input_ids']
                c = tok(completion, add_special_tokens=False)['input_ids']
                stats['rendered'] += 1
                if c[-1] != end:
                    raise RuntimeError(f'{task}: completion does not end with the end token')
                n = len(p) + len(c)
                if n > args.max_length:
                    stats['too_long'] += 1
                    stats['too_long_tokens'] = stats.get('too_long_tokens', 0) + n
                    continue
                ids = np.asarray(p + c, dtype=np.int32)
                rows.append(dict(task=task, source=ex['source'], id=ex['id'], offset=stats['tokens'], n_tokens=n,
                                 prompt_tokens=len(p)))
                tokens_out.write(ids.tobytes())
                if text_out is not None:  # an evaluation set: the request and the teacher's completion as text
                    text_out.write(json.dumps(dict(task=task, source=ex['source'], id=ex['id'], prompt=prompt,
                                                   reasoning=ex['reasoning'], answer=ex['answer'],
                                                   completion_tokens=len(c))) + '\n')
                stats['examples'] += 1
                stats['tokens'] += n
                stats['supervised'] += len(c)
                stats['with_reasoning'] = stats.get('with_reasoning', 0) + bool(ex['reasoning'])
                if len(preview) < 2:
                    preview.append(dict(task=task, id=ex['id'], prompt=prompt, completion=completion))
                if stats['examples'] % 200 == 0:
                    queue.put(('progress', task, shard, dict(stats, seconds=round(time.time() - started))))
                if (want_examples is not None and stats['examples'] >= want_examples) or (
                        want_tokens is not None and stats['tokens'] >= want_tokens):
                    break
        if text_out is not None:
            text_out.close()
        pd.DataFrame(rows, columns=['task', 'source', 'id', 'offset', 'n_tokens', 'prompt_tokens']).to_parquet(
            part / 'index.parquet', index=False)
        stats['seconds'] = round(time.time() - started)
        (part / 'preview.json').write_text(json.dumps(preview) + '\n')
        (part / 'stats.json').write_text(json.dumps(stats, indent=2) + '\n')  # last: it marks a finished part
        queue.put(('done', task, shard, stats))
    except BaseException as error:  # report, then fail the build
        queue.put(('error', task, shard, dict(stats, error=repr(error)[-2000:])))
        raise


def summarize(out_dir):
    import numpy as np
    import pandas as pd
    parts = sorted((out_dir / 'parts').glob('*/index.parquet'))
    index = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()
    tasks = {}
    for task, g in index.groupby('task'):
        n = g.n_tokens.to_numpy()
        tasks[task] = dict(examples=int(len(g)), too_long=0, with_reasoning=0, tokens=int(n.sum()), supervised=int((g.n_tokens - g.prompt_tokens).sum()),
                           sources={k: int(v) for k, v in g.source.value_counts().items()},
                           length={f'p{q}': int(np.percentile(n, q)) for q in (50, 90, 99, 100)})
    stats = {}
    for p in sorted((out_dir / 'parts').glob('*/stats.json')):
        s = json.loads(p.read_text())
        stats[f"{s['task']}-{s['shard']:03d}"] = s
        if s['task'] in tasks:
            tasks[s['task']]['too_long'] += s['too_long']
            tasks[s['task']]['with_reasoning'] += s.get('with_reasoning', 0)
    return dict(tasks=tasks, totals=dict(examples=int(len(index)), tokens=int(index.n_tokens.sum()) if len(index) else 0,
                                         supervised=int((index.n_tokens - index.prompt_tokens).sum()) if len(index) else 0),
                parts=stats)


def identity(args):
    from matchminer_ai.training.trialspace.stage import receipt_id
    return dict(version=FORMAT, split=args.split, versions=args.versions, base_model=args.base_model, base_revision=args.base_revision, seed=args.seed,
                max_length=args.max_length, examples=args.examples, tokens=args.tokens, shards=args.shards,
                label_block_mb=args.label_block_mb, deboilerplate_lines=args.deboilerplate_lines, save_text=args.save_text,
                label_partitions=args.label_partitions, match_earliest_round=args.match_earliest_round,
                excluded=[receipt_id(d) for d in args.exclude_from])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--dataset', type=Path, help=f'Default: <data root>/no_phi/{DATASET}')
    p.add_argument('--base-model', default=BASE_MODEL)
    p.add_argument('--base-revision', default=BASE_REVISION)
    p.add_argument('--examples', nargs='*', default=[], help='task=N examples (per task, all shards together)')
    p.add_argument('--tokens', nargs='*', default=[], help='task=N tokens (per task, all shards together)')
    p.add_argument('--shards', nargs='*', default=[], help='task=K parallel samplers: label shards sample '
                   'independently; the other tasks split one seeded order')
    p.add_argument('--max-length', type=int, default=MAX_LENGTH, help='Drop longer examples (counted in the manifest)')
    p.add_argument('--split', choices=['train', 'test'], default='train', help='test: only held-out patients, trials, '
                   'PDQ summaries and drugs (an evaluation set)')
    p.add_argument('--runs', type=Path, help='JSON {name: path} of the later runs (sources_runs.RUNS), over their '
                   'defaults under <data root>/no_phi')
    p.add_argument('--versions', nargs='*', default=[], help="cohort_*=protocol: only that task's examples from "
                   'synthetic protocols (or ctgov listings)')
    p.add_argument('--cache', type=Path, default=Path(os.environ.get('ONCOREASONING_CACHE', '/tmp')),
                   help='Local disk for copies of large shared files and for older package code')
    p.add_argument('--mb-per-s', type=float, default=60, help='All workers\' NFS reads together')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--exclude-from', nargs='*', default=[], type=Path,
                   help='Earlier data directories whose examples (by task and id) this build skips')
    p.add_argument('--deboilerplate-lines', type=int, default=4, help='Per-line examples per cohort, at most')
    p.add_argument('--save-text', action='store_true', help='Also write each example as text (examples.jsonl per '
                   'part), for an evaluation set sampled with --exclude-from the training sets')
    p.add_argument('--label-partitions', nargs='*', default=[], help='task=k: keep only label pairs in partitions '
                   '0..k-1 of 100 (sources.partition; block sampling), so a cap of a task is its first k partitions')
    p.add_argument('--match-earliest-round', action='store_true', help='Keep a match pair only from the earliest '
                   'round that labeled it (later rounds re-judged 1.34M of 9.82M pairs)')
    p.add_argument('--label-block-mb', type=float, help='Sample label files in sequential blocks of this size '
                   '(MiB), keeping every record in a block, instead of one random seek per record')
    from matchminer_ai.training.paths import no_phi
    from matchminer_ai.training.trialspace import stage
    stage.add_check_arg(p)
    args = p.parse_args()
    args.dataset = args.dataset or no_phi(DATASET)
    args.examples, args.tokens, args.shards = budgets(args.examples), budgets(args.tokens), budgets(args.shards)
    args.label_partitions = budgets(args.label_partitions)
    if args.label_partitions and not args.label_block_mb:
        raise SystemExit('--label-partitions needs --label-block-mb (every block is read and filtered)')
    args.versions = budgets(args.versions, str)
    os.environ['ONCOREASONING_CACHE'] = str(args.cache)
    sys.path.insert(0, str(HERE))
    import sources
    import sources_runs
    args.runs = {**{k: v if k == 'extraction_name' or v is None else str(no_phi(v)) for k, v in sources_runs.RUNS.items()},
                 **(json.loads(args.runs.read_text()) if args.runs else {})}
    all_tasks = [*sources_runs.TASKS, *sources.TASKS]
    unknown = (set(args.examples) | set(args.tokens) | set(args.shards)) - set(all_tasks)
    if unknown:
        raise SystemExit(f'unknown tasks {sorted(unknown)}; tasks are {all_tasks}')
    ident = identity(args)
    if args.check:
        stage.exit_check(args.output_dir, 'oncoreasoning-data', ident)
    if stage.require_new_or_same(args.output_dir, 'oncoreasoning-data', ident):
        print('[skip] oncoreasoning-data already complete', flush=True)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    begun = args.output_dir / 'build_identity.json'  # a stopped build keeps its finished parts, for the same settings
    if begun.exists():
        if json.loads(begun.read_text()) != json.loads(json.dumps(ident)):
            raise SystemExit(f'{args.output_dir} was begun with other settings; use a fresh --output-dir')
    elif (args.output_dir / 'parts').exists():
        raise SystemExit(f'{args.output_dir}/parts exists without its settings; use a fresh --output-dir')
    else:
        begun.write_text(json.dumps(ident, indent=2) + '\n')
    tasks = [t for t in all_tasks if t in args.examples or t in args.tokens]
    jobs = [(t, k, args.shards.get(t, 1)) for t in tasks for k in range(args.shards.get(t, 1))]
    jobs = [(t, k, n) for t, k, n in jobs if not (args.output_dir / 'parts' / f'{t}-{k:03d}' / 'stats.json').exists()]
    args.workers = len(jobs)
    args.weight_total = sum(4 if t in sources.LABEL_DIRS else 1 for t, _, _ in jobs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if 'summary' in tasks:  # the summary shards' local caches, read from the shared copies once at the full pace
        pacer = sources.Pacer(args.mb_per_s)
        for name, columns in (('all_synthetic_notes.parquet', sources.NOTE_COLUMNS),
                              ('patient_serial_summaries.parquet', sources.SUMMARY_COLUMNS)):
            print(json.dumps(dict(event='local cache', path=str(sources.local_cache(
                Path(args.dataset) / 'patient_summaries' / name, columns, pacer)))), flush=True)
    if args.match_earliest_round and 'label_match' in tasks:  # one read of the compact scores for every match shard
        import numpy as np
        pacer = sources.Pacer(args.mb_per_s)
        os.environ['ONCOREASONING_EARLIER_PAIRS'] = str(args.output_dir)
        for r in (2, 3):
            path = args.output_dir / f'match_pairs_before_round{r}.npy'
            if not path.exists():
                pairs = sources.earlier_round_pairs(Path(args.dataset), (1, 2, 3), r, pacer)
                np.save(path, np.fromiter(pairs, dtype=np.uint64, count=len(pairs)))
            print(json.dumps(dict(event='earlier-round match pairs', before_round=r, path=str(path))), flush=True)
    ctx = multiprocessing.get_context('spawn')
    queue = ctx.Queue()
    procs = [ctx.Process(target=run_task, args=(t, k, n, args, args.output_dir, queue), name=f'{t}-{k}', daemon=True) for t, k, n in jobs]
    for proc in procs:
        proc.start()
    pending, failed = {(t, k) for t, k, _ in jobs}, []
    log = (args.output_dir / 'build.log.jsonl').open('a')
    while pending:
        kind, task, shard, stats = queue.get()
        extra = {k: v for k, v in stats.items() if k not in ('task', 'shard')}
        log.write(json.dumps(dict(at=time.strftime('%Y-%m-%dT%H:%M:%S'), event=kind, task=task, shard=shard, **extra)) + '\n')
        log.flush()
        if kind in ('done', 'error'):
            pending.discard((task, shard))
            if kind == 'error':
                failed.append((task, shard, stats.get('error')))
            print(json.dumps(dict(event=kind, task=task, shard=shard, examples=stats.get('examples'),
                                  tokens=stats.get('tokens'), seconds=stats.get('seconds'),
                                  error=(stats.get('error') or '')[-300:] or None)), flush=True)
    for proc in procs:
        proc.join()
    if failed:
        raise SystemExit(f'{len(failed)} task(s) failed: {[(t, k) for t, k, _ in failed]}')
    import chat_formats
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.base_revision, trust_remote_code=True)
    manifest = dict(format=FORMAT, chat_format=chat_formats.name(tokenizer), split=args.split,
                    tokenizer_sha256=chat_formats.fingerprint(tokenizer), base_model=args.base_model, base_revision=args.base_revision, **summarize(args.output_dir))
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    with (args.output_dir / 'preview.jsonl').open('w') as f:
        for path in sorted((args.output_dir / 'parts').glob('*/preview.json')):
            for item in json.loads(path.read_text()):
                f.write(json.dumps(item) + '\n')
    files = sorted(str(p.relative_to(args.output_dir)) for p in args.output_dir.rglob('*')
                   if p.is_file() and p.name != stage.NAME)
    stage.write_receipt(args.output_dir, 'oncoreasoning-data', ident, files)
    print(json.dumps(dict(event='built', **manifest['totals'])), flush=True)


if __name__ == '__main__':
    main()
