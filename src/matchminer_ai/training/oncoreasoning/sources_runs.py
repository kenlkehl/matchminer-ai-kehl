"""Teacher examples from the runs made since the n=5000 training run (user, 2026-12-26: "all the prompts and outputs
for all tasks we trained on ct gov or synthetic data").

``sources.py`` reads the n=5000 run's own artifacts. These adapters read the later runs, which used the current
prompts, and the stages ``sources.py`` never covered: synthetic data generation, guideline processing, the
GoodOption catalog, structured extraction, and the guideline workup and treatment checks.

Each yields ``sources.example`` dicts in a seeded random order. A request is rebuilt with the package code that sent
it (``SNAPSHOTS``: a commit whose prompts differ from the current ones; otherwise this checkout) and checked against
whatever the run stored about it: the rendered prompt's hash, the prompt templates' hash or the input's fingerprint. A
request that does not check out is skipped and counted, never guessed. Only accepted first attempts are used, because
a retry's request carried the previous failure.

GoodOption cataloging and structured extraction kept the accepted answers but not the reasoning. Their examples have
an empty ``reasoning`` and train the answer-only (non-thinking) mode. Extraction records and GoodOption facts are
turned back into the answer format the model was asked for.

Every example has a ``split``: ``test`` for the patient corpus's test patients, the trial corpus's test trials, and a
hashed 5% of PDQ summaries and of drugs; ``train`` for the rest. Trials of the evaluation holdout (``dfci_holdout``)
are never used. Runs are given by name (``build_data.py --runs``, ``RUNS``); all of them are synthetic or public data.
"""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile

from sources import accepted, example, sha256

RUNS = {  # name -> default path under no_phi, or None for a run that must be given with --runs
    'summaries': 'synthetic_dataset_n5000_screened_20261106/patient_summaries_20261203',
    'patient_metadata': 'synthetic_dataset_n5000_screened_20261106/patient_summaries/synthetic_patient_metadata.parquet',
    'ctgov_cohorts': 'ctgov_all_cohorts_20261125',
    'generation': 'synthetic_dataset_n5000_screened_20261106/as_generated/synthetic_generation',
    'protocols': 'synthetic_dataset_n5000_screened_20261106/as_generated/synthetic_protocols/protocols',
    'pdq': 'pdq/catalogs_nemotron_20261125',
    'good_options': 'good_options_catalog_ctgov_all_20261203',
    'extraction': 'dashboard_synthetic/extraction_records',
    'extraction_name': 'n5000_all_nemotron',
    'teacher_tokenizer': 'synthetic_protocolcohorts_v11_cohortsv2_nemotron35_20261029/tokenizer/'
                         'NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4',
    'workup_notes': None,
    'treatment_check': None,
}
SNAPSHOTS = {  # task -> commit whose prompts sent its requests, when the current ones differ
    'patient_summary': '4eb64fd',
    'ctgov_screen': '37c39a2', 'ctgov_list': '37c39a2', 'ctgov_criteria': '37c39a2', 'ctgov_merge': '37c39a2',
    'ctgov_deboilerplate': '37c39a2',
}
HELD_OUT_PERCENT = 5  # of PDQ summaries and of drugs


class Context:
    """One task's run paths, split and shard, and its seeded order."""

    def __init__(self, task, runs, rng, pacer, stats, *, split='train', shard=0, shards=1, cache=None, skip=(),
                 per_group=4):
        self.task, self.runs, self.rng, self.pacer, self.stats = task, runs, rng, pacer, stats
        self.split, self.shard, self.shards, self.skip, self.per_group = split, shard, shards, skip, per_group
        self.cache = Path(cache or os.environ.get('ONCOREASONING_CACHE', '/tmp'))

    def path(self, name):
        value = self.runs.get(name)
        if not value:
            raise ValueError(f'{self.task} needs --runs {name}=PATH')
        return Path(value)

    def count(self, reason):
        self.stats[reason] = self.stats.get(reason, 0) + 1

    def order(self, items):
        """``items`` in this task's seeded order, this shard's part of them."""
        items = list(items)
        self.rng.shuffle(items)
        return items[self.shard::self.shards]

    def read(self, path):
        raw = Path(path).read_bytes()
        self.pacer(len(raw))
        return gzip.decompress(raw) if str(path).endswith('.gz') else raw

    def json(self, path):
        return json.loads(self.read(path))

    def prefetch(self, items, load, threads=32):
        """``(item, load(item))`` in order, reading ahead in threads: on a network filesystem each small file costs a
        round trip. A missing file loads as None and is counted."""
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        def one(item):
            try:
                return load(item)
            except FileNotFoundError:
                return None

        pool, waiting = ThreadPoolExecutor(threads), deque()
        try:
            for item in items:
                waiting.append((item, pool.submit(one, item)))
                if len(waiting) > 2 * threads:
                    first, future = waiting.popleft()
                    yield first, future.result()
            for first, future in waiting:
                yield first, future.result()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def cached(self, path, name):
        """The bytes of a small file that several tasks read, kept on local disk after its first read."""
        copy = self.cache / name
        if copy.exists():
            return copy.read_bytes()
        raw = Path(path).read_bytes()
        self.pacer(len(raw))
        copy.parent.mkdir(parents=True, exist_ok=True)
        partial = copy.with_name(f'{copy.name}.{os.getpid()}')
        partial.write_bytes(raw)
        partial.replace(copy)
        return raw

    def local(self, path):
        """A local copy of a large shared file, made once for every shard and task."""
        import fcntl
        path = Path(path)
        st = path.stat()
        self.cache.mkdir(parents=True, exist_ok=True)
        copy = self.cache / f'{path.stem}_{st.st_size}_{int(st.st_mtime)}{path.suffix}'
        with open(str(copy) + '.lock', 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not copy.exists():
                partial = Path(str(copy) + '.partial')
                shutil.copyfile(path, partial)
                partial.replace(copy)
        return copy

    def keeps(self, split):
        if split != self.split:
            self.stats['other_split'] = self.stats.get('other_split', 0) + 1
        return split == self.split

    def patient_splits(self):
        """{patient_id: split} and {pseudo_mrn: split}; validation patients are training examples here."""
        import pandas as pd
        frame = pd.read_parquet(self.local(self.path('patient_metadata')), columns=['pseudo_mrn', 'patient_id', 'split'])
        splits = ['test' if s == 'test' else 'train' for s in frame.split]
        return dict(zip(frame.patient_id.astype(str), splits)), dict(zip(frame.pseudo_mrn.astype(str), splits))

    def trial_splits(self):
        """{trial id: split}, ``holdout`` for the evaluation holdout, which no split keeps."""
        import pandas as pd
        path = self.path('ctgov_cohorts') / 'inputs' / 'denominator_trials.csv'
        frame = pd.read_csv(self.local(path), usecols=['nct_id', 'split', 'dfci_holdout'])
        return {n: 'holdout' if h else 'test' if s == 'test' else 'train'
                for n, s, h in zip(frame.nct_id, frame.split, frame.dfci_holdout)}

    def teacher_tokenizer(self):
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(str(self.path('teacher_tokenizer')))


def hashed_split(name):
    """train or test for a name with no corpus split of its own (a PDQ summary, a drug)."""
    point = int(hashlib.sha256(f'oncoreasoning-heldout:{name}'.encode()).hexdigest()[:8], 16) % 100
    return 'test' if point < HELD_OUT_PERCENT else 'train'


def snapshot(commit, cache):
    """``src`` of this repository at ``commit``, extracted once under ``cache``."""
    import fcntl
    root = Path(cache) / 'code' / commit
    root.parent.mkdir(parents=True, exist_ok=True)
    with open(str(root) + '.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (root / 'src').exists():
            repo = Path(__file__).resolve().parents[4]
            data = subprocess.run(['git', '-C', str(repo), 'archive', commit, 'src'], check=True,
                                  stdout=subprocess.PIPE).stdout
            partial = Path(str(root) + '.partial')
            shutil.rmtree(partial, ignore_errors=True)
            tarfile.open(fileobj=io.BytesIO(data)).extractall(partial, filter='data')
            partial.replace(root)
    return root / 'src'


def without_empty_system(messages):
    """The request without the empty system message some stages send (the teacher's template renders it as nothing)."""
    return [m for m in messages if m['role'] != 'system' or m['content'].strip()]


# ---------------------------------------------------------------------------------------------- patient summaries
def _summary_tables(ctx, columns=None):
    """The split's notes and serial-summary tables."""
    part = 'test' if ctx.split == 'test' else 'train_validation'
    root = ctx.path('summaries')
    return ctx.local(root / f'notes_{part}.parquet'), ctx.local(root / f'patient_serial_summaries_{part}.parquet')


def _patient_notes(path, column, wanted, columns):
    """{patient: its notes} for ``wanted``, read a row group at a time."""
    import pandas as pd
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import pyarrow as pa
    parquet, parts = pq.ParquetFile(path), []
    kind = parquet.schema_arrow.field(column).type
    values = pa.array(sorted(wanted), pa.string()).cast(kind)
    for batch in parquet.iter_batches(batch_size=65536, columns=columns):
        kept = batch.filter(pc.is_in(batch.column(column), value_set=values))
        if kept.num_rows:
            parts.append(kept.to_pandas())
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    frame[column] = frame[column].astype(str)
    return {pid: g for pid, g in frame.groupby(column, sort=False)}


def _batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def iter_patient_summary(ctx):
    """Serial patient summaries with the current sections. Every synthetic patient's notes fit one chunk, so each
    request is the first segment."""
    import pyarrow.parquet as pq
    from matchminer_ai.config import load_default_preset
    from matchminer_ai.patients.prepare import prepare_patient_notes
    from matchminer_ai.patients.prompt_builder import get_serial_patient_prompt
    tokenizer = ctx.teacher_tokenizer()
    notes_path, serial_path = _summary_tables(ctx)
    serial = pq.read_table(serial_path, columns=['pseudo_mrn', 'chunk_index', 'first_date', 'last_date', 'prior_summary',
                                                 'reasoning_trace', 'new_summary']).to_pandas()
    serial['pseudo_mrn'] = serial.pseudo_mrn.astype(str)
    serial = serial[~serial.pseudo_mrn.duplicated(keep=False)].set_index('pseudo_mrn')
    settings = load_default_preset().patient
    files = settings['prompt_files']
    for wanted in _batches(ctx.order([p for p in serial.index if p not in ctx.skip]), 1500):
        notes = _patient_notes(notes_path, 'pseudo_mrn', wanted, ['pseudo_mrn', 'date', 'synthetic_note'])
        for pid in wanted:
            row = serial.loc[pid]
            if pid not in notes:
                ctx.count('no_notes')
                continue
            chunks = prepare_patient_notes(
                notes[pid].rename(columns={'pseudo_mrn': 'patient_id', 'date': 'note_date', 'synthetic_note': 'note_text'}),
                tokenizer, chunk_size=int(settings['chunk_size']), chunk_overlap=int(settings['chunk_overlap']))
            if len(chunks) != 1 or row.chunk_index != 0 or (chunks.first_date[0], chunks.last_date[0]) != (
                    row.first_date, row.last_date):
                ctx.count('chunk_mismatch')
                continue
            if not str(row.reasoning_trace).strip() or not str(row.new_summary).strip() or str(
                    row.new_summary).startswith('ERROR:'):
                ctx.count('not_accepted')
                continue
            messages = get_serial_patient_prompt(
                prior_summary=None, first_date=row.first_date, last_date=row.last_date, chunk_text=chunks.chunk_text[0],
                tokenizer=tokenizer, max_model_len=200000, margin_tokens=int(settings['prompt_margin_tokens']),
                primer_filename=files['primer'], question_filename=files['question'])
            yield example(ctx.task, 'serial', pid, without_empty_system(messages), row.reasoning_trace, row.new_summary)


# ------------------------------------------------------------------------------------------------- ctgov cohorts
def iter_ctgov(ctx):
    """One step of the cohort pipeline over every cancer-treatment listing: screen, list, criteria, merge or
    deboilerplate (at most ``per_group`` lines of a trial, so the sample spans many trials)."""
    from matchminer_ai.llm.prompts import load_prompt_text
    from matchminer_ai.trials import cohort_boilerplate as cb
    from matchminer_ai.trials import cohort_merge as cm
    from matchminer_ai.trials import cohort_workflow as cw
    step = ctx.task.split('_', 1)[1]
    prompts = cw.load_prompts()
    hashes = cw.prompt_sha256(prompts)
    merge_prompt, line_prompt = load_prompt_text(cm.MERGE_PROMPT), load_prompt_text('trial.cohorts.deboilerplate.user.txt')
    root = ctx.path('ctgov_cohorts')
    splits = ctx.trial_splits()
    listings = {}
    if step in cw.STEPS:
        with open(ctx.local(root / 'inputs' / 'denominator_listings.jsonl')) as lines:
            for line in lines:
                record = json.loads(line)
                listings[record['nct_id']] = record
    folder = root / 'upstream' / 'ctgov_extraction' / 'checkpoints'
    # Every ctgov task takes the trials in one order, so they share the cached checkpoints.
    trials = sorted(t for t, s in splits.items() if s == ctx.split)
    random.Random('ctgov-trials').shuffle(trials)
    load = lambda t: ctx.cached(folder / f'{t}.json.gz', f'{root.name}_checkpoints/{t}.json.gz')
    for trial, raw in ctx.prefetch(trials[ctx.shard::ctx.shards], load):
        if raw is None:
            ctx.count('missing')
            continue
        record = json.loads(gzip.decompress(raw))
        if step in cw.STEPS:
            metadata = record['metadata']
            if metadata.get('prompt_sha256_by_step', {}).get(step) != hashes[step] or trial not in listings:
                ctx.count('prompt_mismatch')
                continue
            seed = listings[trial]
            text = cw.ctgov_trial_text(seed.get('title'), seed.get('brief_summary'), seed.get('eligibility_criteria'))
            attempts = (metadata.get('trial_attempts') or {}).get(trial) or {}
            names = (metadata.get('trial_cohort_names') or {}).get(trial) or []
            if step == 'criteria':
                jobs = [(i, attempts['criteria'][i]) for i in sorted(attempts.get('criteria') or {}, key=int)]
                ctx.rng.shuffle(jobs)
                jobs = jobs[:ctx.per_group]
            else:
                jobs = [(None, attempts.get(step))]
            for i, tried in jobs:
                entry = accepted(tried)
                if entry is None or (i is not None and int(i) >= len(names)):
                    ctx.count('not_accepted')
                    continue
                messages = (cw.build_messages(step, text, prompts) if i is None else
                            cw.build_messages(step, text, prompts, cohort_names=names, cohort_name=names[int(i)]))
                yield example(ctx.task, 'ctgov', trial if i is None else f'{trial}:{i}', messages, entry['reasoning'],
                              entry['answer'])
        elif step == 'merge':
            merge = record.get('merge') or {}
            rows = sorted(record.get('unmerged_cohort_rows') or [], key=lambda r: r['cohort_number'])
            if len(rows) < 2:
                continue
            if merge.get('prompt_sha256') != sha256(merge_prompt):
                ctx.count('prompt_mismatch')
                continue
            entry = accepted((merge.get('trial_attempts') or {}).get(trial))
            if entry is None:
                ctx.count('not_accepted')
                continue
            messages = cm.build_merge_messages([r['cohort_name'] for r in rows],
                                               [r['cohort_eligibility_criteria'] for r in rows], merge_prompt)
            yield example(ctx.task, 'ctgov', trial, messages, entry['reasoning'], entry['answer'])
        else:
            lines = record.get('deboilerplate') or {}
            if lines.get('prompt_sha256') != sha256(line_prompt):
                ctx.count('prompt_mismatch')
                continue
            jobs = []
            for row in record.get('cohort_rows') or []:
                name, text = row['cohort_name'], row['cohort_eligibility_criteria'] or ''
                key = sha256(json.dumps([name, text]))
                saved = next((c for c in lines['cohorts'] if c['input_sha256'] == key), None)
                if saved is None:
                    ctx.count('input_mismatch')
                    continue
                items = cb.split_criteria(text)
                jobs += [(row['cohort_number'], name, items, item) for item in saved.get('items', [])]
            ctx.rng.shuffle(jobs)
            for number, name, items, item in jobs[:ctx.per_group]:
                entry = accepted(item.get('attempts'))
                if entry is None:
                    ctx.count('not_accepted')
                    continue
                messages = cb.build_deboilerplate_messages(name, items, item['number'], line_prompt)
                yield example(ctx.task, 'ctgov', f"{trial}:{number}:{item['number']}", messages, entry['reasoning'],
                              entry['answer'])


# --------------------------------------------------------------------------------------------- synthetic data
def iter_synthetic_protocol(ctx):
    """Full synthetic protocols written from a listing."""
    from matchminer_ai.llm.prompts import load_prompt_text
    from matchminer_ai.trials import synthetic_protocols as sp
    root, splits, layouts = ctx.path('protocols'), ctx.trial_splits(), sp.load_synthetic_protocol_layouts()
    system, user = load_prompt_text(sp.SYNTHETIC_PROTOCOL_SYSTEM_PROMPT), load_prompt_text(sp.SYNTHETIC_PROTOCOL_USER_PROMPT)
    expected = sha256(json.dumps([system, user, layouts], sort_keys=True))
    trials = ctx.order(t for t in sorted(os.listdir(root)) if ctx.keeps(splits.get(t, 'holdout')))
    load = lambda t: [ctx.read(root / t / name) for name in ('meta.json', 'reasoning.txt', 'protocol.md')]
    for trial, files in ctx.prefetch(trials, load):
        if files is None:
            ctx.count('missing')
            continue
        meta, reasoning, answer = json.loads(files[0]), files[1].decode(), files[2].decode()
        if meta.get('prompt_sha256') != expected:
            ctx.count('prompt_mismatch')
            continue
        if meta.get('attempt') != 1 or meta.get('finish_reason') != 'stop' or not reasoning.strip():
            ctx.count('not_accepted')
            continue
        messages = sp.build_synthetic_protocol_messages(meta['seed'], layouts[meta['layout_index']]['text'], system=system,
                                                        user=user)
        yield example(ctx.task, 'ctgov', trial, messages, reasoning, answer)


def _generated(ctx, ident, trial, record, messages, tokenizer):
    """A synthetic-generation record as an example, its request checked by the rendered prompt's hash (which also
    drops the answers of retries)."""
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=True)
    if sha256(prompt) != record['prompt_sha256']:
        ctx.count('prompt_mismatch')
        return None
    if record['finish_reason'] != 'stop' or not str(record['reasoning'] or '').strip():
        ctx.count('not_accepted')
        return None
    return example(ctx.task, trial, ident, without_empty_system(messages), record['reasoning'],
                   record['synthetic_note'] if 'synthetic_note' in record else record['answer'])


def iter_patient_seeds(ctx):
    """Five short patient histories written for one cohort's criteria."""
    from matchminer_ai.training.cohort_format import patient_generation_criteria, read_clinical_csv, training_rows
    from matchminer_ai.training.synthetic.event_prompts import seed_messages
    root, tokenizer, splits = ctx.path('generation'), ctx.teacher_tokenizer(), ctx.trial_splits()
    seed = int(ctx.json(root / 'manifest.json')['seed'])
    spaces = training_rows(read_clinical_csv(ctx.local(root / 'sample_trial_cohort_lineitems.csv')))
    jobs = [(row, kind) for row in spaces.to_dict('records') for kind in ('positive', 'negative')
            if ctx.keeps(splits.get(row['nct_id'], 'holdout'))]

    def load(job):
        index = int(job[0]['space_index'])
        return ctx.json(root / 'patient_seeds' / f'{index // 256:04d}' / f'{job[1]}_{index:08d}.json')

    for (row, kind), record in ctx.prefetch(ctx.order(jobs), load):
        if record is None:
            ctx.count('missing')
            continue
        index = int(row['space_index'])
        messages = seed_messages(patient_generation_criteria(row), kind, random.Random(seed + index))
        ex = _generated(ctx, f'{kind}:{index}', kind, record, messages, tokenizer)
        if ex:
            yield ex


def iter_patient_events(ctx):
    """One patient's full event chronology from a seed."""
    import pyarrow.parquet as pq
    from matchminer_ai.training.synthetic.event_prompts import patient_messages
    root, tokenizer, splits = ctx.path('generation') / 'patient_events', ctx.teacher_tokenizer(), ctx.trial_splits()
    shards = [p for d in sorted(os.scandir(root), key=lambda e: e.name) if d.is_dir()
              for p in sorted(Path(d.path).glob('shard_*.parquet'))]
    for path in ctx.order(shards):
        ctx.pacer(path.stat().st_size)
        rows = pq.read_table(path).to_pylist()
        ctx.rng.shuffle(rows)
        for record in rows:
            if not ctx.keeps(splits.get(record['nct_id'], 'holdout')):
                continue
            ex = _generated(ctx, record['key'], record['patient_class'], record, patient_messages(record['seed_text']),
                            tokenizer)
            if ex:
                yield ex


def iter_synthetic_note(ctx):
    """One clinical note, imaging, pathology or molecular report written from a tagged event history."""
    import pyarrow.parquet as pq
    from matchminer_ai.training.synthetic.note_prompts import build_messages
    tokenizer, splits = ctx.teacher_tokenizer(), ctx.trial_splits()
    parquet = pq.ParquetFile(ctx.path('generation') / 'all_synthetic_notes.parquet')
    columns = ['nct_id', 'key', 'event_type', 'masked_text', 'reasoning', 'synthetic_note', 'finish_reason', 'prompt_sha256']
    positions = [parquet.schema_arrow.names.index(c) for c in columns]
    for group in ctx.order(range(parquet.metadata.num_row_groups)):
        ctx.pacer(sum(parquet.metadata.row_group(group).column(i).total_compressed_size for i in positions))
        rows = parquet.read_row_group(group, columns=columns).to_pylist()
        ctx.rng.shuffle(rows)
        for record in [r for r in rows if ctx.keeps(splits.get(r['nct_id'], 'holdout'))][:16 * ctx.per_group]:
            messages = build_messages([record['masked_text']], tokenizer, max_ctx_tokens=250000)[0]
            ex = _generated(ctx, record['key'], record['event_type'], record, messages, tokenizer)
            if ex:
                yield ex


# ------------------------------------------------------------------------------------------------- guidelines
def iter_guideline(ctx):
    """Every step of the NCI PDQ guideline catalogs (extraction, coverage, details, quote repair, canonicalization,
    cohort criteria), as sent: the request is stored verbatim."""
    from concurrent.futures import ThreadPoolExecutor
    root = ctx.path('pdq')
    diseases = [d for d in sorted(os.listdir(root)) if (root / d / 'checkpoints').is_dir() and hashed_split(d) == ctx.split]
    with ThreadPoolExecutor(16) as pool:
        listed = list(pool.map(lambda d: [root / d / 'checkpoints' / c for c in os.listdir(root / d / 'checkpoints')], diseases))

    def load(job):
        done, attempt, request = (ctx.json(job / name) for name in ('accepted.json', 'attempt-1.json', 'request.json'))
        return None if done.get('repair_applied') or (job / 'attempt-2.json').exists() else (request, attempt)

    jobs = ctx.order(sorted(j for jobs in listed for j in jobs))
    for job, loaded in ctx.prefetch(jobs, load):
        if loaded is None:
            ctx.count('not_accepted')
            continue
        request, attempt = loaded
        choice = attempt['choices'][0]
        reasoning = choice['message'].get('reasoning') or choice['message'].get('reasoning_content') or ''
        if choice.get('finish_reason') != 'stop' or not reasoning.strip() or not (
                choice['message'].get('content') or '').strip():
            ctx.count('not_accepted')
            continue
        step = request['job'].rstrip('0123456789').strip('-')
        yield example(ctx.task, step, f'{job.parent.parent.name}:{job.name[:16]}', request['body']['messages'],
                      reasoning, choice['message']['content'])


def _jsonl(path):
    with open(path) as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)


def iter_workup_note(ctx):
    """Whether one note documents one guideline workup item as done."""
    import pandas as pd
    from matchminer_ai.patients.workup_notes import prompts_digest, workup_note_messages
    from matchminer_ai.training.workup_notes import _unit_key, _units_by_patient
    root = ctx.path('workup_notes')
    config = json.loads((root / 'labels.json').read_text())
    if config['prompts_sha256'] != prompts_digest('llm'):
        raise RuntimeError('the workup note labels were made with other prompts; add their commit to SNAPSHOTS')
    pairs = {r['patient_id']: r for r in _jsonl(root / 'pairs.jsonl')}
    wanted = {p for p, r in pairs.items() if ('test' if r['split'] == 'test' else 'train') == ctx.split}
    notes = pd.read_parquet(ctx.local(root / 'notes.parquet'))
    units = _units_by_patient(notes[notes.patient_id.isin(wanted)], config)
    units = {(p, _unit_key(u)): u for p, us in units.items() for u in us}
    labels = [x for x in _jsonl(ctx.local(root / 'labels.jsonl')) if x['patient_id'] in wanted]
    # "yes" is one answer in several; the sample keeps the natural mix
    for x in ctx.order(labels):
        if x['attempts'] != 1 or x['finish_reason'] != 'stop' or x['done'] not in ('yes', 'no') or not x['reasoning'].strip():
            ctx.count('not_accepted')
            continue
        unit = units.get((x['patient_id'], x['unit']))
        if unit is None:
            ctx.count('missing')
            continue
        messages = workup_note_messages(pairs[x['patient_id']]['items'][int(x['item_index'])], unit)
        yield example(ctx.task, x['done'], f"{x['patient_id']}:{x['unit']}:{x['item_index']}", messages, x['reasoning'],
                      json.dumps(dict(explanation=x['explanation'], done=x['done']), ensure_ascii=False))


def iter_treatment_check(ctx):
    """Whether a proposed treatment is one of a guideline space's options."""
    from matchminer_ai.matching.treatment_check import ANSWER_SCHEMA, treatment_check_messages
    root = ctx.path('treatment_check')
    pairs = {r['patient_id']: r for r in _jsonl(root / 'pairs.jsonl')}
    labels = [x for x in _jsonl(root / 'labels.jsonl') if ('test' if x['split'] == 'test' else 'train') == ctx.split]
    required = ANSWER_SCHEMA['required']
    for x in labels:
        missing = [k for k in required if k not in x]
        if missing:
            raise ValueError(f"treatment-check labels lack {', '.join(missing)}; relabel with the current prompt")
    for x in ctx.order(labels):
        if x['attempts'] != 1 or x['finish_reason'] != 'stop' or not x['verdict'] or not x['reasoning'].strip():
            ctx.count('not_accepted')
            continue
        pair = pairs[x['patient_id']]
        yield example(ctx.task, x['kind'], f"{x['patient_id']}:{x['kind']}",
                      treatment_check_messages(pair['space'], x['proposal'], pair['patient_summary']), x['reasoning'],
                      json.dumps({k: x[k] for k in required}, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------- GoodOption
def _checkpoints(ctx, stage):
    """{key: path} of a catalog build's checkpoints of one stage (file name: the key, then a hash)."""
    directory = ctx.path('good_options') / 'catalog_checkpoints' / stage
    return {e.name.rsplit('-', 1)[0].replace('_', ':', 1): e.path for e in os.scandir(directory) if e.name.endswith('.json')}


def iter_drug_screen(ctx):
    """Which of a trial's interventions are cancer drugs under study. Answer only: no reasoning was kept."""
    from dataclasses import asdict
    from matchminer_ai.trials import drug_catalog as dc
    splits = ctx.trial_splits()
    studies, screens = _checkpoints(ctx, 'ctgov'), _checkpoints(ctx, 'intervention_screening')
    fields = dc.INTERVENTION_SCREENING_JSON_SCHEMA['properties']['interventions']['items']['required']
    trials = ctx.order(t for t in sorted(set(studies) & set(screens)) if ctx.keeps(splits.get(t, 'holdout')))
    for trial, files in ctx.prefetch(trials, lambda t: (ctx.json(studies[t]), ctx.json(screens[t]))):
        study, saved = files[0]['data'].get('study'), files[1]
        items = dc._extract_ctgov_interventions(trial, study or {})
        if not items or saved['input_fingerprint_sha256'] != dc._stable_sha256(
                {'trial_id': trial, 'interventions': [asdict(i) for i in items]}):
            ctx.count('input_mismatch')
            continue
        output = saved['data']['output']
        if set(output) != {str(i) for i in range(len(items))} or any(f not in v for v in output.values() for f in fields):
            ctx.count('not_accepted')
            continue
        answer = dict(interventions=[{f: output[str(i)][f] for f in fields} for i in range(len(items))])
        yield example(ctx.task, 'ctgov', trial, dc.build_intervention_screening_messages(trial, items), '',
                      json.dumps(answer, ensure_ascii=False))


FACT_FIELDS = ('text', 'biomarker', 'tumor_type', 'histology', 'regimen', 'prevalence', 'denominator', 'evidence_level')


def iter_drug_synthesis(ctx):
    """The evidence synthesis of one drug or drug class whose evidence fit one request. Answer only."""
    from dataclasses import asdict
    import pandas as pd
    from matchminer_ai.config import load_default_preset
    from matchminer_ai.trials import drug_catalog as dc
    root = ctx.path('good_options') / 'catalog'
    limits = load_default_preset().good_option_catalog
    jobs = []
    for scope, directory, stage, key, limit in (
            ('drug', 'drug_evidence', 'synthesis', 'drug_id', limits['synthesis_chunk_max_tokens']),
            ('class', 'class_evidence', 'class_synthesis', 'class_id', limits['class_evidence_max_tokens'])):
        paths = _checkpoints(ctx, stage)
        frame = pd.concat([pd.read_parquet(ctx.local(p)) for p in sorted((root / directory).glob('*.parquet'))])
        evidence = {k: g for k, g in frame.groupby(key, sort=False)}
        jobs += [(scope, k, paths[k], evidence[k], int(limit) * 4) for k in sorted(set(paths) & set(evidence))]
    names = {}
    for scope, k, path, rows, limit in ctx.order(jobs):
        if not ctx.keeps(hashed_split(k)):
            continue
        saved = ctx.json(path)
        passages = [dc._evidence_from_record(r) for r in rows.to_dict('records')]
        chunks = dc.chunk_evidence(passages, character_limit=limit)
        if len(chunks) != 1:
            ctx.count('several_rounds')
            continue
        if scope == 'drug':
            if 'drug' not in names:
                names['drug'] = _checkpoints(ctx, 'research')
            drug = ctx.json(names['drug'][k])['data']['drug']
            drug = dc.DrugIdentity(**{**drug, 'aliases': tuple(drug['aliases'])})
            value = {'drug': asdict(drug), 'evidence': [p.to_record() for p in passages]}
        else:
            if 'class' not in names:
                table = pd.read_parquet(root / 'class_summaries.parquet', columns=['class_id', 'class_name'])
                names['class'] = dict(zip(table.class_id, table.class_name))
            drug = dc.DrugIdentity(drug_id=k, preferred_name=f"{names['class'][k]} (drug class)")
            value = {'class_id': k, 'class_name': names['class'][k], 'evidence': [p.to_record() for p in passages]}
        if saved['input_fingerprint_sha256'] != dc._stable_sha256(value):
            ctx.count('input_mismatch')
            continue
        numbers = {p.evidence_id: f'P{i}' for i, p in enumerate(chunks[0], 1)}
        answer = {}
        for category in dc._SYNTHESIS_CATEGORIES:
            answer[category] = [
                {**{f: fact[f] for f in FACT_FIELDS if fact.get(f)},
                 'support_ids': [numbers[s] for s in fact['support_ids'] if s in numbers]}
                for fact in saved['data']['facts'][category]]
        if not any(answer.values()):
            ctx.count('not_accepted')
            continue
        messages = dc.build_synthesis_delta_messages(drug, chunks[0], {c: [] for c in dc._SYNTHESIS_CATEGORIES})
        yield example(ctx.task, scope, k, messages, '', json.dumps(answer, ensure_ascii=False))


# --------------------------------------------------------------------------------------- structured extraction
def _normalized_notes(path, wanted):
    """{patient_id: its normalized notes} as the extraction stages read them."""
    from matchminer_ai.patients.extraction.notes import normalize_notes
    notes = _patient_notes(path, 'patient_id', wanted, ['patient_id', 'date', 'event_type', 'synthetic_note'])
    names = {'date': 'note_date', 'event_type': 'note_type', 'synthetic_note': 'note_text'}
    return {p: normalize_notes(g.rename(columns=names))[0] for p, g in notes.items()}


def document_answer(record, item_types):
    """A document record as the answer the model gave: its fields in schema order, a date the code filled in as ''."""
    answer = dict(document_type=record['document_type'], document_type_text=record['document_type_text'])
    for item_type in item_types:
        items = []
        for item in record['items'].get(item_type.key, []):
            value = dict(evidence=[dict(quote=e['quote']) for e in item['evidence']])
            if item_type.occurrence:
                value['relation'] = item['relation']
            for f in item_type.fields:
                value[f.name] = item[f.name]
                if f.kind == 'date':
                    value[f.name] = (item[f.name]['value'] or '') if item[f.name]['source'] == 'document_text' else ''
            if 'document' in item_type.linkable_levels:
                value['cancer_ids'] = item['cancer_ids']
            items.append(value)
        answer[item_type.key] = items
    return answer


def iter_extract_document(ctx):
    """One note's structured record, with the patient's known cancers for linking. Answer only."""
    from collections import defaultdict
    import pyarrow.parquet as pq
    from matchminer_ai.config import load_default_preset
    from matchminer_ai.patients.extraction import documents as d
    from matchminer_ai.patients.extraction.documents import digest
    root, name = ctx.path('extraction'), ctx.runs['extraction_name']
    manifest = ctx.json(root / name / 'manifest.json')['extraction']['document']
    (_, item_types, _, _, template, guide, guidance, _, _, _, contract) = d._resolve_settings(load_default_preset(), True)
    if contract != manifest['contract_sha256']:
        raise RuntimeError('the document records were made under another extraction contract')
    splits, _ = ctx.patient_splits()
    notes_path, _ = _summary_tables(ctx)
    checkpoints = root / f'.{name}.checkpoints' / 'document_records.jsonl'
    size, block = checkpoints.stat().st_size, 1 << 22
    patients = pq.read_table(ctx.local(root / name / 'patient_records.parquet'), columns=['patient_id', 'record_json'])
    known = {}
    for p, r in zip(patients.column(0).to_pylist(), patients.column(1).to_pylist()):
        if r and splits.get(p) == ctx.split:
            known[p] = r
    starts = ctx.order(range(0, size, block))
    with checkpoints.open('rb') as handle:
        for batch in _batches(starts, 24):  # the notes table is scanned once per batch of blocks
            entries = []
            for start in batch:
                handle.seek(start)
                lines = handle.read(block).split(b'\n')[1:-1]
                ctx.pacer(block)
                ctx.rng.shuffle(lines)
                for line in lines[:25 * ctx.per_group]:
                    entry = json.loads(line)
                    if entry['patient_id'] in known:
                        entries.append(entry)
            by_patient = defaultdict(list)
            for entry in entries:
                attempts = entry['attempts']
                if (entry['extraction_status'] != 'complete' or len(attempts) != 1
                        or attempts[0]['finish_reason'] != 'stop' or entry['contract_sha256'] != contract):
                    ctx.count('not_accepted')
                    continue
                by_patient[entry['patient_id']].append(entry)
            notes = _normalized_notes(notes_path, set(by_patient))
            made = []
            for pid, group in by_patient.items():
                rows = {r.note_id: r for r in notes[pid].itertuples(index=False)} if pid in notes else {}
                cancers = [dict(item_id=x['item_id'], primary_site=x.get('primary_site', ''), histology=x.get('histology', ''),
                                diagnosis_date=(x.get('diagnosis_date') or {}).get('value'))
                           for x in json.loads(known[pid]).get('items', {}).get('diagnoses', [])]
                context = d.linking_block(cancers)
                for entry in group:
                    r = rows.get(entry['note_id'])
                    if r is None or entry['input_sha256'] != digest([pid, r.note_date, r.note_type, r.note_text, context]):
                        ctx.count('input_mismatch')
                        continue
                    content = d._document_prompt(template, guide, guidance, context,
                                                 dict(note_date=r.note_date, note_type=r.note_type, text=r.note_text))
                    made.append(example(ctx.task, r.note_type or 'none', entry['note_id'],
                                        [dict(role='user', content=content)], '',
                                        json.dumps(document_answer(entry['record'], item_types), ensure_ascii=False)))
            ctx.rng.shuffle(made)
            yield from made


def patient_answer(state, item_types):
    """A one-part patient extraction state as the answer the model gave."""
    answer = {}
    for item_type in item_types:
        items = []
        for entry in state.get(item_type.key, []):
            fields = entry['fields']
            value = dict(item_id=entry['item_id'],
                         evidence=[dict(note=e['note_number'], quote=e['quote']) for e in entry['evidence']])
            if item_type.occurrence:
                value['status'] = fields['status']
            value.update({f.name: fields[f.name] for f in item_type.fields})
            if 'patient' in item_type.linkable_levels:
                value['cancer_ids'] = fields['cancer_ids']
            items.append(value)
        answer[item_type.key] = items
    return answer


def iter_extract_patient(ctx):
    """A patient's structured record from all their notes (records made in one part). Answer only."""
    from matchminer_ai.config import load_default_preset
    from matchminer_ai.patients.extraction import patient_records as pr
    from matchminer_ai.patients.extraction.common import fill
    from matchminer_ai.patients.extraction.documents import digest
    from matchminer_ai.patients.extraction.notes import patient_note_list, render_chunk
    root, name = ctx.path('extraction'), ctx.runs['extraction_name']
    manifest = ctx.json(root / name / 'manifest.json')['extraction']['patient']
    settings = pr._resolve_settings(load_default_preset())
    item_types, template, guide, guidance, contract = settings[1], settings[13], settings[14], settings[15], settings[-1]
    if contract != manifest['contract_sha256']:
        raise RuntimeError('the patient records were made under another extraction contract')
    splits, _ = ctx.patient_splits()
    notes_path, _ = _summary_tables(ctx)
    folder = root / f'.{name}.checkpoints' / 'patient_records'
    for wanted in _batches(ctx.order(p for p, s in sorted(splits.items()) if s == ctx.split), 1500):
        notes = _normalized_notes(notes_path, wanted)
        for pid in wanted:
            try:
                saved = ctx.json(folder / f'{digest(pid)[:32]}.json')
            except FileNotFoundError:
                ctx.count('missing')
                continue
            attempts = (saved['attempts'] or {}).get('0') or []
            if (saved['status'] != 'complete' or saved['chunk_count'] != 1 or len(attempts) != 1 or saved['dropped']
                    or attempts[0]['finish_reason'] != 'stop' or saved['contract_sha256'] != contract or pid not in notes):
                ctx.count('not_accepted')
                continue
            listed = patient_note_list(notes[pid])
            quoted = {e['note_id']: e['note_number'] for v in saved['state'].values() for i in v for e in i['evidence']}
            if any(n['note_id'] in quoted and quoted[n['note_id']] != n['note_number'] for n in listed) or not set(
                    quoted) <= {n['note_id'] for n in listed}:
                ctx.count('input_mismatch')
                continue
            content = fill(template, {
                'field_guide': guide, 'extension_guidance': f'\n{guidance}\n' if guidance else '',
                'record': pr.PatientState(item_types).render(), 'part': '1', 'parts': '1',
                'notes': render_chunk([{**n, 'offset': 0} for n in listed])})
            yield example(ctx.task, 'one_part', pid, [dict(role='user', content=content)], '',
                          json.dumps(patient_answer(saved['state'], item_types), ensure_ascii=False))


ADAPTERS = {
    'patient_summary': iter_patient_summary,
    'ctgov_screen': iter_ctgov, 'ctgov_list': iter_ctgov, 'ctgov_criteria': iter_ctgov, 'ctgov_merge': iter_ctgov,
    'ctgov_deboilerplate': iter_ctgov,
    'synthetic_protocol': iter_synthetic_protocol, 'patient_seeds': iter_patient_seeds,
    'patient_events': iter_patient_events, 'synthetic_note': iter_synthetic_note,
    'guideline': iter_guideline, 'workup_note': iter_workup_note, 'treatment_check': iter_treatment_check,
    'drug_screen': iter_drug_screen, 'drug_synthesis': iter_drug_synthesis,
    'extract_document': iter_extract_document, 'extract_patient': iter_extract_patient,
}
TASKS = tuple(ADAPTERS)


def prepare(task, cache):
    """Put the code that sent a task's requests first on ``sys.path`` (nothing when that is this checkout)."""
    if task in SNAPSHOTS:
        sys.path.insert(0, str(snapshot(SNAPSHOTS[task], cache)))
