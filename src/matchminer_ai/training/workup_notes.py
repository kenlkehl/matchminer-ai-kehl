#!/usr/bin/env python3
"""Labels and a LoRA adapter for note-by-note workup review (``patients.workup_notes``).

``python -m matchminer_ai.training.workup_notes pairs|label|prepare|train|evaluate``

- ``pairs``: a seeded sample of synthetic patients per split (``--patients train=N,validation=N,test=N``). Each
  patient's nearest guideline space by TrialSpace (cosine between the patient's cancer history summary and each
  space's cohort key criteria; no decision-model rerank) picks the workup items: the space's own first, then the other
  distinct items of its catalog (the same guideline summary, such as one PDQ summary), up to ``--max-items``
  (seeded), history-and-physical items left out. A catalog's spaces each list few items (NCI PDQ: two on average), so
  the catalog adds items about the patient's cancer that a note may or may not document. Writes ``pairs.jsonl``, the
  patients' notes (``notes.parquet``: patient_id, note_text, note_date, note_type) and ``pairs.json``.
- ``label``: the package's own LLM note path (``answer_note_questions_with_llm``: its prompt, answer schema,
  validation and retries) for every item and note unit of every pair, on the endpoints given (a server registry,
  ``--servers-file``, or ``--endpoint``). Each settled answer is appended to ``labels.jsonl`` with the model's
  reasoning; a rerun asks only the questions without a parsed answer. ``--limit-patients`` per split for a pilot.
- ``prepare``: ``examples.jsonl``, one row per note unit with a labeled answer for each of its items: the state and
  questions rendered with ``patients.workup_notes.note_state`` / ``note_question`` (the decision model's own text),
  the answers (yes = the note documents the step as done), the split and token counts. Units whose state with one
  question exceeds ``--max-length`` tokens are dropped and counted.
- ``train``: a LoRA adapter (peft) on the decision model (default the published MatchEval-1226, so the match
  families it learned stay in its weights) on the train split's examples, with the decision-model training's own
  packing and loss (``training.decision_model``: questions packed after the state as the model serves them, the
  yes/no readout's cross-entropy at each answer slot only). Only the adapter trains (the language model's attention,
  convolution and feed-forward projections); it is saved with ``adapter_contract.json`` (its fingerprint), the base's
  LICENSE and a modification notice. ``patients.workup_notes`` loads it with ``workup_note_decision_model.adapter``.
  ``--max-patients N`` trains on the first N labeled train patients (labeling's order), for a learning curve.
- ``evaluate``: the decision model (with or without an adapter) on a split's labeled units: per question and per
  patient item (the highest P(done) over the notes against any note labeled yes) AUROC, average precision and
  agreement at the cutoff; writes ``metrics_<tag>.json`` and ``scores_<tag>.parquet``.

Synthetic data only: the notes and summaries come from the synthetic run, and the labels from an LLM.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import threading
import time

from matchminer_ai.labeling.files import digest, read_jsonl, write_json, write_jsonl

from matchminer_ai.training.decision_lora import (BASE_MODEL, BASE_REVISION, add_train_arguments, binary_metrics,
                                              train_adapter)


SPLITS = ('train', 'validation', 'test')
BLOCK_UNITS = 64  # note units per block of the label run's sending order (see label)


def _units_by_patient(notes, settings):
    """{patient_id: [NoteUnit]} with the package's note numbering and splitting."""
    from matchminer_ai.patients.workup_decision import _note_rows
    from matchminer_ai.patients.workup_notes import note_units

    out = {}
    for pid, frame in notes.groupby('patient_id', sort=False):
        out[str(pid)] = note_units(_note_rows(frame.drop(columns='patient_id')), int(settings['max_note_chars']),
                                   int(settings['note_overlap_chars']))
    return out


def _unit_key(unit):
    return f"{unit.note['note_number']}.{unit.part or 0}"


# --------------------------------------------------------------------------- #
# pairs
# --------------------------------------------------------------------------- #


def _parse_counts(text):
    counts = {}
    for part in text.split(','):
        split, _, n = part.partition('=')
        if split.strip() not in SPLITS or not n.strip().isdigit():
            raise SystemExit(f'--patients takes train=N,validation=N,test=N, not {text!r}')
        counts[split.strip()] = int(n)
    return counts


def pairs(args):
    import numpy as np
    import pandas as pd
    import pyarrow.dataset as ds
    from matchminer_ai import load_default_preset
    from matchminer_ai.embedding import embed_for_matching
    from matchminer_ai.patients.workup import is_history_and_physical
    from matchminer_ai.population.concordance import catalog_paths
    from matchminer_ai.trials import load_guideline_catalog

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts = _parse_counts(args.patients)
    summaries = pd.read_parquet(args.summaries, columns=['patient_id', 'patient_summary', 'split'])
    rng = random.Random(args.seed)
    chosen = []
    for split, n in counts.items():
        ids = sorted(summaries.patient_id[summaries.split == split].astype(str).unique())
        chosen += [(pid, split) for pid in rng.sample(ids, min(n, len(ids)))]
    patients = summaries.drop_duplicates('patient_id').set_index('patient_id').loc[[p for p, _ in chosen]]
    spaces = load_guideline_catalog(catalog_paths(args.catalogs)).reset_index(drop=True)
    config = load_default_preset()
    config.embedding['device'] = args.device
    print(f'embedding {len(patients)} summaries and {len(spaces)} spaces with TrialSpace on {args.device}', flush=True)
    pv = embed_for_matching(pd.DataFrame({'patient_id': patients.index,
                                          'cancer_history_summary': patients.patient_summary.values}),
                            entity_type='patient', config=config)
    sv = embed_for_matching(spaces[['space_trial_id', 'cohort_key_criteria']], entity_type='trial', config=config)
    P = np.asarray(pv.embedding.tolist(), dtype=np.float32)
    S = np.asarray(sv.embedding.tolist(), dtype=np.float32)
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    sims = P @ S.T
    order = {sid: i for i, sid in enumerate(sv.space_trial_id if 'space_trial_id' in sv else sv.trial_id)}
    spaces = spaces.assign(_vector=spaces.space_trial_id.map(order))

    def clean(items):
        return [{'name': str(i['name']).strip(), 'conditions': str(i.get('conditions') or '').strip()}
                for i in items or [] if str(i.get('name') or '').strip() and not is_history_and_physical(i)]

    by_catalog = defaultdict(list)  # the catalog's distinct items, in space order
    for row in spaces.itertuples():
        seen = {i['name'].lower() for i in by_catalog[row.trial_id]}
        for item in clean(row.diagnostic_workup):
            if item['name'].lower() not in seen:
                by_catalog[row.trial_id].append(item)
                seen.add(item['name'].lower())
    rows, empty = [], 0
    columns = spaces.set_index('_vector')
    for (pid, split), sim in zip(chosen, sims):
        best = int(np.argmax(sim))
        space = columns.loc[best]
        own = clean(space.diagnostic_workup)
        names = {i['name'].lower() for i in own}
        rest = [i for i in by_catalog[space.trial_id] if i['name'].lower() not in names]
        random.Random(f'{args.seed}-{pid}').shuffle(rest)
        items = (own + rest)[:args.max_items]
        if not items:
            empty += 1
            continue
        rows.append(dict(patient_id=pid, split=split, space_trial_id=space.space_trial_id, space_name=space['name'],
                         catalog=space.trial_id, similarity=round(float(sim[best]), 4), own_items=len(own[:args.max_items]),
                         items=items))
    write_jsonl(out / 'pairs.jsonl', rows)
    wanted = [r['patient_id'] for r in rows]
    print(f'reading the notes of {len(wanted)} patients', flush=True)
    table = ds.dataset(args.notes, format='parquet').to_table(
        columns=['patient_id', 'synthetic_note', 'date', 'event_type'], filter=ds.field('patient_id').isin(wanted))
    notes = table.to_pandas().rename(columns={'synthetic_note': 'note_text', 'date': 'note_date',
                                              'event_type': 'note_type'})
    notes = notes[notes.note_text.fillna('').str.strip().ne('')]
    notes.to_parquet(out / 'notes.parquet', index=False)
    manifest = dict(summaries=str(Path(args.summaries).resolve()), notes=str(Path(args.notes).resolve()),
                    catalogs=str(Path(args.catalogs).resolve()), seed=args.seed, max_items=args.max_items,
                    requested=counts, pairs={s: sum(r['split'] == s for r in rows) for s in SPLITS},
                    patients_without_items=empty, note_rows=len(notes),
                    items=sum(len(r['items']) for r in rows), catalogs_used=len({r['catalog'] for r in rows}),
                    retrieval='TrialSpace cosine, nearest space (no rerank)', pairs_sha256=digest(rows))
    write_json(out / 'pairs.json', manifest)
    print(json.dumps(manifest, indent=1), flush=True)


# --------------------------------------------------------------------------- #
# labels
# --------------------------------------------------------------------------- #


def _label_config(args, out):
    from matchminer_ai import load_default_preset
    from matchminer_ai.patients.workup_notes import LLM_SECTION

    config = load_default_preset()
    config.model_metadata_cache_dir = str(out / 'model_metadata')
    remote = dict(enabled=True, provider='openai', request_timeout=args.request_timeout)
    # A fixed ceiling per server (the registry's upstream_concurrency, re-read live, or --max-in-flight), unless
    # --adaptive: the adaptive limiter starts at 32 and grows one step per 32 answers, slow for long answers.
    remote['adaptive_concurrency'] = {**dict(config.remote.get('adaptive_concurrency') or {}),
                                      'enabled': bool(args.adaptive)}
    if args.servers_file:
        remote.update(server_urls=[], server_urls_file=str(Path(args.servers_file).resolve()), use_endpoint_pool=True)
    else:
        remote.update(server_urls=list(args.endpoint))
    config.remote.update(remote)
    section = config.raw[LLM_SECTION]
    section['remote']['model_name'] = args.model
    section['max_concurrent_requests'] = args.max_in_flight
    section['reasoning_effort'] = args.reasoning_effort
    # A looping answer stops here and is asked again (a typical answer is a few hundred tokens).
    section['remote']['request_params']['max_tokens'] = args.max_tokens
    return config


def label(args):
    import pandas as pd
    from matchminer_ai.patients.workup_notes import (LLM_SECTION, answer_note_questions_with_llm, prompts_digest,
                                                     workup_note_llm_settings)

    out = Path(args.data_dir)
    rows = read_jsonl(out / 'pairs.jsonl')
    if args.splits:
        rows = [r for r in rows if r['split'] in args.splits.split(',')]
    if args.limit_patients:
        kept = Counter()
        rows = [r for r in rows if (kept.update([r['split']]) or kept[r['split']] <= args.limit_patients)]
    config = _label_config(args, out)
    settings = workup_note_llm_settings(config)
    notes = pd.read_parquet(out / 'notes.parquet')
    notes = notes[notes.patient_id.isin({r['patient_id'] for r in rows})]
    units = _units_by_patient(notes, settings)
    path = out / 'labels.jsonl'
    done = set()
    if path.exists():
        for line in read_jsonl(path):
            if line.get('done') in ('yes', 'no'):
                done.add((line['patient_id'], line['unit'], line['item_index']))
    # Each prompt starts with its note, so the server can reuse a note's prefix for its other items: in blocks of
    # BLOCK_UNITS note units, every unit's first item, then every unit's second item, and so on, so a note's later
    # items arrive after its first request was read (sent together, none would find it cached).
    pending = [(row, unit) for row in rows for unit in units.get(row['patient_id'], [])]
    questions, keys = [], []
    for start in range(0, len(pending), BLOCK_UNITS):
        block = pending[start:start + BLOCK_UNITS]
        for i in range(max(len(row['items']) for row, _ in block)):
            for row, unit in block:
                key = (row['patient_id'], _unit_key(unit), i)
                if i < len(row['items']) and key not in done:
                    questions.append((row['items'][i], unit))
                    keys.append(key)
    print(f'{len(rows)} patients, {sum(len(units.get(r["patient_id"], [])) for r in rows)} note units, '
          f'{len(questions)} questions to ask ({len(done)} answered before)', flush=True)
    write_json(out / 'labels.json', dict(model=args.model, reasoning_effort=args.reasoning_effort,
                                         max_tokens=args.max_tokens,
                                         prompts_sha256=prompts_digest('llm'), section=LLM_SECTION,
                                         max_note_chars=settings['max_note_chars'],
                                         note_overlap_chars=settings['note_overlap_chars']))
    lock, started, counts = threading.Lock(), time.time(), Counter()
    handle = path.open('a')

    def on_answer(index, answer):
        pid, unit, item = keys[index]
        line = dict(patient_id=pid, unit=unit, item_index=item, done=answer['done'],
                    explanation=answer['explanation'], parse_status=answer['parse_status'],
                    attempts=answer['attempts'], finish_reason=answer['finish_reason'],
                    reasoning=answer['reasoning_text'])
        with lock:
            handle.write(json.dumps(line) + '\n')
            handle.flush()
            counts[answer['done'] or 'failed'] += 1

    def progress(settled, total):
        rate = settled / max(1.0, time.time() - started) * 3600
        print(f'{time.strftime("%H:%M:%S")} {settled}/{total} answered ({dict(counts)}), {rate:,.0f}/hour',
              flush=True)

    try:
        for start in range(0, len(questions), args.chunk):
            answer_note_questions_with_llm(questions[start:start + args.chunk], config=config,
                                           progress_callback=lambda s, t, o=start: progress(o + s, len(questions)),
                                           on_answer=lambda i, a, o=start: on_answer(o + i, a))
    finally:
        handle.close()
    print(f'done: {dict(counts)}', flush=True)


# --------------------------------------------------------------------------- #
# examples
# --------------------------------------------------------------------------- #


def _labels(path):
    """{(patient_id, unit, item_index): yes|no}, the last parsed answer of each question."""
    out = {}
    for line in read_jsonl(path):
        if line.get('done') in ('yes', 'no'):
            out[(line['patient_id'], line['unit'], int(line['item_index']))] = line['done']
    return out


def prepare(args):
    import pandas as pd
    from transformers import AutoTokenizer
    from matchminer_ai.patients.workup_notes import (DECISION_DEFAULTS, note_question, note_state, prompts_digest)

    data = Path(args.data_dir)
    rows = {r['patient_id']: r for r in read_jsonl(data / 'pairs.jsonl')}
    labels = _labels(data / 'labels.jsonl')
    notes = pd.read_parquet(data / 'notes.parquet')
    notes = notes[notes.patient_id.isin(rows)]
    units = _units_by_patient(notes, DECISION_DEFAULTS)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.base_revision)

    def n(text):
        return len(tokenizer(text, add_special_tokens=False)['input_ids'])

    question_tokens = {}
    examples, dropped, answers = [], Counter(), Counter()
    for pid, row in rows.items():
        for unit in units.get(pid, []):
            key = _unit_key(unit)
            got = {i: labels[(pid, key, i)] for i in range(len(row['items'])) if (pid, key, i) in labels}
            if not got:
                continue
            state = note_state(unit)
            questions = {f'done_{i}': note_question(row['items'][i]) for i in got}
            for text in questions.values():
                if text not in question_tokens:
                    question_tokens[text] = n(text) + 16
            state_tokens = n(state)
            q = [question_tokens[t] for t in questions.values()]
            if state_tokens + max(q) > args.max_length - 64:
                dropped[row['split']] += 1
                continue
            for i, value in got.items():
                answers[(row['split'], value)] += 1
            examples.append(dict(patient_id=pid, split=row['split'], unit=key, state=state, questions=questions,
                                 answers={f'done_{i}': v for i, v in got.items()}, tokens=state_tokens + sum(q)))
    write_jsonl(data / 'examples.jsonl', examples)
    manifest = dict(base_model=args.base_model, base_revision=args.base_revision, max_length=args.max_length,
                    prompts_sha256=prompts_digest('decision_model'), labels=len(labels),
                    states={s: sum(e['split'] == s for e in examples) for s in SPLITS},
                    answers={f'{s}:{v}': c for (s, v), c in sorted(answers.items())},
                    dropped_over_max_length=dict(dropped),
                    tokens=dict(total=sum(e['tokens'] for e in examples), max=max((e['tokens'] for e in examples),
                                                                                  default=0)))
    write_json(data / 'prepared.json', manifest)
    print(json.dumps(manifest, indent=1), flush=True)


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #


def train(args):
    from matchminer_ai.patients.workup_notes import prompts_digest

    data = Path(args.data_dir)
    prepared = json.loads((data / 'prepared.json').read_text())
    if prepared['prompts_sha256'] != prompts_digest('decision_model'):
        raise ValueError('The note-by-note decision-model prompts changed since prepare; prepare again')
    rows = [r for r in read_jsonl(data / 'examples.jsonl') if r['split'] == 'train']
    if args.max_patients:
        # The first train patients in pairs.jsonl order, the order labeling asks them in, so smaller sets nest.
        order = [r['patient_id'] for r in read_jsonl(data / 'pairs.jsonl') if r['split'] == 'train']
        labeled = {r['patient_id'] for r in rows}
        keep = set([p for p in order if p in labeled][:args.max_patients])
        if len(keep) < args.max_patients:
            raise ValueError(f'Only {len(keep)} train patients have labels, not {args.max_patients}')
        rows = [r for r in rows if r['patient_id'] in keep]
    notice = (
        f"# Modification notice\n\nA LoRA adapter trained by MatchMiner-AI (`matchminer_ai.training.workup_notes`) on "
        f"[{args.base_model}](https://huggingface.co/{args.base_model}) at revision {args.base_revision}, itself a "
        "fine-tune of LiquidAI/d1-2B, for note-by-note workup review (does this note document a workup step as "
        "done?). Trained on synthetic notes with labels from an LLM. The LFM Open License v1.0 (`LICENSE`) applies, "
        "including its commercial-use limitation.\n\nResearch use only: its answers are screening signals for human "
        "review.\n")
    train_adapter(args, rows, prepared, notice=notice,
                  contract_extra=dict(task='note-by-note workup', max_patients=args.max_patients,
                                      polarity='yes = the note documents the workup step as done'))


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #


def evaluate(args):
    import pandas as pd
    from matchminer_ai import load_default_preset
    from matchminer_ai.patients.workup_notes import (DECISION_SECTION, answer_note_questions_with_decision_model,
                                                     workup_note_decision_settings)

    data = Path(args.data_dir)
    examples = [e for e in read_jsonl(data / 'examples.jsonl') if e['split'] == args.split]
    if args.limit:
        examples = random.Random(args.seed).sample(examples, min(args.limit, len(examples)))
    rows = {r['patient_id']: r for r in read_jsonl(data / 'pairs.jsonl')}
    config = load_default_preset()
    section = config.raw[DECISION_SECTION]
    section.update(model_name=args.model, revision=args.revision, adapter=args.adapter, device=args.device,
                   batch_size=args.batch_size, token_budget=args.token_budget)
    settings = workup_note_decision_settings(config)
    notes = pd.read_parquet(data / 'notes.parquet')
    notes = notes[notes.patient_id.isin({e['patient_id'] for e in examples})]
    units = {pid: {_unit_key(u): u for u in us} for pid, us in _units_by_patient(notes, settings).items()}
    requests, owners = [], []
    for e in examples:
        items = rows[e['patient_id']]['items']
        index = [int(name.split('_')[1]) for name in e['answers']]
        requests.append((units[e['patient_id']][e['unit']], [items[i] for i in index]))
        owners.append((e, index))
    started = time.time()
    scores, metadata = answer_note_questions_with_decision_model(
        requests, config=config, progress_callback=lambda d, t: print(f'{d}/{t} states', flush=True) if d % 640 == 0
        or d == t else None)
    records = []
    for (e, index), ps in zip(owners, scores):
        for i, p in zip(index, ps):
            records.append(dict(patient_id=e['patient_id'], unit=e['unit'], note=int(e['unit'].split('.')[0]),
                                item_index=i, p_done=p, label=int(e['answers'][f'done_{i}'] == 'yes')))
    frame = pd.DataFrame(records)
    cutoff = settings['cutoffs']['done']
    per_item = frame.groupby(['patient_id', 'item_index']).agg(p_done=('p_done', 'max'), label=('label', 'max'))
    result = dict(tag=args.tag, split=args.split, model=args.model, revision=args.revision, adapter=args.adapter,
                  cutoff=cutoff, seconds=round(time.time() - started, 1), states=len(requests),
                  per_question=binary_metrics(frame.p_done.tolist(), frame.label.tolist(), cutoff),
                  per_patient_item=binary_metrics(per_item.p_done.tolist(), per_item.label.tolist(), cutoff),
                  model_metadata={k: v for k, v in metadata.items() if k != 'self_check'})
    frame.to_parquet(data / f'scores_{args.tag}.parquet', index=False)
    write_json(data / f'metrics_{args.tag}.json', result)
    print(json.dumps(result, indent=1), flush=True)


# --------------------------------------------------------------------------- #
# command line
# --------------------------------------------------------------------------- #


def parser():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('pairs')
    a.add_argument('--summaries', required=True, help='Synthetic patient summaries (patient_id, patient_summary, split)')
    a.add_argument('--notes', required=True, help='Synthetic notes (patient_id, synthetic_note, date, event_type)')
    a.add_argument('--catalogs', required=True, help='A guideline catalog root (such as the NCI PDQ catalogs)')
    a.add_argument('--patients', default='train=3000,validation=200,test=200')
    a.add_argument('--max-items', type=int, default=12)
    a.add_argument('--device', default='cpu', help='TrialSpace device')
    a.add_argument('--seed', type=int, default=23)
    a.add_argument('--output-dir', required=True)
    b = sub.add_parser('label')
    b.add_argument('--data-dir', required=True)
    b.add_argument('--servers-file', help='A server registry (servers.json: url, model, upstream_concurrency)')
    b.add_argument('--endpoint', action='append', default=[], help='An OpenAI-compatible /v1 URL (repeatable)')
    b.add_argument('--model', default='nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4')
    b.add_argument('--reasoning-effort', default='high')
    b.add_argument('--max-in-flight', type=int, default=64)
    b.add_argument('--max-tokens', type=int, default=4096, help='Output budget per answer, reasoning included')
    b.add_argument('--request-timeout', type=int, default=3600)
    b.add_argument('--adaptive', action='store_true', help='Adaptive concurrency below the ceiling')
    b.add_argument('--chunk', type=int, default=20000, help='Questions per queue (each queue drains before the next)')
    b.add_argument('--splits', help='Comma-separated splits to label (default all)')
    b.add_argument('--limit-patients', type=int, help='At most this many patients per split (a pilot)')
    c = sub.add_parser('prepare')
    c.add_argument('--data-dir', required=True)
    c.add_argument('--base-model', default=BASE_MODEL)
    c.add_argument('--base-revision', default=BASE_REVISION)
    c.add_argument('--max-length', type=int, default=10000)
    d = sub.add_parser('train')
    add_train_arguments(d)
    d.add_argument('--max-patients', type=int, help='Only the first N labeled train patients (a learning curve)')
    e = sub.add_parser('evaluate')
    e.add_argument('--data-dir', required=True)
    e.add_argument('--tag', required=True)
    e.add_argument('--split', default='validation', choices=SPLITS)
    e.add_argument('--model', default=BASE_MODEL)
    e.add_argument('--revision', default=BASE_REVISION)
    e.add_argument('--adapter')
    e.add_argument('--device', default='auto')
    e.add_argument('--batch-size', type=int, default=32)
    e.add_argument('--token-budget', type=int, default=16384, help='Padded tokens per forward pass')
    e.add_argument('--limit', type=int, help='A seeded sample of this many states')
    e.add_argument('--seed', type=int, default=42)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == 'label' and not (args.servers_file or args.endpoint):
        raise SystemExit('label needs --servers-file or --endpoint')
    {'pairs': pairs, 'label': label, 'prepare': prepare, 'train': train, 'evaluate': evaluate}[args.command](args)


if __name__ == '__main__':
    main()
