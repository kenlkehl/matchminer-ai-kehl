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
import os
from pathlib import Path
import random
import threading
import time

from matchminer_ai.labeling.files import digest, read_jsonl, write_json, write_jsonl

BASE_MODEL = 'ksg-dfci/MatchEval-1226'
BASE_REVISION = '6de6f5ece6c2ef387f1076a80066d23335fd46f0'
LORA_LEAVES = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'in_proj', 'out_proj', 'w1', 'w2', 'w3')


def lora_targets(model):
    """The language model's linear projections (attention, short convolution, feed-forward) by full name: d1's own
    modules include non-linear ones with the same leaf names, which LoRA cannot wrap."""
    import torch
    return sorted(name for name, module in model.named_modules()
                  if isinstance(module, torch.nn.Linear) and '.language_model.' in f'.{name}.'
                  and name.rsplit('.', 1)[-1] in LORA_LEAVES)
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


class Collator:
    """Shuffles and packs a batch of note states into right-padded sequences and their answer slots."""

    def __init__(self, packer, prompt, *, max_length, seed):
        self.packer, self.prompt, self.max_length, self.seed = packer, prompt, max_length, seed
        self.readout = prompt.readout_ids(packer.tokenizer, prompt.Noul(''))
        self.pad = packer.tokenizer.pad_token_id or 0

    def sequences(self, state, names, questions, set_size):
        qs = [self.prompt.as_question(dict(type='noul', instructions=questions[n])) for n in names]
        packed = self.packer._sequences([(state, qs, [])], set_size=set_size)
        if set_size > 1 and any(len(s[2]) > self.max_length for s in packed):
            return self.sequences(state, names, questions, max(1, set_size // 2))
        return packed

    def __call__(self, rows):
        import torch
        from matchminer_ai.training.decision_model import ANSWERS

        ids, state_lens, groups, slot_rows, slot_positions, targets = [], [], [], [], [], []
        for row in rows:
            example = json.loads(row['example'])
            names = list(example['questions'])
            random.Random(f"{self.seed}-{row['epoch']}-{row['index']}").shuffle(names)
            for _, first, seq, state_len, question, ends, _ in self.sequences(
                    example['state'], names, example['questions'], self.packer.set_size):
                r = len(ids)
                ids.append(seq)
                state_lens.append(state_len)
                groups.append(question)
                for k, slots in enumerate(ends):
                    slot_rows.append(r)
                    slot_positions.append(slots[-1])
                    targets.append(ANSWERS.index(example['answers'][names[first + k]]))
        width = max(map(len, ids))
        batch = dict(input_ids=torch.tensor([s + [self.pad] * (width - len(s)) for s in ids]),
                     attention_mask=torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in ids]),
                     slot_rows=torch.tensor(slot_rows), slot_positions=torch.tensor(slot_positions),
                     targets=torch.tensor(targets))
        if state_lens[0] is not None:
            batch['state_len'] = torch.tensor(state_lens)
        if groups[0] is not None:
            batch['question'] = torch.tensor([g + [-1] * (width - len(g)) for g in groups])
        return batch


def train(args):
    import types

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer, Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint
    from matchminer_ai.matching.decision_model import check_decision_model, checkpoint_lfm3, model_identity
    from matchminer_ai.patients.workup_notes import prompts_digest
    from matchminer_ai.training.decision_model import (attend_in_autocast_dtype, d1_module, packer_for, readout_loss,
                                                       split_micro_batch)

    data = Path(args.data_dir)
    prepared = json.loads((data / 'prepared.json').read_text())
    if prepared['prompts_sha256'] != prompts_digest('decision_model'):
        raise ValueError('The note-by-note decision-model prompts changed since prepare; prepare again')
    if (prepared['base_model'], prepared['base_revision']) != (args.base_model, args.base_revision):
        raise ValueError('prepare counted tokens with another base model')
    rows = [r for r in read_jsonl(data / 'examples.jsonl') if r['split'] == 'train']
    if args.max_patients:
        # The first train patients in pairs.jsonl order, the order labeling asks them in, so smaller sets nest.
        order = [r['patient_id'] for r in read_jsonl(data / 'pairs.jsonl') if r['split'] == 'train']
        labeled = {r['patient_id'] for r in rows}
        keep = set([p for p in order if p in labeled][:args.max_patients])
        if len(keep) < args.max_patients:
            raise ValueError(f'Only {len(keep)} train patients have labels, not {args.max_patients}')
        rows = [r for r in rows if r['patient_id'] in keep]
    if args.max_examples:
        rows = random.Random(args.seed).sample(rows, min(args.max_examples, len(rows)))
    if not rows:
        raise ValueError('No training examples')
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.base_revision)
    with checkpoint_lfm3():
        # The base stays frozen, so it can sit in bfloat16 (its own dtype); the adapter trains in float32.
        model = AutoModel.from_pretrained(args.base_model, revision=args.base_revision, trust_remote_code=True,
                                          dtype=getattr(torch, args.base_dtype))
    device = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if torch.cuda.is_available() else 'cpu'
    if args.self_check != 'off':
        check_decision_model(model.to(device), model_identity({'model_name': args.base_model,
                                                               'revision': args.base_revision}), mode=args.self_check)
    attention = model.config.d1_attention
    model.config.use_cache = False
    attend_in_autocast_dtype(model)
    slots = d1_module(model, 'slots')
    packer = packer_for(model, tokenizer, attention)
    prompt = d1_module(model, 'prompt')

    def slot_forward(self, input_ids, attention_mask, slot_rows, slot_positions, state_len=None, question=None, **_):
        return slots.slot_logits(self, input_ids, attention_mask, slot_positions, state_len, question, slot_rows).codes

    model.forward = types.MethodType(slot_forward, model)
    lora = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      target_modules=lora_targets(model), bias='none')
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'LoRA rank {args.lora_rank}: {trainable:,} trainable parameters', flush=True)
    collator = Collator(packer, prompt, max_length=args.max_length, seed=args.seed)
    epochs = max(1, int(round(args.epochs)))
    lengths = [r['tokens'] for _ in range(epochs) for r in rows]
    dataset = Dataset.from_dict(dict(example=[json.dumps(r) for _ in range(epochs) for r in rows], length=lengths,
                                     index=[i for _ in range(epochs) for i in range(len(rows))],
                                     epoch=[e for e in range(epochs) for _ in rows]))
    budget = args.max_micro_batch_tokens or args.batch_size * args.max_length

    class SlotTrainer(Trainer):
        piece_weight = 1.0

        def _get_train_sampler(self, train_dataset=None):
            from transformers.trainer_pt_utils import LengthGroupedSampler
            return LengthGroupedSampler(self.args.train_batch_size * self.args.gradient_accumulation_steps,
                                        lengths=lengths)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            targets = inputs.pop('targets')
            logits = model(**inputs)
            loss = readout_loss(logits, targets, collator.readout) * self.piece_weight
            return (loss, logits) if return_outputs else loss

        def training_step(self, model, inputs, num_items_in_batch=None):
            import contextlib
            pieces = split_micro_batch(inputs, budget)
            if len(pieces) == 1:
                return super().training_step(model, inputs, num_items_in_batch)
            count = sum(int(p['targets'].numel()) for p in pieces)
            total = 0
            try:
                for i, piece in enumerate(pieces):
                    self.piece_weight = piece['targets'].numel() / count
                    last = i == len(pieces) - 1
                    with contextlib.nullcontext() if last or not hasattr(model, 'no_sync') else model.no_sync():
                        total = total + super().training_step(model, piece, num_items_in_batch)
            finally:
                self.piece_weight = 1.0
            return total

    output = Path(args.output_adapter).expanduser().resolve()
    work = Path(args.work_dir or output.with_name(output.name + '_training')).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    trainer = SlotTrainer(model=model, train_dataset=dataset, data_collator=collator, args=TrainingArguments(
        output_dir=str(work), learning_rate=args.learning_rate, num_train_epochs=1, max_steps=args.max_steps or -1,
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_steps=args.warmup, lr_scheduler_type='cosine', weight_decay=0.0, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs=dict(use_reentrant=False),
        train_sampling_strategy='group_by_length', length_column_name='length', remove_unused_columns=False,
        logging_steps=args.logging_steps, save_steps=args.save_steps, save_total_limit=2, report_to='none',
        seed=args.seed, dataloader_num_workers=args.loader_workers, ddp_find_unused_parameters=False,
        use_cpu=not torch.cuda.is_available()))  # the CPU only for smoke tests
    trainer.model_accepts_loss_kwargs = False
    trainer.train(resume_from_checkpoint=get_last_checkpoint(str(work)))
    if trainer.is_world_process_zero():
        save_adapter(model, output, args, prepared, len(rows), trainable)


def save_adapter(model, output, args, prepared, examples, trainable):
    from huggingface_hub import snapshot_download

    model.save_pretrained(str(output))
    base = Path(snapshot_download(args.base_model, revision=args.base_revision)) if not Path(args.base_model).is_dir() \
        else Path(args.base_model)
    if (base / 'LICENSE').exists():
        (output / 'LICENSE').write_bytes((base / 'LICENSE').read_bytes())
    contract = dict(base_model=args.base_model, base_revision=args.base_revision, task='note-by-note workup',
                    prompts_sha256=prepared['prompts_sha256'], labels=prepared['labels'], states=prepared['states'],
                    answers=prepared['answers'], trained_examples=examples, max_patients=args.max_patients,
                    trainable_parameters=trainable,
                    lora=dict(rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout,
                              targets=sorted(LORA_LEAVES)),
                    base_dtype=args.base_dtype, epochs=args.epochs, learning_rate=args.learning_rate,
                    batch_size_per_device=args.batch_size,
                    gradient_accumulation_steps=args.gradient_accumulation_steps, max_length=args.max_length,
                    seed=args.seed, loss=('cross-entropy of the yes/no readout at each answer slot only (as the '
                                          'decision model is read at inference)'),
                    polarity='yes = the note documents the workup step as done')
    contract['fingerprint'] = digest(contract)
    (output / 'adapter_contract.json').write_text(json.dumps(contract, indent=2) + '\n')
    (output / 'NOTICE.md').write_text(
        f"# Modification notice\n\nA LoRA adapter trained by MatchMiner-AI (`matchminer_ai.training.workup_notes`) on "
        f"[{args.base_model}](https://huggingface.co/{args.base_model}) at revision {args.base_revision}, itself a "
        "fine-tune of LiquidAI/d1-2B, for note-by-note workup review (does this note document a workup step as "
        "done?). Trained on synthetic notes with labels from an LLM. The LFM Open License v1.0 (`LICENSE`) applies, "
        "including its commercial-use limitation.\n\nResearch use only: its answers are screening signals for human "
        "review.\n")
    print(f'saved the adapter ({examples} states) to {output}', flush=True)


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #


def auroc(scores, labels):
    """Rank-based AUROC (ties averaged); None without both classes."""
    import pandas as pd
    s = pd.Series(scores, dtype=float)
    y = pd.Series(labels, dtype=int)
    pos, neg = int(y.sum()), int((1 - y).sum())
    if not pos or not neg:
        return None
    ranks = s.rank(method='average')
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def average_precision(scores, labels):
    pairs_ = sorted(zip(scores, labels), key=lambda t: -t[0])
    hits, total, out = 0, sum(labels), 0.0
    if not total:
        return None
    for k, (_, y) in enumerate(pairs_, 1):
        if y:
            hits += 1
            out += hits / k
    return out / total


def _metrics(scores, labels, cutoff):
    predicted = [s >= cutoff for s in scores]
    tp = sum(p and y for p, y in zip(predicted, labels))
    fp = sum(p and not y for p, y in zip(predicted, labels))
    fn = sum(not p and y for p, y in zip(predicted, labels))
    return dict(n=len(labels), positives=int(sum(labels)), auroc=auroc(scores, labels),
                average_precision=average_precision(scores, labels),
                agreement=sum(p == bool(y) for p, y in zip(predicted, labels)) / len(labels) if labels else None,
                precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None)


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
                  per_question=_metrics(frame.p_done.tolist(), frame.label.tolist(), cutoff),
                  per_patient_item=_metrics(per_item.p_done.tolist(), per_item.label.tolist(), cutoff),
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
    d.add_argument('--data-dir', required=True)
    d.add_argument('--output-adapter', required=True)
    d.add_argument('--work-dir')
    d.add_argument('--base-model', default=BASE_MODEL)
    d.add_argument('--base-revision', default=BASE_REVISION)
    d.add_argument('--self-check', choices=['error', 'warn', 'off'], default='error')
    d.add_argument('--base-dtype', choices=['bfloat16', 'float32'], default='bfloat16',
                   help='dtype of the frozen base model (the adapter trains in float32)')
    d.add_argument('--lora-rank', type=int, default=16)
    d.add_argument('--lora-alpha', type=int, default=32)
    d.add_argument('--lora-dropout', type=float, default=0.05)
    d.add_argument('--max-length', type=int, default=10000)
    d.add_argument('--epochs', type=float, default=1)
    d.add_argument('--max-steps', type=int)
    d.add_argument('--max-patients', type=int, help='Only the first N labeled train patients (a learning curve)')
    d.add_argument('--max-examples', type=int)
    d.add_argument('--batch-size', type=int, default=8)
    d.add_argument('--gradient-accumulation-steps', type=int, default=4)
    d.add_argument('--learning-rate', type=float, default=1e-4)
    d.add_argument('--warmup', type=float, default=0.03)
    d.add_argument('--logging-steps', type=int, default=25)
    d.add_argument('--save-steps', type=int, default=500)
    d.add_argument('--max-micro-batch-tokens', type=int)
    d.add_argument('--loader-workers', type=int, default=4)
    d.add_argument('--seed', type=int, default=42)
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
