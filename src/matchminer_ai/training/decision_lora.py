"""LoRA adapters on the decision model, shared by the adapter trainings (``training.workup_notes``,
``training.trial_tags``).

An adapter trains on ``examples.jsonl`` rows: ``state``, ``questions`` (``{name: question text}``), ``answers``
(``{name: "yes" | "no"}``), ``tokens`` (the state and its questions, for length-grouped batches) and ``split``.
``answers`` may leave questions out: those are still asked, with no loss. Questions answered together see each other,
so the questions asked must not depend on the answers (asking only the ones a label settles leaks the label). The
decision-model training's own packing and loss apply (``training.decision_model``: questions packed after the state
as the model serves them, the yes/no readout's cross-entropy at each answer slot only), and only the adapter trains
(the language model's attention, convolution and feed-forward projections). The adapter is saved with
``adapter_contract.json`` (its fingerprint), the base's LICENSE and a modification notice.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import random

from matchminer_ai.labeling.files import digest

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


class Collator:
    """Shuffles and packs a batch of states into right-padded sequences and their answer slots."""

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
                labeled = [(k, example['answers'][names[first + k]]) for k in range(len(ends))
                           if names[first + k] in example['answers']]
                if not labeled:  # asked for no loss: a sequence without labeled questions adds nothing
                    continue
                r = len(ids)
                ids.append(seq)
                state_lens.append(state_len)
                groups.append(question)
                for k, answer in labeled:
                    slot_rows.append(r)
                    slot_positions.append(ends[k][-1])
                    targets.append(ANSWERS.index(answer))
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


def train_adapter(args, rows, prepared, *, contract_extra, notice):
    """Train a LoRA adapter on ``rows`` (examples) and save it to ``args.output_adapter``.

    ``args`` carries the train options (``add_train_arguments``); ``prepared`` is the data's ``prepared.json``
    (labels, states, answers, prompts_sha256); ``contract_extra`` adds the task's own fields to the contract (task,
    polarity, ...); ``notice`` is the modification notice's text (``NOTICE.md``)."""
    import types

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer, Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint
    from matchminer_ai.matching.decision_model import check_decision_model, checkpoint_lfm3, model_identity
    from matchminer_ai.training.decision_model import (attend_in_autocast_dtype, d1_module, packer_for, readout_loss,
                                                       split_micro_batch)

    if (prepared['base_model'], prepared['base_revision']) != (args.base_model, args.base_revision):
        raise ValueError('prepare counted tokens with another base model')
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
        save_adapter(model, output, args, prepared, len(rows), trainable, contract_extra=contract_extra, notice=notice)


def save_adapter(model, output, args, prepared, examples, trainable, *, contract_extra, notice):
    from huggingface_hub import snapshot_download

    model.save_pretrained(str(output))
    base = Path(snapshot_download(args.base_model, revision=args.base_revision)) if not Path(args.base_model).is_dir() \
        else Path(args.base_model)
    if (base / 'LICENSE').exists():
        (output / 'LICENSE').write_bytes((base / 'LICENSE').read_bytes())
    extra = dict(contract_extra)
    polarity = extra.pop('polarity')
    contract = dict(base_model=args.base_model, base_revision=args.base_revision, task=extra.pop('task'),
                    prompts_sha256=prepared['prompts_sha256'], labels=prepared['labels'], states=prepared['states'],
                    answers=prepared['answers'], trained_examples=examples, **extra,
                    trainable_parameters=trainable,
                    lora=dict(rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout,
                              targets=sorted(LORA_LEAVES)),
                    base_dtype=args.base_dtype, epochs=args.epochs, learning_rate=args.learning_rate,
                    batch_size_per_device=args.batch_size,
                    gradient_accumulation_steps=args.gradient_accumulation_steps, max_length=args.max_length,
                    seed=args.seed, loss=('cross-entropy of the yes/no readout at each answer slot only (as the '
                                          'decision model is read at inference)'),
                    polarity=polarity)
    contract['fingerprint'] = digest(contract)
    (output / 'adapter_contract.json').write_text(json.dumps(contract, indent=2) + '\n')
    (output / 'NOTICE.md').write_text(notice)
    print(f'saved the adapter ({examples} states) to {output}', flush=True)


def add_train_arguments(d):
    """The train options every adapter training takes."""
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


# --------------------------------------------------------------------------- #
# metrics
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


def binary_metrics(scores, labels, cutoff):
    predicted = [s >= cutoff for s in scores]
    tp = sum(p and y for p, y in zip(predicted, labels))
    fp = sum(p and not y for p, y in zip(predicted, labels))
    fn = sum(not p and y for p, y in zip(predicted, labels))
    return dict(n=len(labels), positives=int(sum(labels)), auroc=auroc(scores, labels),
                average_precision=average_precision(scores, labels),
                agreement=sum(p == bool(y) for p, y in zip(predicted, labels)) / len(labels) if labels else None,
                precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None)

