#!/usr/bin/env python3
"""Evaluate OncoReasoning against the teacher on examples it was not trained on (user, 2026-11-16).

The evaluation set is ``build_data.py --split test --save-text``: the same verified adapters on the held-out patients,
trials, PDQ summaries and drugs. Every metric compares the student with the teacher's accepted answer, so they measure
agreement with the teacher on synthetic and public data, not clinical accuracy.

    generate  each example's prompt -> the student's completion, with vLLM (default) or, one process per GPU,
              transformers (LFM3, which vLLM does not serve). Sampling defaults to the teacher's: temperature 1, top-p 0.95
    score     parse student and teacher answers per task; write report.json

Per task: ``finished`` (the completion closed its reasoning and ended), ``valid`` (the answer parses as that task's
answer), ``agree`` (the decision fields equal the teacher's: screen yes/no; merge groups; both per-line tags; the five
match answers, all five and the 0-6 score; boilerplate excluded; per-criterion yes/no; workup done; the treatment
options matched; each intervention's disposition and role; a summary's new treatment call), ``agree_count`` (cohorts,
extracted items), ``token_f1`` (bag-of-words F1 with the teacher's answer, for tasks whose answer is text), and
lengths. ``looped`` (it repeats itself, ``loops.py``) and ``ran_long`` (it reached the length limit with new text).
With vLLM an output is stopped once it loops, and ``--retries N`` generates a failed one again (``retried``;
``mean_generated_tokens`` includes the discarded attempts). The lengths and rates otherwise describe the last attempt.
Synthetic protocols, patients and notes are open-ended writing: only whether they finish is scored.

    python -m matchminer_ai.training.oncoreasoning.evaluate generate --eval-data EVAL --model MODEL --output OUT
    python -m matchminer_ai.training.oncoreasoning.evaluate score --eval-data EVAL --output OUT
"""
import argparse
import collections
import json
import os
from pathlib import Path
import re

from matchminer_ai.training.oncoreasoning import chat_formats, loops

FREE_TEXT = ('synthetic_protocol', 'patient_seeds', 'patient_events', 'synthetic_note')
MATCH = ('reasonableness', 'cancer_type', 'burden', 'treatment_history', 'biomarker')


def load_eval(eval_dirs):
    rows = []
    for d in eval_dirs:
        for path in sorted(Path(d).glob('parts/*/examples.jsonl')):
            rows.extend(json.loads(line) for line in path.open())
    return rows


def finished_ids(path):
    return {(o['task'], o['id']) for o in map(json.loads, path.open())} if path.exists() else set()


def usable(kind, task, completion):
    """The completion closed its reasoning and its answer parses. It never looks at the teacher's answer."""
    _, answer, closed = chat_formats.split(kind, completion)
    try:
        decision(task, answer)
    except (ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError):
        return False
    return closed


def run_requests(engine, requests, accept, retries=0):
    """Generate every ``(key, prompt_ids, make_params)`` and yield ``(key, attempts)`` as each finishes.

    An output is stopped as soon as it ends in an exact loop. One that looped, reached its limit or fails
    ``accept(key, text)`` is generated again, at most ``retries`` times; the last attempt is the output."""
    state = {}

    def start(key, ids, make, attempts):
        rid = f'{key}-{len(attempts)}'
        state[rid] = dict(key=key, ids=ids, make=make, attempts=attempts, tokens=[], text=[], checked=0)
        engine.add_request(rid, dict(prompt_token_ids=ids), make(len(attempts)))

    for key, ids, make in requests:
        start(key, ids, make, [])
    while state:
        for result in engine.step():
            s = state.get(result.request_id)
            if s is None:  # stopped, with a last piece still on its way
                continue
            o = result.outputs[0]
            s['tokens'].extend(o.token_ids)
            s['text'].append(o.text)
            reason = o.finish_reason if result.finished else None
            if reason is None:
                if len(s['tokens']) - s['checked'] < loops.CHECK_EVERY:
                    continue
                s['checked'] = len(s['tokens'])
                if not loops.looping_now(s['tokens']):
                    continue
                engine.abort_request([result.request_id])
                reason = 'loop'
            del state[result.request_id]
            text = ''.join(s['text'])
            rejected = {'stop': None if accept(s['key'], text) else 'unusable', 'length': 'length'}.get(reason, reason)
            attempts = s['attempts'] + [dict(text=text, tokens=s['tokens'], ended=reason == 'stop', rejected=rejected)]
            if rejected and len(attempts) <= retries:
                start(s['key'], s['ids'], s['make'], attempts)
            else:
                yield s['key'], attempts


def generate_vllm(rows, args):
    """Every row through one vLLM engine on the visible GPU(s); a rerun continues where it stopped."""
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    path = args.output / 'outputs-0.jsonl'
    done = finished_ids(path)
    rows = [r for r in rows if (r['task'], r['id']) not in done]
    llm = LLM(args.model, revision=args.revision, max_model_len=args.context, seed=args.seed,
              gpu_memory_utilization=args.gpu_memory_utilization, dtype='bfloat16')  # checkpoints are stored in fp32
    tok = llm.get_tokenizer()
    kind = chat_formats.name(tok)
    end = chat_formats.end_token(kind)

    def request(i, r):
        ids = tok(r['prompt'], add_special_tokens=False)['input_ids']
        limit = min(args.max_new_tokens, args.context - len(ids) - 1,
                    r.get('max_new_tokens') or int(args.length_factor * r['completion_tokens']) + 4096)
        return i, ids, lambda attempt: SamplingParams(
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k or -1,
            repetition_penalty=args.repetition_penalty, skip_special_tokens=False,
            stop_token_ids=[tok.convert_tokens_to_ids(end)], max_tokens=limit, output_kind=RequestOutputKind.DELTA)

    def record(a):
        return dict(completion=a['text'].removesuffix(end), ended=a['ended'], new_tokens=len(a['tokens']),
                    **loops.describe(a['tokens'], a['ended']))

    with path.open('a') as out:
        for start in range(0, len(rows), args.save_every):
            batch = rows[start:start + args.save_every]
            for i, attempts in run_requests(llm.llm_engine, [request(i, r) for i, r in enumerate(batch)],
                                            lambda i, text: usable(kind, batch[i]['task'], text.removesuffix(end)), args.retries):
                r = batch[i]
                out.write(json.dumps(dict(id=r['id'], task=r['task'], **record(attempts[-1]), rejected=attempts[-1]['rejected'],
                                          earlier=[dict(record(a), rejected=a['rejected']) for a in attempts[:-1]])) + '\n')
                out.flush()


def generate_worker(gpu, rows, args, out_path):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    tok.padding_side = 'left'
    end = chat_formats.end_token(chat_formats.name(tok))
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, trust_remote_code=True,
                                                 dtype=torch.bfloat16, attn_implementation=args.attention).cuda().eval()
    done = finished_ids(out_path)
    rows = [r for r in rows if (r['task'], r['id']) not in done]
    rows.sort(key=lambda r: len(r['prompt']))
    with out_path.open('a') as out:
        i = 0
        while i < len(rows):
            longest = len(tok(rows[i]['prompt'], add_special_tokens=False)['input_ids'])
            budget = max(1, args.batch_tokens // max(1, longest + args.max_new_tokens))
            batch = rows[i:i + min(budget, args.max_batch)]
            i += len(batch)
            enc = tok([r['prompt'] for r in batch], add_special_tokens=False, return_tensors='pt', padding=True).to('cuda')
            new = min(args.max_new_tokens, max(2 * r['completion_tokens'] + 512 for r in batch))
            with torch.no_grad():
                output = model.generate(**enc, max_new_tokens=new, do_sample=args.temperature > 0,
                                        temperature=args.temperature or None, top_k=args.top_k or None,
                                        repetition_penalty=args.repetition_penalty, pad_token_id=tok.pad_token_id,
                                        top_p=args.top_p if args.temperature else None,
                                        eos_token_id=tok.convert_tokens_to_ids(end))
            for r, ids in zip(batch, output[:, enc['input_ids'].shape[1]:]):
                text = tok.decode(ids, skip_special_tokens=False)
                ended = end in text
                text = text.split(end)[0].replace(tok.pad_token, '')
                out.write(json.dumps(dict(id=r['id'], task=r['task'], completion=text, ended=ended,
                                          new_tokens=int((ids != tok.pad_token_id).sum()))) + '\n')
            out.flush()


def generate(args):
    import multiprocessing
    rows = load_eval(args.eval_data)
    if args.per_task:
        by_task = collections.defaultdict(list)
        for r in rows:
            by_task[r['task']].append(r)
        rows = [r for task_rows in by_task.values() for r in task_rows[:args.per_task]]
    args.output.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    kind = chat_formats.name(AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True))
    (args.output / 'generation.json').write_text(json.dumps(dict(
        chat_format=kind, model=str(args.model), revision=args.revision, temperature=args.temperature, top_p=args.top_p,
        top_k=args.top_k, repetition_penalty=args.repetition_penalty, seed=args.seed, retries=args.retries), indent=2) + '\n')
    if args.engine == 'vllm':
        generate_vllm(rows, args)
        return
    ctx = multiprocessing.get_context('spawn')
    procs = [ctx.Process(target=generate_worker, args=(g, rows[g::args.gpus], args, args.output / f'outputs-{g}.jsonl'))
             for g in range(args.gpus)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode for p in procs):
        raise SystemExit('a generation worker failed')


def load_json(text):
    text = text.strip()
    fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text, re.S)
    return json.loads(fence.group(1) if fence else text)


def decision(task, answer):
    """The task's decision fields from one answer; raises on an invalid answer."""
    if task in FREE_TEXT:
        if not answer.strip():
            raise ValueError('empty answer')
        return {}
    task = task.replace('ctgov_', 'cohort_', 1) if task.startswith('ctgov_') else task
    if task == 'label_boilerplate':
        tail = answer.strip()[-12:]
        if tail.endswith('Yes!'):
            return dict(excluded=True)
        if tail.endswith('No!'):
            return dict(excluded=False)
        raise ValueError('no final Yes!/No!')
    if task == 'summary':
        if not answer.strip():
            raise ValueError('empty summary')
        return dict(text=answer)
    if task == 'patient_summary':
        call = re.search(r'New treatment reasonable:\W*(yes|no)\b', answer, re.I)
        if not call:
            raise ValueError('no new treatment call')
        return dict(text=answer, answer=call.group(1).lower())
    obj = load_json(answer)
    if task == 'label_match':
        labels = obj.get('labels', obj)
        answers = {q: str(labels[q]['answer']).lower() for q in MATCH}
        if not all(a in ('yes', 'no') for a in answers.values()):
            raise ValueError('a match answer is not yes/no')
        return answers
    if task == 'label_criteria':
        a = str(obj.get('answer', obj.get('criterion', {}).get('answer'))).lower()
        if a not in ('yes', 'no'):
            raise ValueError('criterion answer is not yes/no')
        return dict(answer=a)
    if task == 'cohort_screen':
        a = obj['cancer_treatment_trial']
        if a not in ('yes', 'no'):
            raise ValueError('screen is not yes/no')
        return dict(answer=a)
    if task == 'cohort_list':
        names = obj['cohorts']
        if not names or not all(isinstance(n, str) and n.strip() for n in names):
            raise ValueError('empty cohort list')
        return dict(count=len(names), text=' '.join(names))
    if task == 'cohort_criteria':
        text = obj['eligibility_criteria']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('empty criteria')
        return dict(text=text)
    if task == 'cohort_merge':
        return dict(groups=sorted(sorted(int(i) for i in g) for g in obj['groups']))
    if task == 'cohort_deboilerplate':
        if obj['criterion_type'] not in ('inclusion', 'exclusion') or not isinstance(obj['boilerplate'], bool):
            raise ValueError('bad per-line tags')
        return dict(criterion_type=obj['criterion_type'], boilerplate=obj['boilerplate'])
    if task == 'workup_note':
        if obj['done'] not in ('yes', 'no'):
            raise ValueError('done is not yes/no')
        return dict(answer=obj['done'])
    if task == 'treatment_check':
        on_trial = obj.get('on_clinical_trial', False)  # older evaluation answers predate the flag
        if not isinstance(on_trial, bool):
            raise ValueError('on_clinical_trial is not boolean')
        return dict(vague=bool(obj['proposal_too_vague']), on_clinical_trial=on_trial,
                    matches=sorted((int(m['index']), m['fit']) for m in obj['matches']))
    if task == 'drug_screen':
        return dict(entries=sorted((int(i['index']), i['research_disposition'], i['role']) for i in obj['interventions']))
    if task in ('drug_synthesis', 'extract_document', 'extract_patient', 'guideline'):
        if not isinstance(obj, dict):
            raise ValueError('not one JSON object')
        return dict(count=sum(len(v) for v in obj.values() if isinstance(v, list)), text=json.dumps(obj, ensure_ascii=False))
    raise ValueError(f'unknown task {task}')


def score_match(answers):
    if answers['reasonableness'] != 'yes':
        return 0
    return 1 + sum(answers[q] == 'yes' for q in ('cancer_type', 'burden', 'treatment_history')) + 2 * (
        answers['biomarker'] == 'yes')


def token_f1(a, b):
    ta, tb = collections.Counter(re.findall(r'\w+', a.lower())), collections.Counter(re.findall(r'\w+', b.lower()))
    common = sum((ta & tb).values())
    if not common:
        return 0.0
    p, r = common / sum(ta.values()), common / sum(tb.values())
    return 2 * p * r / (p + r)


def score(args):
    references = {(r['task'], r['id']): r for r in load_eval(args.eval_data)}
    kind = json.loads((args.output / 'generation.json').read_text())['chat_format']
    outputs = [json.loads(line) for p in sorted(args.output.glob('outputs-*.jsonl')) for line in p.open()]
    tasks = collections.defaultdict(lambda: collections.defaultdict(list))
    for o in outputs:
        ref = references[o['task'], o['id']]
        m = tasks[o['task'] + (f"/{ref['source']}" if args.by_source else '')]
        reasoning, answer, closed = chat_formats.split(kind, o['completion'])
        m['finished'].append(closed and o['ended'])
        m['new_tokens'].append(o['new_tokens'])
        if 'loop' in o:
            m['looped'].append(o['loop'] is not None)
            m['ran_long'].append(not o['ended'] and o['loop'] is None)
        if 'earlier' in o:
            m['retried'].append(bool(o['earlier']))
            m['generated_tokens'].append(o['new_tokens'] + sum(a['new_tokens'] for a in o['earlier']))
        m['teacher_tokens'].append(ref['completion_tokens'])
        teacher = decision(o['task'], ref['answer'])
        try:
            student = decision(o['task'], answer)
        except (ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError):
            m['valid'].append(False)
            continue
        m['valid'].append(True)
        if o['task'] == 'label_match':
            for q in MATCH:
                m[f'agree_{q}'].append(student[q] == teacher[q])
            m['agree_all5'].append(student == teacher)
            m['agree_score'].append(score_match(student) == score_match(teacher))
        else:
            if 'text' in teacher:
                m['token_f1'].append(token_f1(student['text'], teacher['text']))
            if 'count' in teacher:
                m['agree_count'].append(student['count'] == teacher['count'])
            decided = {k: v for k, v in teacher.items() if k not in ('text', 'count')}
            if decided:
                m['agree'].append({k: student[k] for k in decided} == decided)
    report = {}
    for task, m in sorted(tasks.items()):
        n = len(m['finished'])
        report[task] = dict(n=n, **{k: round(sum(v) / len(v), 4) for k, v in m.items() if v and k not in (
            'new_tokens', 'teacher_tokens', 'generated_tokens')}, mean_new_tokens=round(sum(m['new_tokens']) / n),
            mean_teacher_tokens=round(sum(m['teacher_tokens']) / n))
        if m['generated_tokens']:
            report[task]['mean_generated_tokens'] = round(sum(m['generated_tokens']) / n)
        report[task]['valid_of_all'] = round(sum(m['valid']) / n, 4)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    g = sub.add_parser('generate')
    g.add_argument('--eval-data', type=Path, nargs='+', required=True)
    g.add_argument('--model', required=True)
    g.add_argument('--revision')
    g.add_argument('--output', type=Path, required=True)
    g.add_argument('--gpus', type=int, default=1)
    g.add_argument('--per-task', type=int, help='At most N examples per task')
    g.add_argument('--attention', default='sdpa')
    g.add_argument('--max-new-tokens', type=int, default=32768)
    g.add_argument('--length-factor', type=float, default=4.0, help="vLLM: stop at this many times the teacher's length "
                   '(plus 4,096 tokens), so a loop does not run to --max-new-tokens')
    g.add_argument('--batch-tokens', type=int, default=1_500_000, help='Prompt + new tokens per batch')
    g.add_argument('--max-batch', type=int, default=64)
    g.add_argument('--engine', choices=['vllm', 'transformers'], default='vllm')
    g.add_argument('--context', type=int, default=76800, help='vLLM: prompt + new tokens')
    g.add_argument('--gpu-memory-utilization', type=float, default=0.9)
    g.add_argument('--save-every', type=int, default=1000)
    g.add_argument('--retries', type=int, default=0, help='vLLM: generate again, at most N times, when an output loops, '
                   'reaches its length limit or has no usable answer')
    g.add_argument('--seed', type=int, default=42)
    g.add_argument('--top-p', type=float, default=0.95)
    g.add_argument('--temperature', type=float, default=1.0)
    g.add_argument('--top-k', type=int, default=0)
    g.add_argument('--repetition-penalty', type=float, default=1.0)
    s = sub.add_parser('score')
    s.add_argument('--eval-data', type=Path, nargs='+', required=True)
    s.add_argument('--output', type=Path, required=True)
    s.add_argument('--by-source', action='store_true', help="Report each task's sources separately")
    args = p.parse_args()
    if args.command == 'generate' and args.retries and args.engine != 'vllm':
        p.error('--retries needs --engine vllm')
    (generate if args.command == 'generate' else score)(args)


if __name__ == '__main__':
    main()
