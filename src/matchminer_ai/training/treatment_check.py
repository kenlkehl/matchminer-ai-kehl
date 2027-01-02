#!/usr/bin/env python3
"""A LoRA adapter for the guideline treatment check (``matching.treatment_check_decision``).

``python -m matchminer_ai.training.treatment_check pairs|proposals|extend|label|prepare|train|evaluate``

Is a proposed treatment one of a guideline space's treatment options? The teacher is the package's own LLM check
(``matching.treatment_check``: the same prompts, answer schema, validation and retries), on synthetic patients paired
with NCI PDQ guideline spaces; the adapter learns its answers per option. Each data folder holds one dataset:

- ``pairs``: patients and their guideline space. From summaries (``--summaries``: ``patient_id``,
  ``patient_summary``, ``split``), a seeded sample per split, each paired with the nearest space that lists treatment
  options (TrialSpace cosine between the summary and the spaces' cohort-style key criteria, no rerank); or given pairs
  (``--pairs-file``: ``patient_id``, the summary as ``patient_summary`` or ``cancer_history_summary``,
  ``space_trial_id``), looked up in ``--catalogs``. ``--as-split`` names every pair's split (an evaluation set).
- ``proposals``: the six original proposed treatments per pair (``KINDS``), plus code-written trial-administration,
  trial-negative and systemic-category cases when the space has a suitable option. The LLM rewrites the four original
  options as an oncologist might type them (``treatment_check.proposal_rewrite.txt``) and reads the summary's
  treatment (``treatment_check.proposal_from_summary.txt``); the vague phrases and new rule cases are fixed templates.
- ``extend``: copy an existing synthetic pair/proposal set into a new folder and add only the code-written rule cases.
  The source and its labels are not modified or copied; every check in the destination needs a fresh label.
- ``label``: the LLM check of every proposal (space, summary, proposal), on the server registry; resumable. Labels
  from before ``on_clinical_trial`` was added are refused rather than mixed into a new run. Each label records the
  actual endpoint/model, and ``label-runs.jsonl`` preserves every phase's settings (including a dispatch deadline).
- ``prepare``: ``examples.jsonl``, one row per labeled proposal: the state and every question, with loss on the
  answers its teacher settles, rendered by ``matching.treatment_check_decision`` (``answer_labels``), plus the
  options, the teacher's verdict and token counts. This includes the global ``on_clinical_trial`` yes/no target on
  every example. States over ``--max-length`` tokens with one question are dropped and counted.
- ``train``: the shared LoRA training (``training.decision_lora``) on the train split, on MatchEval-1226.
- ``evaluate``: the decision model (with or without an adapter) on a split: per question family AUROC, average
  precision and agreement against the teacher, and the verdict (from every question's answer, by the check's own
  rules) against the teacher's, overall and per proposal kind; writes ``metrics_<tag>.json`` and
  ``scores_<tag>.parquet``.

Real patients' data (an evaluation set from ``--pairs-file``) stay in their own access-controlled data folder; only
aggregate metrics leave it.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import threading
import time

from matchminer_ai.labeling.files import read_jsonl, write_json, write_jsonl
from matchminer_ai.training.decision_lora import (BASE_MODEL, BASE_REVISION, add_train_arguments, binary_metrics,
                                                  train_adapter)

SPLITS = ('train', 'validation', 'test')
KINDS = ('own', 'own_changed', 'sibling', 'other_cancer', 'patient', 'vague', 'trial_administered',
         'trial_negative', 'systemic_category', 'systemic_member')
ON_TRIAL_TEMPLATE = '{treatment} as part of a clinical trial'
OFF_TRIAL_TEMPLATE = '{treatment} outside a clinical trial'
SYSTEMIC_CATEGORY_PROPOSAL = 'Systemic therapy'
SYSTEMIC_MEMBER_PROPOSAL = 'Chemotherapy'
# Broad or vague phrases: some are too vague (no drug, regimen, class or type of local treatment), some are broad
# categories the check compares at their own level; the teacher decides which.
VAGUE = ('the usual treatment', 'standard of care', 'something gentler', 'continue current management',
         'next line of therapy', 'best available therapy', 'treatment per tumor board', 'chemotherapy',
         'immunotherapy', 'targeted therapy', 'hormone therapy', 'surgery', 'radiation', 'systemic therapy',
         'clinical trial', 'supportive care only')
CHANGES = ('Change it on purpose by adding one drug or treatment that the option does not include.',
           'Change it on purpose by leaving out one of its drugs or treatments (keep at least one).',
           'Change it on purpose by replacing one of its drugs with a drug of another class.',
           'Change it on purpose by using another form of local treatment, or another dose or schedule.')
FAITHFUL = 'Keep it the same treatment: do not add, drop or replace any drug or treatment. If the option offers ' \
           'alternatives, choose one of them.'
PROPOSAL_SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['proposal'],
                   'properties': {'proposal': {'type': 'string'}}}


SET_SIZE = 16  # MatchEval's questions per sequence (d1_set_size), for token counts


def _family(name: str) -> str:
    return name if name in ('vague', 'on_clinical_trial') else name.rsplit('_', 1)[0]


def _space_record(row) -> dict:
    """The fields of a catalog record the check reads (JSON-safe)."""
    menu = row.get('treatment_options')
    options = [{'name': str(o.get('name') or ''), 'category': str(o.get('category') or ''),
                'conditions': str(o.get('conditions') or '')} for o in (list(menu) if menu is not None else [])]
    source = dict(row['source']) if isinstance(row.get('source'), dict) else {}
    return {'space_trial_id': row['space_trial_id'], 'catalog': row['trial_id'], 'name': row['name'],
            'clinical_space_summary': row.get('clinical_space_summary') or '',
            'source': {k: str(source.get(k) or '') for k in ('label', 'title', 'version')},
            'treatment_options': [o for o in options if o['name'].strip()]}


def _catalog(paths):
    from matchminer_ai.population.concordance import catalog_paths
    from matchminer_ai.trials.guideline_catalog import load_guideline_catalog

    paths = [paths] if isinstance(paths, (str, Path)) else paths
    spaces = load_guideline_catalog([f for c in paths for f in catalog_paths(str(c))]).reset_index(drop=True)
    records = [_space_record(r) for r in spaces.to_dict('records')]
    return spaces, [r for r in records if r['treatment_options']]


# --------------------------------------------------------------------------- #
# pairs
# --------------------------------------------------------------------------- #


def pairs(args):
    import numpy as np
    import pandas as pd

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame, records = _catalog(args.catalogs)
    by_id = {r['space_trial_id']: r for r in records}
    rows, skipped = [], Counter()
    if args.pairs_file:
        path = Path(args.pairs_file)
        given = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_json(path, lines=True)
        text = 'patient_summary' if 'patient_summary' in given else 'cancer_history_summary'
        for g in given.to_dict('records'):
            space = by_id.get(g['space_trial_id'])
            summary = str(g.get(text) or '').strip()
            if space is None:
                skipped['space_without_options_or_unknown'] += 1
            elif not summary:
                skipped['no_summary'] += 1
            else:
                rows.append(dict(patient_id=str(g['patient_id']), split=args.as_split or str(g.get('split') or 'test'),
                                 patient_summary=summary, space=space, similarity=None))
        retrieval = 'given pairs'
    else:
        from matchminer_ai import load_default_preset
        from matchminer_ai.embedding import embed_for_matching

        counts = dict(part.split('=') for part in args.patients.split(','))
        summaries = pd.read_parquet(args.summaries, columns=['patient_id', 'patient_summary', 'split'])
        summaries = summaries.drop_duplicates('patient_id')
        summaries = summaries[summaries.patient_summary.fillna('').str.strip().ne('')]
        rng = random.Random(args.seed)
        chosen = []
        for split, n in counts.items():
            ids = sorted(summaries.patient_id[summaries.split == split].astype(str))
            chosen += [(pid, split) for pid in rng.sample(ids, min(int(n), len(ids)))]
        text = summaries.assign(patient_id=summaries.patient_id.astype(str)).set_index('patient_id').patient_summary
        config = load_default_preset()
        config.embedding['device'] = args.device
        keyed = frame[frame.space_trial_id.isin(list(by_id))]
        print(f'embedding {len(chosen)} summaries and {len(keyed)} spaces with TrialSpace on {args.device}', flush=True)
        pv = embed_for_matching(pd.DataFrame({'patient_id': [p for p, _ in chosen],
                                              'cancer_history_summary': [text[p] for p, _ in chosen]}),
                                entity_type='patient', config=config)
        sv = embed_for_matching(keyed[['space_trial_id', 'cohort_key_criteria']], entity_type='trial', config=config)
        P = np.asarray(pv.embedding.tolist(), dtype=np.float32)
        S = np.asarray(sv.embedding.tolist(), dtype=np.float32)
        P /= np.linalg.norm(P, axis=1, keepdims=True)
        S /= np.linalg.norm(S, axis=1, keepdims=True)
        ids = list(sv.space_trial_id if 'space_trial_id' in sv else sv.trial_id)
        for (pid, split), sim in zip(chosen, P @ S.T):
            best = int(np.argmax(sim))
            rows.append(dict(patient_id=pid, split=args.as_split or split, patient_summary=text[pid],
                             space=by_id[ids[best]], similarity=round(float(sim[best]), 4)))
        retrieval = 'TrialSpace cosine, nearest space with treatment options (no rerank)'
    write_jsonl(out / 'pairs.jsonl', rows)
    manifest = dict(catalogs=[str(Path(c).resolve()) for c in args.catalogs], summaries=args.summaries and str(
        Path(args.summaries).resolve()), pairs_file=args.pairs_file and Path(args.pairs_file).name, seed=args.seed,
        retrieval=retrieval, pairs=dict(Counter(r['split'] for r in rows)), skipped=dict(skipped),
        spaces_used=len({r['space']['space_trial_id'] for r in rows}),
        catalogs_used=len({r['space']['catalog'] for r in rows}),
        options=sum(len(r['space']['treatment_options']) for r in rows))
    write_json(out / 'pairs.json', manifest)
    print(json.dumps(manifest, indent=1), flush=True)


# --------------------------------------------------------------------------- #
# proposals
# --------------------------------------------------------------------------- #


def _llm_config(args, out):
    """The LLM check's preset section on the server registry (or endpoints), with the run's model and effort."""
    from matchminer_ai import load_default_preset
    from matchminer_ai.matching.treatment_check import SECTION

    config = load_default_preset()
    config.model_metadata_cache_dir = str(out / 'model_metadata')
    config.debug_mode = True  # keep each answer's text and reasoning with its label
    remote = dict(enabled=True, provider='openai', request_timeout=args.request_timeout, use_endpoint_pool=True)
    remote['adaptive_concurrency'] = {**dict(config.remote.get('adaptive_concurrency') or {}), 'enabled': False}
    if args.servers_file:
        remote.update(server_urls=[], server_urls_file=str(Path(args.servers_file).resolve()))
    else:
        remote.update(server_urls=list(args.endpoint))
    config.remote.update(remote)
    section = config.raw[SECTION]
    section['remote']['model_name'] = args.model
    section['reasoning_effort'] = args.reasoning_effort
    section['remote']['request_params']['max_tokens'] = args.max_tokens
    return config


def _ask(prompts, config, *, effort, max_in_flight, on_answer, progress):
    """One JSON ``{"proposal": ...}`` answer per prompt (the check's section and endpoints, another schema), with up
    to two more attempts for an empty or unreadable one; ``on_answer(index, text or None)``."""
    from copy import deepcopy

    from matchminer_ai.llm.backends import build_llm_runtime_config, get_llm_backend
    from matchminer_ai.llm.request_queue import RequestQueue
    from matchminer_ai.llm.structured import parse_model_json
    from matchminer_ai.matching.treatment_check import _LLM_KEYS, SECTION

    settings = deepcopy(dict(config.raw[SECTION]))
    settings['reasoning_effort'] = effort
    runtime = build_llm_runtime_config(SECTION, {k: v for k, v in settings.items() if k in _LLM_KEYS}, config=config)
    runtime['remote']['request_params']['response_format'] = {
        'type': 'json_schema', 'json_schema': {'name': 'proposal', 'strict': True, 'schema': PROPOSAL_SCHEMA}}
    queue = RequestQueue(get_llm_backend(config), {None: runtime}, chunk_size=max_in_flight, chunks_in_flight=1,
                         model_metadata_cache_dir=config.model_metadata_cache_dir)
    messages = [[{'role': 'user', 'content': p}] for p in prompts]
    for i, m in enumerate(messages):
        queue.add((i, 1), m)
    settled = [0]

    def record(key, answer, _reasoning, finish_reason, _provenance):
        i, attempt = key
        try:
            text = ' '.join(str(parse_model_json(str(answer or ''))[0]['proposal']).split())
            if not text or len(text) > 300 or finish_reason == 'length':
                raise ValueError('empty, too long or cut off')
        except Exception:
            if attempt < 3:
                queue.add((i, attempt + 1), messages[i])
                return
            text = None
        settled[0] += 1
        on_answer(i, text)

    queue.run(record, lambda: progress(settled[0], len(prompts)))


def _is_systemic_category(option) -> bool:
    """Whether an option is a broad systemic-therapy heading, not a regimen or a narrower drug class.

    PDQ often prefixes a particular regimen with its line (``First-line systemic therapy — nivolumab``), and some
    regimen names mention prior systemic therapy. Neither is an open category. The explicit forms below cover the
    broad headings in the source catalogs without treating those specific options as open to every systemic drug.
    """
    name = ' '.join(str(option.get('name') or '').lower().split())
    if not name or 'non-systemic' in name or 'not systemic' in name or 'no prior systemic therapy' in name:
        return False
    return (name == 'systemic therapy' or name.startswith(('systemic therapy for ', 'systemic therapy ('))
            or 'other systemic therapy' in name)


def _rule_proposals(row, rng):
    """Deterministic synthetic proposals for the trial-administration and systemic-category rules.

    These templates are deliberately code-written: generating them needs no LLM and no existing relabeled data.
    """
    base = dict(patient_id=row['patient_id'], split=row['split'])
    space = row['space']
    options = space['treatment_options']
    candidates = [(i, o) for i, o in enumerate(options)
                  if o['name'].strip() and 'clinical trial' not in o['name'].lower()
                  and not _is_systemic_category(o)]
    if candidates:
        i, option = candidates[rng.randrange(len(candidates))]
        for kind, template in (('trial_administered', ON_TRIAL_TEMPLATE),
                               ('trial_negative', OFF_TRIAL_TEMPLATE)):
            yield dict(base, kind=kind, seed_space=space['space_trial_id'], seed_option=i + 1,
                       seed_text=option['name'], instruction=None,
                       proposal=template.format(treatment=option['name']))
    for i, option in enumerate(options):
        if not _is_systemic_category(option):
            continue
        for kind, proposal in (('systemic_category', SYSTEMIC_CATEGORY_PROPOSAL),
                               ('systemic_member', SYSTEMIC_MEMBER_PROPOSAL)):
            yield dict(base, kind=kind, seed_space=space['space_trial_id'], seed_option=i + 1,
                       seed_text=option['name'], instruction=None, proposal=proposal)
        break  # one category option per pair is enough; do not multiply near-duplicate checks


def proposals(args):
    from matchminer_ai.llm.prompts import load_prompt_text

    data = Path(args.data_dir)
    rows = read_jsonl(data / 'pairs.jsonl')
    manifest = json.loads((data / 'pairs.json').read_text())
    _, records = _catalog(args.catalogs or manifest['catalogs'])
    by_catalog = defaultdict(list)
    for r in records:
        by_catalog[r['catalog']].append(r)
    catalogs = sorted(by_catalog)
    path = data / 'proposals.jsonl'
    done = {(p['patient_id'], p['kind']) for p in read_jsonl(path)} if path.exists() else set()
    rewrite, from_summary = load_prompt_text('treatment_check.proposal_rewrite.txt'), load_prompt_text(
        'treatment_check.proposal_from_summary.txt')
    fixed, asks = [], []  # (record without a proposal, prompt)
    for row in rows:
        rng = random.Random(f'{args.seed}-{row["patient_id"]}')
        space = row['space']
        own = space['treatment_options']
        base = dict(patient_id=row['patient_id'], split=row['split'])
        picks = rng.sample(range(len(own)), min(2, len(own)))
        seeds = [('own', space, picks[0], FAITHFUL), ('own_changed', space, picks[-1], rng.choice(CHANGES))]
        names = {o['name'].strip().lower() for o in own}
        siblings = [(s, i) for s in by_catalog[space['catalog']] if s['space_trial_id'] != space['space_trial_id']
                    for i, o in enumerate(s['treatment_options']) if o['name'].strip().lower() not in names]
        if siblings:
            s, i = rng.choice(siblings)
            seeds.append(('sibling', s, i, FAITHFUL))
        others = [c for c in catalogs if c != space['catalog']]
        if others:
            s = rng.choice(by_catalog[rng.choice(others)])
            seeds.append(('other_cancer', s, rng.randrange(len(s['treatment_options'])), FAITHFUL))
        for kind, s, i, instruction in seeds:
            if (row['patient_id'], kind) in done:
                continue
            option = s['treatment_options'][i]
            prompt = rewrite.replace('{instruction}', instruction).replace(
                '{conditions}', option['conditions'] or 'none stated').replace('{option}', option['name'])
            asks.append((dict(base, kind=kind, seed_space=s['space_trial_id'], seed_option=i + 1,
                              seed_text=option['name'], instruction=instruction), prompt))
        if (row['patient_id'], 'patient') not in done:
            asks.append((dict(base, kind='patient', seed_space=None, seed_option=None, seed_text=None,
                              instruction=None), from_summary.replace('{patient_summary}', row['patient_summary'])))
        if (row['patient_id'], 'vague') not in done:
            fixed.append(dict(base, kind='vague', seed_space=None, seed_option=None, seed_text=None, instruction=None,
                              proposal=rng.choice(VAGUE)))
        for record in _rule_proposals(row, rng):
            if (row['patient_id'], record['kind']) not in done:
                fixed.append(record)
    print(f'{len(rows)} pairs: {len(asks)} proposals to write, {len(fixed)} fixed ({len(done)} written before)',
          flush=True)
    lock, counts, started = threading.Lock(), Counter(), time.time()
    with path.open('a') as handle:
        for record in fixed:
            handle.write(json.dumps(record) + '\n')
        handle.flush()

        def on_answer(i, text):
            record = asks[i][0]
            none = text is None or (record['kind'] == 'patient' and text.strip().lower().rstrip('.') == 'none')
            with lock:
                counts[f"{record['kind']}:{'none' if none else 'ok'}"] += 1
                handle.write(json.dumps(dict(record, proposal=None if none else text)) + '\n')
                handle.flush()

        def progress(settled, total):
            if settled % 500 == 0 or settled == total:
                print(f'{time.strftime("%H:%M:%S")} {settled}/{total} ({dict(counts)}), '
                      f'{settled / max(1.0, time.time() - started) * 3600:,.0f}/hour', flush=True)

        if asks:
            _ask([p for _, p in asks], _llm_config(args, data), effort=args.proposal_effort,
                 max_in_flight=args.max_in_flight, on_answer=on_answer, progress=progress)
    print(f'done: {dict(counts)}', flush=True)


def extend(args):
    """Copy a synthetic pair/proposal set and add the code-written rule cases, without labeling or LLM calls.

    The source is never modified and its labels are deliberately not copied: every check in the new folder must be
    labeled again with the current prompt. Rerunning resumes the additional proposals in the destination folder.
    """
    import shutil

    source, data = Path(args.source_dir), Path(args.data_dir)
    if source.resolve() == data.resolve():
        raise ValueError('extend needs a new data directory; the source is read-only')
    data.mkdir(parents=True, exist_ok=True)
    for name in ('pairs.jsonl', 'pairs.json', 'proposals.jsonl'):
        target = data / name
        if not target.exists():
            shutil.copyfile(source / name, target)
    selected = set(Path(args.ids).read_text().split()) if args.ids else None
    rows = [r for r in read_jsonl(data / 'pairs.jsonl') if selected is None or r['patient_id'] in selected]
    path = data / 'proposals.jsonl'
    done = {(p['patient_id'], p['kind']) for p in read_jsonl(path)}
    added = Counter()
    with path.open('a') as handle:
        for row in rows:
            rng = random.Random(f'{args.seed}-{row["patient_id"]}-rule-cases')
            for record in _rule_proposals(row, rng):
                key = (row['patient_id'], record['kind'])
                if key in done:
                    continue
                handle.write(json.dumps(record) + '\n')
                done.add(key)
                added[record['kind']] += 1
        handle.flush()
    manifest = dict(source_dir=str(source.resolve()), seed=args.seed, ids=args.ids and str(Path(args.ids).resolve()),
                    selected_pairs=len(rows), added=dict(sorted(added.items())),
                    templates=dict(on_trial=ON_TRIAL_TEMPLATE, off_trial=OFF_TRIAL_TEMPLATE,
                                   systemic_category=SYSTEMIC_CATEGORY_PROPOSAL,
                                   systemic_member=SYSTEMIC_MEMBER_PROPOSAL),
                    labels='not copied; relabel every check with the current prompt')
    write_json(data / 'extend.json', manifest)
    print(json.dumps(manifest, indent=1), flush=True)


# --------------------------------------------------------------------------- #
# labels
# --------------------------------------------------------------------------- #


def _proposals(data):
    """{(patient_id, kind): record} with a proposal, the last written of each."""
    out = {}
    for p in read_jsonl(data / 'proposals.jsonl'):
        if p.get('proposal'):
            out[(p['patient_id'], p['kind'])] = p
        else:
            out.pop((p['patient_id'], p['kind']), None)
    return out


def label(args):
    from matchminer_ai.matching.treatment_check import check_proposed_treatments_with_llm

    data = Path(args.data_dir)
    rows = {r['patient_id']: r for r in read_jsonl(data / 'pairs.jsonl')}
    path = data / 'labels.jsonl'
    done = set()
    if path.exists():
        previous = read_jsonl(path)
        if any('on_clinical_trial' not in x for x in previous):
            raise ValueError('existing labels predate on_clinical_trial; relabel in a new data directory')
        done = {(x['patient_id'], x['kind']) for x in previous if x.get('verdict')}
    todo = [p for key, p in sorted(_proposals(data).items()) if key not in done and p['patient_id'] in rows]
    if args.splits:
        todo = [p for p in todo if p['split'] in args.splits.split(',')]
    dispatch_before = getattr(args, 'dispatch_before', None)
    started = time.time()
    print(f'{len(todo)} checks to ask ({len(done)} answered before)', flush=True)
    run_metadata = dict(model=args.model, reasoning_effort=args.reasoning_effort, max_tokens=args.max_tokens,
                        prompts='guideline.treatment_check.*', dispatch_before_unix=dispatch_before,
                        servers_file=args.servers_file and str(Path(args.servers_file).resolve()),
                        endpoints=list(args.endpoint), started_unix=started)
    write_json(data / 'labels.json', run_metadata)
    with (data / 'label-runs.jsonl').open('a') as history:
        history.write(json.dumps(run_metadata) + '\n')
    config = _llm_config(args, data)
    lock, counts = threading.Lock(), Counter()
    handle = path.open('a')

    def on_result(i, result):
        p = todo[i]
        provenance = result.get('response_metadata') or {}
        line = dict(patient_id=p['patient_id'], kind=p['kind'], split=p['split'], proposal=p['proposal'],
                    verdict=result['verdict'], proposal_too_vague=result['proposal_too_vague'],
                    on_clinical_trial=result['on_clinical_trial'],
                    matches=[{k: m[k] for k in ('index', 'fit', 'differences', 'conditions', 'conditions_note')}
                             for m in result['matches']],
                    proposal_components=result['proposal_components'], reason=result['reason'],
                    parse_status=result['parse_status'], attempts=result['attempts'],
                    finish_reason=result['finish_reason'], reasoning=result.get('reasoning_text', ''),
                    teacher_provenance={k: provenance.get(k) for k in ('endpoint', 'request_model', 'model_root')})
        with lock:
            handle.write(json.dumps(line) + '\n')
            handle.flush()
            counts[result['verdict'] or 'failed'] += 1

    def progress(settled, total):
        if settled % 250 == 0 or settled == total:
            print(f'{time.strftime("%H:%M:%S")} {settled}/{total} ({dict(counts)}), '
                  f'{settled / max(1.0, time.time() - started) * 3600:,.0f}/hour', flush=True)

    try:
        for start in range(0, len(todo), args.chunk):
            chunk = todo[start:start + args.chunk]
            _, metadata = check_proposed_treatments_with_llm(
                [dict(space=rows[p['patient_id']]['space'], proposal=p['proposal'],
                      patient_summary=rows[p['patient_id']]['patient_summary']) for p in chunk],
                config=config, max_concurrent_requests=args.max_in_flight,
                on_result=lambda i, r, o=start: on_result(o + i, r),
                progress_callback=lambda s, t, o=start: progress(o + s, len(todo)),
                dispatch_before=dispatch_before)
            if metadata.get('undispatched'):
                print(f'dispatch deadline reached: {metadata["undispatched"]} checks in this chunk were not settled; '
                      'accepted requests drained and the rest remain resumable', flush=True)
                break
    finally:
        handle.close()
    settled = sum(counts.values())
    print(f'done: {dict(counts)}; settled {settled}/{len(todo)} this run; '
          f'{len(todo) - settled} left for a resumed run', flush=True)


# --------------------------------------------------------------------------- #
# examples
# --------------------------------------------------------------------------- #


def prepare(args):
    from matchminer_ai.matching import treatment_check_decision as tc

    data = Path(args.data_dir)
    rows = {r['patient_id']: r for r in read_jsonl(data / 'pairs.jsonl')}
    labels = {}
    for x in read_jsonl(data / 'labels.jsonl'):
        if 'on_clinical_trial' not in x:
            raise ValueError('labels predate on_clinical_trial; relabel with the current prompt before prepare')
        if x.get('verdict'):
            labels[(x['patient_id'], x['kind'])] = x
    examples, skipped = [], Counter()
    for (pid, kind), x in sorted(labels.items()):
        row = rows.get(pid)
        if row is None:
            skipped['no_pair'] += 1
            continue
        space = row['space']
        answers = tc.answer_labels(x, len(space['treatment_options']))
        # Every question, as the check asks them; the loss only on those the answer settles. Questions answered
        # together see each other, so asking only the settled ones would give the answer away (partial questions
        # only when no option is the same, conditions only for the matched options).
        examples.append(dict(patient_id=pid, kind=kind, split=row['split'], catalog=space['catalog'],
                             space_trial_id=space['space_trial_id'], options=space['treatment_options'],
                             proposal=x['proposal'], verdict=x['verdict'],
                             state=tc.check_state(space, x['proposal'], row['patient_summary']),
                             questions=tc.check_questions(space), answers=answers))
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
            dropped[e['split']] += 1
            continue
        e['tokens'] = n * -(-len(q) // SET_SIZE) + sum(q)  # the state repeats in each set of questions
        for name, value in e['answers'].items():
            answers_n[f"{e['split']}:{_family(name)}:{value}"] += 1
        kept.append(e)
    write_jsonl(data / 'examples.jsonl', kept)
    manifest = dict(base_model=args.base_model, base_revision=args.base_revision, max_length=args.max_length,
                    prompts_sha256=tc.prompts_digest(), labels=sum(len(e['answers']) for e in kept),
                    states=dict(Counter(e['split'] for e in kept)),
                    kinds=dict(Counter(f"{e['split']}:{e['kind']}" for e in kept)),
                    verdicts=dict(Counter(f"{e['split']}:{e['verdict']}" for e in kept)),
                    answers=dict(sorted(answers_n.items())), dropped_over_max_length=dict(dropped),
                    skipped=dict(skipped), tokens=dict(total=sum(e['tokens'] for e in kept),
                                                       max=max((e['tokens'] for e in kept), default=0)))
    write_json(data / 'prepared.json', manifest)
    print(json.dumps(manifest, indent=1), flush=True)


def train(args):
    from matchminer_ai.matching.treatment_check_decision import prompts_digest

    data = Path(args.data_dir)
    prepared = json.loads((data / 'prepared.json').read_text())
    if prepared['prompts_sha256'] != prompts_digest():
        raise ValueError('The treatment-check decision-model prompts changed since prepare; prepare again')
    rows = [r for r in read_jsonl(data / 'examples.jsonl') if r['split'] == 'train']
    notice = (
        f"# Modification notice\n\nA LoRA adapter trained by MatchMiner-AI (`matchminer_ai.training.treatment_check`) "
        f"on [{args.base_model}](https://huggingface.co/{args.base_model}) at revision {args.base_revision}, itself a "
        "fine-tune of LiquidAI/d1-2B, for the guideline treatment check (is a proposed treatment explicitly given on "
        "a clinical trial, is it one of a guideline space's treatment options, and do that option's own conditions "
        "hold for the patient?). Trained on synthetic "
        "patients, NCI PDQ guideline spaces and proposed treatments, with labels from an LLM. The LFM Open License "
        "v1.0 (`LICENSE`) applies, including its commercial-use limitation.\n\nResearch use only: its answers are "
        "screening signals for human review, not judgments of care.\n")
    train_adapter(args, rows, prepared, notice=notice, contract_extra=dict(
        task=('guideline treatment check (trial administration; too vague; per option: same, partial, conditions met, '
              'conditions not met)'),
        polarity=('vague: yes = too vague to compare; on_clinical_trial: yes = the proposal names a treatment and '
                  'explicitly says it was given, administered or received as part of a clinical trial; same_n: yes = '
                  'option n or one of its choices; partial_n: yes = with no option the same, a closest partial match; '
                  'met_n: yes = a matched option\'s conditions hold or none stated; not_met_n: yes = a matched '
                  'option\'s condition shown not to hold')))


def evaluate(args):
    import pandas as pd
    from matchminer_ai import load_default_preset
    from matchminer_ai.matching import treatment_check_decision as tc
    from matchminer_ai.matching.treatment_check import VERDICTS, treatment_verdict

    data = Path(args.data_dir)
    prepared = json.loads((data / 'prepared.json').read_text())
    if prepared['prompts_sha256'] != tc.prompts_digest():
        raise ValueError('The treatment-check decision-model prompts changed since prepare; prepare again')
    examples = [e for e in read_jsonl(data / 'examples.jsonl') if e['split'] == args.split]
    if args.limit:
        examples = random.Random(args.seed).sample(examples, min(args.limit, len(examples)))
    config = load_default_preset()
    config.raw.setdefault(tc.SECTION, {}).update(model_name=args.model, revision=args.revision, adapter=args.adapter,
                                                 adapter_revision=args.adapter_revision, device=args.device,
                                                 batch_size=args.batch_size, token_budget=args.token_budget)
    settings = tc.treatment_check_settings(config)
    started = time.time()
    # Every question (the verdict reads them all), not only the ones the teacher's answer settles.
    calls = [(e['state'], tc.check_questions({'treatment_options': e['options']})) for e in examples]
    scores, metadata = tc.answer_states(
        calls, config=config,
        progress_callback=lambda d, t: print(f'{d}/{t} states', flush=True) if d % 640 == 0 or d == t else None)
    records, verdicts = [], []
    for e, s in zip(examples, scores):
        for name, value in e['answers'].items():
            records.append(dict(patient_id=e['patient_id'], kind=e['kind'], question=name, family=_family(name),
                                p_yes=s[name], label=int(value == 'yes')))
        verdict = treatment_verdict(tc.decision_answer(s, len(e['options']), settings['cutoffs']), e['options'])
        verdicts.append(dict(patient_id=e['patient_id'], kind=e['kind'], teacher=e['verdict'], model=verdict))
    frame, v = pd.DataFrame(records), pd.DataFrame(verdicts)
    listed = ('listed', 'listed_conditions_unclear', 'listed_conditions_not_met')
    result = dict(tag=args.tag, split=args.split, model=args.model, revision=args.revision, adapter=args.adapter,
                  seconds=round(time.time() - started, 1), states=len(examples), cutoffs=settings['cutoffs'],
                  model_metadata={k: val for k, val in metadata.items() if k != 'self_check'})
    for family in tc.FAMILIES:
        part = frame[frame.family == family]
        if not part.empty:
            result[family] = binary_metrics(part.p_yes.tolist(), part.label.tolist(), settings['cutoffs'][family])

    def verdict_metrics(part):
        return dict(n=len(part), agreement=round(float((part.teacher == part.model).mean()), 4),
                    listed_agreement=round(float((part.teacher.isin(listed) == part.model.isin(listed)).mean()), 4),
                    teacher=dict(Counter(part.teacher)), model=dict(Counter(part.model)))

    result['verdict'] = verdict_metrics(v)
    result['verdict_by_kind'] = {k: verdict_metrics(part) for k, part in v.groupby('kind')}
    result['verdict_confusion'] = {t: dict(Counter(v.model[v.teacher == t])) for t in VERDICTS if (v.teacher == t).any()}
    frame.to_parquet(data / f'scores_{args.tag}.parquet', index=False)
    v.to_parquet(data / f'verdicts_{args.tag}.parquet', index=False)
    write_json(data / f'metrics_{args.tag}.json', result)
    print(json.dumps(result, indent=1), flush=True)


def _iso_unix_time(value):
    """An ISO-8601 timestamp with an explicit timezone, as Unix time for RequestQueue."""
    from datetime import datetime

    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'invalid ISO-8601 timestamp: {value!r}') from exc
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError('the dispatch deadline must include a timezone offset')
    return parsed.timestamp()


def _llm_arguments(c):
    c.add_argument('--data-dir', required=True)
    c.add_argument('--servers-file', help='A server registry (servers.json; re-read live)')
    c.add_argument('--endpoint', action='append', default=[], help='An OpenAI-compatible /v1 URL (repeatable)')
    c.add_argument('--model', default='RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-FP8')
    c.add_argument('--reasoning-effort', default='high')
    c.add_argument('--max-tokens', type=int, default=16384)
    c.add_argument('--max-in-flight', type=int, default=256)
    c.add_argument('--request-timeout', type=float, default=86400)


def parser():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('pairs')
    a.add_argument('--catalogs', nargs='+', required=True, help='Guideline catalog folders (or their parent)')
    a.add_argument('--output-dir', required=True)
    a.add_argument('--summaries', help='Summaries (patient_id, patient_summary, split)')
    a.add_argument('--patients', default='train=3000,validation=200,test=300', help='Patients per split')
    a.add_argument('--pairs-file', help='Given pairs instead (patient_id, summary, space_trial_id)')
    a.add_argument('--as-split', help="Every pair's split (an evaluation set)")
    a.add_argument('--seed', type=int, default=23)
    a.add_argument('--device', default='cuda')
    b = sub.add_parser('proposals')
    _llm_arguments(b)
    b.add_argument('--catalogs', nargs='+', help="The pairs' catalogs (default: as pairs.json records)")
    b.add_argument('--proposal-effort', default='low', help='Reasoning effort for writing the proposals')
    b.add_argument('--seed', type=int, default=23)
    x = sub.add_parser('extend')
    x.add_argument('--source-dir', required=True, help='Existing synthetic pairs/proposals (read-only)')
    x.add_argument('--data-dir', required=True, help='New destination; labels are not copied')
    x.add_argument('--ids', help='Optional file of patient IDs to extend (default: all)')
    x.add_argument('--seed', type=int, default=23)
    c = sub.add_parser('label')
    _llm_arguments(c)
    c.add_argument('--splits', help='Only these splits (comma-separated)')
    c.add_argument('--chunk', type=int, default=20000)
    c.add_argument('--dispatch-before', type=_iso_unix_time,
                   help='Stop dispatching new requests at this ISO-8601 time (timezone required); drain accepted '
                        'requests and leave the rest resumable')
    r = sub.add_parser('prepare')
    r.add_argument('--data-dir', required=True)
    r.add_argument('--base-model', default=BASE_MODEL)
    r.add_argument('--base-revision', default=BASE_REVISION)
    r.add_argument('--max-length', type=int, default=10000)
    d = sub.add_parser('train')
    add_train_arguments(d)
    e = sub.add_parser('evaluate')
    e.add_argument('--data-dir', required=True)
    e.add_argument('--tag', required=True)
    e.add_argument('--split', default='validation')
    e.add_argument('--model', default=BASE_MODEL)
    e.add_argument('--revision', default=BASE_REVISION)
    e.add_argument('--adapter')
    e.add_argument('--adapter-revision')
    e.add_argument('--device', default='auto')
    e.add_argument('--batch-size', type=int, default=16)
    e.add_argument('--token-budget', type=int, default=16384, help='Padded tokens per forward pass')
    e.add_argument('--limit', type=int, help='A seeded sample of this many states')
    e.add_argument('--seed', type=int, default=42)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    {'pairs': pairs, 'proposals': proposals, 'extend': extend, 'label': label, 'prepare': prepare, 'train': train,
     'evaluate': evaluate}[args.command](args)


if __name__ == '__main__':
    main()
