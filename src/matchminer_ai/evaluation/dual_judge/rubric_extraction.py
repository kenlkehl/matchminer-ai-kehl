"""Component A: the ctgov cohort extraction of one trial (screen, cohort names, criteria, merge, line tags).

Non-PHI: a ClinicalTrials.gov listing and what the evaluation's extraction made of it (``retro_fidelity/cohorts.py``,
``<E>/extraction``: training's frozen programs, or a code snapshot). The judges see the listing exactly as the
extractor saw it (title, brief summary and eligibility criteria as one document), the extractor's five prompts
(checked against the hashes the extraction recorded), and the final cohorts with their numbered lines.

**Line tags are judged blind** (user, 2026-12-07: "do the blind tags"): the lines are shown without the extraction's
inclusion/exclusion and key/boilerplate tags, and each judge tags every line itself under the extractor's tagging
rules (``inclusion_or_exclusion``, ``key_or_boilerplate``). The extraction's tags are scored against the reference
(agreed or adjudicated) in the metrics, and the adjudication app shows them only after a unit is decided. Answers
collected before then audited the shown tags; they give no tag units. The screen, cohort set, fidelity and missing
criteria are still audits of what the extraction produced.
"""
from matchminer_ai.evaluation.dual_judge.judging import prompt_text, quote_found

NAME = 'extraction'
PROMPT = 'judge.extraction.txt'
MAX_OUTPUT_TOKENS = 64000
STEPS = ('screen', 'list', 'criteria', 'merge', 'deboilerplate')
SEVERITY = ['none', 'minor', 'major']

_text = {'type': 'string'}
SCHEMA = {
    'type': 'object',
    'required': ['screen', 'cohort_set', 'cohorts', 'overall', 'summary'],
    'properties': {
        'screen': {'type': 'object', 'required': ['verdict', 'reason'],
                   'properties': {'verdict': {'enum': ['correct', 'incorrect']}, 'reason': _text}},
        'cohort_set': {
            'type': 'object',
            'required': ['missing_cohorts', 'spurious_cohorts', 'wrong_merges', 'missed_merges', 'verdict', 'reason'],
            'properties': {
                'missing_cohorts': {'type': 'array', 'items': _text},
                'spurious_cohorts': {'type': 'array', 'items': {'type': 'integer'}},
                'wrong_merges': {'type': 'array', 'items': _text},
                'missed_merges': {'type': 'array', 'items': _text},
                'verdict': {'enum': ['correct', 'defensible', 'incorrect']},
                'reason': _text}},
        'cohorts': {'type': 'array', 'items': {
            'type': 'object', 'required': ['cohort', 'lines', 'missing_criteria'],
            'properties': {
                'cohort': {'type': 'integer'},
                'lines': {'type': 'array', 'items': {
                    'type': 'object',
                    'required': ['line', 'fidelity', 'inclusion_or_exclusion', 'key_or_boilerplate', 'severity', 'note'],
                    'properties': {
                        'line': {'type': 'integer'},
                        'fidelity': {'enum': ['verbatim', 'minor_edit', 'meaning_change', 'not_in_source',
                                              'wrong_cohort']},
                        'inclusion_or_exclusion': {'enum': ['inclusion', 'exclusion']},
                        'key_or_boilerplate': {'enum': ['key', 'boilerplate']},
                        'severity': {'enum': SEVERITY},
                        'note': _text}}},
                'missing_criteria': {'type': 'array', 'items': {
                    'type': 'object', 'required': ['listing_text', 'severity'],
                    'properties': {'listing_text': _text, 'severity': {'enum': ['minor', 'major']}}}}}}},
        'overall': {'enum': ['accurate', 'minor_issues', 'major_issues']},
        'summary': _text,
    },
}

NO_MAJOR = {'none': 'no_major', 'minor': 'no_major', 'major': 'major'}
KINDS = {
    'screen': dict(label='Cancer-treatment screen', values=['correct', 'incorrect']),
    'cohort_set': dict(label='Cohort set (names and merges)', values=['correct', 'defensible', 'incorrect'],
                       collapse={'correct': 'acceptable', 'defensible': 'acceptable', 'incorrect': 'incorrect'}),
    'fidelity': dict(label='Criterion copied faithfully', values=['ok', 'minor', 'major']),
    # the judges' own tags (blind): the reference the extraction's tags are scored against
    'boilerplate_tag': dict(label='Key or boilerplate (blind)', values=['key', 'boilerplate']),
    'type_tag': dict(label='Inclusion or exclusion (blind)', values=['inclusion', 'exclusion']),
    'missing': dict(label='Missing criteria', values=['none', 'minor', 'major'], collapse=NO_MAJOR),
    'overall': dict(label='Overall', values=['accurate', 'minor_issues', 'major_issues'],
                    collapse={'accurate': 'no_major', 'minor_issues': 'no_major', 'major_issues': 'major'}),
}


# --- rendering -----------------------------------------------------------------------------------------------------

PROTOCOL_NOTE = ('The protocol is the trial\'s full protocol document as text (converted from its PDF), sent to the '
                 'extractor whole. Cohorts, their criteria and which criteria apply to which cohort can be spread over '
                 'several sections (schema, eligibility, treatment plan, study parts). The field listing_text holds '
                 'the protocol\'s text.')


def rubric_text(document='ctgov'):
    """The judge rubric for the document the extractor read: a ClinicalTrials.gov listing (the prompt as written) or a
    full protocol (the same rubric, worded for a protocol)."""
    import re
    text = prompt_text(PROMPT).rstrip('\n')
    if document == 'protocol':
        text = text.replace('its ClinicalTrials.gov listing', 'its full protocol document')
        text = re.sub(r'\blisting\b', 'protocol', text)
        text += '\n\n' + PROTOCOL_NOTE
    return text


def system_prompt(instructions, document='ctgov'):
    """The judge rubric, then the extractor's five prompts (the same for every trial)."""
    parts = [rubric_text(document), '', "THE EXTRACTOR'S INSTRUCTIONS"]
    titles = dict(screen='1. Screen', list='2. Cohort names', criteria='3. Criteria (one request per cohort)',
                  merge='4. Merge', deboilerplate='5. Line tags (one request per line)')
    for step in STEPS:
        parts += ['', f'=== {titles[step]} ===', instructions[step]]
    return '\n'.join(parts)


def cohort_block(cohort):
    """A final cohort with its numbered lines under their headings, without the extraction's tags."""
    merged = cohort.get('merged_from_names') or []
    head = f'Cohort {cohort["number"]}: "{cohort["name"]}"'
    if len(merged) > 1:
        head += ' (merged from: ' + '; '.join(f'"{name}"' for name in merged) + ')'
    lines, heading = [head], None
    for item in cohort['items']:
        if item.get('heading') and item['heading'] != heading:
            heading = item['heading']
            lines.append(heading)
        lines.append(f'[{item["number"]}] {item["text"]}')
    return '\n'.join(lines)


def subset_note(item):
    """Why only some cohorts' lines are shown, and what to return for the rest (a large extraction)."""
    shown = ', '.join(str(c['number']) for c in item['cohorts'])
    return (f'This extraction has {item["lines_total"]} criteria lines in {len(item["cohorts"]) + len(item["other_cohorts"])} '
            f'final cohorts, more than one review can cover. The numbered lines of a seeded sample of whole cohorts '
            f'({item["lines_shown"]} lines: cohorts {shown}) are shown for line-level review. The other final cohorts '
            'follow after them with their extracted criteria unnumbered, so that the cohort set and the merges are '
            'judged over every final cohort. Judge screen, cohort_set and overall over the whole extraction, but return '
            'entries in "cohorts" (lines and missing criteria) only for the cohorts whose numbered lines are shown.')


def other_cohort_block(cohort):
    merged = cohort.get('merged_from_names') or []
    head = f'Cohort {cohort["number"]}: "{cohort["name"]}"'
    if len(merged) > 1:
        head += ' (merged from: ' + '; '.join(f'"{name}"' for name in merged) + ')'
    return f'{head}\nExtracted criteria (lines not reviewed here):\n{cohort["criteria"]}'


def render(item, instructions):
    """(system, user) for one trial and document (a ClinicalTrials.gov listing or a full protocol)."""
    document = item.get('document', 'ctgov')
    if item['screen'] == 'yes':
        names = '\n'.join(f'- {name}' for name in item['cohort_names'])
        body = (f'Step 1, screen answer (cancer_treatment_trial): yes\n\nStep 2, cohort names:\n{names}\n\n'
                'Steps 3-5, the final cohorts after merging, each with its numbered criteria lines. Every line shows '
                '[number] and the text, under the heading it was written under. The tags step 5 gave each line are '
                'not shown: tag every line yourself.\n\n' + '\n\n'.join(cohort_block(cohort) for cohort in item['cohorts']))
        if item.get('other_cohorts'):
            body = (subset_note(item) + '\n\n' + body + '\n\nThe other final cohorts (cohort set and merges only):\n\n'
                    + '\n\n'.join(other_cohort_block(cohort) for cohort in item['other_cohorts']))
    else:
        body = 'Step 1, screen answer (cancer_treatment_trial): no\n\nNo cohorts were extracted.'
    tag = 'protocol' if document == 'protocol' else 'listing'
    user = f'<{tag}>\n{item["listing"]}\n</{tag}>\n\n<extraction>\n{body}\n</extraction>'
    return system_prompt(instructions, document), user


def expect(item):
    return dict(cohorts={str(c['number']): [i['number'] for i in c['items']] for c in item['cohorts']})


def validate(answer, expected):
    """Coverage errors: every final cohort and every one of its lines exactly once."""
    errors, wanted = [], expected.get('cohorts', {})
    seen = {}
    for cohort in answer.get('cohorts', []):
        key = str(cohort['cohort'])
        if key in seen:
            errors.append(f'cohort {key} appears twice')
        seen[key] = [line['line'] for line in cohort['lines']]
    if set(seen) != set(wanted):
        errors.append(f'cohorts must be exactly {sorted(wanted, key=int)}; got {sorted(seen, key=int)}')
    for key, numbers in wanted.items():
        got = seen.get(key)
        if got is None:
            continue
        if sorted(got) != sorted(numbers):
            missing, extra = sorted(set(numbers) - set(got)), sorted(set(got) - set(numbers))
            dupes = sorted({n for n in got if got.count(n) > 1})
            errors.append(f'cohort {key}: lines missing {missing}, unknown {extra}, repeated {dupes}')
    return errors


# --- units ---------------------------------------------------------------------------------------------------------

def _worst(severities):
    order = {s: i for i, s in enumerate(SEVERITY)}
    return max(severities, key=order.get, default='none')


def units(item, answer):
    """{unit key: (kind, value, detail)} of one judge's answer."""
    out = {
        'screen': ('screen', answer['screen']['verdict'], dict(reason=answer['screen']['reason'])),
        'cohort_set': ('cohort_set', answer['cohort_set']['verdict'], dict(answer['cohort_set'])),
        'overall': ('overall', answer['overall'], dict(summary=answer['summary'])),
    }
    listing = item['listing']
    for cohort in answer['cohorts']:
        c = cohort['cohort']
        missing = [dict(entry, grounded=quote_found(entry['listing_text'], listing)) for entry in cohort['missing_criteria']]
        out[f'c{c}/missing'] = ('missing', _worst([m['severity'] for m in missing]), dict(missing=missing))
        for line in cohort['lines']:
            key, detail = f'c{c}/l{line["line"]}', dict(line)
            ok = line['fidelity'] in ('verbatim', 'minor_edit')
            out[f'{key}/fidelity'] = ('fidelity', 'ok' if ok else ('major' if line['severity'] == 'major' else 'minor'),
                                      detail)
            if 'key_or_boilerplate' in line:  # a blind answer (an earlier, audit answer gives no tag units)
                out[f'{key}/boilerplate_tag'] = ('boilerplate_tag', line['key_or_boilerplate'], detail)
                out[f'{key}/type_tag'] = ('type_tag', line['inclusion_or_exclusion'], detail)
    return out


def view(item):
    """What the adjudication app shows: the listing and the extraction."""
    document = item.get('document')
    title = item['trial_id'] + {'protocol': ' (protocol)', 'ctgov': ' (ClinicalTrials.gov listing)'}.get(document, '')
    if item.get('other_cohorts'):
        title += f' - lines of {len(item["cohorts"])} of {len(item["cohorts"]) + len(item["other_cohorts"])} cohorts reviewed'
    others = [dict(number=c['number'], name=f'{c["name"]} (lines not reviewed)',
                   merged_from_names=c.get('merged_from_names'), items=[]) for c in item.get('other_cohorts') or []]
    # the lines without the extraction's tags, which are judged blind (pipeline_answer shows one after its decision)
    shown = [dict(c, items=[dict(number=i['number'], heading=i.get('heading'), text=i['text']) for i in c['items']])
             for c in item['cohorts']]
    return dict(kind='extraction', title=title, source=dict(kind='listing', text=item['listing']),
                screen=item['screen'], cohort_names=item['cohort_names'],
                cohorts=sorted(shown + others, key=lambda c: c['number']))


def unit_weight(item, key):
    """A unit's sampling weight: the trial's, and for a line or missing-criteria unit of a line subset also the
    inverse of the share of the trial's lines shown (``line_weight_factor``)."""
    weight = item.get('weight', 1.0)
    if key.startswith('c') and '/' in key:
        weight *= item.get('line_weight_factor', 1.0)
    return weight


def unit_target(item, key):
    """The part of the item a unit is about, for the app (a line's text, a cohort's name)."""
    parts = key.split('/')
    if parts[0].startswith('c') and parts[0][1:].lstrip('-').isdigit():
        cohort = next((c for c in item['cohorts'] if str(c['number']) == parts[0][1:]), None)
        if cohort and len(parts) > 2:
            line = next((i for i in cohort['items'] if f'l{i["number"]}' == parts[1]), None)
            if line:
                heading = f' under "{line["heading"].rstrip(":")}"' if line.get('heading') else ''
                return f'Cohort {cohort["number"]}, line [{line["number"]}]{heading}: {line["text"]}'
        if cohort:
            return f'Cohort {cohort["number"]}: {cohort["name"]}'
    return dict(screen=f'Screen answer: {item["screen"]}', cohort_set='The set of final cohorts',
                overall='The extraction as a whole').get(parts[0], key)


def absolute_choices(item, key):
    """The screen unit's choices in absolute terms: [(value, label)], yes then no, each marked as screened or not, and
    no other labels; None for the other units. The screen is an audit (the judges see the extraction's answer), so its
    values say how the answer compares with the extraction's (correct, incorrect); the line tags are judged blind and
    decided as the tags themselves."""
    if key != 'screen':
        return None
    current = str(item.get('screen', '')).lower()
    if current not in ('yes', 'no'):
        return None
    return [('correct' if answer == current else 'incorrect',
             f'{answer} ({"as screened" if answer == current else "the screen is wrong"})')
            for answer in ('yes', 'no')], {}


def pipeline_answer(item, key):
    """What the extraction itself answered for a unit judged blind (a line's tag), shown only after its decision;
    None for the other units."""
    parts = key.split('/')
    if len(parts) != 3 or parts[2] not in ('boilerplate_tag', 'type_tag'):
        return None
    cohort = next((c for c in item['cohorts'] if f'c{c["number"]}' == parts[0]), None)
    line = next((i for i in cohort['items'] if f'l{i["number"]}' == parts[1]), None) if cohort else None
    if line is None:
        return None
    if parts[2] == 'boilerplate_tag':
        return dict(label="The extraction's tag", value='boilerplate' if line['boilerplate'] else 'key')
    return dict(label="The extraction's tag", value=str(line['criterion_type']).lower())


# --- building (where the data lives: the extraction outputs and the frozen prompts) -------------------------------------------------

def build(fidelity_dir, frozen, n, seed):
    """Seeded, stratified trials of the extraction stage: the rejected trial(s), multi-cohort trials with a merge,
    multi-cohort trials without one, and single-cohort trials. Returns (items, instructions, design).

    Two extraction layouts:
    - training's frozen programs (``cohorts.py``'s default; ``deboilerplate_v4.json`` beside the outputs):
      ``frozen`` is dict(step1=, step2=), the prompt folders of the two code snapshots;
    - a code snapshot (``--extraction-source``; one ``0d_extract_ctgov_cohorts.py`` pass): ``frozen`` is the
      snapshot's prompt folder. Its prompts are checked against the hashes in the extraction's ``manifest.json`` and
      each checkpoint; the merged cohorts' ``merged_from`` indexes the unmerged rows
      (``trial_cohort_lineitems_unmerged.csv``)."""
    import csv
    import gzip
    import json
    import random
    import sys
    from pathlib import Path
    from matchminer_ai.trials.cohort_workflow import ctgov_trial_text  # identical to the frozen registry_trial_text

    csv.field_size_limit(sys.maxsize)
    root = Path(fidelity_dir) / 'extraction'
    instructions, hashes = {}, {}
    snapshot = not isinstance(frozen, dict)
    for step in STEPS:
        folder = Path(frozen) if snapshot else frozen['step2' if step == 'deboilerplate' else 'step1']
        source = folder / f'trial.cohorts.{step}.user.txt'
        instructions[step] = source.read_text().removesuffix('\n')  # load_prompt_text: only the final newline
        hashes[step] = __import__('hashlib').sha256(instructions[step].encode()).hexdigest()
    if snapshot:
        manifest = json.loads((root / 'extraction' / 'manifest.json').read_text())['identity']
        recorded = dict(manifest['prompt_sha256'], merge=manifest['merge']['prompt_sha256'],
                        deboilerplate=manifest['deboilerplate']['prompt_sha256'])
        for step in STEPS:
            if recorded[step] != hashes[step]:
                raise ValueError(f'The snapshot {step} prompt is not the one the extraction used')
        unmerged_rows = {}
        for row in csv.DictReader((root / 'trial_cohort_lineitems_unmerged.csv').open()):
            unmerged_rows.setdefault(row['trial_id'], []).append(row)
    else:
        recorded = json.loads((root / 'deboilerplate_v4.json').read_text())['prompt_sha256']
        if recorded != hashes['deboilerplate']:
            raise ValueError('The frozen deboilerplate prompt is not the one the extraction used')

    listings = {row['nct_id']: row for row in map(json.loads, (root / 'trials.jsonl').open())}
    screened = {row['nct_id']: row['cancer_treatment_trial'] for row in csv.DictReader((root / 'trials_with_cohorts.csv').open())}
    cohorts = {}
    for row in csv.DictReader((root / 'trial_cohort_lineitems_deboilerplated.csv').open()):
        cohorts.setdefault(row['trial_id'], []).append(row)

    def checkpoint(trial):
        data = json.loads(gzip.open(root / 'extraction' / 'checkpoints' / f'{trial}.json.gz').read())
        steps = data['metadata']['prompt_sha256_by_step']
        for step in ('screen', 'list', 'criteria'):
            if steps[step] != hashes[step]:
                raise ValueError(f'{trial}: the frozen {step} prompt is not the one the extraction used')
        merge_sha = (data.get('merge') or {}).get('prompt_sha256')
        if merge_sha and merge_sha != hashes['merge']:
            raise ValueError(f'{trial}: the frozen merge prompt is not the one the extraction used')
        deboilerplate_sha = (data.get('deboilerplate') or {}).get('prompt_sha256')
        if deboilerplate_sha and deboilerplate_sha != hashes['deboilerplate']:
            raise ValueError(f'{trial}: the deboilerplate prompt is not the one the extraction used')
        return data

    def unmerged_names(trial, data):
        if snapshot:
            rows = sorted(unmerged_rows.get(trial, []), key=lambda r: int(r['cohort_number']))
            return [r['cohort_name'] for r in rows]
        return [r['cohort_name'] for r in data.get('unmerged_cohort_rows') or data.get('cohort_rows') or []]

    strata = {'rejected': [], 'merged': [], 'multi': [], 'single': []}
    for trial in sorted(listings):
        rows = cohorts.get(trial, [])
        if screened.get(trial) != 'yes':
            strata['rejected'].append(trial)
        elif any(len(json.loads(r['merged_from'] or '[]')) > 1 for r in rows):
            strata['merged'].append(trial)
        elif len(rows) > 1:
            strata['multi'].append(trial)
        else:
            strata['single'].append(trial)
    rng = random.Random(f'{seed}:extraction')
    take = {'rejected': min(1, len(strata['rejected']))}
    rest = n - take['rejected']
    for i, name in enumerate(('merged', 'multi', 'single')):
        take[name] = min(len(strata[name]), rest // 3 + (1 if i < rest % 3 else 0))
    items = []
    for name, size in take.items():
        for trial in sorted(rng.sample(strata[name], size)):
            data, listing = checkpoint(trial), listings[trial]
            unmerged = unmerged_names(trial, data)
            names = json.loads(data['metadata']['trial_responses'][trial]['list']['answer'])['cohorts'] \
                if screened[trial] == 'yes' else []
            final = []
            for row in sorted(cohorts.get(trial, []), key=lambda r: int(r['cohort_number'])):
                merged_from = json.loads(row['merged_from'] or '[]')
                final.append(dict(number=int(row['cohort_number']), name=row['cohort_name'],
                                  merged_from_names=[unmerged[i] for i in merged_from if i < len(unmerged)],
                                  items=json.loads(row['cohort_criteria_items'])))
            items.append(dict(item_id=trial, trial_id=trial, stratum=name, weight=len(strata[name]) / size,
                              listing=ctgov_trial_text(listing['title'], listing['brief_summary'],
                                                       listing['eligibility_criteria']),
                              screen=screened[trial], cohort_names=names, cohorts=final))
    design = dict(strata={name: len(ids) for name, ids in strata.items()}, sampled=take, prompt_sha256=hashes,
                  layout='snapshot' if snapshot else 'frozen programs')
    return items, instructions, design


LINE_CAP = 300  # numbered lines per review: Gemini 4 Neon writes ~180 output tokens a line within its 65,536 per answer


def line_subset(cohorts, trial, document, seed, cap=LINE_CAP):
    """(shown, others): every cohort when the lines fit in ``cap``, else whole cohorts in a seeded order (sha256 of
    seed, trial, document and cohort number), each added while the shown lines stay within ``cap`` (at least one)."""
    from matchminer_ai.training.trialspace.data import digest
    if sum(len(c['items']) for c in cohorts) <= cap:
        return cohorts, []
    shown, total = [], 0
    for cohort in sorted(cohorts, key=lambda c: digest([seed, trial, document, c['number']])):
        if not shown or total + len(cohort['items']) <= cap:
            shown.append(cohort)
            total += len(cohort['items'])
    chosen = {c['number'] for c in shown}
    return sorted(shown, key=lambda c: c['number']), [c for c in cohorts if c['number'] not in chosen]


def build_oa(trial_data, prompts_dir, n, seed):
    """Seeded OA trials judged twice, on the protocol extraction and on the ClinicalTrials.gov listing extraction
    (user, 2026-12-05: "judge 50 OA protocols and their ctgov listings"). Returns (items, instructions, design).

    ``trial_data``: the OA trial folder (``inputs.csv``; ``protocol/`` and ``ctgov/``, each with ``run_metadata.json``,
    ``cohorts.parquet`` and ``trials/<id>/``). Trials: those with a usable protocol and both extractions, stratified
    by the protocol extraction as ``build`` stratifies (one rejected trial, then merged, multi-cohort and
    single-cohort). Each trial gives a ``<id>-protocol`` and a ``<id>-ctgov`` item with the trial's weight.

    The documents are what the extractor read: the protocol's text file (checked against the recorded sha256 and
    length) and ``ctgov_trial_text`` of the listing. Both runs' five prompt hashes must be those of ``prompts_dir``.
    A merged cohort's ``merged_from`` indexes the cohorts the criteria step assembled (identical criteria are joined
    in code first). An extraction over ``LINE_CAP`` lines has its lines judged for a seeded subset of whole cohorts
    (``line_subset``); its other cohorts are shown with their criteria for the cohort set and merges, and its line
    units weigh ``line_weight_factor`` = lines / lines shown."""
    import hashlib
    import json
    import random
    from pathlib import Path
    import pandas as pd
    from matchminer_ai.trials.cohort_workflow import ctgov_trial_text

    root = Path(trial_data)
    instructions, hashes = {}, {}
    for step in STEPS:
        instructions[step] = (Path(prompts_dir) / f'trial.cohorts.{step}.user.txt').read_text().removesuffix('\n')
        hashes[step] = hashlib.sha256(instructions[step].encode()).hexdigest()
    runs, tables = {}, {}
    for document in ('protocol', 'ctgov'):
        meta = json.loads((root / document / 'run_metadata.json').read_text())
        recorded = dict(meta['extraction']['prompt_sha256_by_step'], merge=meta['merge']['prompt_sha256'],
                        deboilerplate=meta['boilerplate']['prompt_sha256'])
        for step in STEPS:
            if recorded[step] != hashes[step]:
                raise ValueError(f'The {document} extraction used another {step} prompt than {prompts_dir}')
        runs[document] = meta
        frame = pd.read_parquet(root / document / 'cohorts.parquet')
        tables[document] = {t: g.sort_values('cohort_number') for t, g in frame.groupby('trial_id')}
    inputs = pd.read_csv(root / 'inputs.csv', usecols=['trial_id', 'protocol_excluded_reason'])
    usable = set(inputs[inputs.protocol_excluded_reason.isna()].trial_id)
    decisions = {d: runs[d]['extraction']['trial_decisions'] for d in runs}
    trials = sorted(usable & set(decisions['protocol']) & set(decisions['ctgov']))
    listings = {row['trial_id']: row for row in map(json.loads, (root / 'ctgov' / 'listings.jsonl').open())}

    def screen(document, trial):
        return decisions[document][trial]['cancer_treatment_trial']

    def merged(document, trial):
        rows = tables[document].get(trial)
        return rows is not None and any(len(json.loads(m or '[]')) > 1 for m in rows.merged_from)

    strata = {'rejected': [], 'merged': [], 'multi': [], 'single': []}
    for trial in trials:
        rows = tables['protocol'].get(trial)
        if screen('protocol', trial) != 'yes':
            strata['rejected'].append(trial)
        elif merged('protocol', trial):
            strata['merged'].append(trial)
        elif rows is not None and len(rows) > 1:
            strata['multi'].append(trial)
        else:
            strata['single'].append(trial)
    rng = random.Random(f'{seed}:extraction-oa')
    take = {'rejected': min(1, len(strata['rejected']))}
    rest = n - take['rejected']
    for i, name in enumerate(('merged', 'multi', 'single')):
        take[name] = min(len(strata[name]), rest // 3 + (1 if i < rest % 3 else 0))

    def document_text(document, trial):
        if document == 'ctgov':
            listing = listings[trial]
            return ctgov_trial_text(listing['trial_title'], listing['brief_summary'], listing['eligibility_criteria'])
        source = runs['protocol']['extraction']['source_documents'][trial]
        raw = Path(source['protocol_path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != source['sha256']:
            raise ValueError(f'{trial}: the protocol file is not the one the extraction read')
        text = raw.decode('utf-8-sig').replace('\x00', '').strip()
        if len(text) != source['character_count']:
            raise ValueError(f'{trial}: the protocol text length differs from the extraction\'s')
        return text

    def check_trial_files(document, trial):
        """The trial's own records: its extraction and line tags, and its merge when this run sent one (a trial
        with one assembled cohort sends none, and a merge.json left from an earlier run is not this run's)."""
        folder = root / document / 'trials' / trial
        merged_here = trial in (runs[document]['merge'].get('trial_attempts') or {})
        for name in ('extraction.json', 'deboilerplate.json', 'merge.json'):
            path = folder / name
            if not path.exists() or (name == 'merge.json' and not merged_here):
                continue
            data = json.loads(path.read_text())
            if name == 'extraction.json':
                for step, value in data['prompt_sha256_by_step'].items():
                    if value != hashes[step]:
                        raise ValueError(f'{trial} ({document}): its {step} prompt differs')
            elif data.get('prompt_sha256') != hashes['merge' if name == 'merge.json' else 'deboilerplate']:
                raise ValueError(f'{trial} ({document}): its {name} prompt differs')

    items, subsets = [], {}
    for name, size in take.items():
        weight = len(strata[name]) / size if size else 0.0
        for trial in sorted(rng.sample(strata[name], size)):
            for document in ('protocol', 'ctgov'):
                check_trial_files(document, trial)
                yes = screen(document, trial) == 'yes'
                extraction = runs[document]['extraction']
                names = list(extraction['trial_cohort_names'].get(trial) or []) if yes else []
                assembled = [c['cohort_name'] for c in decisions[document][trial].get('cohorts') or []]
                final = []
                rows = tables[document].get(trial)
                for row in ([] if rows is None or not yes else rows.itertuples()):
                    merged_from = json.loads(row.merged_from or '[]')
                    final.append(dict(number=int(row.cohort_number), name=row.cohort_name,
                                      merged_from_names=[assembled[i] for i in merged_from if i < len(assembled)],
                                      items=json.loads(row.cohort_criteria_items), criteria=row.cohort_eligibility_criteria))
                shown, others = line_subset(final, trial, document, seed)
                total, visible = sum(len(c['items']) for c in final), sum(len(c['items']) for c in shown)
                item = dict(item_id=f'{trial}-{document}', trial_id=trial, document=document, stratum=name,
                            weight=weight, listing=document_text(document, trial), screen=screen(document, trial),
                            cohort_names=names, cohorts=[{k: v for k, v in c.items() if k != 'criteria'} for c in shown],
                            lines_total=total, lines_shown=visible)
                if others:
                    item.update(other_cohorts=others, line_weight_factor=total / visible if visible else 1.0)
                    subsets[item['item_id']] = dict(lines=total, shown=visible, cohorts=len(final), cohorts_shown=len(shown))
                items.append(item)
    design = dict(source='oa', trials=len(trials), strata={k: len(v) for k, v in strata.items()}, sampled=take,
                  prompt_sha256=hashes, line_cap=LINE_CAP, line_subsets=subsets,
                  screens_disagree=sum(screen('protocol', t) != screen('ctgov', t)
                                       for t in {i['trial_id'] for i in items}))
    return items, instructions, design
