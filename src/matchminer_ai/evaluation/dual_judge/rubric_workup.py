"""Component E: guideline workup items documented as done, judged blind, against the concordance methods (PHI).

User, 2026-12-22, after the decision-model workup method's zero-shot pilot on the anchored SOC sample (the three methods
agree poorly: compiled extraction queries, Claude reading the full notes, the base d1-2B decision model): "i think we
should do some adjudication", with two judges and the user, starting with a couple of patients, from a stratified,
weighted sample.

One item per sampled patient: their notes through the anchor note and the workup items of the guideline space the
concordance review matched them to (history-and-physical items left out, as the review leaves them out). Each judge
reads the notes and answers every item (``done``, ``partly_done``, ``not_done``, ``not_applicable`` or ``unclear``);
one unit per workup item is the reference the methods are scored against. The methods' answers are never shown to the
judges; the adjudication app shows them only after a unit is decided (``pipeline_answer``).

The sample (``build_concordance``): patients of a concordance run folder (``prepared/`` and the three methods'
``item_results.parquet``), stratified by the share of their items on which the three methods' categories are not all
equal (under 1/3, 1/3 to 2/3, over 2/3), the same number drawn from each stratum; weights (stratum size / sampled)
give population rates. Patients with more than ``MAX_NOTE_CHARS`` of notes are not sampled (the design counts them).
The items are in a seeded random order, so a live test of the first few (``judge_worker --limit``) is a random draw.
"""
from matchminer_ai.evaluation.dual_judge.judging import prompt_text, quote_found

NAME = 'workup'
PROMPT = 'judge.workup.txt'
MAX_OUTPUT_TOKENS = 32000
MAX_NOTE_CHARS = 1_200_000
VALUES = ['done', 'partly_done', 'not_done', 'not_applicable', 'unclear']
# The concordance run's method folders and names, in the order the adjudication app reveals them
METHODS = (('decision_model', 'assessment_decision_model', 'Decision model (base d1-2B)'),
           ('queries', 'assessment', 'Compiled extraction queries'),
           ('full_notes', 'assessment_full_notes', 'Claude, full notes'))
# A method's own status in the reference's terms (its applicability decides not_applicable first)
FACTUAL = dict(met='done', done_not_recommended='done', completed='done', partially_completed='partly_done',
               not_met='not_done', not_documented='not_done', not_done='not_done', planned='not_done',
               not_applicable='not_applicable', unknown='unclear', unclear='unclear', error='unclear')
# Strata: the share of a patient's items on which the three methods' categories are not all equal
STRATA = ('mostly_agree', 'mixed', 'mostly_disagree')  # under 1/3, 1/3 to 2/3, over 2/3

_text = {'type': 'string'}
SCHEMA = {
    'type': 'object',
    'required': ['items'],
    'properties': {'items': {'type': 'array', 'items': {
        'type': 'object',
        'required': ['index', 'answer', 'evidence', 'reason'],
        'properties': {
            'index': {'type': 'integer'},
            'answer': {'enum': VALUES},
            'evidence': {'type': 'array', 'items': {'type': 'object', 'required': ['date', 'quote'],
                                                    'properties': {'date': _text, 'quote': _text}}},
            'reason': _text,
        }}}},
}
KINDS = {'workup': dict(label='Workup item documented as done (blind)', values=VALUES)}


# --- requests, answers and units -----------------------------------------------------------------------------------

def _about(entry):
    about = (entry.get('conditions') or '').strip()
    if entry.get('recommends_against'):
        about = (about + ' ' if about else '') + '(The guideline advises against this step.)'
    return about


def render(item, instructions):
    lines = []
    for entry in item['workup']:
        lines.append(f'[{entry["index"]}] {entry["name"]}')
        if _about(entry):
            lines.append(f'    About this item: {_about(entry)}')
    user = (f'<clinical_notes>\n{item["notes"]}\n</clinical_notes>\n\n'
            f'The anchor note is dated {item["as_of"]}: judge as of that date.\n\n'
            f'Guideline space (the patient population the items are recommended for): {item["space"]}\n\n'
            'Workup items:\n' + '\n'.join(lines))
    return prompt_text(PROMPT).rstrip('\n'), user


def expect(item):
    return {'indices': [entry['index'] for entry in item['workup']]}


def validate(answer, expected):
    errors = []
    given = [entry.get('index') for entry in answer.get('items') or []]
    wanted = expected.get('indices') or []
    if sorted(given) != sorted(wanted):
        missing = sorted(set(wanted) - set(given))
        extra = sorted(set(given) - set(wanted))
        repeated = sorted({i for i in given if given.count(i) > 1})
        errors.append(f'items must answer every index once: missing {missing}, unknown {extra}, repeated {repeated}')
    for entry in answer.get('items') or []:
        if entry.get('answer') in ('done', 'partly_done', 'not_applicable') and not entry.get('evidence'):
            errors.append(f'item {entry.get("index")}: "{entry.get("answer")}" needs at least one quoted passage')
    return errors


def units(item, answer):
    out = {}
    for entry in answer['items']:
        evidence = [dict(e, grounded=quote_found(e['quote'], item['notes'])) for e in entry['evidence']]
        out[str(entry['index'])] = ('workup', entry['answer'], dict(entry, evidence=evidence))
    return out


def _entry(item, key):
    return next(e for e in item['workup'] if str(e['index']) == str(key))


def method_answer(found):
    """A method's answer to one item in the reference's terms, or None when the method has no row."""
    if not found:
        return None
    if found.get('applicability') == 'not_applicable':
        return 'not_applicable'
    return FACTUAL.get(found.get('raw_status'), 'unclear')


def pipeline_answer(item, key):
    """The three methods' answers, shown only after the unit is decided: the decision model's (with P(done)) as the
    value, the others in the text."""
    methods = _entry(item, key)['methods']
    d1 = methods.get('decision_model') or {}
    p_done = d1.get('p_done')
    label = METHODS[0][2] + (f', P(done) = {p_done:.2f}' if isinstance(p_done, (int, float)) else '')
    others = [f'{name}: {(method_answer(methods.get(m)) or "no answer").replace("_", " ")}'
              + (f' ({methods[m]["raw_status"].replace("_", " ")})' if methods.get(m) else '')
              for m, _, name in METHODS[1:]]
    return dict(label=label, value=method_answer(d1) or 'no answer', text='; '.join(others) + '.')


def view(item):
    return dict(kind='workup', title=f'{item["item_id"]} · {item["space"]}', source=dict(kind='notes', text=item['notes']),
                as_of=item['as_of'], space=item['space'],
                items=[dict(index=e['index'], name=e['name'], about=_about(e)) for e in item['workup']])


def unit_target(item, key):
    entry = _entry(item, key)
    about = _about(entry)
    return (f'[{entry["index"]}] {entry["name"]}' + (f' ({about})' if about else '')
            + f': documented as done by the anchor date ({item["as_of"]})?')


# --- metrics -------------------------------------------------------------------------------------------------------

def results(units, ref, items):
    """Each method's answers against the reference (units with a reference other than unclear), weighted to the
    population the patients were drawn from: agreement on the five answers, and done as a screening test (reference
    done against not done). For the decision model also the AUROC of P(done) and agreement at each cutoff."""
    from matchminer_ai.evaluation.dual_judge.metrics import auroc, rate, scored

    by_id = {i['item_id']: i for i in items}
    graded = []
    for u in units:
        truth = ref.get(u['unit_id'])
        if u['kind'] != 'workup' or truth in (None, 'unclear') or u['item_id'] not in by_id:
            continue
        graded.append((u, truth, _entry(by_id[u['item_id']], u['key'])['methods']))
    out = {'reference answers': {v: sum(t == v for _, t, _ in graded) for v in VALUES if v != 'unclear'}}
    for method, _, name in METHODS:
        rows = [(u['item_id'], u['weight'], truth, method_answer(methods.get(method))) for u, truth, methods in graded]
        out[name] = {
            'agrees with the reference': rate([(i, w, int(t == a)) for i, w, t, a in rows]),
            'done: sensitivity (says done where the reference is done)': rate(
                [(i, w, int(a == 'done')) for i, w, t, a in rows if t == 'done']),
            'done: PPV (reference done where it says done)': rate(
                [(i, w, int(t == 'done')) for i, w, t, a in rows if a == 'done']),
            'not done: NPV (reference not done where it says not done)': rate(
                [(i, w, int(t == 'not_done')) for i, w, t, a in rows if a == 'not_done']),
            'unclear (no decision)': rate([(i, w, int(a in ('unclear', None))) for i, w, t, a in rows]),
        }
    scores = [(u['item_id'], u['weight'], int(truth == 'done'), methods['decision_model']['p_done'])
              for u, truth, methods in graded if truth in ('done', 'not_done')
              and isinstance((methods.get('decision_model') or {}).get('p_done'), (int, float))]
    if scores:
        out['decision model P(done): AUROC, reference done vs not done'] = scored(scores, auroc)
        out['decision model P(done): agreement at each cutoff'] = {
            f'{cut:.2f}': rate([(i, w, int((p >= cut) == bool(y))) for i, w, y, p in scores])
            for cut in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)}
    return out


# --- building (where the data lives: the concordance run folder) ---------------------------------------------------

def notes_text(frame):
    """The notes oldest first (undated first), each under '[Note N · date · type]', verbatim."""
    import pandas as pd

    frame = frame.assign(sort_date=pd.to_datetime(frame.note_date, errors='coerce'), sort_order=range(len(frame)))
    frame = frame.sort_values(['sort_date', 'sort_order'], na_position='first', kind='mergesort')
    parts = []
    for n, row in enumerate(frame.itertuples(index=False), 1):
        date = str(row.note_date)[:10] if pd.notna(row.sort_date) else 'undated'
        kind = str(row.note_type).strip() if isinstance(row.note_type, str) and row.note_type.strip() else 'note'
        parts.append(f'[Note {n} · {date} · {kind}]\n{str(row.note_text).strip()}')
    return '\n\n'.join(parts)


def _stratum(share):
    if share < 1 / 3:
        return 'mostly_agree'
    return 'mixed' if share <= 2 / 3 else 'mostly_disagree'


def draw(shares, size, seed):
    """shares: {patient: share of items the methods disagree on}. The same number per stratum (fewer where a stratum
    is smaller, the rest spread over the others), seeded. Returns ([(patient, stratum, weight)], design)."""
    import random
    rng = random.Random(f'{seed}:workup')
    pools = {name: sorted(p for p, s in shares.items() if _stratum(s) == name) for name in STRATA}
    counts = {name: 0 for name in pools}
    while sum(counts.values()) < min(size, len(shares)):
        open_ = [n for n in pools if counts[n] < len(pools[n])]
        counts[min(open_, key=lambda n: (counts[n], STRATA.index(n)))] += 1
    chosen, design = [], dict(strata={n: len(p) for n, p in pools.items()}, sampled=counts)
    for name, pool in pools.items():
        for patient in sorted(rng.sample(pool, counts[name])):
            chosen.append((patient, name, len(pool) / max(1, counts[name])))
    rng.shuffle(chosen)
    return chosen, design


def build_concordance(folder, size, seed):
    """The sample of a concordance run folder (``prepared/``, ``assessment/``, ``assessment_full_notes/``,
    ``assessment_decision_model/``): patients with every method's results on the same items. Items carry the notes
    (PHI), the workup items and the methods' answers under an opaque item id, never the patient id."""
    from pathlib import Path
    import pandas as pd
    from matchminer_ai.population.prepare import load_prepared_population

    folder = Path(folder)
    key = ['patient_id', 'space_trial_id', 'item_index']
    frames = {}
    for method, sub, _ in METHODS:
        columns = key + ['space_name', 'item_name', 'item_conditions', 'raw_status', 'applicability', 'category',
                         'recommends_against']
        frame = pd.read_parquet(folder / sub / 'item_results.parquet')
        extra = [c for c in ('p_done', 'p_planned', 'p_applies') if c in frame]
        frames[method] = frame[columns + extra]
    merged = frames['decision_model'][key + ['space_name', 'item_name', 'item_conditions', 'recommends_against']]
    for method in frames:
        merged = merged.merge(frames[method][key + ['category']].rename(columns={'category': method}), on=key)
    merged['disagree'] = merged[[m for m, _, _ in METHODS]].nunique(axis=1) > 1
    shares = merged.groupby('patient_id').disagree.mean().to_dict()
    prepared = load_prepared_population(folder / 'prepared')
    notes = prepared.notes
    chars = notes.note_text.fillna('').str.len().groupby(notes.patient_id).sum().to_dict()
    too_long = sorted(p for p in shares if chars.get(p, 0) > MAX_NOTE_CHARS)
    chosen, design = draw({p: s for p, s in shares.items() if p not in too_long}, size, seed)
    anchors = prepared.anchors.set_index('patient_id').anchor_date.to_dict()
    lookup = {m: f.set_index(key).to_dict('index') for m, f in frames.items()}
    items, after_anchor = [], 0
    for patient, stratum, weight in chosen:
        rows = merged[merged.patient_id == patient].sort_values('item_index')
        frame = notes[notes.patient_id == patient]
        as_of = str(anchors[patient])[:10]
        after_anchor += int((pd.to_datetime(frame.note_date, errors='coerce') > pd.Timestamp(as_of) + pd.Timedelta(days=1)).sum())
        workup = []
        for row in rows.itertuples(index=False):
            at = (row.patient_id, row.space_trial_id, row.item_index)
            methods = {}
            for method in frames:
                found = lookup[method].get(at)
                if found:
                    methods[method] = {k: (None if isinstance(v, float) and v != v else v) for k, v in found.items()
                                       if k in ('raw_status', 'applicability', 'category', 'p_done', 'p_planned',
                                                'p_applies')}
            workup.append(dict(index=int(row.item_index), name=row.item_name,
                               conditions=row.item_conditions if isinstance(row.item_conditions, str) else '',
                               recommends_against=bool(row.recommends_against), methods=methods))
        items.append(dict(item_id=f'W{len(items) + 1:03d}', stratum=stratum, weight=weight, as_of=as_of,
                          space=rows.space_name.iloc[0], notes=notes_text(frame), note_rows=len(frame),
                          workup=workup))
    design.update(source='concordance', folder=folder.name, patients=len(shares), too_long=len(too_long),
                  items_per_patient=round(merged.groupby('patient_id').size().mean(), 2),
                  notes_after_anchor=after_anchor, workup_items=sum(len(i['workup']) for i in items))
    return items, {}, design
