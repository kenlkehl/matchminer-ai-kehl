"""Component D: a summary's New treatment reasonable call against the notes it was made from (PHI), judged blind.

User, 2026-12-08: "we need some LLM as judge eval of the patient treatment change calls". The summarizer's third
section (since 2026-11-30) answers Yes or No: is considering a new anti-cancer treatment reasonable for the patient as
of the most recent note? Each judge reads the patient's notes as the summarizer read them (sorted by date, repeated
sentences removed, dated headers, Epic plan headers labeled; ``matchminer_ai.patients.prepare``) and the summarizer's
rules for the section (from its primer prompt), and makes the call itself; the summary's call is never shown to the
judges. One unit per patient (``new_treatment``: yes or no) is the reference the summary's call is scored against.
The adjudication app shows the summary's call and its reason only after the unit is decided.

The real sample (``build_oa``, user 2026-12-08): OA patients summarized as of their latest note with a note in the
90 days before the snapshot's latest note, stratified by the summary's call (100 Yes, 100 No) and, within a call,
by note volume (proportional allocation); weights (stratum size / sampled) give population rates. ``build_synthetic``
draws a small synthetic sample the same way, for a pilot without PHI.

A record longer than ``MAX_NOTE_CHARS`` keeps its most recent notes (about 600k Claude tokens); the request says from
which date the notes are shown.
"""
import re

from matchminer_ai.evaluation.dual_judge.judging import prompt_text, quote_found

NAME = 'new_treatment'
PROMPT = 'judge.new_treatment.txt'
MAX_OUTPUT_TOKENS = 32000
MAX_NOTE_CHARS = 1_200_000
YES_RULES = ['new_diagnosis', 'progression', 'toxicity_ended_treatment', 'adjuvant', 'next_phase']
NO_RULES = ['hospice_or_decision_to_stop', 'observation_or_deferral', 'no_condition']
# Note volume in tokens (characters / 4), as rubric_summary.STRATA
VOLUME = (('under_20k', 0, 20_000), ('20k_80k', 20_000, 80_000), ('80k_300k', 80_000, 300_000),
          ('300k_plus', 300_000, None))

_text = {'type': 'string'}
SCHEMA = {
    'type': 'object',
    'required': ['answer', 'rule', 'evidence', 'reason', 'borderline'],
    'properties': {
        'answer': {'enum': ['yes', 'no']},
        'rule': {'enum': YES_RULES + NO_RULES},
        'evidence': {'type': 'array', 'items': {'type': 'object', 'required': ['date', 'quote'],
                                                'properties': {'date': _text, 'quote': _text}}},
        'reason': _text,
        'borderline': {'type': 'boolean'},
    },
}
KINDS = {'new_treatment': dict(label='New treatment reasonable (blind)', values=['yes', 'no'])}


# --- the summarizer's rules ------------------------------------------------------------------------------------------

_SECTION = re.compile(r'^New treatment reasonable:\n\((.*?)\)\n', re.M | re.S)
_SKIN = re.compile(r'^Do not consider localized basal cell.*$', re.M)


def section_rules(primer):
    """The summarizer primer's own instructions for the New treatment reasonable section, verbatim, and its rule on
    which lesions are not cancers. A primer without the section is an error (its summaries have no call)."""
    found = _SECTION.search(primer)
    if not found:
        raise ValueError("the summarizer's primer has no New treatment reasonable section")
    skin = _SKIN.search(primer)
    return found.group(1).strip() + ('\n\n' + skin.group(0).strip() if skin else '')


def system_prompt(instructions):
    return '\n'.join([prompt_text(PROMPT).rstrip('\n'), '', "THE SUMMARIZER'S RULES",
                      'The section is "New treatment reasonable:", described to the summarizer as follows.', '',
                      instructions['rules']])


# --- requests, answers and units -----------------------------------------------------------------------------------

def render(item, instructions):
    shown = (f' The record is very long, so its notes dated before {item["first_shown"]} are left out; judge from the '
             'notes shown.' if item.get('first_shown') else '')
    user = (f'<clinical_notes>\n{item["notes"]}\n</clinical_notes>\n\n'
            f'The most recent note is dated {item["as_of"]}.{shown} Make the call as of that note.')
    return system_prompt(instructions), user


def expect(item):
    return {}


def validate(answer, expected):
    errors = []
    rules = YES_RULES if answer.get('answer') == 'yes' else NO_RULES
    if answer.get('rule') not in rules:
        errors.append(f'rule must be one of {rules} when answer is {answer.get("answer")!r}')
    if not answer.get('evidence'):
        errors.append('evidence must name at least one dated event from the notes')
    return errors


def units(item, answer):
    evidence = [dict(e, grounded=quote_found(e['quote'], item['notes'])) for e in answer['evidence']]
    return {'new_treatment': ('new_treatment', answer['answer'], dict(answer, evidence=evidence))}


def pipeline_answer(item, key):
    """The summary's own call and its reason, shown only after the unit is decided."""
    if key == 'new_treatment' and item.get('call') in ('yes', 'no'):
        return dict(label="The summary's answer", value=item['call'], text=item.get('call_text') or '')
    return None


def view(item):
    return dict(kind='new_treatment', title=item['item_id'], source=dict(kind='notes', text=item['notes']),
                as_of=item['as_of'], first_shown=item.get('first_shown'))


def unit_target(item, key):
    return (f'New treatment reasonable as of the most recent note ({item["as_of"]}): under the summarizer\'s rules, '
            'is considering a new anti-cancer treatment reasonable for the patient?')


# --- building (where the data lives: notes and summaries) ----------------------------------------------------------

def volume_stratum(characters):
    tokens = characters / 4
    return next(name for name, low, high in VOLUME if tokens >= low and (high is None or tokens < high))


def fit_notes(frame, cap=MAX_NOTE_CHARS):
    """(text, first date shown or None): the record as the summarizer read it (``rubric_summary.notes_text``); a
    record longer than ``cap`` keeps its most recent notes, the fewest left out that fit."""
    import pandas as pd
    from matchminer_ai.evaluation.dual_judge.rubric_summary import notes_text

    frame = frame.assign(_order=range(len(frame))).sort_values(
        ['note_date', '_order'], key=lambda c: pd.to_datetime(c, errors='coerce') if c.name == 'note_date' else c,
        kind='mergesort', na_position='first').drop(columns='_order').reset_index(drop=True)
    text = notes_text(frame)
    if len(text) <= cap:
        return text, None
    low, high = 1, len(frame) - 1  # the smallest number of oldest notes left out that fits
    while low < high:
        middle = (low + high) // 2
        if len(notes_text(frame.iloc[middle:])) <= cap:
            high = middle
        else:
            low = middle + 1
    return notes_text(frame.iloc[low:]), str(frame.note_date.iloc[low])[:10]


def allocate(n, pools):
    """Seeded-free proportional allocation of ``n`` over pools (largest remainder), at most each pool's size."""
    total = sum(len(p) for p in pools.values())
    if not total:
        return {k: 0 for k in pools}
    exact = {k: n * len(p) / total for k, p in pools.items()}
    counts = {k: min(len(pools[k]), int(v)) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - int(exact[k]), reverse=True):
        if sum(counts.values()) >= min(n, total):
            break
        if counts[k] < len(pools[k]):
            counts[k] += 1
    while sum(counts.values()) < min(n, total):  # a pool too small for its share: the rest go where patients are left
        k = max((k for k in pools if counts[k] < len(pools[k])), key=lambda k: len(pools[k]) - counts[k])
        counts[k] += 1
    return counts


def draw(patients, sizes, seed):
    """patients: {id: (call, characters)}. A seeded sample, ``sizes`` per call ({'yes': n, 'no': n}), allocated in
    proportion to note volume within each call. Returns ([(id, call, stratum, weight)], design)."""
    import random
    rng = random.Random(f'{seed}:new_treatment')
    chosen, design = [], dict(strata={}, sampled={})
    for call, n in sizes.items():
        pools = {name: sorted(p for p, (c, chars) in patients.items() if c == call and volume_stratum(chars) == name)
                 for name, _, _ in VOLUME}
        for name, count in allocate(n, pools).items():
            stratum = f'{call}/{name}'
            design['strata'][stratum], design['sampled'][stratum] = len(pools[name]), count
            for patient in sorted(rng.sample(pools[name], count)):
                chosen.append((patient, call, stratum, len(pools[name]) / max(1, count)))
    return chosen, design


def instructions_from(prompts):
    from pathlib import Path
    primer = (Path(prompts) / 'patient.serial.user.primer.txt').read_text().removesuffix('\n')
    question = (Path(prompts) / 'patient.serial.user.question.txt').read_text().removesuffix('\n')
    return dict(rules=section_rules(primer)), {
        'primer': __import__('hashlib').sha256(primer.encode()).hexdigest(),
        'question': __import__('hashlib').sha256(question.encode()).hexdigest()}


def _call(section):
    from matchminer_ai.patients.postprocess import new_treatment_answer
    answer = new_treatment_answer(section if isinstance(section, str) else None)  # a missing section is NaN
    return None if answer is None else 'yes' if answer else 'no'


def _items(chosen, notes_of, calls):
    items = []
    for patient, call, stratum, weight in chosen:
        frame = notes_of(patient)
        text, first_shown = fit_notes(frame)
        as_of = str(max(frame.note_date, key=lambda d: str(d)))[:10]
        items.append(dict(item_id=f'T{len(items) + 1:03d}', stratum=stratum, weight=weight, call=call,
                          call_text=calls[patient], notes=text, note_rows=len(frame), as_of=as_of,
                          first_shown=first_shown))
    return items


def build_oa(summaries, patients_file, notes_root, prompts, sizes, seed, recent_days=90):
    """The OA sample: patients with a summary call (``summaries``: the OA run's summaries/*.parquet) and a note in the
    ``recent_days`` before the snapshot's latest note (``patients_file``: the run's patients.parquet), drawn by
    ``draw``; their notes from the run's local copy (``notes_root``: notes/slice-*/bucket=<b>/). Items carry the notes
    (PHI) and an opaque item id, never the MRN."""
    from pathlib import Path
    import duckdb
    import pandas as pd

    instructions, prompt_sha = instructions_from(prompts)
    people = pd.read_parquet(patients_file, columns=['bucket', 'mrn', 'characters', 'last_note'])
    last = pd.to_datetime(people.last_note, errors='coerce')
    snapshot = last.max()
    recent = people[last >= snapshot - pd.Timedelta(days=recent_days)]
    files = sorted(Path(summaries).glob('*.parquet'))
    frame = pd.concat([pd.read_parquet(p, columns=['patient_id', 'new_treatment_reasonable_text']) for p in files])
    frame['call'] = frame.new_treatment_reasonable_text.map(_call)
    calls = dict(zip(frame.patient_id.astype(str), frame.call))
    texts = dict(zip(frame.patient_id.astype(str), frame.new_treatment_reasonable_text.fillna('').str.strip()))
    chars = dict(zip(recent.mrn.astype(str), recent.characters))
    patients = {p: (calls[p], chars[p]) for p in chars if calls.get(p) in ('yes', 'no')}
    chosen, design = draw(patients, sizes, seed)
    bucket = dict(zip(people.mrn.astype(str), people.bucket))
    wanted = [p for p, *_ in chosen]
    globs = sorted({str(Path(notes_root) / 'slice-*' / f'bucket={bucket[p]}' / '*.parquet') for p in wanted})
    con = duckdb.connect()
    con.execute('SET threads = 2')
    con.register('wanted', pd.DataFrame(dict(mrn=[int(p) for p in wanted])))
    notes = con.execute(f"""SELECT mrn, event_date, id, note_text FROM read_parquet([{', '.join(map(repr, globs))}])
                            WHERE mrn IN (SELECT mrn FROM wanted) ORDER BY mrn, event_date, id""").df()  # nosec B608
    con.close()
    notes['patient_id'] = notes.mrn.astype(str)
    groups = {p: g for p, g in notes.groupby('patient_id')}

    def notes_of(patient):
        rows = groups[patient]
        return pd.DataFrame(dict(patient_id=rows.patient_id, note_text=rows.note_text,
                                 note_date=rows.event_date)).reset_index(drop=True)

    items = _items(chosen, notes_of, texts)
    design.update(source='oa', recent_days=recent_days, snapshot_month=str(snapshot)[:7], summarized=len(calls),
                  summary_batches=len(files), eligible=len(patients),
                  calls={c: sum(v[0] == c for v in patients.values()) for c in ('yes', 'no')},
                  truncated=sum(bool(i['first_shown']) for i in items), prompt_sha256=prompt_sha)
    return items, instructions, design


def build_synthetic(fidelity_dir, sources, sizes, seed):
    """A synthetic sample (no PHI) for a pilot: the fidelity run's query patients with a call in the synthetic
    summaries (``sources['summaries']``, training's table, ``patient_new_treatment_text``), their synthetic notes
    (``sources['notes']``) and the prompts of the code snapshot that wrote the summaries (``sources['prompts']``)."""
    import json
    from pathlib import Path
    import pandas as pd
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    instructions, prompt_sha = instructions_from(sources['prompts'])
    sample = json.loads((Path(fidelity_dir) / 'corpus' / 'sample.json').read_text())
    queries = [str(p) for p in sample['patient_queries']]
    table = pd.read_parquet(sources['summaries'], columns=['patient_id', 'patient_new_treatment_text'],
                            filters=[('patient_id', 'in', queries)]).drop_duplicates('patient_id')
    texts = dict(zip(table.patient_id.astype(str), table.patient_new_treatment_text.fillna('').str.strip()))
    notes = ds.dataset(sources['notes']).to_table(
        columns=['patient_id', 'date', 'event_number', 'synthetic_note'],
        filter=pc.field('patient_id').isin(queries)).to_pandas().sort_values(
        ['patient_id', 'date', 'event_number'], kind='stable')
    notes = notes[notes.synthetic_note.fillna('').str.strip().ne('')]
    chars = notes.synthetic_note.str.len().groupby(notes.patient_id.astype(str)).sum()
    patients = {p: (_call(texts.get(p)), int(chars[p])) for p in chars.index if _call(texts.get(p)) in ('yes', 'no')}
    chosen, design = draw(patients, sizes, seed)

    def notes_of(patient):
        rows = notes[notes.patient_id.astype(str) == patient]
        return pd.DataFrame(dict(patient_id=rows.patient_id.astype(str), note_text=rows.synthetic_note,
                                 note_date=rows.date)).reset_index(drop=True)

    items = _items(chosen, notes_of, texts)
    design.update(source='synthetic', query_patients=len(queries), eligible=len(patients),
                  calls={c: sum(v[0] == c for v in patients.values()) for c in ('yes', 'no')},
                  truncated=sum(bool(i['first_shown']) for i in items), prompt_sha256=prompt_sha)
    return items, instructions, design
