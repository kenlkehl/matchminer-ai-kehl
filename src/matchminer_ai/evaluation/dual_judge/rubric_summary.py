"""Component B: one patient summary (index event) against the notes it was written from (PHI).

The judges see the summarizer's instructions (``patient.serial.user.primer.txt`` and ``.question.txt`` of the
inference package; unchanged since 691a6ab on 2026-11-12, before the validation summaries were made on 2026-11-16),
the event's notes exactly as the summarizer read them (sorted by date, repeated sentences removed, dated headers;
``matchminer_ai.patients.prepare``), and the final summary split into numbered statements. Per-chunk running
summaries were not kept, so the whole record is judged against the final summary.

A summary's New treatment reasonable section (the third section, since 2026-11-30) is judged blind (user,
2026-12-07: "do the blind tags"): the section is left out of the statements shown, and each judge answers its question
from the notes under the summarizer's rules (``new_treatment_reasonable``). That answer is a ``new_treatment`` unit,
the reference the summary's own answer (``item['new_treatment']``) is scored against; the adjudication app shows the
summary's answer only after the unit is decided.
"""
import re

from matchminer_ai.evaluation.dual_judge.judging import prompt_text, quote_found

NAME = 'summary'
PROMPT = 'judge.summary.txt'
MAX_OUTPUT_TOKENS = 64000
SEVERITY = ['none', 'minor', 'major']
SECTIONS = ['age', 'sex', 'cancer_type', 'histology', 'current_extent', 'biomarkers', 'treatment_history',
            'performance_status', 'measurable_disease', 'cns_metastases', 'laboratory_values', 'lvef_qtc',
            'treatment_toxicities', 'other_medical_conditions', 'recent_major_surgery', 'other_cancers',
            'trial_participation', 'hospice_or_stopping_treatment', 'other']
HEADINGS = {'age': 'Age', 'sex': 'Sex', 'cancer type': 'Cancer type', 'histology': 'Histology',
            'current extent': 'Current extent', 'biomarkers': 'Biomarkers', 'treatment history': 'Treatment history',
            'other relevant history': 'Other relevant history', 'new treatment reasonable': 'New treatment reasonable'}
NEW_TREATMENT_SECTION = 'New treatment reasonable'
NEW_TREATMENT_ANSWERS = ['yes', 'no', 'not_applicable']

_text = {'type': 'string'}
_evidence = {'type': 'array', 'items': {'type': 'object', 'required': ['date', 'quote'],
                                        'properties': {'date': _text, 'quote': _text}}}
SCHEMA = {
    'type': 'object',
    'required': ['statements', 'omissions', 'overall', 'summary'],
    'properties': {
        'statements': {'type': 'array', 'items': {
            'type': 'object', 'required': ['n', 'verdict', 'severity', 'evidence', 'note'],
            'properties': {'n': {'type': 'integer'},
                           'verdict': {'enum': ['supported', 'unsupported', 'contradicted', 'outdated', 'no_claim']},
                           'severity': {'enum': SEVERITY}, 'evidence': _evidence, 'note': _text}}},
        'omissions': {'type': 'array', 'items': {
            'type': 'object', 'required': ['section', 'severity', 'description', 'evidence'],
            'properties': {'section': {'enum': SECTIONS}, 'severity': {'enum': ['minor', 'major']},
                           'description': _text, 'evidence': _evidence}}},
        'overall': {'enum': ['acceptable', 'minor_issues', 'major_issues']},
        'summary': _text,
        'new_treatment_reasonable': {
            'type': 'object', 'required': ['answer', 'evidence', 'note'],
            'properties': {'answer': {'enum': NEW_TREATMENT_ANSWERS}, 'evidence': _evidence, 'note': _text}},
    },
}
SCHEMA['required'] = [*SCHEMA['required'], 'new_treatment_reasonable']

NO_MAJOR = {'none': 'no_major', 'minor': 'no_major', 'major': 'major'}
KINDS = {
    'statement': dict(label='Statement', values=['ok', 'minor', 'major']),
    'omission': dict(label='Omissions in a section', values=['none', 'minor', 'major'], collapse=NO_MAJOR),
    'overall': dict(label='Overall', values=['acceptable', 'minor_issues', 'major_issues'],
                    collapse={'acceptable': 'no_major', 'minor_issues': 'no_major', 'major_issues': 'major'}),
    'new_treatment': dict(label='New treatment reasonable (blind)', values=['yes', 'no']),
}

_SENTENCE = re.compile(r'(?<=[.;!?])\s+(?=[A-Z#(])')


def statements(summary):
    """The summary's numbered statements: each nonblank line, a line of several sentences split into them, with the
    section (the latest heading seen; a heading line with text after its colon is itself a statement). The New
    treatment reasonable section is left out: it is judged blind (``summary_new_treatment`` keeps its answer)."""
    out, section = [], 'Summary'
    for raw in summary.splitlines():
        line = raw.strip()
        if not line:
            continue
        head = line.split(':', 1)[0].strip().lower()
        if head in HEADINGS:
            section = HEADINGS[head]
            rest = line.split(':', 1)[1].strip()
            if not rest:
                continue
            if head in ('treatment history', 'other relevant history', 'new treatment reasonable'):
                line = rest
        if section == NEW_TREATMENT_SECTION:  # judged blind: not shown
            continue
        for sentence in _SENTENCE.split(line):
            if sentence.strip():
                out.append(dict(n=len(out) + 1, section=section, text=sentence.strip()))
    return out


def system_prompt(instructions):
    return '\n'.join([prompt_text(PROMPT).rstrip('\n'), '', "THE SUMMARIZER'S INSTRUCTIONS",
                      '', '=== For each chunk of notes ===', instructions['primer'],
                      '', '=== Final instruction of each request ===', instructions['question']])


def render(item, instructions):
    numbered, section = [], None
    for s in item['statements']:
        if s['section'] != section:
            section = s['section']
            numbered.append(f'({section})')
        numbered.append(f'[{s["n"]}] {s["text"]}')
    user = (f'<clinical_notes>\n{item["notes"]}\n</clinical_notes>\n\n'
            '<summary>\nThe summary under review, as numbered statements under the sections they belong to:\n\n'
            + '\n'.join(numbered) + '\n\n' + ('(The summary also has a New treatment reasonable section, not shown: '
                                               'answer its question yourself in new_treatment_reasonable.)'
                                               if item.get('new_treatment') is not None else
                                               '(The summary has no New treatment reasonable section.)')
            + '\n</summary>')
    return system_prompt(instructions), user


def summary_new_treatment(summary):
    """The summary's own New treatment reasonable answer: 'yes', 'no', or None (no section, or neither)."""
    from matchminer_ai.patients.postprocess import new_treatment_answer, split_patient_summary_sections

    answer = new_treatment_answer(split_patient_summary_sections(summary or '')[2])
    return None if answer is None else 'yes' if answer else 'no'


def expect(item):
    return dict(statements=len(item['statements']), new_treatment=item.get('new_treatment') is not None)


def validate(answer, expected):
    numbers = [s['n'] for s in answer.get('statements', [])]
    wanted = list(range(1, expected.get('statements', 0) + 1))
    if sorted(numbers) != wanted:
        missing, extra = sorted(set(wanted) - set(numbers)), sorted(set(numbers) - set(wanted))
        dupes = sorted({n for n in numbers if numbers.count(n) > 1})
        return [f'statements must be numbered 1-{len(wanted)} exactly once: missing {missing}, unknown {extra}, '
                f'repeated {dupes}']
    given = (answer.get('new_treatment_reasonable') or {}).get('answer')
    if expected.get('new_treatment') and given not in ('yes', 'no'):
        return ['the summary has a New treatment reasonable section: new_treatment_reasonable.answer must be yes or no']
    return []


def _grounded(evidence, notes):
    return [dict(e, grounded=quote_found(e['quote'], notes)) for e in evidence]


def units(item, answer):
    notes, out = item['notes'], {}
    for s in answer['statements']:
        detail = dict(s, evidence=_grounded(s['evidence'], notes))
        if s['verdict'] in ('supported', 'no_claim'):
            value = 'ok'
        else:
            value = 'major' if s['severity'] == 'major' else 'minor'
        out[f's{s["n"]}'] = ('statement', value, detail)
    by_section = {section: [] for section in SECTIONS}
    for omission in answer['omissions']:
        by_section[omission['section']].append(dict(omission, evidence=_grounded(omission['evidence'], notes)))
    order = {s: i for i, s in enumerate(SEVERITY)}
    for section, found in by_section.items():
        worst = max((o['severity'] for o in found), key=order.get, default='none')
        out[f'omission/{section}'] = ('omission', worst, dict(omissions=found))
    out['overall'] = ('overall', answer['overall'], dict(summary=answer['summary']))
    own = answer.get('new_treatment_reasonable') or {}
    if item.get('new_treatment') is not None and own.get('answer') in ('yes', 'no'):
        out['new_treatment'] = ('new_treatment', own['answer'],
                                dict(own, evidence=_grounded(own.get('evidence') or [], notes)))
    return out


def pipeline_answer(item, key):
    """The summary's own New treatment reasonable answer, shown only after its blind unit is decided."""
    if key == 'new_treatment' and item.get('new_treatment') in ('yes', 'no'):
        return dict(label="The summary's answer", value=item['new_treatment'])
    return None


def view(item):
    return dict(kind='summary', title=item['item_id'], source=dict(kind='notes', text=item['notes']),
                statements=item['statements'])


def unit_target(item, key):
    if key.startswith('s') and key[1:].isdigit():
        s = item['statements'][int(key[1:]) - 1]
        return f'[{s["n"]}] ({s["section"]}) {s["text"]}'
    if key.startswith('omission/'):
        return f'Omissions in section: {key.split("/", 1)[1].replace("_", " ")}'
    if key == 'new_treatment':
        return ('New treatment reasonable: by the rules the summarizer\'s instructions give for that section, is '
                'considering a new anti-cancer treatment reasonable for the patient as of the last note?')
    return 'The summary as a whole'


# --- building (where the data lives: notes, summaries and the inference package) ----------------------------------------------------

STRATA = (  # (name, share of the sample, note volume in tokens, estimated as characters / 4); contiguous, so every
    # query event with a summary is in exactly one stratum
    ('under_20k', 0.25, 0, 20_000), ('20k_80k', 0.375, 20_000, 80_000), ('80k_300k', 0.25, 80_000, 300_000),
    ('300k_plus', 0.125, 300_000, None))


def notes_text(frame):
    """One event's notes as the summarizer read them (validate_note_inputs order, deduplicate_patient_notes, then
    concatenate_and_chunk_notes's dated blocks; a one-token stand-in tokenizer keeps them in one chunk)."""
    from types import SimpleNamespace
    import pandas as pd
    from matchminer_ai.patients.prepare import concatenate_and_chunk_notes, deduplicate_patient_notes, validate_note_inputs

    normalized = validate_note_inputs(frame).sort_values(
        'note_date', key=pd.to_datetime, kind='mergesort', na_position='last')
    notes = [(str(d) if pd.notna(d) else 'unknown date', str(t)) for d, t in zip(normalized.note_date, normalized.note_text)]
    notes = deduplicate_patient_notes(notes)
    one = lambda text, add_special_tokens=False: SimpleNamespace(input_ids=[0])  # noqa: E731
    chunks = concatenate_and_chunk_notes(notes, one, chunk_size=10, chunk_overlap=0)
    return chunks[0][0] if chunks else ''


def _allocate(counts, pools):
    """Seeded strata counts, a short stratum's remainder moved to strata with patients left (synthetic records are
    shorter than real ones, so the long strata can be empty)."""
    taken = [min(c, len(p)) for c, p in zip(counts, pools)]
    short = sum(counts) - sum(taken)
    while short and any(t < len(p) for t, p in zip(taken, pools)):
        for i, pool in enumerate(pools):
            if short and taken[i] < len(pool):
                taken[i] += 1
                short -= 1
    return taken


def build_synthetic(fidelity_dir, sources, n, seed):
    """A synthetic run's summary items (no PHI): seeded query patients of the fidelity run, stratified by note volume
    as ``build`` does, with their synthetic notes (``sources['notes']``, all_synthetic_notes.parquet) and the n=5000
    run's summaries (``sources['summaries']``); the summarizer's prompts are those of ``sources['prompts']``, the code
    snapshot that wrote the summaries."""
    import json
    import random
    from pathlib import Path
    import pandas as pd
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    prompts = Path(sources['prompts'])
    instructions = dict(primer=(prompts / 'patient.serial.user.primer.txt').read_text().removesuffix('\n'),
                        question=(prompts / 'patient.serial.user.question.txt').read_text().removesuffix('\n'))
    sample = json.loads((Path(fidelity_dir) / 'corpus' / 'sample.json').read_text())
    queries = [str(patient) for patient in sample['patient_queries']]
    table = ds.dataset(sources['notes']).to_table(columns=['patient_id', 'date', 'event_number', 'synthetic_note'],
                                                  filter=pc.field('patient_id').isin(queries))
    notes = table.to_pandas().sort_values(['patient_id', 'date', 'event_number'], kind='stable')
    notes = notes[notes.synthetic_note.fillna('').str.strip().ne('')]
    chars = notes.synthetic_note.str.len().groupby(notes.patient_id).sum()
    import pyarrow.parquet as pq
    from matchminer_ai._texts import patient_full_texts
    from matchminer_ai.patients.postprocess import NEW_TREATMENT_HEADING

    # The complete summary: training's table holds the cancer history (patient_summary), the other relevant history
    # (patient_boilerplate_text) and, when written, the New treatment reasonable section (patient_new_treatment_text)
    # apart; joined as the summarizer wrote them, so the judges see every section.
    columns = ['patient_id', 'patient_summary', 'patient_boilerplate_text']
    third = 'patient_new_treatment_text' in pq.read_schema(sources['summaries']).names
    table = pd.read_parquet(sources['summaries'], columns=columns + ['patient_new_treatment_text'] * third,
                            filters=[('patient_id', 'in', queries)]).drop_duplicates('patient_id')
    table = table.rename(columns={'patient_summary': 'cancer_history_summary',
                                  'patient_boilerplate_text': 'general_exclusion_criteria_evidence'})
    full = patient_full_texts(table)
    if third:
        full = [f'{text}\n\n{NEW_TREATMENT_HEADING}\n{section.strip()}' if isinstance(section, str) and section.strip()
                else text for text, section in zip(full, table['patient_new_treatment_text'])]
    summaries = pd.Series(full, index=table.patient_id.tolist())
    rng = random.Random(f'{seed}:summary')
    counts = [int(share * n) for _, share, _, _ in STRATA]
    for i in range(n - sum(counts)):
        counts[i % len(counts)] += 1
    tokens = chars / 4
    pools = [sorted(p for p in tokens[(tokens >= low) & ((tokens < high) if high else True)].index if p in summaries.index)
             for _, _, low, high in STRATA]
    items, design = [], dict(strata={}, sampled={}, query_events=len(queries), source='synthetic',
                             with_summary=sum(p in summaries.index for p in chars.index))
    for (name, *_), pool, count in zip(STRATA, pools, _allocate(counts, pools)):
        design['strata'][name], design['sampled'][name] = len(pool), count
        for patient in sorted(rng.sample(pool, count)):
            rows = notes[notes.patient_id == patient]
            frame = pd.DataFrame(dict(patient_id=rows.patient_id, note_text=rows.synthetic_note, note_date=rows.date))
            summary = summaries[patient]
            items.append(dict(item_id=f'S{len(items) + 1:02d}', event=patient, stratum=name,
                              weight=len(pool) / max(1, count), notes=notes_text(frame), note_rows=len(rows),
                              summary=summary, statements=statements(summary),
                              new_treatment=summary_new_treatment(summary)))
    design['prompt_sha256'] = {k: __import__('hashlib').sha256(v.encode()).hexdigest() for k, v in instructions.items()}
    return items, instructions, design


def build(fidelity_dir, denominators, n, seed, summaries_folder=None, events_only=False):
    """Seeded events of the evaluation's 500 query events, stratified by note volume. Returns (items, instructions,
    design); items carry the notes and the summary (PHI) and an opaque item id, never the MRN.

    The events are drawn from those with one of the evaluation's own summaries (``<denominators>/summaries``).
    ``summaries_folder``: a folder of newer summaries of the same events (``summarize_retro_cohorts --events``; user,
    2026-12-05, for the New treatment reasonable section), whose text is judged instead; every drawn event must have
    one, made by this package's summarizer prompts (the instructions the judges see). ``events_only``: return the
    drawn events (dicts of event and stratum) only, to summarize them before building."""
    import json
    import random
    from pathlib import Path
    import pandas as pd
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    from matchminer_ai.llm.prompts import load_prompt_text

    instructions = dict(primer=load_prompt_text('patient.serial.user.primer.txt'),
                        question=load_prompt_text('patient.serial.user.question.txt'))
    sample = json.loads((Path(fidelity_dir) / 'corpus' / 'sample.json').read_text())
    queries = [int(event) for event in sample['patient_queries']]
    notes_file = Path(denominators) / 'soc_validation' / 'soc_validation_note_level_dataset_minus14.parquet'
    dataset = ds.dataset(notes_file)
    table = dataset.to_table(columns=['pseudo_mrn', 'date', 'RPT_ID', 'text'],  # never dfci_mrn
                             filter=pc.field('pseudo_mrn').isin(queries))
    notes = table.to_pandas().sort_values(['pseudo_mrn', 'date', 'RPT_ID'], kind='stable')
    chars = notes.text.str.len().groupby(notes.pseudo_mrn).sum()

    def read_summaries(folder):
        frame = pd.concat([pd.read_parquet(p, columns=['patient_id', 'patient_summary'])
                           for p in sorted(Path(folder).glob('*.parquet'))])
        return frame.set_index(frame.patient_id.astype(str)).patient_summary

    summaries = read_summaries(Path(denominators) / 'summaries' / 'soc_validation' / 'summaries')
    texts = summaries if summaries_folder is None else None
    rng = random.Random(f'{seed}:summary')
    counts = [int(share * n) for _, share, _, _ in STRATA]
    for i in range(n - sum(counts)):
        counts[i % len(counts)] += 1
    items, design = [], dict(strata={}, sampled={}, query_events=len(queries),
                             with_summary=sum(str(e) in summaries.index for e in chars.index))
    drawn = []
    for (name, _, low, high), count in zip(STRATA, counts):
        tokens = chars / 4
        pool = sorted(int(e) for e in tokens[(tokens >= low) & ((tokens < high) if high else True)].index
                      if str(e) in summaries.index)
        design['strata'][name], design['sampled'][name] = len(pool), min(count, len(pool))
        drawn += [(name, event, len(pool) / max(1, min(count, len(pool))))
                  for event in sorted(rng.sample(pool, min(count, len(pool))))]
    if events_only:
        return [dict(event=str(event), stratum=name) for name, event, _ in drawn]
    if texts is None:
        texts = read_summaries(summaries_folder)
        absent = sum(str(event) not in texts.index for _, event, _ in drawn)
        if absent:
            raise ValueError(f'{absent} drawn events have no summary in {summaries_folder}')
        design['summaries'] = f'newer summaries ({Path(summaries_folder).name})'
    for name, event, weight in drawn:
        rows = notes[notes.pseudo_mrn == event]
        frame = pd.DataFrame(dict(patient_id=rows.pseudo_mrn.astype(str), note_text=rows.text, note_date=rows.date))
        text = notes_text(frame)
        summary = texts[str(event)]
        items.append(dict(item_id=f'S{len(items) + 1:02d}', event=str(event), stratum=name, weight=weight, notes=text,
                          note_rows=len(rows), summary=summary, statements=statements(summary),
                          new_treatment=summary_new_treatment(summary)))
    design['prompt_sha256'] = {k: __import__('hashlib').sha256(v.encode()).hexdigest() for k, v in instructions.items()}
    return items, instructions, design
