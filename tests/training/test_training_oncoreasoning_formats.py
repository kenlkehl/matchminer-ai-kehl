"""OncoReasoning's chat formats, held-out splits and record-to-answer conversions (no model or network needed)."""
import json
import random
import sys
from pathlib import Path

import pytest

from matchminer_ai.patients.extraction import schema
from matchminer_ai.training.oncoreasoning import chat_formats, evaluate

HERE = Path(chat_formats.__file__).parent


@pytest.fixture
def runs(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))  # build_data imports the adapters as top-level modules
    for name in ('sources', 'sources_runs'):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import sources_runs
    return sources_runs


class Tokenizer:
    def __init__(self, *tokens):
        self.tokens = tokens

    def get_vocab(self):
        return dict.fromkeys(self.tokens, 0)

    def apply_chat_template(self, messages, *, enable_thinking, **kwargs):
        return f'<{enable_thinking}>' + ''.join(m['content'] for m in messages)


GEMMA, LFM3 = Tokenizer('<|channel>', '<turn|>'), Tokenizer('<|im_end|>', '</think>')


@pytest.mark.parametrize('tokenizer,reasoning', [(GEMMA, 'because\nso'), (GEMMA, ''), (LFM3, 'because')])
def test_a_rendered_completion_reads_back(tokenizer, reasoning):
    kind = chat_formats.name(tokenizer)
    prompt, completion = chat_formats.render(kind, tokenizer, [dict(role='user', content='q')], reasoning, '{"a": 1}')
    assert prompt == f'<{bool(reasoning)}>q'  # no reasoning: thinking is off
    end = chat_formats.end_token(kind)
    assert completion.endswith(end)
    assert chat_formats.split(kind, completion.removesuffix(end)) == (reasoning, '{"a": 1}', True)


def test_reasoning_that_never_closes_is_unfinished():
    assert chat_formats.split('gemma4', '<|channel>thought\nand so on')[1:] == ('', False)
    assert chat_formats.split('lfm3', 'and so on')[1:] == ('', False)


def test_unknown_tokenizer_is_refused():
    with pytest.raises(ValueError):
        chat_formats.name(Tokenizer('a'))


def test_document_records_become_the_model_answer(runs):
    """Fields in schema order, quotes without offsets, and '' for a date the code filled in from the note."""
    types = schema.item_types_for('document')
    answer_schema = schema.document_response_schema(linking=True)
    item_type = next(t for t in types if t.key == 'imaging_studies')
    properties = answer_schema['properties']['imaging_studies']['items']['properties']
    value = {}
    for f in item_type.fields:
        value[f.name] = {'date': '', 'text_list': [], 'choice_list': []}.get(f.kind, 'x')
    value['relation'] = 'this_report'
    evidence = [dict(note_id='n', note_date='2024-01-02', quote='CT chest', start=0, end=8)]
    record = dict(document_type='imaging_report', document_type_text='', items={'imaging_studies': [
        schema.to_record_item(item_type, 'document', value, evidence, date_fallback='2024-01-02')]})
    assert record['items']['imaging_studies'][0]['study_date']['value'] == '2024-01-02'
    answer = runs.document_answer(record, types)
    assert list(answer) == list(answer_schema['properties'])
    assert answer['imaging_studies'] == [{**value, 'evidence': [dict(quote='CT chest')]}]
    assert list(answer['imaging_studies'][0]) == list(properties)


def test_prefetch_keeps_order_and_marks_missing_files(runs):
    ctx = runs.Context('x', {}, random.Random(0), lambda n: None, {})

    def load(i):
        if i == 3:
            raise FileNotFoundError
        return i * 2

    assert list(ctx.prefetch(range(200), load, threads=4)) == [(i, None if i == 3 else 2 * i) for i in range(200)]


def test_shards_split_one_order(runs):
    orders = [runs.Context('x', {}, random.Random('s'), None, {}, shard=k, shards=3).order(range(20)) for k in range(3)]
    assert sorted(sum(orders, [])) == list(range(20))


def test_hashed_split_is_stable_and_small(runs):
    names = [f'drug-{i}' for i in range(4000)]
    held = [n for n in names if runs.hashed_split(n) == 'test']
    assert held == [n for n in names if runs.hashed_split(n) == 'test'] and 0.03 < len(held) / len(names) < 0.07


@pytest.mark.parametrize('task,answer,expected', [
    ('ctgov_screen', '{"cancer_treatment_trial": "yes"}', dict(answer='yes')),
    ('workup_note', '{"explanation": "e", "done": "no"}', dict(answer='no')),
    ('treatment_check', json.dumps(dict(proposal_too_vague=False, matches=[dict(index=2, fit='same')])),
     dict(vague=False, on_clinical_trial=False, matches=[(2, 'same')])),
    ('treatment_check', json.dumps(dict(proposal_too_vague=False, on_clinical_trial=True, matches=[])),
     dict(vague=False, on_clinical_trial=True, matches=[])),
    ('patient_summary', 'Age: 60\nNew treatment reasonable: Yes. Progression.',
     dict(text='Age: 60\nNew treatment reasonable: Yes. Progression.', answer='yes')),
])
def test_decisions(task, answer, expected):
    assert evaluate.decision(task, answer) == expected


def test_an_answer_without_its_decision_is_invalid():
    with pytest.raises(ValueError):
        evaluate.decision('patient_summary', 'Age: 60')
    with pytest.raises(ValueError):
        evaluate.decision('workup_note', '{"done": "maybe"}')
    with pytest.raises(ValueError, match='on_clinical_trial'):
        evaluate.decision('treatment_check', '{"proposal_too_vague": false, "on_clinical_trial": "false", "matches": []}')
