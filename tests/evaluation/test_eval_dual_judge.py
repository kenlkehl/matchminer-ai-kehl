"""Prompt, parsing, LLM-client and scoring contracts of the dual-judge evaluation (matchminer_ai.evaluation.dual_judge), on
fabricated data: strict schemas written into the shared request, the Claude and Azure request bodies, answer
validation, statement splitting and quote grounding, and units, agreement, adjudication and gold."""
import json
from pathlib import Path

import pytest

from matchminer_ai.evaluation.dual_judge import compare as dj_compare
from matchminer_ai.evaluation.dual_judge import judge_worker, judging, rubric_decision, rubric_extraction, rubric_summary
from matchminer_ai.evaluation.dual_judge import rubric_new_treatment
from matchminer_ai.evaluation.dual_judge import metrics as dj_metrics


def test_strict_schema_closes_objects_types_enums_and_rejects_optional_fields():
    schema = judging.strict_schema({'type': 'object', 'required': ['a'], 'properties': {'a': {'enum': ['x', 'y']}}})
    assert schema['additionalProperties'] is False and schema['properties']['a']['type'] == 'string'
    with pytest.raises(ValueError):
        judging.strict_schema({'type': 'object', 'required': [], 'properties': {'a': {'type': 'string'}}})
    for module in (rubric_extraction, rubric_summary):  # every rubric schema passes both strict modes
        judging.strict_schema(module.SCHEMA)
    judging.strict_schema(rubric_decision.BOILERPLATE_SCHEMA)


def test_request_writes_the_schema_into_the_shared_system_text():
    schema = {'type': 'object', 'required': ['answer'], 'properties': {'answer': {'enum': ['yes', 'no']}}}
    a = judging.make_request('decision', 'x-1', 'RULES', 'TASK', schema, max_output_tokens=100)
    b = judging.make_request('decision', 'x-1', 'RULES', 'TASK', schema, max_output_tokens=100)
    assert a == b and a['request_id'].startswith('decision:x-1:')
    assert a['system'].startswith('RULES\n\nANSWER FORMAT')
    assert json.loads(a['system'].split('fields):\n', 1)[1]) == a['schema']


def test_claude_body_has_effort_and_no_sampling_or_structured_output_feature():
    judge = object.__new__(judge_worker.DatabricksJudge)
    judge.model, judge.effort = 'claude-opus-5-5', 'high'
    request = judging.make_request('summary', 'S01', 'SYS', 'USER', rubric_summary.SCHEMA, max_output_tokens=64000)
    body = judge.body(request, request['user'])
    assert body['model'] == 'claude-opus-5-5' and body['max_tokens'] == 64000
    assert body['output_config'] == {'effort': 'high'}  # the same requests as the first runs' Vertex judge
    assert not {'temperature', 'top_p', 'top_k', 'thinking'} & set(body)
    assert body['system'][0]['text'] == request['system'] and body['system'][0]['cache_control']['type'] == 'ephemeral'
    assert body['messages'] == [{'role': 'user', 'content': 'USER'}]
    judge.structured = True  # --structured: the same request, with the schema enforced
    assert judge.body(request, request['user'])['output_config'] == {
        'effort': 'high', 'format': {'type': 'json_schema', 'schema': request['schema']}}


def test_azure_body_enforces_the_strict_schema_and_parses_refusal_and_truncation():
    judge = object.__new__(judge_worker.AzureJudge)
    judge.model, judge.effort = 'gpt-6-1-sol-deployment', 'high'
    request = judging.make_request('decision', 'd-1', 'SYS', 'USER', rubric_decision.BOILERPLATE_SCHEMA,
                                   max_output_tokens=32000)
    body = judge.body(request, request['user'])
    assert body['text']['format'] == {'type': 'json_schema', 'name': 'mmai_judge_decision', 'strict': True,
                                      'schema': request['schema']}
    assert body['reasoning'] == {'effort': 'high'} and body['max_output_tokens'] == 32000 and body['store'] is False
    assert not {'temperature', 'top_p'} & set(body)
    assert body['input'][0] == {'role': 'system', 'content': request['system']}
    message = lambda *blocks: {'status': 'completed', 'output': [{'type': 'reasoning'},  # noqa: E731
                                                                 {'type': 'message', 'content': list(blocks)}]}
    assert judge_worker.AzureJudge.parse(message({'type': 'output_text', 'text': '{"a": 1}'}))[:2] == ('ok', '{"a": 1}')
    assert judge_worker.AzureJudge.parse(message({'type': 'refusal', 'refusal': 'no'}))[0] == 'refusal'
    assert judge_worker.AzureJudge.parse(dict(message({'type': 'output_text', 'text': '{'}), status='incomplete'))[0] \
        == 'max_tokens'


def test_answer_parsing_and_schema_check():
    assert judging.parse_answer('```json\n{"a": "yes"}\n```') == {'a': 'yes'}
    with pytest.raises(ValueError):
        judging.parse_answer('[1, 2]')
    schema = judging.strict_schema({'type': 'object', 'required': ['a'], 'properties': {'a': {'enum': ['yes', 'no']}}})
    assert judging.check_enums({'a': 'yes'}, schema) == []
    assert len(judging.check_enums({'a': 'maybe', 'b': 1}, schema)) == 2


def test_summary_statements_split_sections_lines_and_sentences():
    summary = ('Age: 61\nSex: Female\nCancer type: Breast cancer\nTreatment history:\n'
               '# 1/2020-6/2020: docetaxel/cyclophosphamide\n# 7/2020-present: letrozole\n\n'
               'Other relevant history:\nECOG 1 as of 3/2021. Hypertension. LVEF 60% on echo 1/2020.')
    parts = rubric_summary.statements(summary)
    assert [p['n'] for p in parts] == list(range(1, 9))
    assert parts[0] == {'n': 1, 'section': 'Age', 'text': 'Age: 61'}
    assert [p['section'] for p in parts[3:5]] == ['Treatment history'] * 2
    assert [p['text'] for p in parts[5:]] == ['ECOG 1 as of 3/2021.', 'Hypertension.', 'LVEF 60% on echo 1/2020.']
    assert rubric_summary.validate({'statements': [{'n': n} for n in range(1, 9)]}, {'statements': 8}) == []
    assert rubric_summary.validate({'statements': [{'n': 1}, {'n': 1}]}, {'statements': 2})


def test_summary_new_treatment_is_withheld_and_answered_blind_by_the_judges():
    summary = ('Age: 61\nTreatment history:\n# 7/2020-present: letrozole\n\nOther relevant history:\nECOG 1.\n\n'
               'New treatment reasonable:\nYes: progression on CT 3/2021. Nothing new started since.')
    parts = rubric_summary.statements(summary)
    assert [p['section'] for p in parts] == ['Age', 'Treatment history', 'Other relevant history']
    item = dict(notes='=== Clinical Note dated 2021-03-01 ===\nCT shows progression.', statements=parts,
                new_treatment=rubric_summary.summary_new_treatment(summary))
    assert item['new_treatment'] == 'yes'
    _, user = rubric_summary.render(item, dict(primer='p', question='q'))
    assert 'progression on CT 3/2021' not in user and 'not shown' in user
    assert rubric_summary.pipeline_answer(item, 'new_treatment') == dict(label="The summary's answer", value='yes')
    answer = dict(statements=[dict(n=n, verdict='supported', severity='none', evidence=[], note='') for n in range(1, 4)],
                  omissions=[], overall='acceptable', summary='',
                  new_treatment_reasonable=dict(answer='no', evidence=[dict(date='2021-03-01', quote='CT shows progression')],
                                                note=''))
    expected = rubric_summary.expect(item)
    assert rubric_summary.validate(answer, expected) == []
    assert rubric_summary.validate(dict(answer, new_treatment_reasonable=dict(answer='not_applicable')), expected)
    kind, value, detail = rubric_summary.units(item, answer)['new_treatment']
    assert (kind, value, detail['evidence'][0]['grounded']) == ('new_treatment', 'no', True)
    assert 'new_treatment' not in rubric_summary.units(dict(item, new_treatment=None), answer)


def test_quote_grounding_ignores_case_and_whitespace_and_follows_ellipsis_order():
    source = 'Started   Letrozole on 7/1/2020.\nTolerating well; no hot flashes.'
    assert judging.quote_found('started letrozole on 7/1/2020', source)
    assert judging.quote_found('Started letrozole ... no hot flashes', source)
    assert not judging.quote_found('no hot flashes ... Started letrozole', source)
    assert not judging.quote_found('anastrozole', source)


def test_extraction_coverage_and_decision_polarity_validation():
    expected = {'cohorts': {'0': [1, 2, 3]}}
    ok = {'cohorts': [{'cohort': 0, 'lines': [{'line': n} for n in (1, 2, 3)]}]}
    assert rubric_extraction.validate(ok, expected) == []
    assert rubric_extraction.validate({'cohorts': [{'cohort': 0, 'lines': [{'line': 1}, {'line': 4}]}]}, expected)
    inclusion = dict(task='criteria', criterion_type='inclusion')
    assert rubric_decision.validate({'answer': 'no', 'criterion_status': 'not_met', 'reason': 'r'}, inclusion) == []
    assert rubric_decision.validate({'answer': 'no', 'criterion_status': 'met', 'reason': 'r'}, inclusion)
    assert rubric_decision.validate({'answer': 'no', 'criterion_status': 'met', 'reason': 'r'},
                                    dict(task='criteria', criterion_type='exclusion')) == []


def _decision_item(item_id, task, teacher, p):
    return dict(item_id=item_id, task=task, cohort_id='NCT0-ctgov-cohort-0', number=None, criterion_type=None,
                stratum='s', weight=1.0, teacher=teacher, decision_p_yes=p,
                messages=[{'role': 'user', 'content': 'synthetic task'}])


def _requests(run_dir, items, ids):
    judging.write_jsonl(run_dir / 'requests' / 'decision.jsonl',
                        [dict(request_id=rid, item_id=item['item_id']) for rid, item in zip(ids, items)])


def _answer(row_id, judge, item_id, answer, status='ok'):
    return dict(request_id=row_id, item_id=item_id, component='decision', judge=judge, attempt=1, final=True,
                status=status, answer=answer)


def test_units_agreement_adjudication_and_gold(tmp_path):
    items = [_decision_item('b-1', 'boilerplate', {'boilerplate': 'yes'}, {'boilerplate': 0.9}),
             _decision_item('b-2', 'boilerplate', {'boilerplate': 'yes'}, {'boilerplate': 0.6}),
             _decision_item('b-3', 'boilerplate', {'boilerplate': 'no'}, {'boilerplate': 0.2})]
    judging.write_jsonl(tmp_path / 'items' / 'decision.jsonl', items)
    _requests(tmp_path, items, ['1', '2', '3'])
    no, yes = {'reason': 'r', 'excluded': True}, {'reason': 'r', 'excluded': False}
    judging.write_jsonl(tmp_path / 'responses' / 'vertex' / 'decision.jsonl',
                        [_answer('1', 'vertex', 'b-1', yes), _answer('2', 'vertex', 'b-2', yes),
                         _answer('3', 'vertex', 'b-3', no)])
    judging.write_jsonl(tmp_path / 'responses' / 'azure' / 'decision.jsonl',
                        [_answer('1', 'azure', 'b-1', yes), _answer('2', 'azure', 'b-2', no),
                         _answer('3', 'azure', 'b-3', None, status='refusal')])
    units, summary = dj_compare.compare(tmp_path, audit_fraction=0.0)
    status = {u['item_id']: u['status'] for u in units}
    assert status == {'b-1': 'agreed', 'b-2': 'disputed', 'b-3': 'single'}
    assert summary['components']['decision']['queued'] == {'disputed': 1, 'single': 1, 'audit': 0}
    # the user decides b-2 "no" (excluded), then changes their mind on b-3 and withdraws it
    journal = judging.Journal(tmp_path / 'adjudications.jsonl')
    journal.append(dict(unit_id='decision:b-2:boilerplate', choice='judge2', value='no', at='2026-11-18T10:00:00'))
    journal.append(dict(unit_id='decision:b-3:boilerplate', choice='other', value='no', at='2026-11-18T10:01:00'))
    journal.append(dict(unit_id='decision:b-3:boilerplate', choice='skip', value=None, at='2026-11-18T10:02:00'))
    decisions = judging.latest_decisions(judging.read_jsonl(tmp_path / 'adjudications.jsonl'))
    assert set(decisions) == {'decision:b-2:boilerplate'}
    by_item = {u['item_id']: u for u in units}
    assert judging.gold(by_item['b-1'], decisions) == ('yes', 'agreed')
    assert judging.gold(by_item['b-2'], decisions) == ('no', 'adjudicated')
    assert judging.gold(by_item['b-3'], decisions) == (None, 'pending')
    result = dj_metrics.metrics(tmp_path)['components']['decision']
    family = result['results']['boilerplate']
    assert family['n'] == 2 and family['teacher_accuracy']['rate'] == 0.5  # the teacher said yes on b-2
    assert family['model_auroc']['value'] == 1.0  # P 0.9 (gold yes) above P 0.6 (gold no)
    judges = result['agreement']['boilerplate']['judges']
    assert judges['azure']['accuracy_adjudicated'] == 1.0 and judges['vertex']['accuracy_adjudicated'] == 0.0


def test_extraction_line_tags_are_judged_and_adjudicated_blind(tmp_path):
    """The judges see the lines without the extraction's tags and tag them themselves; the adjudication view leaves the
    tags out and names the extraction's after the decision; metrics score the extraction's tags against the reference;
    the screen stays an audit, decided as yes or no."""
    from matchminer_ai.evaluation.dual_judge.adjudication import Store
    lines = [dict(number=1, heading='Inclusion criteria:', text='1. Adults.', criterion_type='inclusion', boilerplate=False),
             dict(number=2, heading='Exclusion criteria:', text='1. Bleeding.', criterion_type='exclusion', boilerplate=False)]
    item = dict(item_id='NCT0', trial_id='NCT0', screen='yes', stratum='s', weight=1.0, listing='1. Adults. 1. Bleeding.',
                cohort_names=['A'], cohorts=[dict(number=0, name='A', items=lines)])
    block = rubric_extraction.cohort_block(item['cohorts'][0])
    assert '[2] 1. Bleeding.' in block and 'key' not in block and 'exclusion;' not in block
    judging.write_jsonl(tmp_path / 'items' / 'extraction.jsonl', [item])

    def answer(tag):
        return dict(screen=dict(verdict='correct', reason='r'), cohort_set=dict(
            missing_cohorts=[], spurious_cohorts=[], wrong_merges=[], missed_merges=[], verdict='correct', reason='r'),
            cohorts=[dict(cohort=0, missing_criteria=[], lines=[
                dict(line=1, fidelity='verbatim', inclusion_or_exclusion='inclusion', key_or_boilerplate='key',
                     severity='none', note=''),
                dict(line=2, fidelity='verbatim', inclusion_or_exclusion='exclusion', key_or_boilerplate=tag,
                     severity='none', note='')])], overall='accurate', summary='s')
    judging.write_jsonl(tmp_path / 'requests' / 'extraction.jsonl', [dict(request_id='r1', item_id='NCT0')])
    for judge, tag in (('databricks', 'key'), ('gemini', 'boilerplate')):
        judging.write_jsonl(tmp_path / 'responses' / judge / 'extraction.jsonl', [dict(
            request_id='r1', item_id='NCT0', component='extraction', judge=judge, attempt=1, final=True, status='ok',
            answer=answer(tag))])
    units, _ = dj_compare.compare(tmp_path)
    status = {u['key']: (u['status'], u['compared']['gemini']) for u in units if u['kind'].endswith('_tag')}
    assert status['c0/l2/boilerplate_tag'] == ('disputed', 'boilerplate')
    assert status['c0/l1/type_tag'] == ('agreed', 'inclusion')
    store = Store(tmp_path, user='u')
    found = store.item('extraction', 'NCT0')
    assert 'boilerplate' not in found['view']['cohorts'][0]['items'][1]
    views = {u['key']: u for u in found['units']}
    tag = views['c0/l2/boilerplate_tag']
    assert tag['choices'] == ['key', 'boilerplate'] and 'key' not in tag['target'].split(':', 1)[0]
    assert [views['screen']['choice_labels'][c] for c in views['screen']['choices']] == [
        'yes (as screened)', 'no (the screen is wrong)']
    with pytest.raises(ValueError):
        store.decide(dict(unit_id='extraction:NCT0:c0/l2/boilerplate_tag', choice='other', value='correct'))
    after = {u['key']: u for u in store.decide(dict(unit_id='extraction:NCT0:c0/l2/boilerplate_tag', choice='other',
                                                    value='boilerplate'))['units']}
    assert after['c0/l2/boilerplate_tag']['reveal']['pipeline'] == dict(label="The extraction's tag", value='key')
    results = dj_metrics.metrics(tmp_path)['components']['extraction']['results']
    assert results['lines tagged key that should be boilerplate']['rate'] == 0.5  # line 2 of the two lines
    assert results['lines with a wrong inclusion/exclusion tag']['rate'] == 0.0
    # an earlier audit answer (tags shown) gives no tag units
    legacy = answer('key')
    for line in legacy['cohorts'][0]['lines']:
        del line['inclusion_or_exclusion'], line['key_or_boilerplate']
        line.update(boilerplate_tag='correct', type_tag='correct')
    assert not [k for k in rubric_extraction.units(item, legacy) if k.endswith('_tag')]


def test_awaiting_units_are_not_queued_until_the_other_judge_runs(tmp_path):
    items = [_decision_item('b-1', 'boilerplate', {'boilerplate': 'yes'}, {'boilerplate': 0.9})]
    judging.write_jsonl(tmp_path / 'items' / 'decision.jsonl', items)
    _requests(tmp_path, items, ['1'])
    judging.write_jsonl(tmp_path / 'responses' / 'vertex' / 'decision.jsonl',
                        [_answer('1', 'vertex', 'b-1', {'reason': 'r', 'excluded': False})])
    units, _ = dj_compare.compare(tmp_path, audit_fraction=1.0)
    assert [(u['status'], u['queued']) for u in units] == [('awaiting', False)]


def test_collapsed_kinds_compare_major_versus_not_major_and_kappa():
    kinds = rubric_summary.KINDS
    assert judging.compared(kinds, 'omission', 'minor') == judging.compared(kinds, 'omission', 'none') == 'no_major'
    assert judging.compared(kinds, 'statement', 'minor') == 'minor'
    assert judging.unit_status({'vertex': 'no_major', 'azure': 'no_major'}) == 'agreed'
    assert judging.cohen_kappa([('a', 'a'), ('b', 'b')]) == 1.0
    assert judging.cohen_kappa([('a', 'a'), ('a', 'a')]) is None


def test_answers_to_superseded_requests_are_not_used(tmp_path):
    """A rebuilt component can reuse item ids for new items; only answers to the current requests count."""
    items = [_decision_item('b-1', 'boilerplate', {'boilerplate': 'yes'}, {'boilerplate': 0.9})]
    judging.write_jsonl(tmp_path / 'items' / 'decision.jsonl', items)
    _requests(tmp_path, items, ['new'])
    for judge in judging.DEFAULT_PAIR:
        judging.write_jsonl(tmp_path / 'responses' / judge / 'decision.jsonl',
                            [_answer('old', judge, 'b-1', {'reason': 'r', 'excluded': True})])
    units, _ = dj_compare.compare(tmp_path, audit_fraction=0.0)
    assert units == []  # no current answers, so no units yet


def test_usage_cost_bills_anthropic_cache_tokens():
    usage = dict(input_tokens=1_000_000, cache_write_tokens=1_000_000, cache_read_tokens=1_000_000, output_tokens=0)
    assert judging.usage_cost(usage, dict(usd_in=4.0, usd_out=20.0)) == pytest.approx(4.0 * (1 + 1.25 + 0.1))


def test_pair_sample_takes_each_stratum_s_share_once_with_union_weights():
    import pandas as pd
    from matchminer_ai.evaluation.dual_judge.pairs import STRATA, sample_lines, sample_pairs
    rows = []
    for workflow, ranker in STRATA:  # five pairs of each stratum's own, and pair "shared" on every list
        for patient in [f'{workflow}/{ranker}/{i}' for i in range(5)] + ['shared']:
            rows.append(dict(workflow=workflow, ranker=ranker, patient_id=patient, cohort_id='c1'))
    chosen, pools = sample_pairs(pd.DataFrame(rows), 16, seed=42)
    keys = [(r['patient_id'], r['cohort_id']) for r in chosen]
    assert len(keys) == len(set(keys)) == 16 and all(v['sampled'] == 2 for v in pools.values())
    for row in chosen:  # one stratum: 1 / (2 of 6); every stratum: 1 / (1 - (4/6) ** 8)
        expected = 3.0 if row['patient_id'] != 'shared' else 1 / (1 - (4 / 6) ** 8)
        assert row['weight'] == pytest.approx(expected) and row['pair_id'].startswith('P')
    items = [dict(number=n, criterion_type='inclusion', text=f'line {n}') for n in range(1, 8)]
    lines = sample_lines(chosen[:1], {'c1': dict(trial_id='t1', items=items)}, 5, seed=42)
    assert len(lines) == 5 and lines[0]['weight'] == pytest.approx(chosen[0]['weight'] * 7 / 5)


def test_protocol_rubric_wording_and_whole_cohort_line_subsets():
    listing = rubric_extraction.rubric_text('ctgov')
    protocol = rubric_extraction.rubric_text('protocol')
    assert listing == judging.prompt_text(rubric_extraction.PROMPT).rstrip('\n')
    assert not __import__('re').search(r'\blisting\b', protocol) and 'listing_text' in protocol
    assert 'full protocol document' in protocol
    cohorts = [dict(number=i, items=[{}] * size) for i, size in enumerate([120, 150, 90, 40])]
    shown, others = rubric_extraction.line_subset(cohorts, 'NCT1', 'protocol', seed=42, cap=300)
    assert 0 < sum(len(c['items']) for c in shown) <= 300 and len(shown) + len(others) == 4
    assert rubric_extraction.line_subset(cohorts[:2], 'NCT1', 'protocol', seed=42, cap=300) == (cohorts[:2], [])
    item = dict(weight=2.0, line_weight_factor=1.5)
    assert rubric_extraction.unit_weight(item, 'c1/l3/fidelity') == 3.0 and rubric_extraction.unit_weight(item, 'screen') == 2.0


def test_new_treatment_call_is_judged_blind_and_scored_as_a_screening_test(tmp_path):
    from matchminer_ai.llm.prompts import load_prompt_text
    rules = rubric_new_treatment.section_rules(load_prompt_text('patient.serial.user.primer.txt'))
    assert '1. there is a new cancer diagnosis' in rules and 'basal cell' in rules
    notes = '=== Clinical Note dated 2026-10-01 ===\nCT shows progression of liver metastases.'
    items = [dict(item_id=f'T00{n}', stratum=f'{call}/under_20k', weight=w, call=call, call_text=f'{call.title()}: x{n}',
                  notes=notes, note_rows=1, as_of='2026-10-01', first_shown=None)
             for n, (call, w) in enumerate([('yes', 1.0), ('yes', 1.0), ('no', 9.0), ('no', 9.0)], 1)]
    system, user = rubric_new_treatment.render(items[0], dict(rules=rules))
    assert rules in system and 'x1' not in system + user and '2026-10-01' in user
    yes = dict(answer='yes', rule='progression', evidence=[dict(date='2026-10-01', quote='CT shows progression')],
               reason='r', borderline=False)
    no = dict(yes, answer='no', rule='no_condition')
    assert rubric_new_treatment.validate(yes, {}) == []
    assert rubric_new_treatment.validate(dict(yes, rule='no_condition'), {})  # a No rule under a Yes answer
    assert rubric_new_treatment.pipeline_answer(items[0], 'new_treatment')['text'] == 'Yes: x1'
    judging.write_jsonl(tmp_path / 'items' / 'new_treatment.jsonl', items)
    judging.write_jsonl(tmp_path / 'requests' / 'new_treatment.jsonl',
                        [dict(request_id=str(n), item_id=i['item_id']) for n, i in enumerate(items)])
    # calls yes, yes, no, no; judges: T001 yes, T002 no (summary wrong), T003 no, T004 disputed (decided yes)
    for judge, answers in (('vertex', [yes, no, no, yes]), ('gemini', [yes, no, no, no])):
        judging.write_jsonl(tmp_path / 'responses' / judge / 'new_treatment.jsonl',
                            [dict(_answer(str(n), judge, i['item_id'], a), component='new_treatment')
                             for n, (i, a) in enumerate(zip(items, answers))])
    units, summary = dj_compare.compare(tmp_path)
    assert summary['components']['new_treatment']['units']['disputed'] == 1
    assert rubric_new_treatment.units(items[0], yes)['new_treatment'][2]['evidence'][0]['grounded']
    judging.Journal(tmp_path / 'adjudications.jsonl').append(
        dict(unit_id='new_treatment:T004:new_treatment', choice='judge1', value='yes', at='2026-12-08T10:00:00'))
    results = dj_metrics.metrics(tmp_path)['components']['new_treatment']['results']
    assert results['PPV: reference Yes among summary Yes calls']['rate'] == 0.5
    assert results['NPV: reference No among summary No calls']['rate'] == 0.5
    assert results['sensitivity: summary Yes among reference Yes']['rate'] == 0.1  # weights 1 (T001) and 9 (T004)
    assert results['by reference rule']['no: no_condition'] == dict(agree=1, summary_wrong=1)  # T003, T002


def test_new_treatment_sample_is_proportional_within_a_call_and_long_records_keep_recent_notes():
    import pandas as pd
    patients = {f'p{n}': ('yes' if n < 40 else 'no', 1_000 if n % 4 else 400_000) for n in range(200)}
    chosen, design = rubric_new_treatment.draw(patients, dict(yes=8, no=8), seed=1)
    assert design['sampled'] == {'yes/under_20k': 6, 'yes/20k_80k': 0, 'yes/80k_300k': 2, 'yes/300k_plus': 0,
                                 'no/under_20k': 6, 'no/20k_80k': 0, 'no/80k_300k': 2, 'no/300k_plus': 0}
    weights = {stratum: w for _, _, stratum, w in chosen}
    assert weights['yes/under_20k'] == 30 / 6 and len(chosen) == 16
    frame = pd.DataFrame(dict(patient_id='p', note_date=['2026-01-01', '2026-02-01', '2026-03-01'],
                              note_text=['A' * 500 + '.', 'B' * 500 + '.', 'C' * 500 + '.']))
    text, first = rubric_new_treatment.fit_notes(frame, cap=1300)
    assert first == '2026-02-01' and 'A' * 500 not in text and 'C' * 500 in text


def test_workup_items_are_judged_blind_and_score_each_concordance_method(tmp_path):
    from matchminer_ai.evaluation.dual_judge import rubric_workup
    import pandas as pd

    notes = rubric_workup.notes_text(pd.DataFrame(dict(
        note_text=['Breast MRI performed: 2.1 cm mass.', 'Plan: genetic counseling referral.'],
        note_date=['2024-01-25', '2024-01-05'], note_type=['Radiology', None])))
    assert notes.index('[Note 1 · 2024-01-05 · note]') < notes.index('[Note 2 · 2024-01-25 · Radiology]')

    def methods(d1, p, queries, claude):
        return dict(decision_model=dict(raw_status=d1, applicability='applies', category=d1, p_done=p),
                    queries=dict(raw_status=queries, applicability='applies', category=queries),
                    full_notes=dict(raw_status=claude, applicability='applies', category='x'))
    workup = [dict(index=0, name='Breast MRI', conditions='', recommends_against=False,
                   methods=methods('met', 0.9, 'met', 'completed')),
              dict(index=1, name='Genetic counseling', conditions='If high risk', recommends_against=False,
                   methods=methods('met', 0.6, 'not_met', 'planned'))]
    items = [dict(item_id=f'W00{n}', stratum='mixed', weight=w, as_of='2024-02-01', space='Early breast cancer',
                  notes=notes, note_rows=2, workup=workup) for n, w in ((1, 1.0), (2, 3.0))]
    system, user = rubric_workup.render(items[0], {})
    assert '[1] Genetic counseling' in user and 'If high risk' in user and '2024-02-01' in user
    assert 'completed' not in user and 'planned' not in user and '0.9' not in user  # the methods stay hidden
    answer = dict(items=[dict(index=0, answer='done', evidence=[dict(date='2024-01-25', quote='Breast MRI performed')],
                              reason='r'),
                         dict(index=1, answer='not_done', evidence=[], reason='only planned')])
    expected = rubric_workup.expect(items[0])
    assert rubric_workup.validate(answer, expected) == []
    assert rubric_workup.validate(dict(items=answer['items'][:1]), expected)  # an item missing
    assert rubric_workup.validate(dict(items=[dict(answer['items'][0], evidence=[]), answer['items'][1]]), expected)
    assert rubric_workup.units(items[0], answer)['0'][2]['evidence'][0]['grounded']
    shown = rubric_workup.pipeline_answer(items[0], '1')
    assert shown['value'] == 'done' and 'P(done) = 0.60' in shown['label'] and 'not done (planned)' in shown['text']
    judging.write_jsonl(tmp_path / 'items' / 'workup.jsonl', items)
    judging.write_jsonl(tmp_path / 'requests' / 'workup.jsonl',
                        [dict(request_id=str(n), item_id=i['item_id']) for n, i in enumerate(items)])
    for judge in ('databricks', 'gemini'):
        judging.write_jsonl(tmp_path / 'responses' / judge / 'workup.jsonl',
                            [dict(_answer(str(n), judge, i['item_id'], answer), component='workup')
                             for n, i in enumerate(items)])
    dj_compare.compare(tmp_path)
    results = dj_metrics.metrics(tmp_path)['components']['workup']['results']
    assert results['reference answers'] == dict(done=2, partly_done=0, not_done=2, not_applicable=0)
    assert results['Decision model (base d1-2B)']['agrees with the reference']['rate'] == 0.5
    assert results['Compiled extraction queries']['agrees with the reference']['rate'] == 1.0
    assert results['Claude, full notes']['not done: NPV (reference not done where it says not done)']['rate'] == 1.0
    assert results['decision model P(done): agreement at each cutoff']['0.70']['rate'] == 1.0
    assert '## workup' in dj_metrics.report(dj_metrics.metrics(tmp_path))


def test_workup_sample_takes_equal_strata_and_shuffles():
    from matchminer_ai.evaluation.dual_judge import rubric_workup

    shares = {f'p{n}': s for n, s in enumerate([0.1] * 2 + [0.5] * 20 + [0.9] * 30)}
    chosen, design = rubric_workup.draw(shares, 12, seed=1)
    assert design['sampled'] == dict(mostly_agree=2, mixed=5, mostly_disagree=5)
    weights = {stratum: weight for _, stratum, weight in chosen}
    assert weights == dict(mostly_agree=1.0, mixed=4.0, mostly_disagree=6.0)
    assert [s for _, s, _ in chosen] != sorted(s for _, s, _ in chosen)  # not grouped by stratum
