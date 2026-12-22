#!/usr/bin/env python3
"""Metrics of a dual-judge run: judge agreement and accuracy, and each component's results against the reference
(standard library only). Writes ``metrics/metrics.json`` and ``metrics/report.md``; rerun any time, including on
partial adjudication (pending units are counted and left out).

Reference (gold) per unit: the user's latest adjudication, else the judges' agreed value; disputed or single units
not yet adjudicated are pending. Estimates weight each item by its sampling weight (stratum size / sampled), so
oversampled strata (for example teacher-model disagreements in the decision sample) do not distort rates; 95%
intervals come from a bootstrap over items (one item = one trial, one index event, or one teacher request; in a pair
sample, ``dual_judge.pairs``, one candidate pair with all its requests).

A pair sample's decision results are also reported per ranker (``decision_by_ranker``): over the pairs on that
ranker's top-20 lists, with the same weights.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import random
import statistics

from matchminer_ai.evaluation.dual_judge.judging import (COMPONENTS, PRICES, compared_judges, cohen_kappa, component_module, decided, gold, latest_decisions, log, private,  # noqa: E402
                     read_jsonl, usage_cost, write_json)
from matchminer_ai.evaluation.dual_judge.compare import current_requests, final_answers  # noqa: E402

DRAWS = 1000
# retro_fidelity.common.RANKERS, as the fidelity report letters them (this module needs the standard library only)
RANKER_LETTERS = dict(embeddinggemma2='A', trialspace_round2='B', trialspace_round2_decision='C',
                      trialspace_round2_composite='D')


# --- statistics ----------------------------------------------------------------------------------------------------

def weighted_rate(rows):
    """rows: (cluster, weight, 0/1)."""
    total = sum(w for _, w, _ in rows)
    return None if total == 0 else sum(w * y for _, w, y in rows) / total


def cluster_bootstrap(rows, statistic, draws=DRAWS, seed=42):
    """95% interval of ``statistic(rows)`` resampling clusters (the first field of each row)."""
    clusters = defaultdict(list)
    for row in rows:
        clusters[row[0]].append(row)
    keys = sorted(clusters, key=str)
    if len(keys) < 2:
        return None
    rng, values = random.Random(seed), []
    for _ in range(draws):
        sample = [r for k in rng.choices(keys, k=len(keys)) for r in clusters[k]]
        value = statistic(sample)
        if value is not None:
            values.append(value)
    if len(values) < draws // 2:
        return None
    values.sort()
    return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]]


def rate(rows):
    point = weighted_rate(rows)
    return dict(n=len(rows), items=len({r[0] for r in rows}), rate=point,
                ci95=cluster_bootstrap(rows, weighted_rate) if point is not None else None)


def auroc(rows):
    """Weighted AUROC of rows (cluster, weight, y, p); ties count half."""
    pos = [(w, p) for _, w, y, p in rows if y == 1]
    neg = [(w, p) for _, w, y, p in rows if y == 0]
    total = sum(a for a, _ in pos) * sum(b for b, _ in neg)
    if total == 0:
        return None
    return sum(a * b * (1.0 if p > q else 0.5 if p == q else 0.0) for a, p in pos for b, q in neg) / total


def average_precision(rows):
    """Weighted average precision of rows (cluster, weight, y, p), ranking by p (ties as one group)."""
    positives = sum(w for _, w, y, _ in rows if y == 1)
    if positives == 0:
        return None
    ordered = sorted(rows, key=lambda r: -r[3])
    ap, tp, seen, i = 0.0, 0.0, 0.0, 0
    while i < len(ordered):
        j = i
        while j < len(ordered) and ordered[j][3] == ordered[i][3]:
            j += 1
        group = ordered[i:j]
        tp += sum(w for _, w, y, _ in group if y == 1)
        seen += sum(w for _, w, _, _ in group)
        ap += sum(w for _, w, y, _ in group if y == 1) / positives * (tp / seen)
        i = j
    return ap


def brier(rows):
    total = sum(w for _, w, _, _ in rows)
    return None if total == 0 else sum(w * (p - y) ** 2 for _, w, y, p in rows) / total


def scored(rows, function):
    point = function(rows)
    return dict(value=point, ci95=cluster_bootstrap(rows, function) if point is not None else None)


# --- the run -------------------------------------------------------------------------------------------------------

def judge_costs(run_dir, component, judges):
    out = {}
    for judge in judges:
        current = current_requests(run_dir, component)
        every = read_jsonl(Path(run_dir) / 'responses' / judge / f'{component}.jsonl')
        rows = [row for row in every if row['request_id'] in current]
        superseded = sum(usage_cost(row.get('usage'), row.get('prices') or PRICES[judge])
                         for row in every if row['request_id'] not in current)
        finals = final_answers(run_dir, judge, component)
        if not rows:
            out[judge] = dict(ran=False, superseded_cost_usd=round(superseded, 2))
            continue
        statuses = defaultdict(int)
        for row in finals.values():
            statuses[row['status']] += 1
        seconds = [row['seconds'] for row in rows if row.get('seconds') is not None and row['status'] != 'error']
        cost = sum(usage_cost(row.get('usage'), row.get('prices') or PRICES[judge]) for row in rows)
        out[judge] = dict(ran=True, final=dict(statuses), attempts=len(rows), cost_usd=round(cost, 2),
                          superseded_cost_usd=round(superseded, 2),
                          cost_per_item_usd=round(cost / max(1, len(finals)), 3),
                          median_seconds=statistics.median(seconds) if seconds else None,
                          retried=sum(row['attempt'] == 2 for row in rows),
                          input_tokens=sum((row.get('usage') or {}).get('input_tokens', 0)
                                           + (row.get('usage') or {}).get('cache_read_tokens', 0)
                                           + (row.get('usage') or {}).get('cache_write_tokens', 0) for row in rows),
                          output_tokens=sum((row.get('usage') or {}).get('output_tokens', 0) for row in rows))
    return out


def _count(values):
    out = defaultdict(int)
    for value in values:
        out[value] += 1
    return out


def agreement(units, decisions, judges):
    """Per kind: unit counts by status, agreement and kappa where both answered, each judge's accuracy against the
    reference (all reference units, and adjudicated units only), and the audit's both-wrong rate."""
    out = {}
    for kind in sorted({u['kind'] for u in units}):
        mine = [u for u in units if u['kind'] == kind]
        both = [u for u in mine if all(u['compared'][j] is not None for j in judges)]
        pairs = [(u['compared'][judges[0]], u['compared'][judges[1]]) for u in both]
        entry = dict(units=len(mine), **{s: sum(u['status'] == s for u in mine)
                                         for s in ('agreed', 'disputed', 'single', 'awaiting', 'missing')},
                     queued=sum(u['queued'] for u in mine),
                     adjudicated=sum(u['unit_id'] in decisions for u in mine),
                     pending=sum(u['queued'] and u['unit_id'] not in decisions for u in mine),
                     agreement=(sum(a == b for a, b in pairs) / len(pairs)) if pairs else None,
                     kappa=cohen_kappa(pairs), judges={})
        for judge in judges:
            with_gold, adjudicated = [], []
            for u in mine:
                value, source = gold(u, decisions)
                if value is None or u['compared'][judge] is None:
                    continue
                with_gold.append(u['compared'][judge] == value)
                if source == 'adjudicated':
                    adjudicated.append(u['compared'][judge] == value)
            entry['judges'][judge] = dict(
                accuracy=(sum(with_gold) / len(with_gold)) if with_gold else None, n=len(with_gold),
                accuracy_adjudicated=(sum(adjudicated) / len(adjudicated)) if adjudicated else None,
                n_adjudicated=len(adjudicated))
        entry['distribution'] = {judge: dict(sorted(_count(u['compared'][judge] for u in mine
                                                          if u['compared'][judge] is not None).items()))
                                 for judge in judges}
        audited = [u for u in mine if u['queue_reason'] == 'audit' and u['unit_id'] in decisions]
        entry['audit'] = dict(decided=len(audited), both_wrong=sum(
            decisions[u['unit_id']]['value'] != next(v for v in u['compared'].values() if v is not None) for u in audited))
        out[kind] = entry
    return out


def reference(units, decisions):
    """{unit_id: gold value} for units with a reference."""
    out = {}
    for u in units:
        value, _ = gold(u, decisions)
        if value is not None:
            out[u['unit_id']] = value
    return out


def extraction_results(units, ref, items=()):
    """Extraction rates. The line tags are judged blind: the extraction's own tag (from the items) is scored against
    the reference tag."""
    def rows(kind, positive):
        return [(u['item_id'], u['weight'], int(ref[u['unit_id']] in positive))
                for u in units if u['kind'] == kind and u['unit_id'] in ref]
    from matchminer_ai.evaluation.dual_judge.rubric_extraction import pipeline_answer
    by_id = {i['item_id']: i for i in items}

    def tags(kind, wrong=None):
        """(item, weight, flag) per line with a reference: the extraction's tag differs from it (``wrong``: only
        the extraction's tag ``wrong[0]`` where the reference is ``wrong[1]``)."""
        out = []
        for u in units:
            if u['kind'] != kind or u['unit_id'] not in ref or u['item_id'] not in by_id:
                continue
            mine = (pipeline_answer(by_id[u['item_id']], u['key']) or {}).get('value')
            flag = mine != ref[u['unit_id']] if wrong is None else (mine, ref[u['unit_id']]) == wrong
            out.append((u['item_id'], u['weight'], int(flag)))
        return out
    return {
        'screen correct': rate(rows('screen', {'correct'})),
        'cohort set acceptable (correct or defensible)': rate(rows('cohort_set', {'acceptable'})),
        'lines with a fidelity error': rate(rows('fidelity', {'minor', 'major'})),
        'lines with a major fidelity error': rate(rows('fidelity', {'major'})),
        'lines with a wrong key/boilerplate tag': rate(tags('boilerplate_tag')),
        'lines tagged boilerplate that should be key': rate(tags('boilerplate_tag', ('boilerplate', 'key'))),
        'lines tagged key that should be boilerplate': rate(tags('boilerplate_tag', ('key', 'boilerplate'))),
        'lines with a wrong inclusion/exclusion tag': rate(tags('type_tag')),
        'cohorts missing a major criterion': rate(rows('missing', {'major'})),
        'trials with major issues overall': rate(rows('overall', {'major'})),
    }


def summary_results(units, ref, items=()):
    def rows(kind, positive, key_prefix=None):
        return [(u['item_id'], u['weight'], int(ref[u['unit_id']] in positive)) for u in units
                if u['kind'] == kind and u['unit_id'] in ref and (key_prefix is None or u['key'] == key_prefix)]
    out = {'statements with an error': rate(rows('statement', {'minor', 'major'})),
           'statements with a major error': rate(rows('statement', {'major'})),
           'summaries with major issues overall': rate(rows('overall', {'major'})),
           'summaries with a major omission in any section': None}
    by_item = defaultdict(list)
    for u in units:
        if u['kind'] == 'omission' and u['unit_id'] in ref:
            by_item[(u['item_id'], u['weight'])].append(ref[u['unit_id']] == 'major')
    out['summaries with a major omission in any section'] = rate(
        [(item, weight, int(any(flags))) for (item, weight), flags in by_item.items()])
    sections = sorted({u['key'].split('/', 1)[1] for u in units if u['kind'] == 'omission'})
    out['major omissions by section'] = {s: rate(rows('omission', {'major'}, f'omission/{s}')) for s in sections}
    # The summary's own New treatment reasonable answer against the reference answer (summaries with the section).
    own = {i['item_id']: i.get('new_treatment') for i in items}
    graded = [(u['item_id'], u['weight'], ref[u['unit_id']], own.get(u['item_id'])) for u in units
              if u['kind'] == 'new_treatment' and u['unit_id'] in ref and own.get(u['item_id']) in ('yes', 'no')]
    if graded:
        out['new treatment reasonable: summary answer differs from the reference'] = rate(
            [(item, weight, int(gold != answer)) for item, weight, gold, answer in graded])
        out['new treatment reasonable: summary says Yes where the reference says No'] = rate(
            [(item, weight, int(answer == 'yes')) for item, weight, gold, answer in graded if gold == 'no'])
        out['new treatment reasonable: summary says No where the reference says Yes'] = rate(
            [(item, weight, int(answer == 'no')) for item, weight, gold, answer in graded if gold == 'yes'])
    return out


def new_treatment_results(units, ref, items):
    """The summary's New treatment reasonable call (``item['call']``) against the reference answer, as a screening
    test for "a new treatment is reasonable": weighted to the population the patients were drawn from (the sample is
    stratified by the call). Also agreement by note volume, and the rules the reference rests on (the judges' rules
    where a judge gave the reference answer)."""
    by_id = {i['item_id']: i for i in items}
    graded = [(u, ref[u['unit_id']], by_id[u['item_id']]['call']) for u in units
              if u['kind'] == 'new_treatment' and u['unit_id'] in ref and u['item_id'] in by_id
              and by_id[u['item_id']].get('call') in ('yes', 'no')]

    def rows(keep, flag):
        return [(u['item_id'], u['weight'], int(flag(gold, call))) for u, gold, call in graded if keep(gold, call)]
    out = {
        'summary call differs from the reference': rate(rows(lambda g, c: True, lambda g, c: g != c)),
        'reference Yes (weighted prevalence)': rate(rows(lambda g, c: True, lambda g, c: g == 'yes')),
        'PPV: reference Yes among summary Yes calls': rate(rows(lambda g, c: c == 'yes', lambda g, c: g == 'yes')),
        'NPV: reference No among summary No calls': rate(rows(lambda g, c: c == 'no', lambda g, c: g == 'no')),
        'sensitivity: summary Yes among reference Yes': rate(rows(lambda g, c: g == 'yes', lambda g, c: c == 'yes')),
        'specificity: summary No among reference No': rate(rows(lambda g, c: g == 'no', lambda g, c: c == 'no')),
    }
    volumes = sorted({str(u.get('stratum') or '').split('/')[-1] for u, _, _ in graded})
    out['by note volume'] = {v: rate([(u['item_id'], u['weight'], int(truth != call)) for u, truth, call in graded
                                      if str(u.get('stratum') or '').split('/')[-1] == v]) for v in volumes}
    rules = defaultdict(lambda: dict(agree=0, summary_wrong=0))
    for u, truth, call in graded:
        given = sorted({(d or {}).get('rule') for j, d in (u.get('details') or {}).items()
                        if u['values'].get(j) == truth and (d or {}).get('rule')})
        name = given[0] if len(given) == 1 else 'judges differ' if given else 'adjudicated (no judge)'
        rules[f'{truth}: {name}']['agree' if truth == call else 'summary_wrong'] += 1
    out['by reference rule'] = dict(sorted(rules.items()))
    out['borderline (either judge)'] = sum(any((d or {}).get('borderline') for d in (u.get('details') or {}).values())
                                           for u, _, _ in graded)
    return out


def decision_results(units, ref, items):
    by_id = {i['item_id']: i for i in items}
    out = {}
    for family in sorted({u['kind'] for u in units}):
        teacher, model = [], []
        for u in units:
            if u['kind'] != family or u['unit_id'] not in ref:
                continue
            item, y = by_id[u['item_id']], int(ref[u['unit_id']] == 'yes')
            cluster = item.get('cluster') or u['item_id']
            teacher.append((cluster, u['weight'], int(item['teacher'][family] == ref[u['unit_id']])))
            p = item['decision_p_yes'].get(family)
            if p is not None:
                model.append((cluster, u['weight'], y, p))
        out[family] = dict(n=len(teacher), reference_yes=sum(y for _, _, y, _ in model),
                           teacher_accuracy=rate(teacher), model_auroc=scored(model, auroc),
                           model_auprc_yes=scored(model, average_precision),
                           model_auprc_no=scored([(c, w, 1 - y, 1 - p) for c, w, y, p in model], average_precision),
                           model_brier=scored(model, brier))
    return out


def decision_by_ranker(units, ref, items):
    """decision_results over the pairs on each ranker's lists (items with ``rankers``; a pair sample only)."""
    by_id = {i['item_id']: i for i in items}
    present = {r for i in items for r in i.get('rankers') or []}
    order = [r for r in RANKER_LETTERS if r in present] + sorted(present - set(RANKER_LETTERS))
    return {r: decision_results([u for u in units if r in (by_id[u['item_id']].get('rankers') or [])], ref, items)
            for r in order}


def metrics(run_dir):
    run_dir = Path(run_dir)
    units = read_jsonl(run_dir / 'compare' / 'units.jsonl')
    by_component = {c: read_jsonl(run_dir / 'items' / f'{c}.jsonl') for c in COMPONENTS}
    # a decision that is not one of its unit's choices (one asking for the tag a line already has) stays pending
    decisions = decided(units, latest_decisions(read_jsonl(run_dir / 'adjudications.jsonl')),
                        {c: {i['item_id']: i for i in rows} for c, rows in by_component.items()},
                        {c: component_module(c) for c in COMPONENTS})
    ref = reference(units, decisions)
    judges = compared_judges(run_dir)
    result = dict(units=len(units), with_reference=len(ref), adjudications=len(decisions), judges=list(judges),
                  components={})
    for component in COMPONENTS:
        mine = [u for u in units if u['component'] == component]
        if not mine:
            continue
        items = by_component[component]
        entry = dict(items=len(items), judges=judge_costs(run_dir, component, judges),
                     agreement=agreement(mine, decisions, judges))
        if component == 'extraction':
            entry['results'] = extraction_results(mine, ref, items)
            documents = {i['item_id']: i.get('document') for i in items}
            if len(set(documents.values()) - {None}) > 1:  # an OA run: protocol and listing extractions apart
                entry['by_document'] = {d: extraction_results([u for u in mine if documents[u['item_id']] == d], ref,
                                                              items)
                                        for d in sorted(set(documents.values()) - {None})}
        elif component == 'summary':
            entry['results'] = summary_results(mine, ref, items)
        elif component == 'new_treatment':
            entry['results'] = new_treatment_results(mine, ref, items)
        elif component == 'workup':
            entry['results'] = component_module('workup').results(mine, ref, items)
        else:
            entry['results'] = decision_results(mine, ref, items)
            by_ranker = decision_by_ranker(mine, ref, items)
            if by_ranker:
                entry['by_ranker'] = by_ranker
        result['components'][component] = entry
    return result


# --- report --------------------------------------------------------------------------------------------------------

def fmt(value, digits=3):
    if value is None:
        return '-'
    return f'{value:.{digits}f}' if isinstance(value, float) else str(value)


def ci(entry, key='rate'):
    if not entry or entry.get(key) is None:
        return '-'
    interval = entry.get('ci95')
    return fmt(entry[key]) + (f' ({fmt(interval[0])}-{fmt(interval[1])})' if interval else '')


def report(result):
    JUDGES = result['judges']
    lines = ['# Dual-judge evaluation', '',
             f'{result["units"]} units, {result["with_reference"]} with a reference (agreed or adjudicated), '
             f'{result["adjudications"]} adjudicated. Rates are weighted by sampling weight; 95% intervals resample '
             'items. Small samples give wide intervals.', '']
    for component, entry in result['components'].items():
        lines += [f'## {component} ({entry["items"]} items)', '', '### Judges', '',
                  '| Judge | Final statuses | Retried | Cost | Cost/item | Median s/request | Input tokens | Output tokens | '
                  'Spent on superseded requests |', '|---|---|---|---|---|---|---|---|---|']
        for judge, j in entry['judges'].items():
            if not j['ran']:
                lines.append(f'| {judge} | not run | | | | | | | ${j["superseded_cost_usd"]} |')
                continue
            lines.append(f'| {judge} | {j["final"]} | {j["retried"]} | ${j["cost_usd"]} | ${j["cost_per_item_usd"]} | '
                         f'{fmt(j["median_seconds"], 1)} | {j["input_tokens"]:,} | {j["output_tokens"]:,} | '
                         f'${j["superseded_cost_usd"]} |')
        lines += ['', '### Agreement and adjudication', '',
                  '| Unit | Units | Agreed | Disputed | Single | Awaiting | Agreement | Kappa | Queued | Adjudicated | '
                  'Pending | ' + ' | '.join(f'{j} accuracy (adjudicated)' for j in JUDGES) + ' | Audit both wrong |',
                  '|---' * (12 + len(JUDGES)) + '|']
        for kind, a in entry['agreement'].items():
            accuracy = ' | '.join(
                f'{fmt(a["judges"][j]["accuracy"])} ({fmt(a["judges"][j]["accuracy_adjudicated"])}, '
                f'n={a["judges"][j]["n_adjudicated"]})' for j in JUDGES)
            lines.append(f'| {kind} | {a["units"]} | {a["agreed"]} | {a["disputed"]} | {a["single"]} | {a["awaiting"]} | '
                         f'{fmt(a["agreement"])} | {fmt(a["kappa"])} | {a["queued"]} | {a["adjudicated"]} | '
                         f'{a["pending"]} | {accuracy} | {a["audit"]["both_wrong"]}/{a["audit"]["decided"]} |')
        lines += ['', "### Each judge's answers (compared values; before any adjudication)", '',
                  '| Unit | ' + ' | '.join(JUDGES) + ' |', '|---' * (1 + len(JUDGES)) + '|']
        for kind, a in entry['agreement'].items():
            lines.append(f'| {kind} | ' + ' | '.join(
                ', '.join(f'{v} {n}' for v, n in a['distribution'][j].items()) or '-' for j in JUDGES) + ' |')
        lines += ['', '### Results against the reference', '']
        results = entry['results']
        if component == 'decision':
            lines += ['| Question | n | Reference yes | Teacher accuracy | Model AUROC | AUPRC (yes) | AUPRC (no) | Brier |',
                      '|---|---|---|---|---|---|---|---|']
            for family, r in results.items():
                lines.append(f'| {family} | {r["n"]} | {r["reference_yes"]} | {ci(r["teacher_accuracy"])} | '
                             f'{ci(r["model_auroc"], "value")} | {ci(r["model_auprc_yes"], "value")} | '
                             f'{ci(r["model_auprc_no"], "value")} | {ci(r["model_brier"], "value")} |')
            if entry.get('by_ranker'):
                lines += ['', "### By ranker (the pairs on each ranker's top-20 lists)", '',
                          '| Ranker | Question | n | Reference yes | Teacher accuracy | Model AUROC | Brier |',
                          '|---|---|---|---|---|---|---|']
                for ranker, families in entry['by_ranker'].items():
                    name = f'{RANKER_LETTERS[ranker]} ({ranker})' if ranker in RANKER_LETTERS else ranker
                    for family, r in families.items():
                        lines.append(f'| {name} | {family} | {r["n"]} | {r["reference_yes"]} | '
                                     f'{ci(r["teacher_accuracy"])} | {ci(r["model_auroc"], "value")} | '
                                     f'{ci(r["model_brier"], "value")} |')
        elif component == 'workup':
            answers = results['reference answers']
            lines += ['Reference answers (unclear left out): ' + ', '.join(f'{k.replace("_", " ")} {v}'
                                                                           for k, v in answers.items()) + '.', '',
                      '| Method | Measure | Units | Items | Rate (95% CI) |', '|---|---|---|---|---|']
            for name, measures in results.items():
                if isinstance(measures, dict) and measures and all(isinstance(r, dict) and 'rate' in r
                                                                   for r in measures.values()) and 'P(done)' not in name:
                    for measure, r in measures.items():
                        lines.append(f'| {name} | {measure} | {r["n"]} | {r["items"]} | {ci(r)} |')
            auc = results.get('decision model P(done): AUROC, reference done vs not done')
            if auc:
                lines += ['', f'Decision model P(done), reference done vs not done: AUROC {ci(auc, "value")}.', '',
                          '| P(done) cutoff | Units | Agreement (95% CI) |', '|---|---|---|']
                for cut, r in results['decision model P(done): agreement at each cutoff'].items():
                    lines.append(f'| {cut} | {r["n"]} | {ci(r)} |')
        elif component == 'new_treatment':
            lines += ['| Measure | Units | Items | Rate (95% CI) |', '|---|---|---|---|']
            for name, r in results.items():
                if isinstance(r, dict) and 'rate' in r:
                    lines.append(f'| {name} | {r["n"]} | {r["items"]} | {ci(r)} |')
            lines += ['', f'Units either judge marked borderline: {results["borderline (either judge)"]}.', '',
                      '| Note volume: summary call differs | Units | Rate (95% CI) |', '|---|---|---|']
            for volume, r in results['by note volume'].items():
                lines.append(f'| {volume} | {r["n"]} | {ci(r)} |')
            lines += ['', '| Reference: the rule it rests on | Summary agrees | Summary wrong |', '|---|---|---|']
            for rule, counts in results['by reference rule'].items():
                lines.append(f'| {rule} | {counts["agree"]} | {counts["summary_wrong"]} |')
        elif entry.get('by_document'):
            names = list(entry['by_document'])
            lines += ['| Measure | ' + ' | '.join(f'{d}: units | {d}: rate (95% CI)' for d in names) + ' |',
                      '|---' * (1 + 2 * len(names)) + '|']
            for name in entry['by_document'][names[0]]:
                cells = []
                for d in names:
                    r = entry['by_document'][d].get(name)
                    cells += [str(r['n']) if r else '0', ci(r) if r else '-']
                lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
        else:
            lines += ['| Measure | Units | Items | Rate (95% CI) |', '|---|---|---|---|']
            for name, r in results.items():
                if name == 'major omissions by section':
                    continue
                lines.append(f'| {name} | {r["n"]} | {r["items"]} | {ci(r)} |' if r else f'| {name} | 0 | 0 | - |')
            if 'major omissions by section' in results:
                lines += ['', '| Section: major omission | Summaries | Rate (95% CI) |', '|---|---|---|']
                for section, r in results['major omissions by section'].items():
                    lines.append(f'| {section} | {r["n"]} | {ci(r)} |')
        lines.append('')
    return '\n'.join(lines) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', required=True, type=Path)
    args = p.parse_args(argv)
    private()
    result = metrics(args.run_dir)
    write_json(args.run_dir / 'metrics' / 'metrics.json', result)
    (args.run_dir / 'metrics' / 'report.md').write_text(report(result))
    log(f'metrics: {result["units"]} units, {result["with_reference"]} with a reference, '
        f'{result["adjudications"]} adjudicated -> {args.run_dir / "metrics"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
