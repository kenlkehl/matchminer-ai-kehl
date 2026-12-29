import random
from types import SimpleNamespace

from matchminer_ai.training.oncoreasoning import evaluate, loops


def text(n, seed=0):
    rng = random.Random(seed)
    return [rng.randrange(50_000) for _ in range(n)]


def test_an_exact_loop_is_found_where_it_starts():
    d = loops.describe(text(1000) + text(37, 1) * 30, ended=False)
    assert d['loop'] == 'exact' and d['period'] == 37 and abs(d['onset'] - 1000) <= 1


def test_a_near_loop_restates_with_changes():
    block, ids = text(400, 2), text(3000)
    for i in range(15):
        ids += block[:200] + [60_000 + i] + block[200:]
    d = loops.describe(ids, ended=False)
    assert d['loop'] == 'near' and 2500 <= d['onset'] <= 4000


def test_a_draft_copied_into_the_answer_is_not_a_loop():
    draft = text(3000, 3)
    assert loops.describe(text(500) + draft + draft, ended=True)['loop'] is None
    assert loops.describe(text(9000), ended=False)['loop'] is None


def test_a_loop_is_seen_while_generating():
    assert loops.looping_now(text(1000) + text(37, 1) * 6)
    assert loops.looping_now(text(1000) + text(900, 1) * 3)
    assert not loops.looping_now(text(1000) + text(37, 1) * 3)  # under MIN_RUN
    assert not loops.looping_now(text(1000) + text(900, 1) * 2)
    assert not loops.looping_now(text(1000) + text(37, 1) * 6 + text(5, 2))  # it got out
    assert not loops.looping_now([7] * 10) and not loops.looping_now([])


class Engine:
    """Plays scripted outputs, one list of (tokens, text, finish_reason) pieces per attempt."""

    def __init__(self, scripts):
        self.scripts, self.running, self.aborted, self.params = scripts, {}, [], []

    def add_request(self, rid, prompt, params):
        key, attempt = rid.split('-')
        self.running[rid] = list(self.scripts[int(key)][int(attempt)])
        self.params.append(params)

    def abort_request(self, rids):
        self.aborted += rids  # its next piece still arrives, as with a real engine

    def step(self):
        results = []
        for rid, pieces in list(self.running.items()):
            tokens, words, reason = pieces.pop(0)
            if not pieces:
                del self.running[rid]
            results.append(SimpleNamespace(request_id=rid, finished=reason is not None, outputs=[
                SimpleNamespace(token_ids=tokens, text=words, finish_reason=reason)]))
        return results


def run(scripts, retries):
    engine = Engine(scripts)
    requests = [(i, [1], lambda attempt: attempt) for i in range(len(scripts))]
    return engine, dict(evaluate.run_requests(engine, requests, lambda key, t: t.endswith('ok'), retries))


def test_failed_outputs_are_generated_again():
    good = [([1], 'a ', None), ([2], 'ok', 'stop')]
    loop = [(text(9, 1) * 40, 'loop', None), ([3], 'late', None)]
    engine, out = run([[good], [loop, good], [[([1], 'cut', 'length')], [([1], 'bad', 'stop')], good]], retries=2)
    assert [[a['rejected'] for a in out[i]] for i in range(3)] == [[None], ['loop', None], ['length', 'unusable', None]]
    assert engine.aborted == ['1-0'] and out[1][0]['text'] == 'loop' and out[1][1]['text'] == 'a ok'
    assert out[2][-1]['tokens'] == [1, 2] and out[2][-1]['ended']


def test_retries_stop_at_the_limit():
    bad = [([1], 'bad', 'stop')]
    assert [a['rejected'] for a in run([[bad]], 0)[1][0]] == ['unusable']
    assert [a['rejected'] for a in run([[bad] * 3], 2)[1][0]] == ['unusable'] * 3
