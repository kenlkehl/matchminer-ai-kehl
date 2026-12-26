import random

from matchminer_ai.training.oncoreasoning import loops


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
