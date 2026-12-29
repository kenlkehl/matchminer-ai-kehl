"""Repetition in generated token ids: whether a completion got stuck, and where.

``exact``: the text repeats itself back to back (a period of at most ``MAX_PERIOD`` tokens, at least ``MIN_RUN`` tokens
of it and at least three times). ``near``: a completion that never ended whose last ``TAIL`` tokens are nearly all
copies of its own earlier text (restating with small changes). Normal completions copy too, a reasoning's draft into
the answer, so ``near`` is only read for completions that did not end."""
import numpy as np

MAX_PERIOD, MIN_RUN, TAIL, GRAM = 1000, 200, 2048, 16
CHECK_EVERY = 256  # new tokens between checks of an output still being generated


def exact_loop(ids):
    """{start, period, tokens} of the longest back-to-back repetition, or None."""
    t, best = np.asarray(ids), None
    for period in range(1, min(MAX_PERIOD, len(t) // 3) + 1):
        same = t[period:] == t[:-period]
        edges = np.flatnonzero(np.diff(np.concatenate([[0], same.astype(np.int8), [0]])))
        if not len(edges):
            continue
        lengths = edges[1::2] - edges[::2]
        i = int(lengths.argmax())
        n = int(lengths[i]) + period
        if n >= max(MIN_RUN, 3 * period) and (best is None or n > best['tokens']):
            best = dict(start=int(edges[2 * i]), period=period, tokens=n)
    return best


def looping_now(ids):
    """Whether the text so far ends in an exact loop, by ``exact_loop``'s thresholds; quick enough to ask while generating."""
    t = np.asarray(ids[-(3 * MAX_PERIOD):])
    if len(t) < MIN_RUN:
        return False
    for period in np.flatnonzero(t[-2::-1][:MAX_PERIOD] == t[-1]) + 1:
        need = max(MIN_RUN, 3 * period)
        if need <= len(t) and np.array_equal(t[-need + period:], t[-need:-period]):
            return True
    return False


def copied(ids, n=GRAM):
    """Per token: inside an n-gram that already appeared earlier."""
    ids, seen, mark = list(ids), set(), np.zeros(len(ids), bool)
    for i in range(len(ids) - n + 1):
        gram = tuple(ids[i:i + n])
        if gram in seen:
            mark[i:i + n] = True
        else:
            seen.add(gram)
    return mark


def describe(ids, ended):
    mark, loop = copied(ids), exact_loop(ids)
    tail = float(mark[-TAIL:].mean()) if len(mark) else 0.0
    kind = 'exact' if loop else 'near' if not ended and len(ids) >= 2 * TAIL and tail >= 0.8 else None
    onset = None
    if kind == 'exact':
        onset = loop['start']
    elif kind == 'near':  # the last token before the copying tail: the end of the last window that is mostly new text
        windows = [mark[i:i + 512].mean() for i in range(0, len(mark), 512)]
        onset = 512 * (max([i for i, m in enumerate(windows) if m < 0.5], default=-1) + 1)
    return dict(loop=kind, onset=onset, period=loop and loop['period'], loop_tokens=loop and loop['tokens'],
                copied=round(float(mark.mean()), 3) if len(mark) else 0.0, copied_tail=round(tail, 3))
