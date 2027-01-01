from bisect import bisect_left
from collections import defaultdict

import numpy as np

from .score import words


def assign_words(raw, d):
    out = []
    first = 0
    for a, b, t, w in raw:
        start = max(0, a - 0.1)
        while first < len(d) and d[first][1] < start:
            first += 1
        near = [x for x in d[first:] if x[0] < b + 0.1]
        if not near:
            near = d
        for u, v, token in w:
            if not token.strip() or not a <= (u + v) / 2 <= b:
                continue
            mid = (u + v) / 2 - 0.08

            def key(x, u=u, v=v, mid=mid):
                i, j, _s = x
                return (min(v - 0.08, j) - max(u - 0.08, i), min(j - mid, mid - i))

            s = max(reversed(near), key=key)[2]
            out.append([u, v, s, token])
    return words(out)


def longest(seq):
    best = 0
    for i in range(len(seq)):
        for n in range(1, min(12, (len(seq) - i) // 4) + 1):
            j = i + n
            while j + n <= len(seq) and seq[j : j + n] == seq[i : i + n]:
                j += n
            if j - i >= 4 * n:
                best = max(best, j - i)
    return best


def segments(active):
    rows = []
    for col in range(active.shape[1]):
        edges = np.flatnonzero(np.diff(np.r_[False, active[:, col], False]))
        rows.extend((a / 100, b / 100, col + 1) for a, b in edges.reshape(-1, 2))
    return sorted(rows, key=lambda row: row[0])


def windows(active):
    total = active.sum(1)
    i = 0
    while i < len(total):
        j = min(i + 1000, len(total))
        if j < len(total):
            cuts = np.where(total[i + 580 : j] == 0)[0] + i + 580
            if len(cuts):
                j = int(
                    max(
                        cuts,
                        key=lambda t: t * 0.025 - (total[t - 12 : t + 12] > 0).sum(),
                    )
                )
        speakers = np.flatnonzero(active[i:j].sum(0) >= 10)
        if len(speakers):
            yield i, j, speakers
        i = j


def finish(base, adapted, spans, active, retry):
    times = defaultdict(list)
    for t in base:
        times[t[2]].append(t[0])

    def supported(row):
        mid, s, token, a, b = row
        if active[max(0, round(a * 100) - 8) : round(b * 100) + 8, s - 1].any():
            return True
        matches = times[token]
        index = bisect_left(matches, mid - 0.4)
        return index < len(matches) and abs(matches[index] - mid) < 0.4

    def inside(t):
        return a <= 100 * t[0] < b

    out = []
    for a, b, speakers in spans:
        if len(speakers) == 1:
            continue
        rows = [t for t in adapted if inside(t)]
        if retry:
            for s in {t[1] for t in rows}:
                n = longest([t[2] for t in rows if t[1] == s])
                if n < 8:
                    continue
                candidate = [t for t in base if inside(t) and t[1] == s]
                if candidate and longest([t[2] for t in candidate]) < n:
                    rows = [t for t in rows if t[1] != s] + candidate
        out.extend(rows)

    def multi(t):
        return any(a <= 100 * t[0] < b and len(s) > 1 for a, b, s in spans)

    out.extend(t for t in base if not multi(t))
    out.extend(t for t in adapted if not multi(t))
    return sorted(filter(supported, out), key=lambda t: t[0])
