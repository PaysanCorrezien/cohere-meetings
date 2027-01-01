import collections
import re

import numpy as np
from rapidfuzz.distance import Levenshtein as lev
from scipy.optimize import linear_sum_assignment
from whisper_normalizer.english import EnglishTextNormalizer


def tok(v):
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", v.replace("’", "'").lower())


def words(w):
    return [
        (round((a + b) / 2, 4), s, v, a, b)
        for a, b, s, t in sorted(w, key=lambda x: (x[0] + x[1]) / 2)
        if not t.startswith("<")
        for v in tok(t)
    ]


def streams(w):
    d = collections.defaultdict(list)
    for _, s, v, *_ in w:
        d[s].append(v)
    return list(d.values())


def scores(r, h):
    a, b = streams(r), streams(h)
    n = max(len(a), len(b))
    a += [[]] * (n - len(a))
    b += [[]] * (n - len(b))
    m = np.array([[lev.distance(x, y) for x in a] for y in b], dtype=int).reshape(
        len(b), len(a)
    )
    return {
        "n": len(r),
        "hyp": len(h),
        "wer": lev.distance([x[2] for x in r], [x[2] for x in h]),
        "cp": int(m[linear_sum_assignment(m)].sum()),
    }


normal = EnglishTextNormalizer(compat="whisper")


def normalized(w):
    streams = collections.defaultdict(list)
    for t, s, v, *_ in w:
        streams[s].append(v)
    return [normal(" ".join(t)).split() for t in streams.values()]


def compare(r, h):
    a, b = normalized(r), normalized(h)
    n = sum(map(len, a))
    k = max(len(a), len(b))
    a.extend([[]] * (k - len(a)))
    b.extend([[]] * (k - len(b)))
    m = np.array([[lev.distance(x, y) for x in a] for y in b], dtype=int).reshape(
        len(b), len(a)
    )
    return np.array([n, int(m[linear_sum_assignment(m)].sum())])


def measure(ref, hyp):
    result = scores(ref, hyp)
    n, e = compare(ref, hyp)
    return dict(result, normalized_n=int(n), normalized_cp=int(e))
