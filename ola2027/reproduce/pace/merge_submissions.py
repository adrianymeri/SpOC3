"""Build the merged small-graph submissions (a method's final vectors plus PACE orderings, best 20 points) as
decision vectors, so that ESA's code can score them.

    python3 merge_submissions.py <instance .gr> <runs dir with <method>/best.json> <out dir> <order.json> [...]

Every vector's (width, t) is recomputed from scratch; the best 20-point subset of the union is chosen exactly
(pace_merge.best_k) and written as <out dir>/<method>/best.json with the score this script expects ESA to give.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pace_eval import read_esa_graph, step_degrees            # noqa: E402
from pace_merge import best_k, hv                             # noqa: E402

gr, runs, out, orders = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
n, edges = read_esa_graph(gr)


def point(order, t):
    deg = step_degrees(n, edges, order)
    return max(deg[t:]), t


pace_vecs = {}                                                # (w, t) -> decision vector, every point of each staircase
for p in orders:
    order = json.load(open(p))
    deg = step_degrees(n, edges, order)
    suffix = [0] * (n + 1)
    for t in range(n - 1, -1, -1):
        suffix[t] = max(deg[t], suffix[t + 1])
    for t in range(n):
        key = (suffix[t], t)
        if not any(k[0] == key[0] and k[1] <= t for k in pace_vecs):
            pace_vecs[key] = order + [t]
summary = {}
for m in sorted(os.listdir(runs)):
    sub = json.load(open(os.path.join(runs, m, 'best.json')))
    vecs = {}
    for dv in sub['decisionVector']:
        dv = [int(v) for v in dv]
        vecs.setdefault(point(dv[:-1], dv[-1]), dv)
    assert -hv(list(vecs), n) == sub['score'], m             # from-scratch points reproduce the campaign score
    pool = dict(pace_vecs); pool.update(vecs)
    best, chosen = best_k(list(pool), n)
    os.makedirs(os.path.join(out, m), exist_ok=True)
    json.dump({'decisionVector': [pool[p] for p in chosen], 'score': -best},
              open(os.path.join(out, m, 'best.json'), 'w'))
    summary[m] = dict(score=sub['score'], merged=-best, gain=best + sub['score'], vectors=len(chosen))
print(json.dumps(summary))
