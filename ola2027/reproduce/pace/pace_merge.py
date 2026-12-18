"""What a PACE 2017 ordering adds to the final submissions on an ESA instance.

    python3 pace_merge.py <instance> <points file data/<instance>.txt> <pace_eval output .json> [...]

For every method's final submission (its (width, t) points), and for the PACE staircase alone, prints the
hypervolume (reference point (n, n)) of the best 20-point subset, before and after adding the PACE staircase(s).
The best subset is exact: dynamic programming over the non-dominated points sorted by width.
"""
import json
import sys


def nondominated(pts):
    best = {}
    for w, t in pts:
        best[w] = min(t, best.get(w, t))
    out, tmin = [], None
    for w in sorted(best):                       # keep a point only if its t beats every smaller width's t
        if tmin is None or best[w] < tmin:
            out.append((w, best[w])); tmin = best[w]
    return out


def hv(pts, n):
    P = nondominated(pts)
    return sum(((P[i + 1][0] if i + 1 < len(P) else n) - w) * (n - t) for i, (w, t) in enumerate(P))


def best_k(pts, n, k=20):
    P = nondominated(pts)                        # widths ascending, thresholds descending
    m = len(P)
    if m <= k:
        return hv(P, n), P
    # g[c][i]: best area right of w_i using c points, the smallest-width chosen point being i
    NEG = float('-inf')
    g = [[NEG] * m for _ in range(k + 1)]
    arg = [[None] * m for _ in range(k + 1)]
    for i in range(m):
        g[1][i] = (n - P[i][0]) * (n - P[i][1])
    for c in range(2, k + 1):
        for i in range(m):
            wi, ti = P[i]
            bv, bj = NEG, None
            for j in range(i + 1, m):
                if g[c - 1][j] == NEG:
                    continue
                v = g[c - 1][j] + (P[j][0] - wi) * (n - ti)
                if v > bv:
                    bv, bj = v, j
            g[c][i], arg[c][i] = bv, bj
    c, i = max(((c, i) for c in range(1, k + 1) for i in range(m)), key=lambda ci: g[ci[0]][ci[1]])
    best, chosen = g[c][i], []
    while i is not None:
        chosen.append(P[i]); i = arg[c][i]; c -= 1
    assert hv(chosen, n) == best
    return best, chosen


def main():
    inst, pfile, pace_files = sys.argv[1], sys.argv[2], sys.argv[3:]
    subs = {}
    for line in open(pfile):
        d = json.loads(line)
        subs[d['path'].split('/')[-2]] = (d['n'], [tuple(p) for p in d['points']], d['scratch'])
    pace = [json.load(open(f)) for f in pace_files]
    n = next(iter(subs.values()))[0]
    extra = [tuple(p) for d in pace for p in d['staircase']]
    res = {'instance': inst, 'pace': [dict(td=d['td'], elimination_width=d['elimination_width']) for d in pace]}
    res['pace_alone'] = best_k(extra, n)[0]
    res['methods'] = {}
    for m, (nn, pts, scratch) in sorted(subs.items()):
        assert nn == n and len(pts) <= 20 and hv(pts, n) == -scratch, m
        merged, chosen = best_k(pts + extra, n)
        res['methods'][m] = dict(score=-hv(pts, n), merged=-merged, gain=merged - hv(pts, n),
                                 endpoint=min(w for w, t in pts if t == 0) if any(t == 0 for w, t in pts) else None)
    print(json.dumps(res))


if __name__ == '__main__':
    main()
