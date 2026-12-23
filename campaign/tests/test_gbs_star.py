#!/usr/bin/env python3
"""
test_gbs_star.py -- the star readout (engine/gbs_engine.c: te_gbs_read, te_gbs_read_at; METHOD.md, Proposition 6).

  1. the higher neighbours and subtree sizes the engine works with equal independent ones (reachability through
     earlier vertices; a walk of the elimination tree), on orderings of real instances;
  2. on random graphs (connected or not) and every width, the engine's star has exactly the head size of a plain
     Python version of the same greedy rule, written here with sets;
  3. the ordering behind every claim is a permutation, has the claimed head, and by the engine's exact elimination
     has no step above the width after it; esa_eval agrees on a sample;
  4. a star never claims a larger head than the single-part readout;
  5. exhaustively, over ALL orderings of small graphs and every width: no star claims a head below the exact optimum.

    python3 campaign/tests/test_gbs_star.py [instances ...]
"""
import itertools
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torso_engine as te  # noqa: E402
import structure  # noqa: E402
import gbs_engine as ge  # noqa: E402
from common import staircase_t_at  # noqa: E402
from test_gbs_extract import reach_up  # noqa: E402

DATA = os.path.join(ROOT, "data")
MAXW = te.MAX_TW


def ref_star(n, perm, hn, parent, d, w):
    """The greedy star of y_solve, with sets: the head size for width w."""
    pos = {int(v): i for i, v in enumerate(perm)}
    children = [[] for _ in range(n)]
    for v in range(n):
        if parent[v] >= 0:
            children[parent[v]].append(v)

    def subtree(v):
        out, st = set(), [v]
        while st:
            x = st.pop()
            out.add(x)
            st += children[x]
        return out

    def part(v):
        out, st = set(), [v]
        while st:
            x = st.pop()
            out.add(x)
            st += [y for y in children[x] if d[y] <= w]
        return out
    cand = [int(v) for v in reversed(perm) if d[int(v)] <= w]
    if not cand:
        return n
    size = {v: len(part(v)) for v in cand}
    sub = {v: subtree(v) for v in cand}
    single = None
    for v in map(int, perm):                                   # the first of the best single parts, in elimination order
        if d[v] <= w and (single is None or size[v] + d[v] > size[single] + d[single]):
            single = v
    best = -1
    for start in (single, None):
        U, covered, tops = set(), set(), []
        nxt = start
        while True:
            if nxt is None:
                bv = None
                for v in cand:
                    if v in covered or (U & sub[v]):
                        continue
                    p = parent[v]
                    if p >= 0 and d[p] <= w and d[v] == d[p] + 1 and p not in U:
                        continue
                    add = hn[v] - U
                    if len(U) + len(add) > w + 1:
                        continue
                    if not add:
                        covered |= sub[v]
                        tops.append(v)
                    elif bv is None or size[v] * len(hn[bv] - U) > size[bv] * len(add):
                        bv = v
                nxt = bv
            if nxt is None:
                break
            U |= hn[nxt]
            covered |= sub[nxt]
            tops.append(nxt)
            nxt = None
        val = sum(size[v] for v in tops) + min(w + 1, n - len(covered))
        best = max(best, val)
    return n - best


def filled(eng, perm):
    n = eng.n
    pos = np.empty(n, dtype=np.int64)
    pos[perm] = np.arange(n)
    nbrs = [eng.neighbours(v) for v in range(n)]
    hn = [set(reach_up(nbrs, pos, v)) for v in range(n)]
    parent = [min(h, key=lambda u: pos[u]) if h else -1 for h in hn]
    return pos, hn, parent


def check_claims(eng, dec, perm, deg, widths, what, single=None):
    """Points 3 and 4 for one ordering; returns (failures, claims by width)."""
    bad = 0
    n = eng.n
    _, t1 = dec.torsos(perm, deg)
    _, t2 = dec.torsos(perm, deg, widths=np.asarray(widths, dtype=np.int32))
    for w in widths:
        if t2[w] > t1[w]:
            bad += 1
            print(f"  {what}: the star at width {w} claims head {t2[w]}, the single part {t1[w]}")
        t_at, q = dec.torso_at(perm, deg, w, star=True)
        if t_at != t2[w] and not any(t2[x] == t2[w] for x in widths if x < w):
            bad += 1
            print(f"  {what}: torso_at({w}) gives head {t_at}, the readout claims {t2[w]}")
        if q is not None:
            d3, _ = eng.eval(q, abort_cap=False)
            if not eng.is_perm(q) or (t_at < n and int(d3[t_at:].max(initial=0)) > w):
                bad += 1
                print(f"  {what}: the ordering behind the star at width {w} does not reach it")
    return bad, t1, t2


def check_instance(inst, g):
    import esa_eval
    eng = te.Engine(os.path.join(DATA, inst + ".gr"))
    n = eng.n
    S = structure.load(eng)
    dec = ge.Decoder(eng, np.ascontiguousarray(S["stat"][:, :12]), S["twin"], S["clique"])
    nbrs = [eng.neighbours(v) for v in range(n)]
    adj_bits = esa_eval.build_adj_bitsets(n, [set(a.tolist()) for a in nbrs]) if n < 1500 else None
    bad = n_claims = n_esa = lower = 0
    gain = 0
    H, sub = np.zeros((n, n), dtype=np.uint8), np.zeros(n, dtype=np.int32)
    for trial in range(5):
        pol = ge.Policy(12)
        if trial == 0:
            pol = ge.min_degree_policy(12)
        elif trial == 1:
            pol.lw[12 + 8] = -1.0
            pol.lw[12] = -0.01
        else:
            pol.lw[: pol.nl] = g.normal(0, 0.3, pol.nl)
            pol.lw[12] -= 1.0
        perm, deg, first = dec.decode(pol, 0, (0.01 * g.random(n)).astype(np.float32))
        pos = np.empty(n, dtype=np.int64)
        pos[perm] = np.arange(n)
        # 1. higher neighbours and subtree sizes
        ge.lib.te_gbs_star_debug(eng.g, te.as_perm(perm), te.as_perm(deg), H.ctypes.data, sub.ctypes.data)
        if not np.array_equal(H.sum(1)[perm], deg):
            bad += 1
            print(f"  {inst}: numbers of higher neighbours are not the step degrees")
        parent = dec.etree(perm)
        for v in g.choice(n, size=min(n, 25), replace=False):
            if set(np.flatnonzero(H[v]).tolist()) != set(reach_up(nbrs, pos, int(v))):
                bad += 1
                print(f"  {inst}: higher neighbours of {v} are wrong")
        s2 = np.ones(n, dtype=np.int64)
        for v in perm:
            if parent[v] >= 0:
                s2[parent[v]] += s2[v]
        if not np.array_equal(s2, sub):
            bad += 1
            print(f"  {inst}: subtree sizes are wrong")
        # 3. and 4.
        top = min(MAXW, int(deg.max()))
        widths = sorted(set(int(x) for x in g.integers(0, top + 1, 12)) | {0, 1, 2, top})
        b, t1, t2 = check_claims(eng, dec, perm, deg, widths, f"{inst} [{trial}]")
        bad += b
        n_claims += len(widths)
        lower += int(sum(t2[w] < t1[w] for w in widths))
        gain += int(sum(t1[w] - t2[w] for w in widths))
        if adj_bits is not None and trial < 3:
            w = widths[len(widths) // 2]
            t_at, q = dec.torso_at(perm, deg, w, star=True)
            if q is not None and t_at < n and int(eng.eval(q, abort_cap=False)[0].max()) <= MAXW:
                n_esa += 1
                we, t_ = esa_eval.evaluate([int(x) for x in q], int(t_at), adj_bits, n)
                if we > w or t_ != t_at:
                    bad += 1
                    print(f"  {inst}: esa_eval gives ({we}, {t_}) for a star claimed as ({w}, {t_at})")
        # the orderings te_gbs_read writes out
        none = np.full(MAXW + 1, n, dtype=np.int32)
        cands, _ = dec.torsos(perm, deg, none, 6, widths=np.asarray(widths, dtype=np.int32))
        for q, w, t in cands:
            d2, first2 = eng.eval(q, abort_cap=False)
            if not eng.is_perm(q) or (first2 < 0 and t < n and int(d2[t:].max(initial=0)) > w):
                bad += 1
                print(f"  {inst}: a written ordering does not reach its claim ({w}, {t})")
    print(f"  {inst}: n={n}, 5 orderings, {n_claims} claims checked ({n_esa} also with esa_eval); the star holds more than "
          f"the best single part at {lower}, by {gain / max(1, lower):.0f} vertices on average", flush=True)
    return bad


def small_graph(tmp, k, n, p_edge, g):
    edges = [(u, v) for u in range(n) for v in range(u + 1, n) if g.random() < p_edge]
    if not any(v == n - 1 for _, v in edges):                  # the file's n is its largest label + 1
        edges.append((int(g.integers(0, n - 1)), n - 1))
    path = os.path.join(tmp, f"s{n}_{k}.gr")
    with open(path, "w") as f:
        for u, v in edges:
            f.write(f"{u} {v}\n")
    return te.Engine(path)


def check_random(g, count=400):
    """Point 2 (and 3, 4) on random graphs of 5 to 40 vertices."""
    bad = claims = 0
    tmp = tempfile.mkdtemp()
    for k in range(count):
        n = int(g.integers(5, 41))
        eng = small_graph(tmp, k, n, float(g.uniform(0.03, 0.5)), g)
        if eng.n != n:
            continue
        dec = ge.Decoder(eng, np.zeros((n, 1), dtype=np.float32))
        for _ in range(3):
            perm = g.permutation(n).astype(np.int32)
            if g.random() < 0.5:
                pol = ge.Policy(1)
                pol.lw[1 + (8 if g.random() < 0.5 else 0)] = -1.0
                perm = dec.decode(pol, 0, (0.01 * g.random(n)).astype(np.float32))[0]
            deg = eng.eval(perm, abort_cap=False)[0]
            pos, hn, parent = filled(eng, perm)
            d = [len(h) for h in hn]
            for w in range(0, max(d) + 1):
                claims += 1
                want = min(ref_star(n, perm, hn, parent, d, w), dec.torso_at(perm, deg, w)[0])
                got, q = dec.torso_at(perm, deg, w, star=True)
                if got != want:
                    bad += 1
                    print(f"  random graph {k} (n={n}), width {w}: engine {got}, reference {want}")
            b, _, _ = check_claims(eng, dec, perm, deg, list(range(0, max(d) + 1)), f"random graph {k}")
            bad += b
        os.remove(os.path.join(tmp, f"s{n}_{k}.gr"))
    print(f"  random: {count} graphs of 5 to 40 vertices, {claims:,} claims equal to the plain version's", flush=True)
    return bad


def check_exhaustive(g, sizes=((5, 60), (6, 60), (7, 25))):
    """Point 5."""
    bad = total = 0
    better = 0
    tmp = tempfile.mkdtemp()
    for n, count in sizes:
        perms = np.array(list(itertools.permutations(range(n))), dtype=np.int32)
        for k in range(count):
            eng = small_graph(tmp, k, n, float(g.uniform(0.15, 0.8)), g)
            if eng.n != n:
                continue
            dec = ge.Decoder(eng, np.zeros((n, 1), dtype=np.float32))
            ws = np.arange(n, dtype=np.int32)
            exact = np.full(n, n, dtype=np.int64)
            star = np.full(n, n, dtype=np.int64)
            for perm in perms:
                deg = eng.eval(perm, abort_cap=False)[0]
                sw, st = eng.staircase(deg)
                exact = np.minimum(exact, [staircase_t_at(sw, st, w, n) for w in range(n)])
                _, t1 = dec.torsos(perm, deg)
                _, t2 = dec.torsos(perm, deg, widths=ws)
                star = np.minimum(star, t2[:n])
                better += int((t2[:n] < t1[:n]).sum())
            if (star < exact).any():
                bad += 1
                print(f"  exhaustive n={n} graph {k}: a star claims {star}, the exact front is {exact}")
            total += len(perms)
    print(f"  exhaustive: {total:,} orderings of graphs with 5 to 7 vertices, every width: no star beats the exact front "
          f"({better:,} times it holds more than the best single part)", flush=True)
    return bad


def main():
    insts = sys.argv[1:] or ["small-graph", "synth-1", "medium-graph", "synth-4", "large-graph", "synth-6"]
    ge.lib.te_gbs_star_debug.restype = None
    vp = ge.ctypes.c_void_p
    ge.lib.te_gbs_star_debug.argtypes = [vp, ge._i32, ge._i32, vp, vp]
    g = np.random.default_rng(17)
    t0 = time.time()
    bad = check_random(g)
    bad += check_exhaustive(g)
    for inst in insts:
        bad += check_instance(inst, g)
    print(f"\n{bad} failures ({time.time() - t0:.0f}s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
