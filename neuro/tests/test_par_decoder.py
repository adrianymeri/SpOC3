#!/usr/bin/env python3
"""The decoder with local competition (neuro/par_engine.c) against a plain reference (neuro/ref_par.py), against
the campaign engine's own evaluation, and against Proposition 9 on real orderings.

    python3 neuro/tests/test_par_decoder.py            # two to three minutes
    python3 neuro/tests/test_par_decoder.py --quick

Development instances only (data/); no test instance is read.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import par_engine as pe   # noqa: E402
import ref_par            # noqa: E402
import depth as D         # noqa: E402

ge, te = pe.ge, pe.te
import structure          # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
QUICK = "--quick" in sys.argv
fails = 0


def check(ok, msg):
    global fails
    if not ok:
        fails += 1
        print("FAIL", msg, flush=True)
    return ok


def random_engine(g, lo=6, hi=60):
    n = int(g.integers(lo, hi))
    A = np.triu(g.random((n, n)) < g.uniform(0.05, 0.5), 1)
    for v in range(1, n):
        if not A[:v, v].any():
            A[g.integers(0, v), v] = True
    f = tempfile.NamedTemporaryFile("w", suffix=".gr", delete=False)
    f.writelines(f"{a} {b}\n" for a, b in zip(*np.nonzero(A)))
    f.close()
    eng = te.Engine(f.name)
    os.unlink(f.name)
    return eng


def classes(eng, g):
    n = eng.n
    seen = {}
    twin = np.array([seen.setdefault(frozenset(eng.neighbours(v).tolist()) | {v}, v) for v in range(n)],
                    dtype=np.int32)
    clique = np.full(n, -1, dtype=np.int32)
    order = [int(x) for x in g.permutation(n)]
    grown = [order[0]]
    for v in order[1:]:
        nb = set(eng.neighbours(v).tolist())
        if all(u in nb for u in grown):
            grown.append(v)
    clique[grown] = 0
    return twin, clique


def invariants(eng, dec, perm, deg, bad, tag):
    """What must hold for every rollout: a permutation, the engine's own step degrees, rounds that are
    independent sets, counters that are the filled graph's."""
    n = eng.n
    ok = check(eng.is_perm(perm), f"{tag}: not a permutation")
    d2, bad2 = eng.eval(perm, abort_cap=False)
    ok &= check(np.array_equal(deg, d2), f"{tag}: step degrees differ from the engine's evaluation")
    ok &= check(bad == bad2, f"{tag}: first step above the cap {bad} against {bad2}")
    c = dec.counts()
    ok &= check(c["spikes_delivered"] == int(deg.sum()), f"{tag}: spikes delivered")
    ok &= check(c["pair_operations"] == int((deg.astype(np.int64) * (deg - 1) // 2).sum()), f"{tag}: pairs")
    ok &= check(c["synapses_created"] == int(deg.sum()) - eng.m, f"{tag}: synapses created "
                f"{c['synapses_created']} against {int(deg.sum()) - eng.m}")
    ok &= check(c["rounds"] == int(dec.round_of.max()) and np.all(np.diff(dec.round_of) >= 0), f"{tag}: rounds")
    h = pe.height(eng, perm)
    ok &= check(c["rounds"] >= h, f"{tag}: {c['rounds']} rounds, tree height {h}")
    ok &= check(h >= int(deg.max()) + 1, f"{tag}: height {h} below width + 1")
    return ok


def independent_rounds(eng, perm, round_of):
    """Every round is a set of pairwise non-adjacent vertices of the graph at its start (plain sets)."""
    cur = [set(eng.neighbours(v).tolist()) for v in range(eng.n)]
    i = 0
    while i < len(perm):
        j = i
        while j < len(perm) and round_of[j] == round_of[i]:
            j += 1
        fire = [int(x) for x in perm[i:j]]
        if any(b in cur[a] for a in fire for b in fire):
            return False
        for v in fire:
            nb = cur[v]
            for a in nb:
                cur[a].discard(v)
                cur[a].update(b for b in nb if b != a)
            cur[v] = set()
        i = j
    return True


def main():
    g = np.random.default_rng(20261225)
    t0 = time.time()

    # ---- 1. random graphs, random networks: the engine against the plain reference
    same = total = 0
    for k in range(300 if not QUICK else 60):
        eng = random_engine(g)
        n = eng.n
        local = k % 3 == 0
        if local:
            stat, twin, clique = np.zeros((n, 1), dtype=np.float32), None, None
        else:
            stat = g.normal(0, 1, (n, 12)).astype(np.float32)
            twin, clique = classes(eng, g)
        window = [float("inf"), 0.0, 0.003, 0.01, 0.05, 0.3][k % 6] if k % 7 else float(g.uniform(0, 0.2))
        dec = pe.ParDecoder(eng, stat, twin, clique, window)
        dec.inhibit_capped = bool(k % 4 == 3)
        pol = ge.Policy(dec.ns, 3)
        pol.lw[: pol.nl] = g.normal(0, 0.3, pol.nl).astype(np.float32)
        pol.lw[dec.ns] -= 1.0
        if local:
            pol.lw[:dec.ns] = 0
            pol.lw[dec.ns + 6] = 0
            pol.lw[dec.ns + 7] = 0
        bias = g.normal(0, 0.05, n).astype(np.float32) if k % 2 else None
        target = int(g.integers(0, 12))
        head = None
        if k % 5 == 4:
            head = g.permutation(n)[: int(g.integers(1, max(2, n // 2)))].astype(np.int32)
        perm, deg, bad = dec.decode(pol, target, bias, head=head)
        rp, rd, rr, rb = ref_par.decode(eng, dec, pol, target, bias, head, window, dec.inhibit_capped)
        total += 1
        ok = np.array_equal(perm, rp) and np.array_equal(deg, rd) and np.array_equal(dec.round_of, rr) and bad == rb
        same += ok
        check(ok, f"random graph {k} (n = {n}, local = {local}): the engine and the reference differ")
        invariants(eng, dec, perm, deg, bad, f"random graph {k}")
        if head is None:
            check(independent_rounds(eng, perm, dec.round_of), f"random graph {k}: a round is not independent")
    print(f"random graphs: {same} of {total} rollouts identical to the plain reference "
          f"(ordering, step degrees, round of every vertex) [{time.time() - t0:.0f}s]", flush=True)

    # ---- 2. Proposition 9 on the engine: an ordering executed with its positions as potentials
    t0 = time.time()
    cnt = 0
    for k in range(120 if not QUICK else 30):
        eng = random_engine(g, 8, 80)
        n = eng.n
        dec = pe.ParDecoder(eng, np.zeros((n, 1), dtype=np.float32))
        pol = ge.Policy(1, 3)                                    # all weights zero: only the thresholds speak
        perm0 = g.permutation(n).astype(np.int32)
        pos = np.empty(n, dtype=np.int64)
        pos[perm0] = np.arange(n)
        perm, deg, bad = dec.decode(pol, 0, (-pos).astype(np.float32))
        deg0, _ = eng.eval(perm0, abort_cap=False)
        h, lv = pe.height(eng, perm0, levels=True)
        adj = [set(eng.neighbours(v).tolist()) for v in range(n)]
        check(h == D.tree_height(D.eliminate(adj, perm0.tolist())[2]), "te_par_height against the plain height")
        ok = dec.rounds == h
        posd = np.empty(n, dtype=np.int64)
        posd[perm] = np.arange(n)
        ok &= np.array_equal(deg[posd], deg0[pos])               # the same step degree for every vertex
        ok &= np.array_equal(dec.round_of[posd], lv)             # round = level in the tree
        ok &= np.array_equal(dec.etree(perm), dec.etree(perm0))  # the same elimination tree
        check(ok, f"Proposition 9 on a random graph (n = {n})")
        cnt += 1
    names = ["small-graph", "synth-1", "medium-graph", "synth-4"] + ([] if QUICK else ["large-graph", "synth-6"])
    rows = []
    for name in names:
        eng = te.Engine(os.path.join(REPO, "data", name + ".gr"))
        n = eng.n
        dec = pe.ParDecoder(eng, np.zeros((n, 1), dtype=np.float32))
        dec.inhibit_capped = True          # original degrees reach 538 on the large family: above the cap of 500
        pol = ge.Policy(1, 3)
        crng = te.Rng(7)
        for trial in range(3):
            perm0, deg0, bad0 = eng.greedy(crng, trial)          # min-degree orderings with random ties
            perm0 = np.asarray(perm0, dtype=np.int32)
            pos = np.empty(n, dtype=np.int64)
            pos[perm0] = np.arange(n)
            perm, deg, bad = dec.decode(pol, 0, (-pos).astype(np.float32))
            h, lv = pe.height(eng, perm0, levels=True)
            posd = np.empty(n, dtype=np.int64)
            posd[perm] = np.arange(n)
            ok = dec.rounds == h and np.array_equal(deg[posd], np.asarray(deg0)[pos]) \
                and np.array_equal(dec.round_of[posd], lv) and np.array_equal(dec.etree(perm), dec.etree(perm0))
            check(ok, f"Proposition 9 on {name}, min-degree ordering {trial}")
            check(dec.counts()["rounds_decided_by_default_rule"] == 0, f"{name}: a replay never waits for the cap")
            cnt += 1
        rows.append((name, n, h, int(np.asarray(deg0).max())))
    print(f"Proposition 9 on the engine: {cnt} orderings; rounds = height of the tree, every vertex in the round "
          f"of its level, same step degrees, same tree [{time.time() - t0:.0f}s]", flush=True)
    for name, n, h, w in rows:
        print(f"    {name}: n = {n}, a min-degree ordering of width {w} runs in {h} rounds", flush=True)

    # ---- 3. learned-size instances: the engine against the reference, and the invariants
    t0 = time.time()
    for name in (["small-graph", "synth-1"] if QUICK else ["small-graph", "synth-1", "medium-graph", "synth-4"]):
        eng = te.Engine(os.path.join(REPO, "data", name + ".gr"))
        n = eng.n
        S = structure.load(eng)
        for local in (True, False):
            if local:
                dec = pe.ParDecoder(eng, np.zeros((n, 1), dtype=np.float32))
            else:
                dec = pe.ParDecoder(eng, np.ascontiguousarray(S["stat"][:, :12]), S["twin"], S["clique"])
            for trial in range(2 if not QUICK else 1):
                pol = ge.Policy(dec.ns, 3)
                if trial == 0:                                   # min-fill with a little of everything
                    pol.lw[dec.ns + 8] = -1.0
                    pol.lw[dec.ns + 0] = -0.05
                else:
                    pol.lw[: pol.nl] = g.normal(0, 0.05, pol.nl).astype(np.float32)
                    pol.lw[dec.ns + 0] -= 1.0
                    pol.lw[dec.ns + 8] -= 0.5
                if local:
                    pol.lw[:dec.ns] = 0
                    pol.lw[dec.ns + 6] = 0
                    pol.lw[dec.ns + 7] = 0
                bias = (1e-3 * g.random(n)).astype(np.float32)
                line = []
                for window in (float("inf"), 0.02, 0.0):
                    dec.window = window
                    perm, deg, bad = dec.decode(pol, 0, bias)
                    invariants(eng, dec, perm, deg, bad, f"{name} local={local} trial {trial} window {window}")
                    rp, rd, rr, rb = ref_par.decode(eng, dec, pol, 0, bias, None, window)
                    check(np.array_equal(perm, rp) and np.array_equal(dec.round_of, rr) and bad == rb,
                          f"{name} local={local} trial {trial} window {window}: the engine and the reference differ")
                    line.append(f"window {window:g}: {dec.counts()['rounds']} rounds, width {int(deg.max())}")
                print(f"    {name}, {'local' if local else 'all inputs'}, network {trial} ({n} neurons): "
                      + "; ".join(line), flush=True)
    print(f"development instances against the plain reference [{time.time() - t0:.0f}s]", flush=True)

    # ---- 4. window 0 with thresholds that leave no ties is the campaign's decoder, one neuron per round
    t0 = time.time()
    cnt = 0
    for k in range(60 if not QUICK else 15):
        eng = random_engine(g, 8, 70)
        n = eng.n
        stat = np.zeros((n, 1), dtype=np.float32)
        dec = pe.ParDecoder(eng, stat, window=0.0)
        seq = ge.Decoder(eng, stat)
        pol = ge.Policy(1, 3)
        pol.lw[1 + 0] = -1.0
        pol.lw[1 + 8] = float(g.normal(0, 0.5))
        pol.lw[1 + 4] = pol.lw[1 + 5] = 0.0                   # the spike times are counted differently (rounds)
        bias = g.permutation(n).astype(np.float32) * np.float32(1e-3) * np.float32(1.0 / 64)   # all different
        a = dec.decode(pol, 0, bias)
        b = seq.decode(pol, 0, bias)
        same_all = np.array_equal(a[0], b[0])
        if dec.rounds == n:                                    # no two neurons ever tied: must be the same ordering
            check(same_all, f"window 0 without ties differs from the campaign's decoder (n = {n})")
            cnt += 1
    print(f"window 0: {cnt} rollouts without ties identical to the campaign's decoder [{time.time() - t0:.0f}s]",
          flush=True)

    # ---- 5. the shortest tree of a decomposition (Jess and Kees) against the plain version
    t0 = time.time()
    cnt = shorter = 0
    for k in range(200 if not QUICK else 40):
        eng = random_engine(g, 6, 70)
        n = eng.n
        perm0 = g.permutation(n).astype(np.int32)
        deg0, _ = eng.eval(perm0, abort_cap=False)
        r, q = pe.shortest(eng, perm0, deg0)
        adj = [set(eng.neighbours(v).tolist()) for v in range(n)]
        H = D.filled_graph(adj, perm0.tolist())
        rounds, jk = D.jess_kees(H)
        degq, _ = eng.eval(q, abort_cap=False)
        ok = r == len(rounds) and q.tolist() == jk
        # q is a perfect elimination ordering of perm0's filled graph; on the graph itself it creates no edge
        # outside it, so it needs no more width, spikes or rounds than perm0
        ok &= D.filled_edges(D.eliminate(adj, q.tolist())[1]) <= D.filled_edges(D.eliminate(adj, perm0.tolist())[1])
        ok &= int(degq.max()) <= int(deg0.max()) and int(degq.sum()) <= int(deg0.sum())
        ok &= pe.height(eng, q) <= r <= pe.height(eng, perm0)
        shorter += r < pe.height(eng, perm0)
        check(ok, f"the shortest tree on a random graph (n = {n})")
        cnt += 1
    print(f"the shortest tree of a decomposition: {cnt} orderings, identical to the plain version, no edge outside "
          f"the filled graph, never wider or taller than the ordering itself (shorter on {shorter}) "
          f"[{time.time() - t0:.0f}s]",
          flush=True)

    # ---- 6. the same seed gives the same rollout; the campaign's decoder is untouched
    eng = te.Engine(os.path.join(REPO, "data", "synth-1.gr"))
    dec = pe.ParDecoder(eng, np.zeros((eng.n, 1), dtype=np.float32))
    seq = ge.Decoder(eng, np.zeros((eng.n, 1), dtype=np.float32))
    pol = ge.min_degree_policy(1, 3)
    a = dec.decode(pol, 0)
    s1 = seq.decode(pol, 0)
    b = dec.decode(pol, 0)
    s2 = seq.decode(pol, 0)
    check(np.array_equal(a[0], b[0]) and np.array_equal(s1[0], s2[0]), "repeatability")
    f1 = dec.decode(pol, 0, forced=s1[0])
    check(np.array_equal(f1[0], s1[0]) and np.array_equal(f1[1], s1[1]), "a replay goes through the campaign's decoder")

    print(f"\n{fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
