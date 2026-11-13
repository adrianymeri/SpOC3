#!/usr/bin/env python3
"""
test_gbs_decoder.py -- the event-driven spiking decoder (engine/gbs_engine.c).

  1. its step degrees equal the campaign engine's evaluation of the ordering it returns;
  2. with the caches switched off (every tree of a neuron recomputed at every update) it returns the
     same ordering, so the event-driven shortcuts change nothing;
  3. an independent slow decoder in numpy (all potentials recomputed from scratch at every step from
     the replayed inputs) picks the same vertex at every step;
  4. the inputs it reports at firing time equal those of a forced replay of its ordering,
     and the degree input equals the step degree;
  5. the fill of every vertex in the original graph equals a direct count.

    python3 campaign/tests/test_gbs_decoder.py [instances ...]
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import torso_engine as te, structure, gbs_engine as ge

DATA = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data")


def random_policy(g, ns, depth=3, max_trees=12, live_bias=True):
    p = ge.Policy(ns, depth)
    p.lw[: p.nl] = g.normal(0, 0.3, p.nl)
    p.lw[ns] -= 1.0
    nint, nleaf = (1 << depth) - 1, 1 << depth
    for _ in range(int(g.integers(0, max_trees + 1))):
        feat = g.integers(0, p.nf, nint)
        if live_bias:                                   # mostly live inputs, with realistic thresholds
            feat = np.where(g.random(nint) < 0.7, g.integers(ns, ns + ge.NLIVE, nint), feat)
        thr = np.empty(nint, dtype=np.float32)
        for i, f in enumerate(feat):
            j = f - ns
            thr[i] = (g.normal(0, 1) if f < ns else
                      g.uniform(0, 3) if j == 0 else g.normal(0, 0.3) if j in (1, 7) else
                      g.uniform(0, 1) if j in (2, 4, 5, 6) else g.uniform(0, 1.5) if j == 3 else
                      g.uniform(0, 1))
        thr[g.random(nint) < 0.1] = np.inf
        if g.random() < 0.5:                            # an oblivious tree: one split per level
            for d in range(depth):
                lo, hi = (1 << d) - 1, (2 << d) - 1
                feat[lo:hi] = feat[lo]; thr[lo:hi] = thr[lo]
        p.add_tree(feat, thr, g.normal(0, 0.2, nleaf))
    return p


def slow_decode(eng, dec, pol, target, bias):
    """Reference: at every step recompute every alive vertex's inputs and potential in numpy."""
    n, ns = eng.n, dec.ns
    adj = [set(eng.neighbours(v).tolist()) for v in range(n)]
    orig = [set(a) for a in adj]
    alive = np.ones(n, dtype=bool)
    el = np.zeros(n); ft = np.ones(n, dtype=np.float32); lt = np.zeros(n, dtype=np.float32)
    fb = (np.sqrt(dec.fill0.astype(np.float32)) * np.float32(0.01)).astype(np.float32)
    osh = (dec.fill0 != 0).astype(np.float32)
    twin = dec.twin; clique = dec.clique
    cls_size = np.bincount(twin, minlength=n).astype(np.float64)
    cls_alive = cls_size.copy()
    clq_alive = np.bincount(clique[clique >= 0], minlength=n).astype(np.float64) if clique is not None else None
    perm = []
    X = np.zeros((n, dec.nf), dtype=np.float32)
    X[:, :ns] = dec.stat
    d0 = eng.deg0.astype(np.float32)
    inv_d0 = np.where(d0 > 0, np.float32(1.0) / np.maximum(d0, 1), np.float32(0.0)).astype(np.float32)
    inv_cls = (np.float32(1.0) / np.maximum(cls_size, 1).astype(np.float32)).astype(np.float32)
    for i in range(n):
        dc = np.array([len(adj[v]) for v in range(n)], dtype=np.float32)
        X[:, ns + 0] = dc * np.float32(0.01)
        X[:, ns + 1] = (dc - np.float32(target)) * np.float32(0.01)
        X[:, ns + 2] = el.astype(np.float32) * inv_d0
        X[:, ns + 3] = (dc - (d0 - el.astype(np.float32))) * np.float32(0.01)
        X[:, ns + 4] = ft; X[:, ns + 5] = lt
        X[:, ns + 6] = cls_alive[twin].astype(np.float32) * inv_cls[twin]
        X[:, ns + 7] = np.where(clique >= 0, (clq_alive[np.maximum(clique, 0)] - 1 - target).astype(np.float32) * np.float32(0.01), 0)
        X[:, ns + 8] = fb; X[:, ns + 9] = osh
        X[:, ns + ge.NLIVE] = np.float32(i * np.float32(1.0 / n)); X[:, ns + ge.NLIVE + 1] = np.float32(target / 500.0)
        ok = alive & (dc <= te.MAX_TW)
        if not ok.any():
            return None                                   # cap fallback: not compared
        u = pol.predict(X, bias).copy()                 # the decoder's arithmetic, mirrored in numpy
        u[~ok] = -np.inf
        v = int(np.flatnonzero(u == u.max())[0])
        perm.append(v)
        nb = list(adj[v])
        for a in nb:
            adj[a].discard(v)
            adj[a].update(x for x in nb if x != a)
        for a in orig[v]:
            el[a] += 1
        adj[v] = set(); alive[v] = False
        cls_alive[twin[v]] -= 1
        if clique[v] >= 0:
            clq_alive[clique[v]] -= 1
        tp = np.float32((i + 1) * np.float32(1.0 / n))
        nbs = set(nb)
        for a in nb:
            if ft[a] >= 1.0:
                ft[a] = tp
            lt[a] = tp
            dv = len(adj[a]); o = len(adj[a] - nbs)
            fb[a] = np.sqrt(np.float32(o * (dv - o) + o * (o - 1) // 2)) * np.float32(0.01)
            osh[a] = np.float32(o) / np.float32(dv) if dv else np.float32(0.0)
    return np.array(perm, dtype=np.int32)


def main():
    insts = sys.argv[1:] or ["small-graph", "synth-1", "medium-graph", "synth-4", "large-graph"]
    g = np.random.default_rng(11)
    bad = 0
    for inst in insts:
        t0 = time.time()
        eng = te.Engine(os.path.join(DATA, inst + ".gr"))
        S = structure.load(eng)
        stat = np.ascontiguousarray(S["stat"][:, :12])
        dec = ge.Decoder(eng, stat, S["twin"], S["clique"])
        if eng.m < 20000:                               # te_gbs_fill0 against a direct count
            A = [set(eng.neighbours(v).tolist()) for v in range(eng.n)]
            f0 = [sum(1 for i, a in enumerate(sorted(A[v])) for b in sorted(A[v])[i + 1:] if b not in A[a]) for v in range(eng.n)]
            if not np.array_equal(np.array(f0), dec.fill0):
                bad += 1
                print(f"  {inst}: te_gbs_fill0 differs from a direct count")
        trials = 40 if eng.n < 2000 else 12
        slow_checked = 0
        for trial in range(trials):
            pol = random_policy(g, 12)
            bias = g.normal(0, 0.05, eng.n).astype(np.float32) if trial % 2 else None
            target = int(g.integers(0, 320))
            X = np.zeros((eng.n, dec.nf), dtype=np.float32)
            perm, deg, first = dec.decode(pol, target, bias, X)
            d2, f2 = eng.eval(perm, abort_cap=False)
            ok = eng.is_perm(perm) and np.array_equal(deg, d2) and first == f2
            ge.lib.te_gbs_debug(1)
            p2, dg2, _ = dec.decode(pol, target, bias)
            ge.lib.te_gbs_debug(0)
            ok &= np.array_equal(perm, p2)
            ok &= np.array_equal(X, dec.features(perm, target))
            ok &= np.array_equal(np.rint(X[:, 12] * 100).astype(np.int64), deg)
            if eng.m < 20000 and trial < 6:              # the slow reference is O(n^2) per rollout
                ps = slow_decode(eng, dec, pol, target, bias)
                if ps is not None:
                    slow_checked += 1
                    ok &= np.array_equal(perm, ps)
            if not ok:
                bad += 1
                print(f"  {inst}: MISMATCH in trial {trial} (trees {pol.ntrees}, target {target})")
        print(f"  {inst}: n={eng.n} {trials} random networks ok; slow reference compared {slow_checked} ({time.time() - t0:.0f}s)", flush=True)
    print(f"\n{bad} failures")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
