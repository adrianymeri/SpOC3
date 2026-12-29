"""
ref_par.py -- the network with local competition, written plainly: Python sets for the graph, numpy float32 for
the potentials exactly as the engine computes them (campaign/gbs_engine.py, Policy.predict). Slow; it exists to
check par_engine.c vertex by vertex (tests/test_par_decoder.py).
"""
from __future__ import annotations

import numpy as np

import par_engine as pe

ge, te = pe.ge, pe.te


def decode(eng, dec, pol, target, bias=None, head=None, window=float("inf"), inhibit_capped=False):
    """Returns (perm, deg, round_of, bad) of one rollout with local competition; the same rule as par_engine.c:
    a neuron fires if its potential is at least (the highest among those that can fire) - window and no live
    neighbour beats it (a neighbour above the cap counts only with inhibit_capped)."""
    n, ns = eng.n, dec.ns
    nbr0 = [eng.neighbours(v).astype(np.int64).tolist() for v in range(n)]
    cur = [set(a) for a in nbr0]
    alive = np.ones(n, dtype=bool)
    d0 = eng.deg0.astype(np.float32)
    inv_d0 = np.where(d0 > 0, np.float32(1.0) / np.maximum(d0, 1), np.float32(0.0)).astype(np.float32)
    dci = eng.deg0.astype(np.int64).copy()
    el = np.zeros(n, dtype=np.int64)
    ft = np.ones(n, dtype=np.float32)
    lt = np.zeros(n, dtype=np.float32)
    fb = (np.sqrt(dec.fill0.astype(np.float32)) * np.float32(0.01)).astype(np.float32)
    osh = (dec.fill0 != 0).astype(np.float32)
    twin = np.arange(n, dtype=np.int32) if dec.twin is None else dec.twin
    clique = np.full(n, -1, dtype=np.int32) if dec.clique is None else dec.clique
    cls_size = np.bincount(twin, minlength=n).astype(np.float64)
    cls_alive = cls_size.copy()
    inv_cls = (np.float32(1.0) / np.maximum(cls_size, 1).astype(np.float32)).astype(np.float32)
    clq_alive = np.bincount(clique[clique >= 0], minlength=n).astype(np.float64)
    X = np.zeros((n, dec.nf), dtype=np.float32)
    X[:, :ns] = dec.stat
    inv_n = np.float32(1.0) / np.float32(n)
    head = [] if head is None else [int(x) for x in head]
    perm, degs, round_of = [], [], []
    rounds, first_bad = 0, -1

    def potentials():
        dcv = dci.astype(np.float32)
        X[:, ns + 0] = dcv * np.float32(0.01)
        X[:, ns + 1] = (dci - target).astype(np.float32) * np.float32(0.01)
        X[:, ns + 2] = el.astype(np.float32) * inv_d0
        X[:, ns + 3] = (dci - (eng.deg0.astype(np.int64) - el)).astype(np.float32) * np.float32(0.01)
        X[:, ns + 4] = ft
        X[:, ns + 5] = lt
        X[:, ns + 6] = (cls_alive[twin].astype(np.float32) * inv_cls[twin]) if dec.twin is not None else np.float32(1.0)
        X[:, ns + 7] = np.where(clique >= 0, (clq_alive[np.maximum(clique, 0)] - 1 - target).astype(np.float32)
                                * np.float32(0.01), np.float32(0.0))
        X[:, ns + 8] = fb
        X[:, ns + 9] = osh
        return pol.predict(X, bias)

    while len(perm) < n:
        if len(perm) < len(head):
            fire = [head[len(perm)]]
        else:
            u = potentials()
            ok = alive & (dci <= te.MAX_TW)
            if not ok.any():
                cand = np.flatnonzero(alive)
                fire = [int(cand[np.argmin(dci[cand])])]
            else:
                fire = []
                for rule in ((inhibit_capped, False) if inhibit_capped else (False,)):
                    thr = np.float32(u[ok].max()) - np.float32(window)
                    for v in np.flatnonzero(ok & (u >= thr)):
                        v = int(v)
                        if all((not (ok[w] or rule)) or (u[v] > u[w]) or (u[v] == u[w] and v < w) for w in cur[v]):
                            fire.append(v)
                    if fire:
                        break
        rounds += 1
        tp = np.float32(rounds) * inv_n
        for v in fire:
            nb = sorted(cur[v])
            d = len(nb)
            if d > te.MAX_TW and first_bad < 0:
                first_bad = len(perm)
            perm.append(v)
            degs.append(d)
            round_of.append(rounds)
            alive[v] = False
            for a in nb:
                cur[a].discard(v)
                cur[a].update(b for b in nb if b != a)
            cur[v] = set()
            for a in nbr0[v]:
                el[a] += 1
            cls_alive[twin[v]] -= 1
            if clique[v] >= 0:
                clq_alive[clique[v]] -= 1
            nbs = set(nb)
            for a in nb:
                dv = len(cur[a])
                dci[a] = dv
                o = len(cur[a] - nbs)
                fb[a] = np.sqrt(np.float32(o * (dv - o) + o * (o - 1) // 2)) * np.float32(0.01)
                osh[a] = np.float32(o) / np.float32(dv) if dv else np.float32(0.0)
                if ft[a] >= 1.0:
                    ft[a] = tp
                lt[a] = tp
    return (np.array(perm, dtype=np.int32), np.array(degs, dtype=np.int32), np.array(round_of, dtype=np.int32),
            first_bad)
