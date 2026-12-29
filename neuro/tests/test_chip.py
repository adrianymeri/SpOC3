#!/usr/bin/env python3
"""The spike-level model (neuro/chip.py) against the decoder with local competition (neuro/par_engine.c): the same
neurons must fire in the same rounds. Development instances only.

    python3 neuro/tests/test_chip.py [--quick] [--large]
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import chip               # noqa: E402
import par_engine as pe   # noqa: E402

ge, te = pe.ge, pe.te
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


def local_policy(g, ns, scale=0.3):
    pol = ge.Policy(ns, 3)
    pol.lw[: pol.nl] = g.normal(0, scale, pol.nl).astype(np.float32)
    pol.lw[ns + 0] -= 1.0
    pol.lw[:ns] = 0
    pol.lw[ns + 6] = pol.lw[ns + 7] = 0
    return pol


def main():
    g = np.random.default_rng(20261226)
    # ---- the word of a potential orders like the potential
    u = np.concatenate([g.normal(0, 1, 2000), g.normal(0, 1e-6, 500), [0.0, -0.0, 1e-30, -1e-30, 3.5, -3.5]])
    u = u.astype(np.float32)
    w = chip.word32(u)
    idx = np.argsort(u, kind="stable")
    check(np.all(np.diff(w[idx]) >= 0) and all((u[a] < u[b]) == (w[a] < w[b]) for a, b in g.integers(0, len(u), (4000, 2))),
          "word32 does not order like the values")
    check(all(chip.unword32(x) == y for x, y in zip(w[:200], u[:200])), "unword32 is not the inverse of word32")

    # ---- random graphs
    t0 = time.time()
    same = total = 0
    for k in range(160 if not QUICK else 40):
        eng = random_engine(g)
        n = eng.n
        stat = np.zeros((n, 1), dtype=np.float32)
        window = [float("inf"), 0.0, 0.01, 0.05, 0.3][k % 5]
        dec = pe.ParDecoder(eng, stat, window=window)
        pol = local_policy(g, 1)
        bias = g.normal(0, 0.05, n).astype(np.float32) if k % 2 else None
        perm, deg, bad = dec.decode(pol, 0, bias)
        r = chip.run(eng, dec, pol, 0, bias, window)
        total += 1
        ok = r is not None and np.array_equal(r[0], perm) and np.array_equal(r[1], deg) and np.array_equal(r[2], dec.round_of)
        same += ok
        check(ok, f"random graph {k} (n = {n}, window {window}): the spikes and the decoder differ")
        if r is not None:
            c, d = r[3], dec.counts()
            check(c["rounds"] == d["rounds"] and c["elimination_deliveries"] == d["spikes_delivered"]
                  and c["pair_operations"] == d["pair_operations"] and c["synapses_created"] == d["synapses_created"]
                  and c["candidates"] == d["candidates"], f"random graph {k}: counts differ")
    print(f"random graphs: {same} of {total} rollouts, the same neurons fire in the same rounds [{time.time() - t0:.0f}s]",
          flush=True)

    # ---- development instances
    names = ["small-graph", "synth-1"] + ([] if QUICK else ["medium-graph", "synth-4"]) \
        + (["large-graph", "synth-6"] if "--large" in sys.argv else [])
    rows = []
    for name in names:
        eng = te.Engine(os.path.join(REPO, "data", name + ".gr"))
        n = eng.n
        stat = np.zeros((n, 1), dtype=np.float32)
        for window in (0.03, float("inf")):
            dec = pe.ParDecoder(eng, stat, window=window)
            pol = ge.Policy(1, 3)                                  # min-fill with random thresholds
            pol.lw[1 + 8] = -1.0
            pol.lw[1 + 0] = -0.05
            bias = (0.01 * g.random(n)).astype(np.float32)
            t0 = time.time()
            perm, deg, bad = dec.decode(pol, 0, bias)
            if bad >= 0:
                continue
            r = chip.run(eng, dec, pol, 0, bias, window)
            ok = r is not None and np.array_equal(r[0], perm) and np.array_equal(r[2], dec.round_of)
            check(ok, f"{name}, window {window}: the spikes and the decoder differ")
            if r is not None:
                c = r[3]
                seq = chip.sequential_counts(eng, deg)
                rows.append({"instance": name, "n": n, "window": window, "identical": bool(ok), **c,
                             "sequential_time_steps": seq["time_steps"], "seconds": round(time.time() - t0, 1)})
                print(f"    {name} (n = {n}), window {window:g}: {c['rounds']} rounds, {c['time_steps']:,} time steps "
                      f"(one neuron per cycle: {seq['time_steps']:,}), competition deliveries "
                      f"{c['competition_deliveries']:,}, elimination deliveries {c['elimination_deliveries']:,}, "
                      f"identical: {ok} [{time.time() - t0:.0f}s]", flush=True)
    # ---- the counter protocol: a known ordering executed without any comparison of potentials
    import depth as D
    t0 = time.time()
    same = total = 0
    for k in range(120 if not QUICK else 30):
        eng = random_engine(g)
        n = eng.n
        adj = [set(int(u) for u in eng.neighbours(v)) for v in range(n)]
        perm = g.permutation(n).astype(np.int32)
        deg, hn, parent = D.eliminate(adj, perm.tolist())
        level = D.levels_from_leaves(parent)
        pos = np.empty(n, dtype=np.int64)
        pos[perm] = np.arange(n)
        fill = sum(deg) - sum(len(a) for a in adj) // 2
        higher = {}                                                 # who hears whom: the later ends of the filled edges, by round
        for v in range(n):
            for u in hn[v]:
                higher[(level[v], u)] = higher.get((level[v], u), 0) + 1
        echoes = sum(max([c for (lev, _), c in higher.items() if lev == x], default=1) for x in range(1, D.tree_height(parent) + 1))
        for tagged in (False, True):
            r = chip.run_execution(eng, perm, tagged=tagged)
            total += 1
            ok = r is not None and all(r[2][i] == level[r[0][i]] for i in range(n)) \
                and all(r[1][i] == deg[pos[r[0][i]]] for i in range(n)) and r[3]["rounds"] == D.tree_height(parent) \
                and r[3]["synapses_created"] == fill and r[3]["competition_spikes"] == 0 \
                and r[3]["echo_steps"] == echoes \
                and r[3]["time_steps"] == (3 * r[3]["rounds"] + echoes if tagged else r[3]["rounds"] + 3 * n)
            same += ok
            check(ok, f"counter protocol, random graph {k} (n = {n}, tagged {tagged}): not the tree's levels")
    print(f"counter protocol on random graphs: {same} of {total} executions fire level r of the elimination tree in "
          f"round r, with the ordering's step degrees and fill-in and no competition spike [{time.time() - t0:.0f}s]",
          flush=True)
    for name in names:
        eng = te.Engine(os.path.join(REPO, "data", name + ".gr"))
        n = eng.n
        stat = np.zeros((n, 1), dtype=np.float32)
        dec = pe.ParDecoder(eng, stat, window=0.0)
        pol = ge.Policy(1, 3)
        pol.lw[1 + 0] = -1.0                                       # min-degree
        perm, deg, bad = dec.decode(pol, 0, (0.001 * g.random(n)).astype(np.float32))
        if bad >= 0:
            continue
        rounds_q, q = pe.shortest(eng, perm, deg)
        for what, o in (("min-degree ordering", perm), ("its shortest execution", q)):
            dq, _ = eng.eval(o, abort_cap=False)
            h, lev = pe.height(eng, o, levels=True)
            t0 = time.time()
            r = chip.run_execution(eng, o)
            pos = np.empty(n, dtype=np.int64)
            pos[o] = np.arange(n)
            ok = r is not None and r[3]["rounds"] == h and np.array_equal(r[2], np.asarray(lev)[r[0]]) \
                and np.array_equal(r[1], dq[pos[r[0]]]) and r[3]["synapses_created"] == int(dq.sum()) - eng.m
            check(ok, f"counter protocol, {name}, {what}: not the tree's levels")
            if r is not None:
                print(f"    {name}, {what}: width {int(dq.max())}, {r[3]['rounds']} rounds, {3 * r[3]['rounds'] + r[3]['echo_steps']:,} "
                      f"time steps with spikes that carry their source, {r[3]['time_steps']:,} without (one neuron at a time: "
                      f"{4 * n:,}), identical: {ok} [{time.time() - t0:.0f}s]", flush=True)
    out = os.path.join(os.path.dirname(HERE), "results", "chip_check.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"\n{fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
