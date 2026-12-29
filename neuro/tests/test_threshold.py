#!/usr/bin/env python3
"""The network with one adaptive threshold (neuro/thr_engine.c) against the spike-by-spike model (neuro/thr_spikes.py) and
against Proposition 16. Development instances and random graphs only.

    python3 neuro/tests/test_threshold.py [--quick]
"""
from __future__ import annotations

import itertools
import os
import random
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import depth as D            # noqa: E402
import thr_engine as th      # noqa: E402
import thr_spikes            # noqa: E402

ge, te = th.ge, th.te
REPO = os.path.dirname(os.path.dirname(HERE))
QUICK = "--quick" in sys.argv
fails = 0


def check(ok, msg):
    global fails
    if not ok:
        fails += 1
        print("FAIL", msg, flush=True)
    return ok


def engine_of(edges):
    f = tempfile.NamedTemporaryFile("w", suffix=".gr", delete=False)
    f.writelines(f"{a} {b}\n" for a, b in edges)
    f.close()
    eng = te.Engine(f.name)
    os.unlink(f.name)
    return eng


def random_engine(g, lo=6, hi=70):
    n = int(g.integers(lo, hi))
    A = np.triu(g.random((n, n)) < g.uniform(0.03, 0.5), 1)
    for v in range(1, n):
        if not A[:v, v].any():
            A[g.integers(0, v), v] = True
    return engine_of(zip(*np.nonzero(A)))


def random_weights(g):
    W = np.zeros(10, dtype=np.int32)
    for k in (0, 1, 2, 3, 4, 5, 8, 9):
        W[k] = int(np.clip(np.rint(g.normal(0, 60)), -127, 127))
    if g.random() < 0.7:
        W[0] = -127
    return W


def compare(eng, W, B, res, step, jump, what):
    n = eng.n
    dec = th.ThresholdDecoder(eng, np.zeros((n, 1), np.float32), res, step, jump)
    perm, deg, bad = dec.decode_integers(W, B, 0)
    r = thr_spikes.run(eng, W, B, res, step, jump)
    if bad >= 0:
        return check(r is None, f"{what}: the decoder breaks the cap, the spikes do not")
    c = dec.counts()
    ok = (r is not None and r["perm"] == perm.tolist() and r["deg"] == deg.tolist() and r["round_of"] == dec.round_of.tolist()
          and all(r["counts"][k] == c[k] for k in ("rounds", "steps_without_bid", "elimination_deliveries", "pair_operations",
                                                   "synapses_created", "bids_sent", "bids_delivered", "live_rounds",
                                                   "live_steps_without_bid", "live_firings", "largest_round", "echo_steps",
                                                   "live_echo_steps")))
    ev, _ = eng.eval(perm, abort_cap=False)
    return check(ok and np.array_equal(ev, deg), f"{what}: the spikes, the decoder and the campaign's engine differ")


def main():
    g = np.random.default_rng(20261228)
    # ---- the decoder against the spike-by-spike model
    t0, same = time.time(), 0
    total = 60 if QUICK else 400
    for k in range(total):
        eng = random_engine(g)
        B = np.clip(np.rint(g.normal(0, 300, eng.n)), -32767, 32767).astype(np.int32) if k % 2 else None
        res = int(g.choice([1, 2, 4]))
        same += compare(eng, random_weights(g), B, res, int(g.choice([1, 32, 127, 254, 508])) * res // 4 + 1,
                        int(g.choice([0, 1, 3, 16, 64])), f"random graph {k}")
    print(f"random graphs: {same} of {total} rollouts agree with the spike-by-spike model in every neuron, round, synapse, bid "
          f"and time step [{time.time() - t0:.0f}s]", flush=True)
    names = ["small-graph", "synth-1"] + ([] if QUICK else ["medium-graph", "synth-4", "synth-6"])
    for name in names:
        eng = te.Engine(os.path.join(REPO, "data", name + ".gr"))
        t0, same, runs = time.time(), 0, 2 if QUICK else 4
        for k in range(runs):
            W = np.zeros(10, dtype=np.int32)
            W[0], W[8] = [(-127, 0), (-6, -127), (-60, -127), (-127, -90)][k]
            if k >= 2:
                W[[2, 4, 5, 9]] = np.rint(g.normal(0, 40, 4)).astype(np.int32)
            B = np.rint(g.normal(0, 200, eng.n)).astype(np.int32)
            same += compare(eng, W, B, 4, 254, 32, f"{name}, network {k}")
        print(f"    {name}: {same} of {runs} networks [{time.time() - t0:.0f}s]", flush=True)

    # ---- Proposition 16: min-degree weights, step one synapse, jump 1: exactly the neurons of smallest degree bid, and a rollout of
    #      R rounds takes exactly 5 R + K - (smallest degree of the graph) time steps (K: steps spent on echoes; the search for the
    #      first level apart)
    def min_degree(eng, what):
        n = eng.n
        W = np.zeros(10, dtype=np.int32)
        W[0] = -127
        dec = th.ThresholdDecoder(eng, np.zeros((n, 1), np.float32), 1, 127, 1)
        perm, deg, bad = dec.decode_integers(W, None, 0)
        if bad >= 0:
            return
        c = dec.counts()
        steps = c["steps_without_bid"] + th.ROUND_STEPS * c["rounds"] + c["echo_steps"]
        R, K = c["rounds"], c["echo_steps"]
        first = min(len(eng.neighbours(v)) for v in range(n))                    # the smallest degree of the graph
        check(c["steps_without_bid"] == R - first and steps == 5 * R + K - first, f"{what}: {steps} steps, {R} rounds")
        cur = [set(int(u) for u in eng.neighbours(v)) for v in range(n)]         # replay: every round fires vertices of least degree
        alive = set(range(n))
        for r in range(1, R + 1):
            least = min(len(cur[v]) for v in alive)
            fire = [int(v) for v, x in zip(perm, dec.round_of) if x == r]
            check(all(len(cur[v]) == least for v in fire), f"{what}, round {r}: a neuron fires above the smallest degree")
            check(not any(b in cur[a] for a in fire for b in fire), f"{what}, round {r}: connected neurons fire together")
            for v in fire:
                nb = cur[v]
                for a in nb:
                    cur[a].discard(v)
                    cur[a].update(b for b in nb if b != a)
                cur[v] = set()
                alive.discard(v)
        _, _, parent = D.eliminate([set(int(u) for u in eng.neighbours(v)) for v in range(n)], perm.tolist())
        check(R >= D.tree_height(parent), f"{what}: fewer rounds than the tree is high")

    cnt = 0
    for n in range(2, 6 if QUICK else 7):
        pairs = list(itertools.combinations(range(n), 2))
        codes = range(1, 1 << len(pairs))
        if n == 6:
            codes = random.Random(6).sample(codes, 4000)
        for code in codes:
            e = [p for k, p in enumerate(pairs) if code >> k & 1]
            if max(b for _, b in e) != n - 1:
                continue
            min_degree(engine_of(e), f"graph {e}")
            cnt += 1
    for k in range(40 if QUICK else 400):
        min_degree(random_engine(g), f"random graph {k}")
        cnt += 1
    for name in ("small-graph", "medium-graph", "large-graph"):
        min_degree(te.Engine(os.path.join(REPO, "data", name + ".gr")), name)
        cnt += 1
    print(f"Proposition 16: {cnt} graphs, every round fires neurons of smallest degree, exactly 5 R + K - (smallest degree) time steps", flush=True)
    print(f"\n{fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
