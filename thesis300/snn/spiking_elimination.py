#!/usr/bin/env python3
"""The elimination network as a spiking network in a standard simulator (Brian2).

The campaign's decoder (campaign/engine/gbs_engine.c) computes what the network does; it is not itself a simulation of
neurons. This file is one. It uses only what a digital neuromorphic chip offers: neurons with integer state and a
threshold, binary spikes, fixed and plastic synapses whose updates use the pre-synaptic spike and a flag of the
post-synaptic neuron, one inhibitory neuron, and a global time step. No Python code runs inside the loop.

One vertex, one neuron. A cycle eliminates one vertex and has 2B + 4 time steps:

  step 0            every live neuron loads its membrane with its potential V (the weighted sum of its dendritic
                    inputs, an integer of B bits; the last bits are a fixed priority, so there are no ties);
  steps 1 .. 2B     winner-take-all by integrate-and-fire neurons with a common threshold that halves every two steps:
                    a neuron with V >= theta spikes and subtracts theta (soft reset); if anyone spiked, the inhibitory
                    neuron fires in the next step and silences every competitor that did not. After B thresholds the
                    neuron with the largest V is the only one left;
  step 2B + 1       it fires. The spike runs along its live synapses and marks the receivers; the neuron stays silent;
  step 2B + 2       every receiver echoes one spike to its synaptic sites. A site whose two sides both received the
                    elimination spike becomes a synapse: w <- w OR (r_pre AND r_post). This coincidence rule is the
                    fill-in of the elimination game, and as a matrix it is the outer product r r^T;
  step 2B + 3       the receivers update their own counters (degree, neighbours outside the last clique, spike times).

compare() checks the firing order against a plain Python reference with the same fixed-point potentials and against the
campaign's C decoder, and reports time steps and spikes.

    python3 thesis300/snn/spiking_elimination.py --random 200
    python3 thesis300/snn/spiking_elimination.py --instance small:small-graph:0 --instance medium:synth-4:0
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "campaign"))

BK = 31                      # bits of a potential
CAP = 500


def fixed_point(W, n, drive):
    """umin and scale so that every reachable potential fits BK bits."""
    big = np.array([0.01 * n, 0.01 * (n + CAP), 1.0, 0.02 * n, 1.0, 1.0, 1.0, 0.01 * (n + CAP), 0.01 * n, 1.0])
    r = float(np.abs(drive).max() + np.abs(W) @ big) + 1e-6
    return -r, (2.0 ** BK - 2) / (2 * r)


def probe_fill(adj0):
    """The one input that does not start at a trivial value, measured by the network itself before the first cycle:
    the fill each neuron's own firing would create, that is, the pairs of its neighbours without a synapse. Neuron v
    fires once; its receivers are marked. Then every receiver b, in a time slot of its own, sends one spike along its
    synapses, and every marked neuron that hears it answers with one; v counts the answers on its own synapses. That
    count is the sum over b of |N(b) and N(v)|, twice the number of pairs of neighbours that have a synapse. Binary
    spikes, the graph's own synapses, two time steps per slot. Returns (fill, time steps, spikes delivered)."""
    fill, steps, spikes = np.zeros(len(adj0), dtype=np.int64), 0, 0
    for v, nb in enumerate(adj0):
        d, answers = len(nb), 0
        spikes += d
        for b in nb:
            heard = [a for a in adj0[b] if a in nb]              # b's spike reaches d(b) neurons, these are marked
            spikes += len(adj0[b]) + sum(len(adj0[a]) for a in heard)
            answers += len(heard)                                # each answer runs along the synapse to v, too
        steps += 1 + 2 * d
        fill[v] = (d * (d - 1) - answers) // 2
    return fill, steps, spikes


def reference(adj0, drive, W, target, twin, clique, fill0):
    """The elimination game with the network's potentials, written plainly: float64 inputs, fixed-point potentials."""
    n = len(adj0)
    adj = [set(a) for a in adj0]
    d0 = np.array([len(a) for a in adj0], dtype=float)
    inv = np.where(d0 > 0, 1.0 / np.maximum(d0, 1), 0.0)
    alive = np.ones(n, dtype=bool)
    el, ft, lt = np.zeros(n), np.ones(n), np.zeros(n)
    fb, osh = np.sqrt(fill0.astype(float)) * 0.01, (fill0 != 0).astype(float)
    size = np.bincount(twin, minlength=n).astype(float)
    cls = size[twin].copy()
    qs = np.bincount(clique[clique >= 0], minlength=n).astype(float)
    clq = np.where(clique >= 0, qs[np.maximum(clique, 0)], 0.0)
    umin, scale = fixed_point(W, n, drive)
    out, degs = [], []
    for i in range(n):
        deg = np.array([len(a) for a in adj], dtype=float)
        x = np.stack([deg * 0.01, (deg - target) * 0.01, el * inv, (deg - (d0 - el)) * 0.01, ft, lt, cls / size[twin],
                      np.where(clique >= 0, (clq - 1 - target) * 0.01, 0.0), fb, osh])
        u = drive + sum(W[k] * x[k] for k in range(10))
        V = np.floor((u - umin) * scale)
        V[~(alive & (deg <= CAP))] = -1
        if V.max() < 0:
            return None, None
        v = int(np.argmax(V))
        nb = list(adj[v])
        out.append(v)
        degs.append(len(nb))
        for a in nb:
            adj[a].discard(v)
            adj[a].update(b for b in nb if b != a)
        adj[v] = set()
        alive[v] = False
        for a in adj0[v]:
            el[a] += 1
        cls[twin == twin[v]] -= 1
        if clique[v] >= 0:
            clq[clique == clique[v]] -= 1
        for a in nb:
            if ft[a] >= 1:
                ft[a] = (i + 1) / n
            lt[a] = (i + 1) / n
            dv = len(adj[a])
            o = dv - (len(nb) - 1)
            fb[a] = math.sqrt(o * (dv - o) + o * (o - 1) / 2) * 0.01
            osh[a] = o / dv if dv else 0.0
    return np.array(out), np.array(degs)


def simulate(adj0, drive, W, target, twin, clique, fill0, codegen="cython"):
    """The same network as spiking neurons in Brian2. Returns (firing order, counts)."""
    import brian2 as b2
    b2.prefs.codegen.target = codegen
    b2.BrianLogger.suppress_hierarchy("brian2")
    b2.start_scope()
    b2.defaultclock.dt = 1 * b2.ms
    n = len(adj0)
    bi = max(1, math.ceil(math.log2(n)))
    B = BK + bi                                                  # potential bits, then priority bits
    L = 2 * B + 4
    umin, scale = fixed_point(W, n, drive)
    d0 = np.array([len(a) for a in adj0])
    ns = {"L": L, "B": B, "bi": bi, "umin": umin, "scale": scale, "target": float(target), "nn": float(n), "CAP": CAP}
    ns.update({f"W{k}": float(W[k]) for k in range(10)})
    G = b2.NeuronGroup(n, """
        ph = t_in_timesteps % L : integer (shared)
        theta = 2.0**(B - 1 - (ph - 1)//2) : 1 (shared)
        u = drive + W0*(deg*0.01) + W1*((deg - target)*0.01) + W2*(el*invd0) + W3*((deg - (d0 - el))*0.01) + W4*ft
            + W5*lt + W6*(cls/size) + W7*(isq*((clq - 1 - target)*0.01)) + W8*fb + W9*osh : 1
        drive : 1 (constant)
        invd0 : 1 (constant)
        d0 : 1 (constant)
        size : 1 (constant)
        isq : 1 (constant)
        pri : 1 (constant)
        alive : 1
        deg : 1
        el : 1
        cls : 1
        clq : 1
        ft : 1
        lt : 1
        fb : 1
        osh : 1
        V : 1
        comp : 1
        bid : 1
        recv : 1
        m : 1
        dsz : 1
        """, events={
        "load": "ph == 0 and alive == 1",
        "compete": "ph % 2 == 1 and ph < 2*B and comp == 1 and V >= theta",
        "fire": "ph == 2*B + 1 and comp == 1",
        "echo": "ph == 2*B + 2 and recv == 1",
        "settle": "ph == 2*B + 3 and recv == 1"}, namespace=ns, name="vertices")
    G.run_regularly("bid = bid*int(ph % 2 == 0)", when="start")
    G.run_on_event("load", "V = floor((u - umin)*scale)*2.0**bi + pri\ncomp = int(deg <= CAP)")
    G.run_on_event("compete", "V -= theta\nbid = 1")
    G.run_on_event("fire", "alive = 0\ncomp = 0\nrecv = 0")
    G.run_on_event("settle", """
        ft = ft*int(ft < 1) + int(ft >= 1)*(t_in_timesteps//L + 1)/nn
        lt = (t_in_timesteps//L + 1)/nn
        fb = sqrt((deg - dsz)*dsz + (deg - dsz)*(deg - dsz - 1)/2)*0.01
        osh = int(deg > 0)*(deg - dsz)/(deg + int(deg == 0))
        recv = 0
        m = 0
        dsz = 0""")
    G.drive, G.d0, G.deg, G.alive, G.ft = drive, d0, d0, 1, 1
    G.invd0 = np.where(d0 > 0, 1.0 / np.maximum(d0, 1), 0.0)
    G.fb, G.osh = np.sqrt(fill0.astype(float)) * 0.01, (fill0 != 0).astype(float)
    size = np.bincount(twin, minlength=n).astype(float)
    G.size, G.cls = size[twin], size[twin]
    qs = np.bincount(clique[clique >= 0], minlength=n).astype(float)
    G.isq, G.clq = (clique >= 0).astype(float), np.where(clique >= 0, qs[np.maximum(clique, 0)], 0.0)
    G.pri = 2.0 ** bi - 1 - np.arange(n)                          # the lower index wins
    I = b2.NeuronGroup(1, "vi : 1", threshold="vi >= 1", reset="vi = 0", name="inhibitory")
    up = b2.Synapses(G, I, on_pre={"pre": "vi_post += 1"}, on_event={"pre": "compete"}, name="to_inhibitory")
    up.connect()
    down = b2.Synapses(I, G, on_pre="comp_post = comp_post*bid_post", name="from_inhibitory")
    down.connect()
    S = b2.Synapses(G, G, "w : 1\nw0 : 1 (constant)", on_pre={
        "spike": "recv_post = w*alive_post\nel_post += w0\ndeg_post -= w\nw = 0",
        "coincide": "m_post += recv_post*w\ndeg_post += recv_post*(1 - w)\ndsz_post += recv_post\nw += recv_post*(1 - w)"},
        on_event={"spike": "fire", "coincide": "echo"}, name="plastic")
    ii, jj = np.nonzero(~np.eye(n, dtype=bool))
    S.connect(i=ii, j=jj)
    A = np.zeros((n, n), dtype=bool)
    for v, a in enumerate(adj0):
        A[v, list(a)] = True
    S.w, S.w0 = A[ii, jj].astype(float), A[ii, jj].astype(float)
    obj = [G, I, up, down, S]
    for name, lab, var in (("twins", twin, "cls"), ("clique", clique, "clq")):
        same = (lab[:, None] == lab[None, :]) & (lab[:, None] >= 0) & ~np.eye(n, dtype=bool)
        if same.any():
            C = b2.Synapses(G, G, on_pre={"pre": f"{var}_post -= 1"}, on_event={"pre": "fire"}, name=name)
            a, b = np.nonzero(same)
            C.connect(i=a, j=b)
            obj.append(C)
    fire = b2.EventMonitor(G, "fire", variables="deg")
    echo = b2.EventMonitor(G, "echo", record=False)
    bids = b2.EventMonitor(G, "compete", record=False)
    inh = b2.SpikeMonitor(I, record=False)
    b2.Network(*obj, fire, echo, bids, inh).run(n * L * b2.ms)
    degs = np.array(fire.deg, dtype=int)
    return np.array(fire.i, dtype=int), {
        "time_steps": n * L, "steps_per_cycle": L, "elimination_spikes": int(fire.num_events),
        "deliveries": int(degs.sum()), "echo_spikes": int(echo.num_events), "competition_spikes": int(bids.num_events),
        "inhibitory_spikes": int(inh.num_spikes), "coincidence_pairs": int((degs * (degs - 1) // 2).sum()),
        "synapses_created": int((degs.sum() - sum(len(a) for a in adj0) // 2))}


def compare(eng, stat, twin, clique, lw, target, bias=None, codegen="cython"):
    """One network on one graph: Brian2 against the reference and against the campaign's C decoder."""
    import gbs_engine as ge
    n, nstat = eng.n, stat.shape[1]
    dec = ge.Decoder(eng, np.ascontiguousarray(stat), twin, clique)
    pol = ge.Policy(nstat, 3)
    pol.lw[: pol.nl] = lw
    pc, dc, bad = dec.decode(pol, int(target), None if bias is None else bias.astype(np.float32))
    adj0 = [set(eng.neighbours(v).tolist()) for v in range(n)]
    drive = stat.astype(np.float64) @ pol.lw[:nstat].astype(np.float64)
    if bias is not None:
        drive = drive + bias
    W = pol.lw[nstat: nstat + 10].astype(np.float64)
    cq = clique if clique is not None else np.full(n, -1)
    pr, dr = reference(adj0, drive, W, target, twin, cq, dec.fill0)
    if pr is None or bad >= 0:
        return None
    t0 = time.time()
    ps, cnt = simulate(adj0, drive, W, target, twin, cq, dec.fill0, codegen)
    cnt["seconds"] = round(time.time() - t0, 1)
    return {"brian_is_reference": bool(np.array_equal(ps, pr)), "brian_is_decoder": bool(np.array_equal(ps, pc)),
            "same_degrees": bool(np.array_equal(dr, dc)), **cnt}


def random_case(g, lo=6, hi=40):
    """A random connected graph with random inputs, weights and (half the time) thresholds."""
    import tempfile
    import torso_engine as te
    n = int(g.integers(lo, hi))
    A = np.triu(g.random((n, n)) < g.uniform(0.08, 0.5), 1)
    for v in range(1, n):
        if not A[:v, v].any():
            A[g.integers(0, v), v] = True
    f = tempfile.NamedTemporaryFile("w", suffix=".gr", delete=False)
    f.writelines(f"{a} {b}\n" for a, b in zip(*np.nonzero(A)))
    f.close()
    eng = te.Engine(f.name)
    os.unlink(f.name)
    seen = {}
    twin = np.array([seen.setdefault(frozenset(eng.neighbours(v).tolist()) | {v}, v) for v in range(n)], dtype=np.int32)
    clique = np.full(n, -1, dtype=np.int32)
    if g.random() < 0.5:                                          # a real clique of the graph, grown greedily
        order = [int(x) for x in g.permutation(n)]
        grown = [order[0]]
        for v in order[1:]:
            nb = set(eng.neighbours(v).tolist())
            if all(u in nb for u in grown):
                grown.append(v)
        clique[grown] = 0
    lw = g.normal(0, 0.3, 22)
    lw[12] -= 1.0
    return (eng, g.normal(0, 1, (n, 12)).astype(np.float32), twin, clique, lw, int(g.integers(0, 12)),
            g.normal(0, 0.05, n) if g.random() < 0.5 else None)


def main():
    import argparse
    import json
    import pickle
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", type=int, default=0, help="number of random graphs")
    ap.add_argument("--instance", action="append", default=[],
                    help="FAMILY:NAME:INDEX, a frozen network on an instance (a test instance only after the unlock)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = []
    g = np.random.default_rng(7)
    for k in range(a.random):
        case = random_case(g)
        r = compare(*case, codegen="numpy")
        if r is not None:
            rows.append({"graph": f"random {k}", "n": case[0].n, "m": case[0].m, **r})
            if not (r["brian_is_reference"] and r["brian_is_decoder"]):
                print("DIFFERENT", rows[-1], flush=True)
    if a.random:
        print(f"random graphs: {len(rows)} networks, Brian2 = reference on {sum(r['brian_is_reference'] for r in rows)}, "
              f"= C decoder on {sum(r['brian_is_decoder'] for r in rows)}", flush=True)
    if a.instance:
        import torso_engine as te
        import structure
        import gbs_engine as ge
    for spec in a.instance:
        fam, name, k = spec.split(":")
        nets = pickle.load(open(os.path.join(HERE, "..", "frozen", fam + ".pkl"), "rb"))["networks"]
        pol = ge.Policy.from_state(nets[int(k)])
        sys.path.insert(0, os.path.join(HERE, ".."))
        import config300 as C
        if C.is_test(name) and not os.path.exists(os.path.join(HERE, "..", "state", "TEST_UNLOCKED")):
            raise SystemExit(f"{name} is a test instance and the test set is locked (thesis300/unlock_test.sh)")
        eng = te.Engine(C.instance_path(name))
        if pol.ns == 1:                                 # a strictly local network: nothing about the whole graph is loaded
            stat, twin, clq = np.zeros((eng.n, 1), dtype=np.float32), np.arange(eng.n, dtype=np.int32), np.full(eng.n, -1, dtype=np.int32)
        else:
            S = structure.load(eng)
            stat, twin = S["stat"][:, :12], S["twin"]
            clq = S["clique"] if S["clique"] is not None else np.full(eng.n, -1, dtype=np.int32)
        r = compare(eng, stat, twin, clq, pol.lw[: pol.nl], 0)
        rows.append({"graph": name, "network": f"{fam} {k}", "n": eng.n, "m": eng.m, **(r or {"skipped": "cap"})})
        print(json.dumps(rows[-1]), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
