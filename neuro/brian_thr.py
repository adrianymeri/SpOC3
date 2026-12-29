#!/usr/bin/env python3
"""
brian_thr.py -- the network with one adaptive threshold as spiking neurons in a standard simulator (Brian 2).

A third implementation, beside the event-driven decoder (thr_engine.c) and the spike-by-spike program (thr_spikes.py), after
the pattern of the campaign's thesis300/snn/spiking_elimination.py: neurons with integer state and a threshold, binary spikes,
synapses whose updates use the pre-synaptic spike and variables of the post-synaptic neuron, one common line that all neurons
hear, a global time step. No Python code runs inside the loop. Spikes carry nothing here, so the neurons of a round fire one
after another (three time steps each); a rollout takes E + 2 R + 3 n time steps after the first level has been found
(ADDENDUM-N.md, sections 2 and 3.2). It needs brian2, which the registered experiment does not.

    python3 neuro/brian_thr.py --random 100
    python3 neuro/brian_thr.py --instance small-graph synth-1

One vertex, one neuron. The phases of a round:

  0  test     a neuron that may fire and whose potential is at or above its own copy of the threshold bids. The bid runs along
              its enabled synapses and to the common line. If the line stays silent, every neuron lowers its copy of the
              threshold; else the round is decided and every neuron raises it.
  1  claim    a bidder that heard a bid over a site whose direction bit gives the other end priority withdraws; the others
              claim: every claim reaches all provisioned sites, and each claimant counts the claimants of lower index, which is
              its turn.
  2  fire     the neuron whose turn it is fires along its enabled synapses and is silent for good.
  3  echo     its receivers echo to their sites; a site whose neuron received the same spike is switched on (the fill-in).
  4  update   the receivers update their counters. Then the next claimant's turn, or a new test.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import thr_engine as th          # noqa: E402
import thr_spikes                # noqa: E402

te = th.te
CAP = te.MAX_TW


def simulate(eng, W, B, res, step, jump, level0, steps, codegen="cython"):
    """`steps` time steps of the network, started at the level level0. Returns the firing order, the step degrees, the round and
    the time step of every firing, and the numbers of bids and of echoes."""
    import brian2 as b2
    b2.prefs.codegen.target = codegen
    b2.BrianLogger.suppress_hierarchy("brian2")
    b2.start_scope()
    b2.defaultclock.dt = 1 * b2.ms
    n = eng.n
    nb = [eng.neighbours(v).tolist() for v in range(n)]
    d0 = np.array([len(x) for x in nb], dtype=float)
    sets = [set(x) for x in nb]
    fill0 = np.array([sum(1 for a in x for b in x if a < b and b not in sets[a]) for x in nb], dtype=np.int64)
    ns = {"res": float(res), "one": 100.0 * res, "step": float(step), "J": float(jump), "CAP": float(CAP), "nn": float(n)}
    ns.update({f"W{k}": float(W[k]) for k in range(10)})
    line = b2.NeuronGroup(1, """
        phase : 1
        bids : 1
        left : 1
        turn : 1
        rnd : 1
        """, namespace=ns, name="line")
    G = b2.NeuronGroup(n, """
        phase : 1 (linked)
        bids : 1 (linked)
        turn : 1 (linked)
        rnd : 1 (linked)
        U = offset + W0*res*deg + W1*res*deg + W2*floor((200*res*gone + d0)/(2*d0 + int(d0 == 0)))
            + W3*res*(deg - (d0 - gone)) + W4*first + W5*last + W8*root + W9*outside : 1
        offset : 1 (constant)
        d0 : 1 (constant)
        alive : 1
        deg : 1
        gone : 1
        first : 1
        last : 1
        root : 1
        outside : 1
        level : 1
        adapt : 1
        bidding : 1
        held : 1
        claimed : 1
        slot : 1
        recv : 1
        others : 1
        """, events={
        "bid": "phase == 0 and alive == 1 and deg <= CAP and U >= level + adapt*step",
        "claim": "phase == 1 and bidding == 1 and held == 0",
        "fire": "phase == 2 and claimed == 1 and slot == turn",
        "echo": "phase == 3 and recv == 1",
        "settle": "phase == 4 and recv == 1"}, namespace=ns, name="vertices")
    for v in ("phase", "bids", "turn", "rnd"):
        setattr(G, v, b2.linked_var(line, v))
    G.run_on_event("bid", "bidding = 1")
    G.run_on_event("claim", "claimed = 1")
    G.run_on_event("fire", "alive = 0\nclaimed = 0\nrecv = 0")
    G.run_on_event("settle", """
        now_ = floor(one*rnd/nn)
        out_ = deg - others
        x_ = (out_*(deg - out_) + out_*(out_ - 1)/2)*res*res
        r_ = floor(sqrt(x_))
        root = r_ + int(x_ - r_*r_ > r_)
        outside = floor((200*res*out_ + deg)/(2*deg + int(deg == 0)))*int(deg > 0)
        first = first*int(first < one) + now_*int(first >= one)
        last = now_
        recv = 0
        others = 0""")
    # every neuron's own copy of the threshold, moved by what it hears on the line
    G.run_regularly("""
        level += int(phase == 0)*(int(bids > 0)*adapt - int(bids == 0)*int(adapt == 0))*step
        adapt = int(phase == 0)*(int(bids > 0)*J + int(bids == 0)*floor(adapt/2)) + int(phase != 0)*adapt
        bidding = bidding*int(phase == 0)
        held = held*int(phase == 0)
        slot = slot*int(phase != 0)""", when="end", order=0)
    line.run_regularly("""
        rnd += int(phase == 0)*int(bids > 0)
        turn = int(phase == 4)*(turn + 1) + int(phase == 2 or phase == 3)*turn
        phase = int(phase == 0)*int(bids > 0) + 2*int(phase == 1) + 3*int(phase == 2) + 4*int(phase == 3) + 2*int(phase == 4)*int(left > 0)
        bids = 0""", when="end", order=1)
    G.offset = 0 if B is None else np.asarray(B, dtype=float)
    G.d0, G.deg, G.alive, G.first = d0, d0, 1, 100.0 * res
    G.root = [thr_spikes.nearest_root(int(x) * res * res) for x in fill0]
    G.outside = (fill0 > 0) * 100.0 * res
    G.level, G.adapt = float(level0), float(jump)
    to_line = b2.Synapses(G, line, on_pre={"b": "bids_post += 1", "c": "left_post += 1", "f": "left_post -= 1"},
                          on_event={"b": "bid", "c": "claim", "f": "fire"}, name="to_line")
    to_line.connect()
    S = b2.Synapses(G, G, """
        w : 1
        w0 : 1 (constant)
        first_goes : 1 (constant)
        lower : 1 (constant)
        """, on_pre={
        "bids": "held_post += w*first_goes",
        "claims": "slot_post += lower",
        "spike": "recv_post = w*alive_post\ngone_post += w0\ndeg_post -= w\nw = 0",
        "coincide": "deg_post += recv_post*(1 - w)\nothers_post += recv_post\nw += recv_post*(1 - w)"},
        on_event={"bids": "bid", "claims": "claim", "spike": "fire", "coincide": "echo"}, name="plastic")
    ii, jj = np.nonzero(~np.eye(n, dtype=bool))
    S.connect(i=ii, j=jj)
    A = np.zeros((n, n), dtype=bool)
    for v, x in enumerate(nb):
        A[v, x] = True
    rank = np.empty(n)
    rank[sorted(range(n), key=lambda v: (thr_spikes.priority(v), v))] = np.arange(n)
    S.w, S.w0 = A[ii, jj].astype(float), A[ii, jj].astype(float)
    S.first_goes, S.lower = (rank[ii] < rank[jj]).astype(float), (ii < jj).astype(float)
    fire = b2.EventMonitor(G, "fire", variables=["deg"])
    bids = b2.EventMonitor(G, "bid", record=False)
    echoes = b2.EventMonitor(G, "echo", record=False)
    rounds = b2.StateMonitor(line, "rnd", record=True, when="start")
    b2.Network(line, G, to_line, S, fire, bids, echoes, rounds).run(int(steps) * b2.ms)
    t = np.rint(np.asarray(fire.t / b2.ms)).astype(int)
    return {"perm": np.array(fire.i, dtype=int).tolist(), "deg": np.rint(np.array(fire.deg)).astype(int).tolist(),
            "round_of": np.rint(np.asarray(rounds.rnd[0]))[t].astype(int).tolist(), "t": t.tolist(),
            "bids_sent": int(bids.num_events), "echoes": int(echoes.num_events)}


def compare(eng, W, B, res, step, jump, codegen="cython"):
    """One network on one graph: Brian 2 against the decoder and the spike-by-spike program. None if the rollout is void."""
    n = eng.n
    dec = th.ThresholdDecoder(eng, np.zeros((n, 1), np.float32), res, step, jump)
    perm, deg, bad = dec.decode_integers(W, B, 0)
    r = thr_spikes.run(eng, W, B, res, step, jump)
    if bad >= 0 or r is None:
        return None
    c = dec.counts()
    want = c["steps_without_bid"] + 2 * c["rounds"] + 3 * n
    pot = [level_of(eng, W, B, res, v) for v in range(n) if len(eng.neighbours(v)) <= CAP]
    t0 = time.time()
    s = simulate(eng, W, B, res, step, jump, max(pot), want + 5, codegen)
    same = (s["perm"] == perm.tolist() == r["perm"] and s["deg"] == deg.tolist() and s["round_of"] == dec.round_of.tolist()
            and s["bids_sent"] == c["bids_sent"] and s["echoes"] == c["elimination_deliveries"]
            and len(s["t"]) == n and s["t"][-1] + 3 == want)
    return {"n": n, "identical": bool(same), "rounds": c["rounds"], "time_steps": want, "bids_sent": s["bids_sent"],
            "seconds": round(time.time() - t0, 1)}


def level_of(eng, W, B, res, v):
    """The potential of neuron v before the first round."""
    nb = eng.neighbours(v).tolist()
    s = {a: set(eng.neighbours(a).tolist()) for a in nb}
    fill = sum(1 for a in nb for b in nb if a < b and b not in s[a])
    d = len(nb)
    return (0 if B is None else int(B[v])) + int(W[0]) * res * d + int(W[1]) * res * d + int(W[4]) * 100 * res \
        + int(W[8]) * thr_spikes.nearest_root(fill * res * res) + int(W[9]) * (100 * res if fill else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", type=int, default=0, help="number of random graphs with random networks")
    ap.add_argument("--instance", nargs="+", default=[], help="development instances, with two networks each")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(HERE, "tests"))
    import test_threshold as T
    rows, bad = [], 0
    g = np.random.default_rng(29)
    for k in range(a.random):
        eng = T.random_engine(g, 6, 40)
        B = np.clip(np.rint(g.normal(0, 300, eng.n)), -32767, 32767).astype(np.int32) if k % 2 else None
        r = compare(eng, T.random_weights(g), B, 4, 508, 16, codegen="numpy")
        if r is not None:
            rows.append({"graph": f"random {k}", **r})
            bad += not r["identical"]
    if rows:
        print(f"random graphs: {len(rows) - bad} of {len(rows)} networks agree in every firing, step degree, round, bid and time step",
              flush=True)
    for name in a.instance:
        eng = te.Engine(os.path.join(os.path.dirname(HERE), "data", name + ".gr"))
        for k in range(2):
            W = np.zeros(10, dtype=np.int32)
            W[0], W[8] = [(-127, -90), (-60, -127)][k]
            W[[2, 4, 5, 9]] = np.rint(g.normal(0, 40, 4)).astype(np.int32)
            r = compare(eng, W, np.rint(g.normal(0, 200, eng.n)).astype(np.int32), 4, 508, 16)
            if r is not None:
                rows.append({"graph": name, **r})
                bad += not r["identical"]
                print(json.dumps(rows[-1]), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)
    print(f"{bad} differences")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
