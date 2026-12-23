#!/usr/bin/env python3
"""
test_relay_snn.py -- the fixed-synapse spiking decoder (relay_snn.py) against the C decoder.

For random networks (and, when given, the learned networks of finished runs) the relay decoder,
which never creates a synapse, must return the same ordering, vertex by vertex, as the C decoder
that keeps the filled graph; at every step the degree it holds for the winner must equal the size
of the winner's wave. On small graphs every wave is also simulated spike by spike (literal mode)
and must reach the same neurons with the same number of spikes as the component-based waves.

    python3 campaign/tests/test_relay_snn.py [instances ...]
"""
import os, sys, time, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
import torso_engine as te, structure, gbs_engine as ge
from relay_snn import RelayDecoder
from test_gbs_decoder import random_policy

DATA = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data")


def random_graph(g, n, p):
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if g.random() < p]
    for i in range(n - 1):                        # keep it connected
        if not any(a == i or b == i for a, b in edges):
            edges.append((i, i + 1))
    edges.append((n - 2, n - 1))
    return sorted(set(edges))


def check(eng, dec, rd, pol, target, bias, literal, tag):
    perm, deg, first = dec.decode(pol, target, bias)
    p2, d2, C = rd.decode(pol, target, bias, literal=literal, check=literal)
    if p2 is None:
        return True, None                         # cap fallback: not compared
    ok = np.array_equal(perm, p2) and np.array_equal(deg, d2)
    if not ok:
        print(f"  {tag}: MISMATCH (target {target}, trees {pol.ntrees})")
    return ok, C


def main():
    insts = sys.argv[1:] or ["small-graph", "synth-1", "medium-graph", "synth-4", "large-graph"]
    g = np.random.default_rng(5)
    bad = 0
    # 1. random small graphs, every wave simulated spike by spike
    tmp = tempfile.mkdtemp()
    t0 = time.time()
    nrand = nlocal = 0
    for k in range(40):
        n = int(g.integers(8, 40))
        edges = random_graph(g, n, float(g.uniform(0.08, 0.5)))
        path = os.path.join(tmp, f"r{k}.gr")
        with open(path, "w") as f:
            f.write("".join(f"{a} {b}\n" for a, b in edges))
        eng = te.Engine(path)
        S = structure.load(eng)
        stat = np.zeros((eng.n, 12), dtype=np.float32)       # small graphs can have fewer spectral columns
        k12 = min(12, S["stat"].shape[1])
        stat[:, :k12] = S["stat"][:, :k12]
        dec = ge.Decoder(eng, stat, S["twin"], S["clique"])
        rd = RelayDecoder(eng, dec)
        for trial in range(5):
            pol = random_policy(g, 12)
            bias = g.normal(0, 0.05, eng.n).astype(np.float32) if trial % 2 else None
            ok, _ = check(eng, dec, rd, pol, int(g.integers(0, n)), bias, True, f"random graph {k}")
            bad += not ok
            nrand += 1
        # strictly local networks: no static input, no twin class, no clique is loaded
        dec = ge.Decoder(eng, np.zeros((eng.n, 1), dtype=np.float32))
        rd = RelayDecoder(eng, dec)
        for trial in range(2):
            pol = random_policy(g, 1)
            bias = g.normal(0, 0.05, eng.n).astype(np.float32) if trial % 2 else None
            ok, _ = check(eng, dec, rd, pol, int(g.integers(0, n)), bias, True, f"random graph {k}, strictly local")
            bad += not ok
            nlocal += 1
    print(f"  random graphs: {nrand} rollouts, and {nlocal} of strictly local networks, literal waves checked ({time.time() - t0:.0f}s)", flush=True)
    # 2. development instances
    for inst in insts:
        t0 = time.time()
        eng = te.Engine(os.path.join(DATA, inst + ".gr"))
        S = structure.load(eng)
        dec = ge.Decoder(eng, np.ascontiguousarray(S["stat"][:, :12]), S["twin"], S["clique"])
        rd = RelayDecoder(eng, dec)
        literal = eng.m < 5000
        trials = 4 if eng.n < 2000 else 2
        for trial in range(trials):
            pol = random_policy(g, 12)
            bias = g.normal(0, 0.05, eng.n).astype(np.float32) if trial % 2 else None
            ok, C = check(eng, dec, rd, pol, int(g.integers(0, 320)), bias, literal and trial == 0, inst)
            bad += not ok
        dec = ge.Decoder(eng, np.zeros((eng.n, 1), dtype=np.float32))
        ok, C = check(eng, dec, RelayDecoder(eng, dec), random_policy(g, 1), int(g.integers(0, 320)), None, False, inst + ", strictly local")
        bad += not ok
        print(f"  {inst}: n={eng.n} m={eng.m} {trials} random networks and a strictly local one ok{' (literal waves in trial 0)' if literal else ''}"
              f" ({time.time() - t0:.0f}s)", flush=True)
    print(f"\n{bad} failures")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
