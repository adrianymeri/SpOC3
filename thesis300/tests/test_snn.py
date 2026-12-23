#!/usr/bin/env python3
"""The spiking network of METHOD.md section 4.2, simulated spike by spike in Brian2, against the plain reference and
the campaign's C decoder on random networks. Skips (exit 0) when Brian2 is not installed.

    python3 thesis300/tests/test_snn.py [count]          default 40 random networks
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "snn"))

import numpy as np  # noqa: E402
import spiking_elimination as se  # noqa: E402


def check_probe(names=("small-graph", "synth-1", "synth-4")):
    """The network's own measurement of the initial fill inputs against the engine's (te_gbs_fill0)."""
    import gbs_engine as ge
    import torso_engine as te
    for name in names:
        eng = te.Engine(os.path.join(HERE, "..", "..", "data", name + ".gr"))
        adj = [set(eng.neighbours(v).tolist()) for v in range(eng.n)]
        fill, steps, spikes = se.probe_fill(adj)
        want = ge.Decoder(eng, np.zeros((eng.n, 1), dtype=np.float32)).fill0
        assert np.array_equal(fill, want), name
        print(f"probe of the initial fill on {name}: equal to the engine's on all {eng.n} vertices, {steps:,} time steps, {spikes:,} spikes delivered")


check_probe()
try:
    import brian2  # noqa: F401
except ImportError:
    print("SKIP: Brian2 is not installed (python3 -m pip install --user brian2)")
    sys.exit(0)


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    g = np.random.default_rng(11)
    done = same_ref = same_dec = 0
    for k in range(count):
        case = se.random_case(g)
        r = se.compare(*case, codegen="numpy")
        if r is None:                                   # a network that hits the cap of 500: not comparable
            continue
        done += 1
        same_ref += bool(r["brian_is_reference"])
        same_dec += bool(r["brian_is_decoder"])
        if not (r["brian_is_reference"] and r["brian_is_decoder"]):
            print(f"FAIL: random network {k}: Brian2 differs ({r})")
            sys.exit(1)
    assert done > 0, "no network compared"
    print(f"Brian2 = reference on {same_ref} and = C decoder on {same_dec} of {done} random networks")


if __name__ == "__main__":
    main()
