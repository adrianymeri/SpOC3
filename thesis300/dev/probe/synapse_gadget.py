#!/usr/bin/env python3
"""
synapse_gadget.py -- the graphs of Proposition 8 (METHOD.md, section 4.1): what a network that creates synapses
delivers on them, what fixed-synapse protocols deliver, and the proposition's lower bound.

H(k, L): a path p_1..p_L, k leaves at p_1 (the set A), k leaves at p_L (B) and k isolated vertices (C); the labels of
A and C are drawn at random. Order: p_2..p_{L-1}, p_1, p_L, then A and C by label, then B. With k = floor(sqrt(L)):

    growing synapses   |E(H+)| = 2L + 2k^2 + 2k - 3 spikes: linear in n
    any protocol whose spikes travel along the graph's own synapses: at least (L - 1) k / log2(e T) for some labelling

The protocols are run, not only counted: the engine eliminates the graph (P1), campaign/relay_snn.py runs P2 with every
wave through the relays. "P2, news only" counts the waves of the firing neurons alone, the least a relay network has to
send to tell the other side who fired.

    python3 thesis300/dev/probe/synapse_gadget.py
"""
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "campaign"))
import numpy as np  # noqa: E402
import gbs_engine as ge  # noqa: E402
import torso_engine as te  # noqa: E402
from relay_snn import RelayDecoder  # noqa: E402

B_BITS = 31


def gadget(L, k, g, tmp):
    n = L + 3 * k
    lab = g.permutation(n)                                  # labels in the file are arbitrary
    path, a, b, c = lab[:L], lab[L:L + k], lab[L + k:L + 2 * k], lab[L + 2 * k:]
    edges = [(path[i], path[i + 1]) for i in range(L - 1)] + [(path[0], x) for x in a] + [(path[-1], x) for x in b]
    edges.append((n - 1, n - 1))                            # the reader takes n from the largest label
    f = os.path.join(tmp, f"h{L}.gr")
    with open(f, "w") as h:
        for u, v in edges:
            h.write(f"{u} {v}\n")
    order = list(path[1:-1]) + [path[0], path[-1]] + sorted(list(a) + list(c)) + list(b)
    return f, n, np.array(order, dtype=np.int32)


def main():
    g = np.random.default_rng(7)
    tmp = tempfile.mkdtemp()
    rows = []
    print(f"{'L':>6}{'k':>5}{'n':>7}{'m':>7}{'growing':>10}{'formula':>9}{'P2, news only':>15}{'P2, all':>14}{'lower bound':>13}")
    for L in (16, 36, 64, 144, 256, 576, 1024, 2025):
        k = int(math.isqrt(L))
        f, n, order = gadget(L, k, g, tmp)
        eng = te.Engine(f)
        assert eng.n == n
        deg, _ = eng.eval(order, abort_cap=False)
        p1 = int(deg.sum())
        formula = 2 * L + 2 * k * k + 2 * k - 3
        dec = ge.Decoder(eng, np.zeros((n, 1), dtype=np.float32), np.arange(n, dtype=np.int32), np.full(n, -1, dtype=np.int32))
        bias = np.empty(n, dtype=np.float32)
        bias[order] = -np.arange(n, dtype=np.float32) / n   # the thresholds alone decide the order
        perm, d2, C = RelayDecoder(eng, dec).decode(ge.Policy(1), 0, bias)
        assert np.array_equal(perm, order) and np.array_equal(d2, deg)
        T = n * (2 * B_BITS + 2 * math.ceil(math.log2(n)) + 4)
        low = (L - 1) * k / math.log2(math.e * T)
        rows.append((n, p1, C["synaptic_events"] - C["marker_events"], C["synaptic_events"], low))
        print(f"{L:>6}{k:>5}{n:>7}{eng.m:>7}{p1:>10,}{formula:>9,}{rows[-1][2]:>15,}{rows[-1][3]:>14,}{low:>13,.0f}")
        assert p1 == formula
    x = np.log([r[0] for r in rows[-4:]])
    for j, name in ((1, "growing synapses"), (2, "P2, news only"), (3, "P2, all waves"), (4, "lower bound")):
        print(f"exponent of n over the last four sizes, {name}: {np.polyfit(x, np.log([r[j] for r in rows[-4:]]), 1)[0]:.2f}")


if __name__ == "__main__":
    main()
