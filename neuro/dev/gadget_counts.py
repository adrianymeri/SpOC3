#!/usr/bin/env python3
"""
gadget_counts.py -- the graphs of Propositions 8' and 17 (ADDENDUM-N.md, section 2), measured: spikes and rounds of the growing
network, deliveries of the relay protocol P2 of thesis300/METHOD.md, section 4.1 (the graph's own synapses, eliminated neurons as
relays, run wave by wave with campaign/relay_snn.py), and the lower bounds.

    python3 neuro/dev/gadget_counts.py [--large]          # writes neuro/dev/gadget_counts.csv
"""
import csv
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np                       # noqa: E402
import par_engine as pe                  # noqa: E402
from relay_snn import RelayDecoder       # noqa: E402

ge, te = pe.ge, pe.te


def dissected(lo, hi):
    depth, todo = {}, [(lo, hi, 0)]
    while todo:
        a, b, d = todo.pop()
        if a <= b:
            m = (a + b) // 2
            depth[m] = d
            todo += [(a, m - 1, d + 1), (m + 1, b, d + 1)]
    return sorted(depth, key=lambda v: -depth[v])


def part(L, k, bits, tmp):
    n = L + 3 * k
    u, b, v = [[L + 3 * j + c for j in range(k)] for c in range(3)]
    edges = [(i, i + 1) for i in range(L - 1)] + [(L - 1, x) for x in b] + [(0, v[j] if bits[j] else u[j]) for j in range(k)]
    edges.append((n - 1, n - 1))                            # the reader takes n from the largest label
    f = os.path.join(tmp, f"p{L}_{k}.gr")
    with open(f, "w") as h:
        h.writelines(f"{x} {y}\n" for x, y in edges)
    return f, n, np.array(dissected(1, L - 2) + [0, L - 1] + list(range(L, n)), dtype=np.int32)


def main():
    g, tmp, rows = np.random.default_rng(8), tempfile.mkdtemp(), []
    sizes = [(16, 4), (64, 8), (256, 16), (1024, 32)] + ([(2025, 45)] if "--large" in sys.argv else [])
    for L, k in sizes + [(L, 1) for L, _ in sizes]:
        f, n, order = part(L, k, g.integers(0, 2, k), tmp)
        eng = te.Engine(f)
        assert eng.n == n
        deg, _ = eng.eval(order, abort_cap=False)
        dec = ge.Decoder(eng, np.zeros((n, 1), dtype=np.float32), np.arange(n, dtype=np.int32), np.full(n, -1, dtype=np.int32))
        bias = np.empty(n, dtype=np.float32)
        bias[order] = -np.arange(n, dtype=np.float32) / n   # the thresholds alone decide the order
        perm, d2, C = RelayDecoder(eng, dec).decode(ge.Policy(1), 0, bias)
        assert np.array_equal(perm, order) and np.array_equal(d2, deg) and int(deg.sum()) == 2 * L + 2 * k * k + 2 * k - 3
        T = n * (2 * 31 + 2 * math.ceil(math.log2(n)) + 4)  # the time steps of the campaign's sequential network
        rows.append([L, k, n, eng.m, int(deg.sum()), pe.height(eng, order), int(C["synaptic_events"]),
                     round((L - 1) * k / math.log2(math.e * T)) if k >= math.log2(math.e * T) else "", L])
        print(rows[-1], flush=True)
    with open(os.path.join(HERE, "gadget_counts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["L", "k", "n", "edges", "spikes of the growing network", "its rounds", "deliveries of the relay protocol P2",
                    "Proposition 8', no bus: at least", "Proposition 17, no bus: at least this many time steps"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
