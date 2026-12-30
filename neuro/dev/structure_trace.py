#!/usr/bin/env python3
"""
structure_trace.py -- the structure and the trace of a network that creates its synapses, in the terms of Aimone (Science
Advances 12, eaej6790, 2026), whose framework assumes a graph that exists before the run and does not change.

    python3 neuro/dev/structure_trace.py [--tables DIR]

Written on 30 December 2026, after the registration of the addendum. No registered outcome uses it, and it runs on development
instances and on the 32 x 32 mesh of that paper's case study only.

An ordering is executed by counters (neuro/chip.py, run_execution): in round t every neuron without a live neighbour that comes
earlier fires along its live synapses, and receivers of the same spike become connected. Counted here, per execution:
    loaded         synapses at the start (the edges of the graph)
    ever           synapses that exist at some time (the edges of the filled graph)
    at once        the largest number of synapses that exist at the same time
    all pairs      n (n - 1) / 2, what a fixed network needs that delivers every such spike over a synapse of its own
    rounds, steps  the depth in rounds and in time steps (3 per round and one per echo)
    spikes         elimination spikes delivered; one per synapse that ever exists (checked)
    coincidences   pairs of receivers that heard the same spike, sum of d (d - 1) / 2: the local operations
    intensity      spikes / (synapses x rounds), over the synapses that ever exist and over all pairs
    first, last    share of the spikes delivered in the first and in the last tenth of the rounds
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NEURO = os.path.dirname(HERE)
REPO = os.path.dirname(NEURO)
for p in (os.path.join(REPO, "thesis300"), os.path.join(REPO, "campaign"), REPO, NEURO):
    sys.path.insert(0, p)

import ensure_built              # noqa: E402,F401
import par_engine as pe          # noqa: E402
import chip                      # noqa: E402
import config300 as C            # noqa: E402

te = pe.te


def mesh(path, k=32):
    """The k x k mesh with nearest-neighbour coupling, as a graph file."""
    e = [(i * k + j, i * k + j + 1) for i in range(k) for j in range(k - 1)]
    e += [(i * k + j, i * k + j + k) for i in range(k - 1) for j in range(k)]
    with open(path, "w") as f:
        for a, b in e:
            f.write(f"{a} {b}\n")
    return path


def measure(eng, perm):
    """The counts of the module's docstring for one ordering, from an execution that is replayed synapse by synapse."""
    n = eng.n
    r = chip.run_execution(eng, perm, tagged=True)
    order, deg, round_of, cnt = r
    pos = np.empty(n, dtype=np.int64)
    pos[order] = np.arange(n)
    adj = [set(int(u) for u in eng.neighbours(v)) for v in range(n)]
    live = sum(len(a) for a in adj) // 2
    ever, used = live, {}
    peak = live
    R = int(round_of.max())
    per_round = np.zeros(R + 1, dtype=np.int64)
    synapses_at = np.zeros(R + 1, dtype=np.int64)
    i = 0
    for t in range(1, R + 1):
        synapses_at[t] = live
        while i < n and round_of[i] == t:
            v = int(order[i])
            rec = sorted(adj[v])
            per_round[t] += len(rec)
            for u in rec:
                key = (min(u, v), max(u, v))
                used[key] = used.get(key, 0) + 1
                adj[u].discard(v)
            live -= len(rec)
            for a in range(len(rec)):
                for b in range(a + 1, len(rec)):
                    if rec[b] not in adj[rec[a]]:
                        adj[rec[a]].add(rec[b])
                        adj[rec[b]].add(rec[a])
                        live += 1
                        ever += 1
            adj[v] = set()
            i += 1
        peak = max(peak, live)
    spikes = int(per_round.sum())
    assert spikes == int(deg.sum()) == ever == len(used) and set(used.values()) == {1}      # one spike per synapse, on every one
    tenth = max(1, R // 10)
    pairs = n * (n - 1) // 2
    d = deg.astype(np.int64)
    return {"n": n, "loaded": int(eng.m), "ever": ever, "at_once": peak, "all_pairs": pairs, "fan_out": int(d.max()), "rounds": R,
            "steps": int(cnt["time_steps"]), "spikes": spikes, "coincidences": int((d * (d - 1) // 2).sum()),
            "intensity_ever": spikes / (ever * R), "intensity_pairs": spikes / (pairs * R),
            "first_tenth": float(per_round[1:tenth + 1].sum() / spikes), "last_tenth": float(per_round[R - tenth + 1:].sum() / spikes)}


def shortest(eng, perm):
    deg, _ = eng.eval(perm, abort_cap=False)
    _, q = pe.shortest(eng, perm, deg)
    return q


def write_table(rows, folder):
    """The table of the thesis (Section "Structure, trace and growth"); the mesh's min-degree ordering in its shortest execution."""
    label = {"mesh, row by row": "mesh, row by row", "mesh, min-degree, shortest": "mesh, min-degree"}
    out = ["% written by neuro/dev/structure_trace.py; do not edit", "\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
           " & & \\multicolumn{4}{c}{Synapses} & & & & \\\\", "\\cmidrule(lr){3-6}",
           "Graph & $n$ & loaded & ever & at once & all pairs & Rounds & Steps & Coincidences & Intensity (\\%) \\\\", "\\midrule"]
    for name, r in rows:
        if name == "mesh, min-degree":
            continue
        out.append(f"{label.get(name, name)} & {r['n']:,} & {r['loaded']:,} & {r['ever']:,} & {r['at_once']:,} & {r['all_pairs']:,} & "
                   f"{r['rounds']:,} & {r['steps']:,} & {r['coincidences']:,} & {100 * r['intensity_ever']:.2f} \\\\")
        if name == "mesh, min-degree, shortest":
            out.append("\\midrule")
    out += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(folder, "d_structure.tex"), "w") as f:
        f.write("\n".join(out) + "\n")


def main():
    tmp = os.environ.get("TMPDIR", "/tmp")
    eng = te.Engine(mesh(os.path.join(tmp, "mesh32.gr")))
    rows = []
    row = np.arange(eng.n, dtype=np.int32)
    rows.append(("mesh, row by row", measure(eng, row)))
    best = None
    for s in range(200):                                             # min-degree with random ties, the best fill of 200
        p, dg, _ = eng.greedy(te.Rng(s))
        if best is None or int(dg.sum()) < best[0]:
            best = (int(dg.sum()), p.copy())
    rows.append(("mesh, min-degree", measure(eng, best[1])))
    rows.append(("mesh, min-degree, shortest", measure(eng, shortest(eng, best[1]))))
    for inst in C.OFFICIAL:                                          # the endpoint decompositions of the development runs
        e = te.Engine(C.instance_path(inst))
        doc = json.load(open(os.path.join(HERE, "comparison", inst, "na", "levels", "L180s.json")))
        dv = min(doc["decisionVector"], key=lambda v: v[-1])
        rows.append((inst, measure(e, shortest(e, np.asarray(dv[:-1], dtype=np.int32)))))
    for name, r in rows:
        print(f"{name:<28}" + "  ".join(f"{k}={v:,.4g}" if isinstance(v, float) else f"{k}={v:,}" for k, v in r.items()), flush=True)
    json.dump(dict(rows), open(os.path.join(HERE, "structure_trace.json"), "w"), indent=1)
    if "--tables" in sys.argv:
        write_table(rows, sys.argv[sys.argv.index("--tables") + 1])


if __name__ == "__main__":
    main()
