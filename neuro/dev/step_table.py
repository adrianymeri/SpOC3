#!/usr/bin/env python3
"""
step_table.py -- the choice of the step of the adaptive threshold (ADDENDUM-N.md, section 3.5).

Reads the level files of the selection runs (na at 120 CPU-seconds, nine development instances, seeds 1 and 2, three steps),
writes neuro/dev/step_sweep.csv and prints the choice and the Markdown table of the addendum.

    python3 neuro/dev/step_table.py --collect <sweep folder>      # copy the level files into neuro/dev/step_sweep/
    python3 neuro/dev/step_table.py                                # from the copied files

Rule (fixed before the first of these runs): the lowest mean rank of the score over the 18 pairs of instance and seed; ties go
to the larger step, which takes fewer time steps.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(HERE, "step_sweep")
STEPS = [508, 254, 127]                       # units of the potential: 508 = one synapse at the largest weight
NAME = {508: "one synapse", 254: "a half", 127: "a quarter"}
INSTANCES = ["synth-1", "synth-2", "synth-3", "synth-4", "synth-5", "synth-15", "synth-6", "synth-7", "synth-23"]
SEEDS = [1, 2]


def collect(src):
    for f in sorted(glob.glob(os.path.join(src, "*", "s*@*", "levels", "L120s.json"))):
        inst, tag = f.split(os.sep)[-4], f.split(os.sep)[-3]
        d = json.load(open(f))
        keep = {k: d.get(k) for k in ("problem", "score", "budget_s", "evaluations", "level_s", "variant", "seed", "front", "extra")}
        os.makedirs(os.path.join(STORE, inst), exist_ok=True)
        with open(os.path.join(STORE, inst, tag + ".json"), "w") as g:
            json.dump(keep, g)


def main():
    if "--collect" in sys.argv:
        collect(sys.argv[sys.argv.index("--collect") + 1])
    data = {}
    for f in glob.glob(os.path.join(STORE, "*", "s*@*.json")):
        s, k = os.path.basename(f)[1:-5].split("@")
        data[(f.split(os.sep)[-2], int(k), int(s))] = json.load(open(f))
    ranks, rows, factor = {s: [] for s in STEPS}, [], {s: [] for s in STEPS}
    for i in INSTANCES:
        for k in SEEDS:
            got = {s: data[(i, k, s)] for s in STEPS if (i, k, s) in data}
            if len(got) < len(STEPS):
                print(f"missing: {i} seed {k}: have {sorted(got)}")
                continue
            sc = {s: got[s]["score"] for s in STEPS}
            for s in STEPS:
                ranks[s].append(1 + sum(x < sc[s] for x in sc.values()) + 0.5 * (sum(x == sc[s] for x in sc.values()) - 1))
                factor[s].append(got[s]["extra"]["time_steps_together"])
            rows.append([i, k] + [x for s in STEPS for x in (sc[s], got[s]["extra"]["rounds_per_rollout"],
                                                            got[s]["extra"]["time_steps_together"])])
    with open(os.path.join(HERE, "step_sweep.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "seed"] + [f"{x}, step {NAME[s]}" for s in STEPS for x in ("score", "rounds", "time steps")])
        w.writerows(rows)
    print("| Instance | seed | one synapse | a half | a quarter |\n|---|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | " + " | ".join(f"{r[2 + 3 * j]:,} ({r[4 + 3 * j]:,.0f})" for j in range(3)) + " |")
    mean = {s: sum(ranks[s]) / len(ranks[s]) for s in STEPS if ranks[s]}
    out = os.path.join(HERE, "comparison_results", "tables")                    # the thesis's table
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "d_step.tex"), "w") as f:
        f.write("% written by neuro/dev/step_table.py; do not edit\n\\begin{tabular}{lrrrr}\n\\toprule\n"
                "Instance & Seed & Step of one synapse & Half a synapse & A quarter \\\\\n\\midrule\n")
        for r in rows:
            f.write(f"{r[0]} & {r[1]} & " + " & ".join(f"{r[2 + 3 * j]:,} ({r[4 + 3 * j]:,.0f})" for j in range(3)) + " \\\\\n")
        f.write("\\midrule\nMean rank & & " + " & ".join(f"{mean[s]:.2f}" for s in STEPS) + " \\\\\n\\bottomrule\n\\end{tabular}\n")
    print("\nmean rank: " + ", ".join(f"{NAME[s]} {mean[s]:.2f} (best on {sum(r == 1 for r in ranks[s])})" for s in STEPS))
    best = min(STEPS, key=lambda s: (round(mean[s], 9), -s))
    print(f"choice: {NAME[best]} (step {best}, jump {16 * 508 // best})")


if __name__ == "__main__":
    main()
