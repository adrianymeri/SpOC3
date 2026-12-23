#!/usr/bin/env python3
"""Collect the three-minute comparison runs of 23 December 2026 (status.json of every finished run) into
logs/runs180.csv and print the tables of METHOD.md sections 6.3 and 6.4.

    python3 collect.py <root of the run folders: instance/tag.s1/...>
"""
import csv
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
D300 = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
TAGS = {"star": "with stars", "starrest": "with stars and restarts", "starlocalrest": "stars, restarts, strictly local inputs (first code)",
        "slr2": "stars, restarts, strictly local inputs", "slr3": "stars, restarts, strictly local, its own start",
        "pure": "the same without polishing", "rgxstar": "control with stars (rgxs)"}


def family(i):
    k = {"small-graph": 1, "medium-graph": 4, "large-graph": 6}.get(i) or int(i.split("-")[1])
    return "small" if k in (1, 2, 3, *range(8, 15)) else "medium" if k in (4, 5, *range(15, 23)) else "large"


def main():
    root = sys.argv[1]
    base = {r["instance"]: int(r["spiketorso_180s"]) for r in csv.DictReader(open(os.path.join(D300, "dev", "devtable_final.csv")))}
    best16 = {r["instance"]: int(r["best9_16h"]) for r in csv.DictReader(open(os.path.join(D300, "dev", "devtable_final.csv")))}
    rows = {}
    for inst in sorted(os.listdir(root)):
        d = os.path.join(root, inst)
        if inst not in base or not os.path.isdir(d):
            continue
        for run in sorted(os.listdir(d)):
            st = os.path.join(d, run, "status.json")
            if os.path.exists(st) and os.path.exists(os.path.join(d, run, "done")):
                s = json.load(open(st))
                rows[(inst, run.split(".")[0])] = (int(s["score"]), s["budget_s"], s["front"][-1][0], s["evaluations"])
    with open(os.path.join(HERE, "..", "logs", "runs180.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "family", "variant", "what", "score", "budget_s", "endpoint_width", "evaluations"])
        for (i, t), v in sorted(rows.items()):
            w.writerow([i, family(i), t, TAGS.get(t, t), *v])
    tags = [t for t in TAGS if any(k[1] == t for k in rows)]
    key = {"small": 0, "medium": 1, "large": 2}
    insts = sorted({i for i, _ in rows}, key=lambda i: (key[family(i)], 0 if "graph" in i else int(i.split("-")[1])))
    print("| Instance | Family | 21 November | " + " | ".join(TAGS[t] for t in tags) + " |")
    print("|---|---|---:|" + "---:|" * len(tags))
    for i in insts:
        print(f"| {i} | {family(i)} | {base[i]:,} | " + " | ".join(f"{base[i] - rows[(i, t)][0]:+,}" if (i, t) in rows else "" for t in tags) + " |")
    for t in tags:
        for fam in ("small", "medium", "large"):
            d = [base[i] - rows[(i, t)][0] for i in insts if family(i) == fam and (i, t) in rows]
            if d:
                print(f"{t:14} {fam:7} better than 21 November on {sum(x > 0 for x in d)} of {len(d)}, median {statistics.median(d):+,.0f}")
    for t in ("starrest", "slr2", "slr3"):
        for fam in ("small", "medium", "large"):
            d = [rows[(i, "rgxstar")][0] - rows[(i, t)][0] for i in insts if family(i) == fam and (i, t) in rows and (i, "rgxstar") in rows]
            if d:
                print(f"{t:9} against rgxs, {fam:7}: ahead on {sum(x > 0 for x in d)} of {len(d)}, median {statistics.median(d):+,.0f}")
    for fam in ("small", "medium", "large"):
        d = [best16[i] - rows[(i, "slr3")][0] for i in insts if family(i) == fam and (i, "slr3") in rows]
        if d:
            print(f"slr3 against the best of nine at 16 h, {fam}: ahead on {sum(x > 0 for x in d)} of {len(d)}, median {statistics.median(d):+,.0f}")


if __name__ == "__main__":
    main()
