#!/usr/bin/env python3
"""The table and the counts of METHOD.md section 6.11, from logs/runs180.csv (written by collect.py), the control's runs of
22 December (../review1222/logs/runs180.csv) and the development table of 21 November (../devtable_final.csv)."""
import csv
import math
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = os.path.dirname(os.path.dirname(HERE))
base, best16 = {}, {}
for r in csv.DictReader(open(os.path.join(DEV, "devtable_final.csv"))):
    base[r["instance"]], best16[r["instance"]] = int(r["spiketorso_180s"]), int(r["best9_16h"])
R = {}
for r in csv.DictReader(open(os.path.join(DEV, "review1223", "logs", "runs180.csv"))):
    R[(r["instance"], r["variant"])] = int(r["score"])
for r in csv.DictReader(open(os.path.join(DEV, "review1222", "logs", "runs180.csv"))):
    if r["variant"] == "rgx" and r["state"] == "complete":
        R[(r["instance"], "rgx")] = int(r["score"])
num = lambda i: {"small-graph": 0, "medium-graph": 3.5, "large-graph": 5.5}.get(i) if "graph" in i else int(i.split("-")[1])
fam = lambda i: "small" if i in ("small-graph",) or num(i) in (1, 2, 3, *range(8, 15)) else \
    "medium" if i == "medium-graph" or num(i) in (4, 5, *range(15, 23)) else "large"
order = {"small": 0, "medium": 1, "large": 2}
insts = sorted({i for i, v in R if v in ("slr3", "rgxstar", "starrest")}, key=lambda i: (order[fam(i)], "graph" not in i, num(i)))
cols = [("starrest", "with stars and restarts"), ("slr3", "strictly local, with stars and restarts"), ("rgx", "control `rgx`"),
        ("rgxstar", "control with stars, `rgxs`")]
print("| Instance | Family | 21 November | " + " | ".join(c for _, c in cols) + " |\n|---|---|---:|" + "---:|" * len(cols))
for i in insts:
    print(f"| {i} | {fam(i)} | {base[i]:,} | " + " | ".join(f"{base[i] - R[(i, v)]:+,}" if (i, v) in R else "" for v, _ in cols) + " |")
print()


def line(what, a, b):
    out = []
    for f in ("small", "medium", "large"):
        d = [b(i) - a(i) for i in insts if fam(i) == f and a(i) is not None and b(i) is not None]
        if d:
            out.append(f"{f} {sum(x > 0 for x in d)} of {len(d)}, median {math.floor(st.median(d) + 0.5):+,}")
    print(f"{what}: " + "; ".join(out))


g = lambda v: (lambda i: R.get((i, v)))
B = lambda i: base[i]
line("strictly local better than 21 November", g("slr3"), B)
line("stars and restarts better than 21 November", g("starrest"), B)
line("control with stars better than the control without", g("rgxstar"), g("rgx"))
line("21 November ahead of the control with stars", B, g("rgxstar"))
line("stars and restarts ahead of the control with stars", g("starrest"), g("rgxstar"))
line("strictly local ahead of the control with stars", g("slr3"), g("rgxstar"))
line("strictly local ahead of the best of nine at 16 h", g("slr3"), lambda i: best16[i])
line("control with stars ahead of the best of nine at 16 h", g("rgxstar"), lambda i: best16[i])
