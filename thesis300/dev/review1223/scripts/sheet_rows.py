#!/usr/bin/env python3
"""The rows that the check of 23 December adds to the tabs Thesis300 and Thesis300 data, all read from the logs.

    python3 sheet_rows.py out.json
"""
import csv
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = os.path.dirname(os.path.dirname(HERE))
base, best16 = {}, {}
for r in csv.DictReader(open(os.path.join(DEV, "devtable_final.csv"))):
    base[r["instance"]], best16[r["instance"]] = int(r["spiketorso_180s"]), int(r["best9_16h"])
R = {}
for r in csv.DictReader(open(os.path.join(HERE, "..", "logs", "runs180.csv"))):
    R[(r["instance"], r["variant"])] = int(r["score"])
for r in csv.DictReader(open(os.path.join(DEV, "review1222", "logs", "runs180.csv"))):
    if r["variant"] == "rgx" and r["state"] == "complete":
        R[(r["instance"], "rgx")] = int(r["score"])
num = lambda i: 0 if "graph" in i else int(i.split("-")[1])
fam = lambda i: "small" if i == "small-graph" or num(i) in (1, 2, 3, *range(8, 15)) else \
    "medium" if i == "medium-graph" or num(i) in (4, 5, *range(15, 23)) else "large"
order = {"small": 0, "medium": 1, "large": 2}
insts = sorted({i for i, v in R if v == "slr3"}, key=lambda i: (order[fam(i)], num(i)))
half = lambda x: int(math.floor(x + 0.5))
f = lambda x: f"{x:,}"
d = lambda x: f"'{x:+,}" if x > 0 else f"{x:,}"


def fsum(fa, a, b):
    v = [b(i) - a(i) for i in insts if fam(i) == fa and a(i) is not None and b(i) is not None]
    m = st.median(v)
    return len(v), sum(x > 0 for x in v), d(half(m))


S = lambda i: R.get((i, "slr3"))
X = lambda i: R.get((i, "rgxstar"))
top = []
for fa in ("small", "medium", "large"):
    n, w, m = fsum(fa, S, lambda i: best16[i])
    _, w2, m2 = fsum(fa, S, lambda i: base[i])
    n3, w3, m3 = fsum(fa, S, X)
    n4, w4, m4 = fsum(fa, X, lambda i: best16[i])
    top.append([fa, n, w, m, w2, m2, n3, w3, m3, f"{w4} of {n4}"])
data = []
for k, i in enumerate(insts, 1):
    data.append([k, i, fam(i), f(base[i]), f(R[(i, "starrest")]) if (i, "starrest") in R else "", f(S(i)),
                 f(R[(i, "rgx")]) if (i, "rgx") in R else "", f(X(i)) if X(i) else "", f(best16[i]),
                 d(base[i] - S(i)), d(X(i) - S(i)) if X(i) else "", d(best16[i] - S(i))])
T = json.load(open(os.path.join(HERE, "..", "logs", "transfer_synth.json")))
tr = []
for fa in ("small", "medium", "large"):
    ks = [k for k in range(1, 31) if fam(f"synth-{k}") == fa]
    loc = {k: T[str(k)]["local"]["score"] for k in ks}
    con = {k: T[str(k)]["control"]["score"] for k in ks}
    tr.append([fa, T[str(ks[0])]["networks"], len(ks), sum(loc[k] < con[k] for k in ks), d(half(st.median(con[k] - loc[k] for k in ks))),
               sum(loc[k] < best16[f"synth-{k}"] for k in ks), sum(con[k] < best16[f"synth-{k}"] for k in ks),
               round(st.median(T[str(k)]["local"]["cpu_s"] for k in ks), 1)])
P = json.load(open(os.path.join(HERE, "..", "logs", "transfer_pace_small.json")))
pr = []
for name, a, b in (("Real graphs, treewidth up to 10", 0, 10), ("Real graphs, treewidth 11 to 30", 11, 30), ("Real graphs, treewidth above 30", 31, 9999)):
    v = [r for r in P if a <= r["tw"] <= b]
    pr.append([name, v[0]["networks"], len(v), sum(r["local"]["score"] < r["control"]["score"] for r in v),
               sum(r["local"]["score"] > r["control"]["score"] for r in v), sum(r["local"]["score"] == r["control"]["score"] for r in v)])
trows = []
for n, k in enumerate(sorted(range(1, 31), key=lambda k: (order[fam(f"synth-{k}")], k)), 1):
    x, i = T[str(k)], f"synth-{k}"
    trows.append([n, i, fam(i), x["networks"], f(x["local"]["score"]), f(x["control"]["score"]), f(best16[i]), f(base[i]),
                  d(x["control"]["score"] - x["local"]["score"]), d(best16[i] - x["local"]["score"]), round(x["local"]["cpu_s"], 1)])
json.dump({"top": top, "data": data, "transfer": tr, "pace": pr, "transfer_rows": trows}, open(sys.argv[1], "w"))
