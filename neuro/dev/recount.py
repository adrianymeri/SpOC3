#!/usr/bin/env python3
"""
recount.py -- the outcomes of Addendum N counted a second time, from the table of scores, by a program that shares no code
with neuro/analyze_n.py (the registered analysis).

    python3 neuro/dev/recount.py [folder with levels.csv and compare.csv]      # default: neuro/addendum-results

Written on 30 December 2026, after the registration and after the runs. It decides nothing: the outcomes are those of the
registered program, and this one says whether an independent count gives the same. It needs scipy.
"""
import csv
import os
import statistics as st
import sys

from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "addendum-results")
LEVELS = (60, 180, 600)
GROUPS = ("dev", "S", "M", "L", "test", "pace", "hard")
PAIRS = (("na", "rgxs", "greater"), ("na", "spk", "two-sided"), ("na", "na-seq", "two-sided"), ("spk", "rgxs", "greater"))

rows = list(csv.DictReader(open(os.path.join(FOLDER, "levels.csv"))))
score = {(r["instance"], r["variant"], int(r["seed"]), int(r["level_s"])): int(r["score"]) for r in rows}
groups = {r["instance"]: r["group"].split("/") for r in rows}
print(f"{len(rows)} stored submissions; confirmed by the engine: {sum(r['engine_check'] == 'ok' for r in rows)}; "
      f"by esa_eval: {sum(r['esa_check'] == 'ok' for r in rows)}; "
      f"in doubt: {sum(r['engine_check'] != 'ok' or r['esa_check'] not in ('ok', '') for r in rows)}")

counted = {}
for level in LEVELS:
    tests = []
    for g in GROUPS:
        members = sorted(i for i in groups if g in groups[i])
        for a, b, side in PAIRS:
            x = [score[(i, a, 1, level)] for i in members]
            y = [score[(i, b, 1, level)] for i in members]
            better, worse = sum(p < q for p, q in zip(x, y)), sum(p > q for p, q in zip(x, y))
            lead = [(q - p) / abs(q) for p, q in zip(x, y)]
            p = binomtest(better, better + worse, 0.5, alternative=side).pvalue if better + worse else 1.0
            tests.append({"key": (level, g, a, b), "n": len(members), "count": (better, len(members) - better - worse, worse),
                          "p": p, "median": st.median(lead), "min": min(lead), "max": max(lead)})
    # Holm's correction over all comparisons of a level except the primary one, which is tested alone
    primary = next(t for t in tests if t["key"][1:] == ("test", "na", "rgxs"))
    primary["holm"] = primary["p"]
    rest = sorted((t for t in tests if t is not primary), key=lambda t: t["p"])
    running = 0.0
    for k, t in enumerate(rest):
        running = max(running, min(1.0, (len(rest) - k) * t["p"]))
        t["holm"] = running
    counted.update({t["key"]: t for t in tests})

registered = {(int(c["level_s"]), c["group"], c["a"], c["b"]): c
              for c in csv.DictReader(open(os.path.join(FOLDER, "compare.csv")))}
different = 0
for key, t in counted.items():
    c = registered[key]
    same = (int(c["a_better"]), int(c["tie"]), int(c["b_better"])) == t["count"] \
        and abs(float(c["p"]) - t["p"]) <= 1e-6 * t["p"] and abs(float(c["p_holm"]) - t["holm"]) <= 1e-6 * t["holm"] \
        and all(abs(float(c[f"{m}_lead"]) - t[m]) < 1e-12 for m in ("median", "min", "max"))
    different += not same
    if not same:
        print("DIFFERENT", key, t, c)
print(f"{len(counted)} comparisons counted again, {different} differ from the registered analysis "
      f"({len(registered)} in compare.csv)")

subset = [f"{f}{k:03d}" for f in "SML" for k in range(1, 11)]
spread, all_better = [], dict.fromkeys("SML", 0)
for i in subset:
    v = [score[(i, "na", s, 600)] for s in (1, 2, 3)]
    spread.append((max(v) - min(v)) / abs(v[0]))
    all_better[i[0]] += all(s < score[(i, "rgxs", 1, 600)] for s in v)
print(f"three seeds on {len(subset)} instances: median spread {100 * st.median(spread):.4f} %, every seed better than the "
      f"control on {sum(all_better.values())} {all_better}")
sys.exit(1 if different else 0)
