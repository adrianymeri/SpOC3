#!/usr/bin/env python3
"""
test_analysis.py -- the frozen analysis (analyze300.py) on invented scores with a known answer: the counts, the sign
test, Holm's correction, and what happens when cuda-torso stands at a lower level or has no level at all.

    python3 thesis300/tests/test_analysis.py
"""
import contextlib
import io
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import analyze300 as Z  # noqa: E402
import config300 as C  # noqa: E402

bad = 0


def check(what, ok):
    global bad
    bad += not ok
    print(f"  {'[ok]  ' if ok else 'FAILED'} {what}")


def fill(win, tie, no_gpu=0, low_gpu=0, seed=1):
    """Scores of every method: SpikeTorso the only best on `win` test instances, tied for best on `tie`, behind on the rest."""
    rng = random.Random(seed)
    for x in (Z.BY, Z.OUT, Z.DATA, Z.TESTS):
        x.clear()
    order = rng.sample(C.TEST, len(C.TEST))
    for i in C.TEST + C.PACE + C.HARD:
        for m in C.TABLE_METHODS:
            if C.VARIANT[m].get("gpu") and (i, m) not in Z.GPU_KEYS:
                continue
            s = -1_000_000 - rng.randrange(100)
            if m == C.PROPOSED:
                k = order.index(i) if i in C.TEST else 0
                s = -1_000_500 if k < win else -1_000_300 if k < win + tie else -999_000
            elif m == "hc":
                s = -1_000_300
            lv = C.GPU_LEVELS_H if C.VARIANT[m].get("gpu") else C.LEVELS_H
            Z.BY[(i, m)] = {"levels": {h: {"score": s} for h in lv}}
    gone = rng.sample(C.TEST, no_gpu + low_gpu)
    for i in gone[:no_gpu]:
        Z.BY[(i, C.GPU_METHOD)]["levels"].clear()
    for i in gone[no_gpu:]:
        del Z.BY[(i, C.GPU_METHOD)]["levels"][4]


def run(h=4, over=False, insts=None):
    Z.OVER = over
    with contextlib.redirect_stdout(io.StringIO()) as f:
        Z.main_comparison("TEST SET", insts or C.TEST, h, "test", primary=h == 4)
    return (Z.DATA.get("test") or {}).get(f"{h:g}"), f.getvalue()


fill(250, 20)
r, _ = run()
a = r["all"]
check("counts: better 250, equal 20, worse 30", (a["better"], a["equal"], a["worse"], a["n"]) == (250, 20, 30, 300))
check("sign test: P(X >= 250) for 280 coin tosses", math.isclose(a["p_sign"], sum(math.comb(280, k) for k in range(250, 281)) / 2 ** 280))
check("the three families add up", all(sum(r[f][k] for f in C.FAMILIES) == a[k] for k in ("better", "equal", "worse")))
check("a tie shares the best rank", a["mean_rank"]["hc"] < 2 and a["mean_rank"][C.PROPOSED] < 2)
check("the primary test is in no family of tests", all(t[0] != "TEST SET, 4 h, all" for t in Z.TESTS["secondary"]) and len(Z.TESTS["secondary"]) == 3)
fill(250, 20, low_gpu=40)
r, txt = run()
check("cuda-torso at a lower level stands in, and is reported", "lower level on 40 instances" in txt and r["all"]["n"] == 300
      and r["all methods at the level"]["n"] == 260)
fill(250, 20, no_gpu=25)
r, txt = run()
check("cuda-torso without a level: incomplete while the campaign runs", r is None and "275 of 300 instances complete" in txt)
r, txt = run(over=True)
check("... and left out there once it is over", r["all"]["n"] == 300 and "left out, on 25 instances" in txt and r["all methods at the level"]["n"] == 275)
fill(250, 20)
r, txt = run(h=8)
check("no 8-hour level of cuda-torso is expected", r["all"]["n"] == 300 and C.GPU_METHOD not in r["all"]["mean_rank"])
del Z.BY[(C.TEST[7], "ne1")]["levels"][4]
r, txt = run(over=True)
check("a missing level of a CPU method: not tested", "299 of 300" in txt and "incomplete" in txt)
rows = [["a", 0.01, None], ["b", 0.04, None], ["c", 0.03, None]]
Z.holm(rows)
check("Holm's correction", [round(x[2], 10) for x in rows] == [0.03, 0.06, 0.06])
print(f"\n{bad} failures")
sys.exit(1 if bad else 0)
