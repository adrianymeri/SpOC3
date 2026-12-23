#!/usr/bin/env python3
"""METHOD.md section 6.8: the frozen strictly local networks on the 163 graphs of the PACE 2017 exact track with fewer
than 500 vertices, against as many rollouts of the control. Needs the graphs (pace_small/: index.json with name, n, m,
treewidth, made from the PACE repository) and prints the table.

    python3 transfer.py <pace_small> <out>
"""
import collections
import contextlib
import io
import json
import os
import statistics as st
import sys

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path[:0] = [os.path.join(R, "campaign"), os.path.join(R, "thesis300")]
import zeroshot300 as z  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
z.instance_path = lambda name: f"{src}/{name}.gr"
os.makedirs(out, exist_ok=True)
rows = []
for name, n, m, tw in json.load(open(src + "/index.json")):
    p = f"{out}/{name}.json"
    if not os.path.exists(p):
        with contextlib.redirect_stdout(io.StringIO()):
            z.run(name, out)
    r = {k: v for k, v in json.load(open(p)).items() if k != "decisionVector"}
    rows.append({**r, "tw": tw, "n": n})
for tag in ("local", "control", "start"):
    d = [r[tag]["endpoint"] - r["tw"] for r in rows]
    print(f"{tag:<8} {rows[0][tag]['rollouts']} rollouts: endpoint = treewidth on {sum(x == 0 for x in d)} of {len(d)}, within 1 on "
          f"{sum(x <= 1 for x in d)}, mean gap {st.mean(d):.2f}, largest {max(d)}, median CPU {st.median(r[tag]['cpu_s'] for r in rows)} s")
bins = collections.OrderedDict([("treewidth up to 10", (0, 10)), ("11 to 30", (11, 30)), ("above 30", (31, 9999)), ("all", (0, 9999))])
for name, (a, b) in bins.items():
    v = [r for r in rows if a <= r["tw"] <= b]
    print(f"{name:<20} {len(v):>4} graphs: local better {sum(r['local']['score'] < r['control']['score'] for r in v)}, equal "
          f"{sum(r['local']['score'] == r['control']['score'] for r in v)}, worse {sum(r['local']['score'] > r['control']['score'] for r in v)}")
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", "transfer_pace_small.json"), "w"))
