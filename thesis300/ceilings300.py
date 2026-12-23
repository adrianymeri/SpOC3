#!/usr/bin/env python3
"""Certified per-width ceilings for the test and PACE instances (PROTOCOL.md, section 6, "Certified ceilings").

Runs bound_width.py's bound on every instance once, after the unlock, and writes results/ceilings.json (ceiling,
treewidth bound, per-width bounds) and results/ceilings_cert/<instance>.json (every clique and inseparable set).
It reads only the graphs; no method runs. Before the unlock it accepts development instances only.

    python3 thesis300/ceilings300.py --all          # the 300 and the PACE family
    python3 thesis300/ceilings300.py synth-4 ...    # named instances
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import config300 as C  # noqa: E402
from bound_width import per_width_bound, ceiling  # noqa: E402
from torso import Graph  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instances", nargs="*")
    ap.add_argument("--all", action="store_true", help="every test and PACE instance")
    ap.add_argument("--out", default=os.path.join(C.RESULTS))
    a = ap.parse_args()
    names = (list(C.TEST_ORDER) + list(C.PACE) + list(C.HARD)) if a.all else a.instances
    unlocked = os.path.exists(os.path.join(C.STATE, C.UNLOCK))
    if not unlocked and any(n in C._TEST_SET for n in names):
        raise SystemExit("the test set is locked (thesis300/unlock_test.sh): ceilings of test instances come after the unlock")
    os.makedirs(os.path.join(a.out, "ceilings_cert"), exist_ok=True)
    path = os.path.join(a.out, "ceilings.json")
    try:
        with open(path) as f:
            done = json.load(f)                         # resumable: a stored ceiling is final
    except (OSError, ValueError):
        done = {}
    for name in names:
        if name in done:
            continue
        t0 = time.process_time()
        g = Graph.load(C.instance_path(name))
        L, lb, src, packings = per_width_bound(g)
        c = ceiling(g.n, lb)
        done[name] = {"n": g.n, "L": L, "ceiling": -int(c), "lb": lb, "source": src,
                      "cpu_s": round(time.process_time() - t0, 1)}
        cert = {str(s): {"cliques": cl, "rest_degeneracy": d} for s, v in packings.items() if s != "linked"
                for (cl, d) in [v]}
        cert["linked"] = {str(k): sets for k, sets in packings.get("linked", {}).items()}
        with open(os.path.join(a.out, "ceilings_cert", name + ".json"), "w") as f:
            json.dump(cert, f)
        with open(path + ".tmp", "w") as f:
            json.dump(done, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(path + ".tmp", path)
        print(f"{name:<12} n={g.n:5d} L={L:4d} ceiling {-int(c):>13,}  ({done[name]['cpu_s']} CPU-s)", flush=True)


if __name__ == "__main__":
    main()
