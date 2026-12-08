#!/usr/bin/env python3
"""The decoder's ablation switch (te_policy_set_mode), added 8 Dec 2026 for the OLA 2027 study.
Mode 0 is the campaign's adaptive decoder; mode 1 freezes the live inputs (a fixed sort of the initial
scores); mode 2 keeps only the current degree and its excess over the target live.
    python3 campaign/tests/test_decode_mode.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import structure                                    # noqa: E402
import torso_engine as te                           # noqa: E402
from methods.neuro import HIDDEN, min_degree_policy  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
fails = 0
for inst in ["small-graph", "medium-graph"]:
    eng = te.Engine(os.path.join(DATA, inst + ".gr"))
    stat = np.ascontiguousarray(structure.load(eng)["stat"][:, :6], dtype=np.float32)
    md = min_degree_policy(6).astype(np.float32)
    out = {}
    for mode in (0, 1, 2):
        assert te.policy_set_mode(mode) == mode
        perm, deg, bad = te.policy_decode(eng, stat, md, HIDDEN, 300, 64)
        assert sorted(perm.tolist()) == list(range(eng.n)) and bad == -1
        out[mode] = perm.copy()
    te.policy_set_mode(0)
    # min-degree weights read only the current degree: mode 2 must equal mode 0
    ok1 = np.array_equal(out[0], out[2])
    # mode 1 with the min-degree weights: a sort by original degree (the cap is not binding here)
    d0 = eng.deg0[out[1]]
    ok2 = bool(np.all(d0[:-1] <= d0[1:]))
    # random weights: the three modes give three different orderings
    g = np.random.default_rng(1)
    th = (min_degree_policy(6) + 0.3 * g.standard_normal(md.size)).astype(np.float32)
    perms = []
    for mode in (0, 1, 2):
        te.policy_set_mode(mode)
        perms.append(te.policy_decode(eng, stat, th, HIDDEN, 300, 64)[0].copy())
    te.policy_set_mode(0)
    ok3 = not np.array_equal(perms[0], perms[1]) and not np.array_equal(perms[0], perms[2])
    for name, ok in (("mode 2 = mode 0 for min-degree weights", ok1), ("mode 1 is a fixed sort", ok2),
                     ("modes differ for random weights", ok3)):
        print(f"{'ok  ' if ok else 'FAIL'} {inst}: {name}")
        fails += not ok
print("all passed" if not fails else f"{fails} failed")
sys.exit(1 if fails else 0)
