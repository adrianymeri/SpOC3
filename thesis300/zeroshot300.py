#!/usr/bin/env python3
"""
zeroshot300.py -- phase Z: networks learned on development instances, frozen, decoded on new ones.

No learning at all: for every network of a frozen set (thesis300/frozen/<family>.pkl, written before
the test set was unlocked and listed with its SHA-256 in PROTOCOL.md), one rollout per target width,
every ordering evaluated exactly and banked, and every torso its decomposition holds written out,
evaluated exactly and banked (torso extraction, the method's readout). The submission is the
archive's best 20 points, stored in ESA's format and scored by the engine; each rollout costs what
one decode costs on a chip. The start (min-degree and min-fill as networks, banked the same way) is
recorded beside it, so the table separates what the frozen learning adds from what the readout and
the classical rules already give.

    python3 thesis300/zeroshot300.py --export <family> <run_dir>     # write a frozen set (before the unlock)
    python3 thesis300/zeroshot300.py [--out DIR] <instance> [...]     # decode (test instances only after the unlock)

Which sets are decoded: the set of the instance's family (small: S..., synth small, small-graph;
medium: M...; large: L...); on a PACE instance, and on any other instance, all three sets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "campaign"))
import numpy as np  # noqa: E402
import torso_engine as te  # noqa: E402
import structure  # noqa: E402
import gbs_engine as ge  # noqa: E402

FROZEN = os.path.join(HERE, "frozen")
SMALL = {"small-graph"} | {f"synth-{i}" for i in (1, 2, 3, 8, 9, 10, 11, 12, 13, 14)}
MEDIUM = {"medium-graph"} | {f"synth-{i}" for i in (4, 5, 15, 16, 17, 18, 19, 20, 21, 22)}
LARGE = {"large-graph"} | {f"synth-{i}" for i in (6, 7, 23, 24, 25, 26, 27, 28, 29, 30)}
TARGETS_CLIQUE = [0, 10, 50, 100, 200, 300, 400, 499]
TARGETS_PLAIN = [0, 10]


def family(name):
    if name in SMALL or (name[:1] == "S" and name[1:].isdigit()):
        return "small"
    if name in MEDIUM or (name[:1] == "M" and name[1:].isdigit()):
        return "medium"
    if name in LARGE or (name[:1] == "L" and name[1:].isdigit()):
        return "large"
    return None


sys.path.insert(0, HERE)
import config300 as C  # noqa: E402


def is_test(name):
    return name in C._TEST_SET or name in getattr(C, "PACE", ())


def instance_path(name):
    return C.instance_path(name) if hasattr(C, "instance_path") else os.path.join(ROOT, "data", name + ".gr")


def export(fam, run_dir):
    d = pickle.load(open(os.path.join(run_dir, "ckpt.pkl"), "rb"))
    nets = []
    for w in sorted(d["method_state"]["spec"]):
        sp = d["method_state"]["spec"][w]
        pol = sp["pol"] if isinstance(sp["pol"], ge.Policy) else ge.Policy.from_state(sp["pol"])
        nets.append(pol.state())
    os.makedirs(FROZEN, exist_ok=True)
    path = os.path.join(FROZEN, fam + ".pkl")
    meta = {"family": fam, "source_instance": d["instance"], "source_seed": d["seed"],
            "source_budget_s": round(float(d["budget"]), 1), "source_score": d["best_score"], "networks": nets}
    with open(path, "wb") as f:
        pickle.dump(meta, f, protocol=4)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print(f"{path}: {len(nets)} networks from {d['instance']} (seed {d['seed']}, {meta['source_budget_s']} CPU-s,"
          f" score {d['best_score']:,}), sha256 {h}")


def bank(eng, dec, arch, perm, deg, kmax=16):
    arch.add_deg(perm, deg)
    cands, _ = dec.torsos(perm, deg, dec.arch_best(arch), kmax)
    for q, w, t in cands:
        arch.eval_add(eng, q)


def decode_set(eng, dec, arch, nets, targets):
    k = 0
    for st in nets:
        pol = ge.Policy.from_state(st)
        for tg in targets:
            perm, deg, bad = dec.decode(pol, tg, None)
            k += 1
            if bad >= 0:                                 # the cap was hit: bank what is valid of it
                arch.eval_add(eng, perm)
                continue
            bank(eng, dec, arch, perm, deg)
    return k


def check_frozen(s):
    """The frozen files are part of the protocol: refuse one whose SHA-256 is not the one in SHA256SUMS."""
    sums = os.path.join(FROZEN, "SHA256SUMS")
    if not os.path.exists(sums):
        raise SystemExit(f"{sums} is missing: the frozen networks have no recorded hashes")
    want = {}
    for line in open(sums):
        h, f = line.split()
        want[f.lstrip("*")] = h
    got = hashlib.sha256(open(os.path.join(FROZEN, s + ".pkl"), "rb").read()).hexdigest()
    if want.get(s + ".pkl") != got:
        raise SystemExit(f"frozen/{s}.pkl has SHA-256 {got}, SHA256SUMS records {want.get(s + '.pkl')}")


def run(name, out_dir):
    if is_test(name) and not os.path.exists(os.path.join(HERE, "state", "TEST_UNLOCKED")):
        raise SystemExit(f"{name} is a test instance and the test set is locked (thesis300/unlock_test.sh)")
    eng = te.Engine(instance_path(name))
    S = structure.load(eng)
    dec = ge.Decoder(eng, np.ascontiguousarray(S["stat"][:, :12]), S["twin"], S["clique"])
    has_cliques = S["clique"] is not None and (S["clique"] >= 0).any()
    targets = TARGETS_CLIQUE if has_cliques else TARGETS_PLAIN
    fam = family(name)
    sets = [fam] if fam else ["small", "medium", "large"]
    t0 = time.process_time()
    arch = te.Archive(eng.n)
    rollouts = 0
    used = []
    for s in sets:
        check_frozen(s)
        meta = pickle.load(open(os.path.join(FROZEN, s + ".pkl"), "rb"))
        rollouts += decode_set(eng, dec, arch, meta["networks"], targets)
        used.append(s)
    cpu = time.process_time() - t0
    # the start, banked the same way (min-degree and min-fill as networks)
    t1 = time.process_time()
    a0 = te.Archive(eng.n)
    for kind in ("mindeg", "minfill"):
        p = ge.Policy(dec.ns, 3)
        if kind == "mindeg":
            p.lw[dec.ns] = -1.0
        else:
            p.lw[dec.ns + 8] = -1.0
            p.lw[dec.ns] = -0.01
        perm, deg, bad = dec.decode(p, 0, None)
        if bad >= 0:
            a0.eval_add(eng, perm)
        else:
            bank(eng, dec, a0, perm, deg)
    cpu0 = time.process_time() - t1
    sub = arch.decision_vectors(20)
    # independent re-score of the stored submission with the engine
    pts = []
    for x in sub:
        deg, first = eng.eval(np.array(x[:-1], dtype=np.int32), abort_cap=False)
        t = int(x[-1])
        w = int(deg[t:].max()) if t < eng.n else 0
        if (deg > te.MAX_TW).any():
            w = te.MAX_TW + 1
        pts.append((w, t))
    hv = te.hv_points(pts, eng.n) if hasattr(te, "hv_points") else None
    res = {"instance": name, "family": fam, "sets": used, "rollouts": rollouts, "cpu_s": round(cpu, 2),
           "score": arch.score(), "rescored": None if hv is None else -int(hv),
           "start_score": a0.score(), "start_cpu_s": round(cpu0, 2)}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump({**res, "decisionVector": sub}, f)
    print(json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", nargs=2, metavar=("FAMILY", "RUN_DIR"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "zeroshot"))
    ap.add_argument("--all", action="store_true", help="every test and PACE instance (phase Z, after the unlock)")
    ap.add_argument("instances", nargs="*")
    a = ap.parse_args()
    if a.export:
        export(*a.export)
        return
    names = (list(C.TEST_ORDER) + list(C.PACE)) if a.all else a.instances
    for name in names:
        if os.path.exists(os.path.join(a.out, name + ".json")):
            continue                                  # resumable: a stored result is final
        run(name, a.out)


if __name__ == "__main__":
    main()
