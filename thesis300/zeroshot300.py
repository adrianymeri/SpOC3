#!/usr/bin/env python3
"""
zeroshot300.py -- phase Z: networks learned on one development graph each, frozen, decoded on new graphs.

No learning at all. Three frozen sets exist (thesis300/frozen/<family>.pkl, listed with their SHA-256 in SHA256SUMS):
the per-width specialists of one three-minute run of the strictly local configuration on small-graph, on medium-graph
and on large-graph, written on 23 December 2026. A network is its synaptic weights only: eight numbers, one per input
that a neuron measures from its own spikes. The thresholds a specialist learned belong to the vertices of its graph
and are left behind; specialists with the same weights are kept once. On a new graph three things are run, each read
by torso extraction with stars at every width, every ordering evaluated exactly and banked, and the archive's best 20
points stored as a submission in ESA's format:

    local     one rollout of every network of the set. No input shows the target width or anything computed from the
              whole graph, so a network has nothing but its eight weights to bring along
    control   as many rollouts of rules that learned nothing: min-fill and min-degree with random priorities, same
              decoder, same readout (the iterative greedy scheme of Kask et al. 2011)
    start     min-degree and min-fill once each

`local` against `control` is what the learning transfers.

    python3 thesis300/zeroshot300.py --export <family> <run_dir>     # write a frozen set (before the campaign)
    python3 thesis300/zeroshot300.py [--out DIR] <instance> [...]     # decode (test instances only after the unlock)
    python3 thesis300/zeroshot300.py --all                            # every test and PACE instance

Which sets are decoded: the set of the instance's family (small: S..., synth small, small-graph; medium: M...;
large: L...); on a PACE instance, and on any other graph, all three sets.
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
import gbs_engine as ge  # noqa: E402

FROZEN = os.path.join(HERE, "frozen")
SMALL = {"small-graph"} | {f"synth-{i}" for i in (1, 2, 3, 8, 9, 10, 11, 12, 13, 14)}
MEDIUM = {"medium-graph"} | {f"synth-{i}" for i in (4, 5, 15, 16, 17, 18, 19, 20, 21, 22)}
LARGE = {"large-graph"} | {f"synth-{i}" for i in (6, 7, 23, 24, 25, 26, 27, 28, 29, 30)}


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
    p = d["params"]
    if not all(x in p["mask"] for x in C.LOCAL):
        raise SystemExit(f"{run_dir}: not a run of the strictly local configuration")
    nets, seen = [], set()
    spec = d["method_state"]["spec"]
    for w in sorted(spec):
        pol = spec[w]["pol"] if isinstance(spec[w]["pol"], ge.Policy) else ge.Policy.from_state(spec[w]["pol"])
        key = tuple(np.round(pol.lw.astype(float), 6)) + (pol.ntrees,)
        if key not in seen:
            seen.add(key)
            nets.append(pol.state())
    os.makedirs(FROZEN, exist_ok=True)
    path = os.path.join(FROZEN, fam + ".pkl")
    meta = {"family": fam, "source_instance": d["instance"], "source_seed": d["seed"], "source_params": p,
            "source_budget_s": round(float(d["budget"]), 1), "source_score": d["best_score"], "specialists": len(spec), "networks": nets}
    with open(path, "wb") as f:
        pickle.dump(meta, f, protocol=4)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print(f"{path}: {len(nets)} networks from {len(spec)} specialists of {d['instance']} (seed {d['seed']}, {meta['source_budget_s']} CPU-s,"
          f" score {d['best_score']:,}), sha256 {h}")


WIDTHS = np.arange(te.MAX_TW + 1, dtype=np.int32)          # stars are read at every width: an ordering is worth it here


def bank(eng, dec, arch, perm, deg, kmax=16):
    arch.add_deg(perm, deg)
    cands, _ = dec.torsos(perm, deg, dec.arch_best(arch), kmax, WIDTHS)
    for q, w, t in cands:
        arch.eval_add(eng, q)


def decode_set(eng, dec, arch, nets):
    """One rollout of every network; returns how many."""
    for st in nets:
        pol = ge.Policy.from_state(st)
        assert pol.ns == dec.ns, "a frozen network has inputs this decoder does not have"
        perm, deg, bad = dec.decode(pol, 0, None)
        if bad >= 0:                                         # the cap was hit: bank what is valid of it
            arch.eval_add(eng, perm)
            continue
        bank(eng, dec, arch, perm, deg)
    return len(nets)


def greedy(dec, kind):
    p = ge.Policy(dec.ns, 3)
    if kind == "mindeg":
        p.lw[dec.ns] = -1.0
    else:
        p.lw[dec.ns + 8] = -1.0
        p.lw[dec.ns] = -0.01
    return p


# the control's rules in turn: rule, size of the random priority (the best noise levels of the development sweep)
CONTROL = [("minfill", 0.03), ("minfill", 1e-4), ("mindeg", 1e-4)]


def decode_control(eng, dec, arch, rollouts, seed=1):
    g = np.random.default_rng(seed)
    rules = [(greedy(dec, k), noise) for k, noise in CONTROL]
    for r in range(rollouts):
        pol, noise = rules[r % len(rules)]
        perm, deg, bad = dec.decode(pol, 0, (noise * g.random(eng.n)).astype(np.float32))
        if bad >= 0:
            arch.eval_add(eng, perm)
        else:
            bank(eng, dec, arch, perm, deg)


def rescore(eng, sub):
    """Independent re-score of a stored submission with the engine."""
    pts = []
    for x in sub:
        deg, first = eng.eval(np.array(x[:-1], dtype=np.int32), abort_cap=False)
        t = int(x[-1])
        w = int(deg[t:].max()) if t < eng.n else 0
        if (deg > te.MAX_TW).any():
            w = te.MAX_TW + 1
        pts.append((w, t))
    return -int(te.hv_points(pts, eng.n))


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
    if is_test(name) and not os.path.exists(os.path.join(C.STATE, C.UNLOCK)):
        raise SystemExit(f"{name} is a test instance and the test set is locked (thesis300/unlock_test.sh)")
    eng = te.Engine(instance_path(name))
    dec = ge.Decoder(eng, np.zeros((eng.n, 1), dtype=np.float32))       # nothing computed from the whole graph
    fam = family(name)
    sets = [fam] if fam else ["small", "medium", "large"]
    nets = []
    for s in sets:
        check_frozen(s)
        nets += pickle.load(open(os.path.join(FROZEN, s + ".pkl"), "rb"))["networks"]
    res, subs = {"instance": name, "family": fam, "sets": sets, "networks": len(nets)}, {}

    def reading(tag, fill):
        t0 = time.process_time()
        arch = te.Archive(eng.n)
        k = fill(arch)
        cpu = time.process_time() - t0
        sub = arch.decision_vectors(20)
        sc = rescore(eng, sub)
        if sc != arch.score():
            raise SystemExit(f"{name}/{tag}: the stored submission scores {sc}, the archive {arch.score()}")
        # the smallest width of a whole ordering found (t = 0), whether or not the best 20 points include it
        ends = [w for w, t in enumerate(arch.best_t_all()) if t == 0]
        res[tag] = {"score": sc, "endpoint": ends[0] if ends else None, "rollouts": k, "cpu_s": round(cpu, 3)}
        subs[tag] = sub

    reading("local", lambda a: decode_set(eng, dec, a, nets))
    reading("control", lambda a: (decode_control(eng, dec, a, len(nets)), len(nets))[1])

    def start(a):
        for kind in ("mindeg", "minfill"):
            perm, deg, bad = dec.decode(greedy(dec, kind), 0, None)
            if bad >= 0:
                a.eval_add(eng, perm)
            else:
                bank(eng, dec, a, perm, deg)
        return 2
    reading("start", start)
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, name + ".json.tmp")
    with open(tmp, "w") as f:
        json.dump({**res, "decisionVector": {k: v for k, v in subs.items() if k != "start"}}, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, os.path.join(out_dir, name + ".json"))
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
    names = (list(C.TEST_ORDER) + list(C.PACE) + list(C.HARD)) if a.all else a.instances
    for name in names:
        try:
            with open(os.path.join(a.out, name + ".json")) as f:
                json.load(f)
            continue                                  # resumable: a stored result is final
        except (OSError, ValueError):
            pass
        run(name, a.out)


if __name__ == "__main__":
    main()
