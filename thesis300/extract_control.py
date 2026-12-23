#!/usr/bin/env python3
"""
extract_control.py -- what the stored submissions of every method are worth when they are read by
torso extraction.

The thesis method reads the whole tree decomposition of every ordering it evaluates (torso
extraction, campaign/engine/gbs_engine.c); the earlier methods read an ordering only at its end, as
the score does. This script is a control for that difference. For every stored level submission
(runs/<instance>/<variant>/levels/L<h>h.json) it takes the orderings in the file, reads each by the
extraction, evaluates the orderings the extraction writes out with the campaign engine, and repeats on
the new archive's orderings until nothing improves (at most ROUNDS rounds). The archive's best 20
points are the submission "with extraction".

It is a lower bound on what the readout would give those methods: it sees the at most 20 orderings a
method submitted, not the millions it evaluated. The control inside the search is the pair of
variants ne1x / ne2x (campaign/methods/readout.py).

Output
    results/control.csv        instance, family, variant, level_h, stored score, score with extraction
    runs/<instance>/<variant>/levels/L<h>h.x.json   the submission with extraction, every ordering of it
                                                   evaluated by the campaign engine

    python3 thesis300/extract_control.py [--variants ne1,ne2,...] [--levels 1,8] [--instances S001,...]

Nothing here starts or changes a run. It reads stored submissions only, so it obeys the same lock as
the campaign: test-set submissions exist only after the unlock.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "campaign"))

import numpy as np  # noqa: E402

import config300 as C  # noqa: E402
import gbs_engine as ge  # noqa: E402
import torso_engine as te  # noqa: E402

ROUNDS = 5
PER_ORDERING = 16
# the readout of the frozen configuration: with stars of parts, at every width, if that one reads them
WIDTHS = np.arange(te.MAX_TW + 1, dtype=np.int32) if C.SPK.get("star") else None


def with_extraction(eng, dec, best):
    """(stored score by the engine, score with extraction, the new submission's decision vectors)."""
    n = eng.n
    arch = te.Archive(n)
    perms = []
    for dv in best.get("decisionVector", []):
        p = np.asarray(dv[:-1], dtype=np.int32)
        if len(p) != n or not eng.is_perm(p):
            return None
        arch.eval_add(eng, p)
        perms.append(p)
    stored = arch.score()
    seen = set()
    for _ in range(ROUNDS):
        before = arch.score()
        pw, _ = arch.pareto()
        pool = perms + [arch.get_perm(int(w)) for w in pw]
        for p in pool:
            if p is None:
                continue
            key = p.tobytes()
            if key in seen:
                continue
            seen.add(key)
            deg, first = eng.eval(p, abort_cap=False)
            if first >= 0:
                continue
            cands, _ = dec.torsos(p, deg, dec.arch_best(arch), PER_ORDERING, WIDTHS)
            for q, w, t in cands:
                arch.eval_add(eng, q)
        if arch.score() == before:
            break
    return stored, arch.score(), arch.decision_vectors()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="")
    ap.add_argument("--levels", default="")
    ap.add_argument("--instances", default="")
    ap.add_argument("--no-table", action="store_true", help="store the submissions only (several processes, finish300.sh)")
    a = ap.parse_args()
    variants = [v for v in a.variants.split(",") if v] or list(C.TABLE_METHODS)
    levels = [float(x) for x in a.levels.split(",") if x] or None
    only = set(x for x in a.instances.split(",") if x)
    rows = []
    for inst in C.INSTANCES:
        if only and inst not in only:
            continue
        eng = dec = None
        for variant in variants:
            ldir = os.path.join(C.run_dir(inst, variant), "levels")
            if not os.path.isdir(ldir):
                continue
            for name in sorted(os.listdir(ldir)):
                if not (name.startswith("L") and name.endswith("h.json")):
                    continue
                h = float(name[1:-6])
                if levels and h not in levels:
                    continue
                out_path = os.path.join(ldir, name[:-5] + ".x.json")
                src = os.path.join(ldir, name)
                if os.path.exists(out_path) and os.path.getmtime(out_path) >= os.path.getmtime(src):
                    done = json.load(open(out_path))
                    rows.append([inst, C.FAMILY.get(inst, ""), variant, f"{h:g}", done["stored_score"], done["score"]])
                    continue
                if eng is None:
                    eng = te.Engine(C.instance_path(inst))
                    dec = ge.Decoder(eng, np.zeros((eng.n, 1), dtype=np.float32))
                best = json.load(open(src))
                res = with_extraction(eng, dec, best)
                if res is None:
                    continue
                stored, score, dvs = res
                sub = {"score": int(score), "stored_score": int(stored), "source": name, "decisionVector": dvs,
                       "note": "the stored submission read by torso extraction (thesis300/extract_control.py)"}
                tmp = out_path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(sub, f)
                os.replace(tmp, out_path)
                rows.append([inst, C.FAMILY.get(inst, ""), variant, f"{h:g}", int(stored), int(score)])
    if a.no_table:
        print(f"{len(rows)} submissions read: {a.instances}")
        return
    os.makedirs(C.RESULTS, exist_ok=True)
    path = os.path.join(C.RESULTS, "control.csv")
    with open(path + ".tmp", "w") as f:
        f.write("instance,family,variant,level_h,stored,with_extraction\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")
    os.replace(path + ".tmp", path)
    print(f"{len(rows)} submissions read; {path}")


if __name__ == "__main__":
    main()
