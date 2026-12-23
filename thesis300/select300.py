#!/usr/bin/env python3
"""
select300.py -- the only decision of the campaign, taken by a rule: which configuration of the thesis method,
and which learning control, go to the test set.

The rule (PROTOCOL.md, section 8; written before any of these runs was started). Phase A ran every candidate
configuration (config300.CANDIDATES) and both learning controls (config300.CONTROLS) on the 33 development
instances. At the 2-hour level the candidates are ranked on every instance by the score of their stored
submission (the mean of the tied ranks on a tie; a run without a valid ordering ranks last), and the candidate
with the lowest mean rank over the instances is the configuration frozen for the test set. An exact tie goes to
the candidate listed first (the simpler one). The control is chosen in the same way between its two versions.

Every score is recomputed from the stored submission by the campaign's engine, and the engine's number counts; if a
submission claims another one, or its file is unreadable, that is noted in the result. Nothing here looks at a test
instance. The result is written once, to state/selection.json, and never overwritten.

    python3 thesis300/select300.py            decide (the supervisor runs this when phase A is complete)
    python3 thesis300/select300.py --show     print the table for the levels reached so far, decide nothing
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aggregate300 as A  # noqa: E402
import config300 as C  # noqa: E402


NOTES = []                              # whatever was not as it should be, for the record


def level_score(inst, variant, h, gave_up):
    """The score of a run's stored submission at level h, recomputed by the engine; 0 if it has no valid ordering;
    None if the run has not reached the level. A run that was given up counts with its last submission."""
    rd, name, L = C.run_dir(inst, variant), f"{inst}/{variant}", h * 3600.0
    best = A.read_json(os.path.join(rd, "levels", A.level_name(h)))
    if best is None:                        # not stored, or unreadable
        b = float((A.read_json(os.path.join(rd, "status.json")) or {}).get("budget_s", 0.0))
        if b < L - A.EPS and name not in gave_up:
            return None                     # not there yet
        if b > L + A.level_tol(L):          # the run has gone on: the score it logged when it stopped at the level
            sc = A.logged_score_at(A.read_anytime(os.path.join(rd, "anytime.csv")), A.slice_ends(os.path.join(rd, "log.txt")), L)
            if sc is not None:
                NOTES.append(f"{name}: no readable submission stored at {h:g} h; the score logged there counts")
            return sc
        # the run stands at the level, or was given up below it: its last submission stands
        best = A.read_json(os.path.join(rd, "best.json"))
        NOTES.append(f"{name}: no readable submission stored at {h:g} h; its last one counts")
        if best is None:
            return 0
    if not best.get("decisionVector"):
        return 0
    got = A.engine_score(inst, best)
    if got != best.get("score"):
        NOTES.append(f"{name}: the submission claims {best.get('score')}, the engine scores it {got}")
    return got or 0


def mean_ranks(scores, names):
    """{name: mean rank over the instances}; lower scores rank first, 0 (nothing valid) last, ties share their mean rank."""
    ranks = {v: [] for v in names}
    for row in scores.values():
        for v in names:
            less = sum(1 for u in names if row[u] < row[v])
            same = sum(1 for u in names if row[u] == row[v])
            ranks[v].append(less + (same + 1) / 2)
    return {v: sum(r) / len(r) for v, r in ranks.items()}


def table(names, h, gave_up):
    out = {}
    for inst in C.DEV:
        row = {v: level_score(inst, v, h, gave_up) for v in names}
        if all(x is not None for x in row.values()):
            out[inst] = row
    return out


def describe(scores, names, base):
    """Per name: mean rank, and wins and median relative difference against `base`, per family."""
    mr = mean_ranks(scores, names)
    out = {}
    for v in names:
        d = {"mean_rank": round(mr[v], 4)}
        for fam in ["all"] + C.FAMILIES:
            rows = [r for i, r in scores.items() if fam == "all" or C.FAMILY[i] == fam]
            if not rows:
                continue
            diff = [(r[base] - r[v]) / abs(r[base]) if r[base] else 0.0 for r in rows]
            d[fam] = {"better": sum(1 for x in diff if x > 0), "equal": sum(1 for x in diff if x == 0),
                      "worse": sum(1 for x in diff if x < 0), "median_relative_difference": statistics.median(diff)}
        out[v] = d
    return out


def show(title, desc, names, base):
    print(title)
    print(f"  {'':<62}{'mean rank':>10}   better / equal / worse than {base}, median difference small / medium / large")
    for v in sorted(names, key=lambda x: desc[x]["mean_rank"]):
        d = desc[v]
        fam = " / ".join(f"{100 * d[f]['median_relative_difference']:+.4f}%" if f in d else "-" for f in C.FAMILIES)
        print(f"  {C.LABEL[v]:<62}{d['mean_rank']:>10.3f}   {d['all']['better']:>3} / {d['all']['equal']:>2} / {d['all']['worse']:>2}   {fam}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true", help="print the tables for what is complete, write nothing")
    a = ap.parse_args()
    path = os.path.join(C.STATE, C.SELECTION)
    if os.path.exists(path) and not a.show:
        print(f"already decided: {json.load(open(path))['decision']}")
        return
    gave_up = A.read_json(os.path.join(C.STATE, "gave_up.json"), {}) or {}
    cand, ctl = list(C.CANDIDATES), list(C.CONTROLS)
    levels = C.SHORT_LEVELS_H if a.show else [C.SELECT_LEVEL_H]
    for h in levels:
        out = {}
        for key, names in (("candidates", cand), ("controls", ctl)):
            sc = table(names, h, gave_up)
            if len(sc) != len(C.DEV) and not a.show:
                raise SystemExit(f"phase A is not complete at {h:g} h: {len(sc)} of {len(C.DEV)} development instances have every {key[:-1]}")
            if not sc:
                print(f"{key} at {h:g} h: no instance is complete yet")
                continue
            out[key] = describe(sc, names, names[0])
            show(f"{key} at {h:g} h on {len(sc)} development instances", out[key], names, names[0])
    if a.show:
        return
    pick = min(cand, key=lambda v: (out["candidates"][v]["mean_rank"], cand.index(v)))
    ctl_pick = min(ctl, key=lambda v: (out["controls"][v]["mean_rank"], ctl.index(v)))
    decision = f"SpikeTorso on the test set is `{pick}` ({C.LABEL[pick]}); the learning control is `{ctl_pick}` ({C.LABEL[ctl_pick]})"
    doc = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "rule": "lowest mean rank over the development instances (PROTOCOL.md, section 8)",
           "level_h": C.SELECT_LEVEL_H, "instances": len(C.DEV), "candidate": pick, "params": C.CANDIDATES[pick], "control": ctl_pick,
           "decision": decision, "candidates": out["candidates"], "controls": out["controls"], "given_up": sorted(gave_up),
           "notes": sorted(set(NOTES))}
    os.makedirs(C.STATE, exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(doc, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)
    for x in doc["notes"]:
        print("NOTE: " + x)
    print("DECISION: " + decision)


if __name__ == "__main__":
    main()
