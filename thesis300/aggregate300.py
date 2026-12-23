#!/usr/bin/env python3
"""
aggregate300.py -- turns every run's files into the thesis campaign's results.

Run by the supervisor every 15 minutes (and by status300.sh / snapshot300.sh).
Reads runs/<instance>/<variant>/{status.json,best.json,anytime.csv,log.txt,
levels/L<h>h.json} and writes

    results/summary.csv         one row per run: score, budget, state, checks
    results/levels.csv          one row per run and level reached: the score
                                the run had when it stopped at that level
    results/table_test.csv      the sheet's layout for the test set: instance,
                                level, one column per method of the main table
    results/table_dev.csv       development set: every variant of phase A, and the frozen configuration, by level
    results/table_ablation.csv  test subset: the thesis method and its ablations by level
    results/table_readout.csv   test subset: the thesis method, NE-1 and NE-2 without and with the readout
    results/table_seeds.csv     test subset: seeds 1 and 2 of the thesis method, NE-1 and NE-2
    results/table_seeds_all.csv test set: seeds 1, 2 and 3 of the thesis method
    results/table_reference.csv every test instance: the two PACE 2017 treewidth solvers of phase K
    results/table_pace.csv      PACE 2017 family: every method by level, with the exact treewidth
    results/pace_endpoint.csv   PACE 2017 family: every method's endpoint width against the exact treewidth
    results/table_hard.csv      hard PACE family: every CPU method by level
    results/hard_endpoint.csv   hard PACE family: every method's endpoint width (no treewidth is published)
    results/table_parts.csv     where each lead comes from: the endpoint (the point with t = 0) or the staircase below it
    results/table_start.csv     the thesis method's start (before any learning, with and without the readout)
                                against its own score and the best other method's at every level
    results/table_time.csv      time to target: for every level, how long each method needs to reach the best
                                score any other method has at that level, and the thesis method's speed-up
    results/official_time.csv   the long runs on the ESA instances: when each board entry and the OLA 2027 best
                                were reached
    results/table_anytime.csv   every method's score after 1, 10 and 30 minutes of its budget
    results/official.csv        the thesis method on the ESA instances: score over CPU time
    results/STATUS.txt          the terminal view (thesis300/status300.sh)

"The thesis method" is the frozen configuration (variant spk, state/selection.json) in every table of the test set.
A run that was given up (state/gave_up.json) keeps its last submission at the levels it did not reach.

A level's score. When a run stops at a level the supervisor stores the
submission it has then as levels/L<h>h.json (archive_level below). The table's
number is that file's score; the file is re-scored by the campaign engine
when it is first seen and by esa_eval.py (the port of ESA's evaluator) a few
per pass, oldest first (--verify-all: every one not yet checked). So
every number in the tables is backed by a stored submission that the official
scoring code has re-scored. A level without a stored submission (it cannot
happen in a normal campaign) falls back to the score the run logged when the
slice ended and is flagged in STATUS.txt.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "campaign"))
sys.path.insert(0, REPO)

import config300 as C  # noqa: E402

VERIFY = os.path.join(C.RESULTS, "verify")
ESA_SECONDS = 300          # esa_eval time per pass (a submission takes 0.1 to 10 s)
ESA_SECONDS_FINAL = 1800   # ... of the closing pass; --verify-all has no limit
EPS = 5.0 if not C.TEST_MODE else 0.5       # seconds of budget counted as "level reached"
NO_VALID = "no valid yet"


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def write_csv(path, header, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


def read_anytime(path):
    rows = []
    try:
        with open(path) as f:
            r = csv.reader(f)
            next(r, None)
            for row in r:
                if len(row) < 4:
                    continue
                try:
                    rows.append((float(row[0]), row[1], int(float(row[2])), row[5] if len(row) > 5 else ""))
                except ValueError:
                    pass
    except OSError:
        pass
    return rows


SLICE_END = re.compile(r"session end \(slice-done\) at budget (\d+)s, score (-?[\d,]+)")


def slice_ends(path):
    """(budget s, score) of every slice that stopped at its level, from a CPU run's log.txt."""
    out = []
    try:
        with open(path) as f:
            for line in f:
                m = SLICE_END.search(line)
                if m:
                    out.append((float(m.group(1)), int(m.group(2).replace(",", ""))))
    except OSError:
        pass
    return out


def level_tol(L_s):
    """A slice stops at the first step past its level: how far past still counts as that level."""
    return max(60.0, 0.05 * L_s)


def logged_score_at(rows, ends, L_s, gpu=False):
    """The score a run logged at level L_s (seconds): the slice-end line if there is one, else the
    best anytime row at or before the level (cuda-torso: its last checkpoint row of the slice)."""
    for bud, sc in ends:
        if L_s - 0.5 <= bud <= L_s + level_tol(L_s):
            return sc
    best = None
    lim = L_s + (level_tol(L_s) if gpu else 1e-6)
    for bud, _, sc, _ in rows:
        if bud <= lim:
            best = sc if (best is None or gpu) else min(best, sc)
    return best


def level_name(h):
    return f"L{h:g}h.json"


def archive_level(key):
    """Store the submission of a run that has just stopped at a level as levels/L<h>h.json.

    Called by the supervisor when a slice ends and again before the next slice starts (so a
    supervisor that died in between loses nothing), never while the run is active. The run need not
    have ended its slice cleanly: a power cut right after a checkpoint within the last seconds of a
    level leaves a run that counts as having reached it (EPS), and that checkpoint's submission is the
    level's. Returns the level (hours) archived, or None."""
    inst, variant = key
    rd = C.run_dir(inst, variant)
    st = read_json(os.path.join(rd, "status.json"))
    if not st:
        return None
    b = float(st.get("budget_s", 0.0))
    reached = [h for h in C.levels_of(inst, variant) if h * 3600.0 - EPS <= b]
    if not reached:
        return None
    h = max(reached)                         # the level the run has just stopped at
    L = h * 3600.0
    if b > L + level_tol(L):
        return None                          # stopped well past a level (a long run): not a level's submission
    dst = os.path.join(rd, "levels", level_name(h))
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return None
    src = os.path.join(rd, "best.json")
    best = read_json(src)
    if best is None or best.get("score") != st.get("score"):
        return None                          # best.json and status.json disagree: leave it to the fallback
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    with open(src, "rb") as f, open(tmp, "wb") as g:
        shutil.copyfileobj(f, g)
        g.flush()
        os.fsync(g.fileno())                 # on the disk before it gets its name: a power cut leaves no empty file
    os.replace(tmp, dst)
    return h


# ------------------------------------------------------------------- checks

_engines = {}


def engine_score(inst, best, with_endpoint=False):
    """The submission's score by the campaign engine (None if it is not a valid submission); with
    with_endpoint also the width of its vector with t = 0 (None if it has none)."""
    import numpy as np
    import torso_engine as te
    eng = _engines.get(inst)
    if eng is None:
        if len(_engines) > 40:
            _engines.clear()
        eng = _engines[inst] = te.Engine(C.instance_path(inst))
    pts = []
    dvs = best.get("decisionVector", [])
    if len(dvs) > 20:
        return (None, None) if with_endpoint else None
    for dv in dvs:
        p = np.asarray(dv[:-1], dtype=np.int32)
        if len(p) != eng.n or not eng.is_perm(p):
            return (None, None) if with_endpoint else None
        pts.append((eng.fitness(p, int(dv[-1])), int(dv[-1])))
    score = -int(te.hv_points(pts, eng.n))
    if not with_endpoint:
        return score
    ends = [w for w, t in pts if t == 0 and w <= te.MAX_TW]
    return score, (min(ends) if ends else None)


def esa_score(inst, best):
    import esa_eval
    from torso import Graph
    g = Graph.load(C.instance_path(inst))
    pts = []
    dvs = best.get("decisionVector", [])
    if len(dvs) > 20:
        return None
    for dv in dvs:
        perm, t = [int(x) for x in dv[:-1]], int(dv[-1])
        pts.append(esa_eval.evaluate(perm, t, g.bits, g.n))
    return -int(esa_eval.hypervolume_2d(pts, g.n))


def verify_file(inst, variant, tag, path, esa_until):
    """Engine check when the file is new or has changed; esa_eval while the pass has time left."""
    if not os.path.exists(path):
        return None
    os.makedirs(VERIFY, exist_ok=True)
    vpath = os.path.join(VERIFY, f"{inst}__{variant}__{tag}.json")
    v = read_json(vpath, {})
    mt = os.path.getmtime(path)
    best = None
    if v.get("mtime") != mt:
        best = read_json(path)
        if best is None:
            return v or None
        claimed = best.get("score")
        if claimed == 0 and not best.get("decisionVector"):
            v = {"mtime": mt, "claimed": 0, "engine": 0, "engine_ok": True, "esa": 0, "esa_ok": True,
                 "esa_checked": "nothing to score"}
        else:
            es, ep = engine_score(inst, best, with_endpoint=True)
            v = {"mtime": mt, "claimed": claimed, "engine": es, "engine_ok": es is not None and es == claimed,
                 "endpoint": ep, "esa": None, "esa_ok": None, "esa_checked": None}
        write_json(vpath, v)
    if v.get("esa_ok") is None and time.time() < esa_until:
        best = best or read_json(path)
        try:
            e = esa_score(inst, best)
            v["esa"] = e
            v["esa_ok"] = e is not None and e == best.get("score")
        except Exception as ex:          # never let a check kill the aggregation
            v["esa_error"] = repr(ex)
        v["esa_checked"] = time.strftime("%Y-%m-%d %H:%M")
        write_json(vpath, v)
    return v


# ------------------------------------------------------------------- collect

def board():
    out = {}
    path = os.path.join(C.REPO, "leaderboard-references", "esa_leaderboard.csv")
    try:
        with open(path) as f:
            for row in csv.DictReader(f):
                out.setdefault(row["problem"], []).append((int(row["score"]), row["username"]))
    except OSError:
        pass
    for k in out:
        out[k].sort()
    return out


def stored_score(inst, variant, h, path):
    """The score written in a stored submission; from the record of its check when the file has not changed since
    (the submissions are large, the records are not)."""
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return None
    v = read_json(os.path.join(VERIFY, f"{inst}__{variant}__L{h:g}h.json"))
    if v and v.get("mtime") == mt and v.get("claimed") is not None:
        return v["claimed"]
    stored = read_json(path)
    return None if stored is None else stored.get("score")


def references(esa_until):
    """Phase K: [(instance, solver, result, checks of its two submissions)]."""
    out = []
    folder = os.path.join(C.RESULTS, "reference")
    for ph in C.PHASES:
        if ph["name"] != "K":
            continue
        for inst, variant in ph["keys"]:
            res = read_json(os.path.join(folder, f"{inst}.{variant}.json"))
            if res is None:
                continue
            chk = {}
            for tag, key in (("end", "score_end"), ("readout", "score_readout")):
                v = verify_file(inst, variant, tag, os.path.join(C.run_dir(inst, variant), tag + ".json"), esa_until) or {}
                chk[tag] = bool(v.get("engine_ok")) and v.get("claimed") == res.get(key)
                if v.get("esa_ok") is False:
                    chk[tag] = False
            out.append((inst, variant, res, chk))
    return out


def collect(esa_seconds=ESA_SECONDS):
    now = time.time()
    esa_until = float("inf") if esa_seconds is None else now + esa_seconds
    gave_up = read_json(os.path.join(C.STATE, "gave_up.json"), {}) or {}
    runs = []
    for inst, variant in C.all_keys():
        if C.VARIANT[variant].get("ref"):
            continue                                        # phase K has its own table (reference)
        rd = C.run_dir(inst, variant)
        st = read_json(os.path.join(rd, "status.json"))
        dead = f"{inst}/{variant}" in gave_up
        if st is None:
            if not dead:
                continue
            st = {"state": "given up", "score": 0}          # it never got as far as a first checkpoint
        gpu = bool(C.VARIANT[variant].get("gpu"))
        rows = read_anytime(os.path.join(rd, "anytime.csv"))
        ends = [] if gpu else slice_ends(os.path.join(rd, "log.txt"))
        score = st.get("score")
        no_valid = score == 0
        hb = os.path.join(rd, "heartbeat")
        last_imp, prev = None, None
        for bud, w, sc, kind in rows:
            if sc != 0 and (prev is None or sc < prev):
                last_imp, prev = w, sc
        r = {"instance": inst, "variant": variant, "family": C.FAMILY[inst],
             "set": "test" if C.is_test(inst) else "dev", "gpu": gpu,
             "state": st.get("state"), "no_valid": no_valid, "score": None if no_valid else score,
             "budget_s": float(st.get("budget_s", 0.0)), "evaluations": st.get("evaluations"),
             "endpoint": (st.get("front") or [[None]])[-1][0], "last_improvement_utc": last_imp,
             "heartbeat_age_min": round((now - os.path.getmtime(hb)) / 60, 1) if os.path.exists(hb) else None,
             "rows": rows, "ends": ends, "extra": st.get("extra") or {}, "levels": {}, "given_up": dead}
        # levels reached
        for h in C.levels_of(inst, variant):
            L = h * 3600.0
            lf = os.path.join(rd, "levels", level_name(h))
            if r["budget_s"] < L - EPS:
                if not dead:
                    continue
                lf = os.path.join(rd, "best.json")           # given up before this level: its last submission stands
                if not os.path.exists(lf):
                    r["levels"][h] = {"score": NO_VALID, "stored": True, "path": None, "given_up": True}
                    continue
            sc = stored_score(inst, variant, h, lf)
            if sc is not None:
                r["levels"][h] = {"score": (NO_VALID if sc == 0 else sc), "stored": True, "path": lf,
                                  "given_up": r["budget_s"] < L - EPS}
            else:
                sc = logged_score_at(rows, ends, L, gpu)
                if sc is not None:
                    r["levels"][h] = {"score": (NO_VALID if sc == 0 else sc), "stored": False, "path": None}
        runs.append(r)
    # checks: level files first (they are final), oldest first; then the current best.json files
    todo = []
    for r in runs:
        for h, lv in r["levels"].items():
            if lv["stored"] and lv["path"]:
                todo.append((os.path.getmtime(lv["path"]), r, f"L{h:g}h", lv["path"], lv))
    todo.sort(key=lambda x: x[0])
    for _, r, tag, path, lv in todo:
        v = verify_file(r["instance"], r["variant"], tag, path, esa_until) or {}
        lv["engine_ok"], lv["esa_ok"] = v.get("engine_ok"), v.get("esa_ok")
        lv["endpoint"] = v.get("endpoint")
    cur = []
    for r in runs:
        bp = os.path.join(C.run_dir(r["instance"], r["variant"]), "best.json")
        if os.path.exists(bp):
            cur.append((os.path.getmtime(bp), r, bp))
    cur.sort(key=lambda x: x[0])
    for _, r, bp in cur:
        v = verify_file(r["instance"], r["variant"], "current", bp, esa_until) or {}
        r["engine_ok"], r["esa_ok"] = v.get("engine_ok"), v.get("esa_ok")
    return runs


# -------------------------------------------------------------------- tables

def cell(by, inst, variant, h):
    r = by.get((inst, variant))
    if r is None:
        return ""
    lv = r["levels"].get(h)
    return "" if lv is None else lv["score"]


def start_score(by, inst, variant):
    """The score a run has before it has learned anything: the "init" row of its anytime curve. For the
    thesis method that is its starting orderings (min-degree with random ties, clique-quota constructions,
    the two classical rules as networks), each banked with the readout; for its no-extraction ablation the
    same orderings without the readout."""
    r = by.get((inst, variant))
    if r is None:
        return None
    return next((sc for bud, w, sc, kind in r["rows"] if kind == "init" and sc != 0), None)


def time_to(rows, target):
    """The budget (CPU-seconds; GPU-seconds for cuda-torso) at which an anytime curve first reaches a score at or
    below target, or None. A row is written at most every max(5 s, 1 % of the elapsed budget), so a time is an upper
    bound by at most that much."""
    for bud, w, sc, kind in rows:
        if sc != 0 and sc <= target:
            return bud
    return None


# the nine methods' best scores on the ESA instances at the end of the OLA 2027 campaign (15 November 2026, every score
# checked with ESA's own code): the references the thesis method's long runs are timed against, with each run's budget
OLA_BEST = {"small-graph": (-1829669, "cuda-torso", "a 60 GPU-h run"),
            "medium-graph": (-1746819, "NE-2", "a 718.5 CPU-h run"),
            "large-graph": (-5495953, "NE-1", "a 718.5 CPU-h run")}


def best_other(by, inst, h, variants):
    """The best score among `variants` at level h, the method that has it, and how many have the level."""
    vals = [(cell(by, inst, m, h), m) for m in variants]
    vals = [(v, m) for v, m in vals if isinstance(v, (int, float))]
    if not vals:
        return None, "", 0
    v, m = min(vals)
    return v, m, len(vals)


def complete_level(by, keys, levels):
    """The highest level every one of the runs has reached (None if not even the first)."""
    done = None
    for h in levels:
        if all((k in by and h in by[k]["levels"]) for k in keys):
            done = h
        else:
            break
    return done


def rank_stats(by, insts, variants, h):
    """wins and mean rank of each variant over the instances on which all of them have level h.
    A tie for the best score is a win for every tied variant; 'no valid yet' ranks last."""
    wins = {v: 0 for v in variants}
    ranks = {v: [] for v in variants}
    counted = 0
    for inst in insts:
        vals = {v: cell(by, inst, v, h) for v in variants}
        if any(x == "" for x in vals.values()):
            continue
        counted += 1
        nums = {v: x for v, x in vals.items() if isinstance(x, int)}
        for v in variants:
            if v in nums:
                rk = 1 + sum(1 for x in nums.values() if x < nums[v])
                ranks[v].append(rk)
                if rk == 1:
                    wins[v] += 1
            else:
                ranks[v].append(len(nums) + 1)
    return counted, wins, ranks


def build(esa_seconds=ESA_SECONDS):
    os.makedirs(C.RESULTS, exist_ok=True)
    runs = collect(esa_seconds)
    by = {(r["instance"], r["variant"]): r for r in runs}
    for i in C.DEV:                                 # on the development set the frozen configuration has its candidate's name
        if (i, C.DEV_PROPOSED) in by and C.SELECTED:
            by[(i, C.PROPOSED)] = by[(i, C.DEV_PROPOSED)]
    sup = read_json(os.path.join(C.STATE, "supervisor_status.json"), {})
    B = board()

    # summary.csv
    hdr = ["instance", "set", "family", "variant", "label", "state", "score", "budget_h", "evaluations",
           "endpoint_width", "last_improvement_utc", "engine_check", "esa_eval_check", "heartbeat_age_min"]
    rows = []
    for r in runs:
        rows.append([r["instance"], r["set"], r["family"], r["variant"], C.LABEL[r["variant"]],
                     (r["state"] or "") + (", no valid ordering yet" if r["no_valid"] else ""),
                     "" if r["score"] is None else r["score"], round(r["budget_s"] / 3600, 3), r["evaluations"],
                     r["endpoint"], r["last_improvement_utc"], r.get("engine_ok"), r.get("esa_ok"),
                     r["heartbeat_age_min"]])
    write_csv(os.path.join(C.RESULTS, "summary.csv"), hdr, rows)

    # levels.csv
    rows = []
    for r in runs:
        for h in sorted(r["levels"]):
            lv = r["levels"][h]
            rows.append([r["instance"], r["set"], r["family"], r["variant"], h, lv["score"],
                         ("given up, last submission" if lv.get("given_up") else "stored") if lv["stored"] else "logged",
                         lv.get("engine_ok"), lv.get("esa_ok")])
    write_csv(os.path.join(C.RESULTS, "levels.csv"),
              ["instance", "set", "family", "variant", "level_h", "score", "source", "engine_check", "esa_eval_check"],
              rows)

    # table_test.csv: the sheet's data layout (one block per level). The learning control (restarted greedy rules with
    # the readout) is the last column: it is not one of the methods the "best other method" is taken from
    cpu_cols = [m for m in C.TABLE_METHODS if not C.VARIANT[m].get("gpu")] + [C.LEARNING_CONTROL]
    cols = C.TABLE_METHODS + [C.LEARNING_CONTROL]
    rows = []
    for h in C.LEVELS_H:
        for k, inst in enumerate(C.TEST, 1):
            vals = []
            for m in cols:
                if C.VARIANT[m].get("gpu") and h not in C.GPU_LEVELS_H:
                    vals.append("—")
                else:
                    vals.append(cell(by, inst, m, h))
            if any(v != "" and v != "—" for v in vals):
                rows.append([k, inst, C.FAMILY[inst], h] + vals)
    write_csv(os.path.join(C.RESULTS, "table_test.csv"),
              ["#", "instance", "family", "level_h"] + [C.LABEL[m] for m in cols], rows)

    def simple_table(name, insts, variants, levels):
        out = []
        for h in levels:
            for k, inst in enumerate(insts, 1):
                vals = [cell(by, inst, v, h) for v in variants]
                if any(v != "" for v in vals):
                    out.append([k, inst, C.FAMILY[inst], h] + vals)
        write_csv(os.path.join(C.RESULTS, name), ["#", "instance", "family", "level_h"] + [C.LABEL[v] for v in variants], out)

    simple_table("table_dev.csv", C.DEV, C.PHASE_A, sorted(set(C.LEVELS_H + C.DEV_LONG_LEVELS_H)))
    simple_table("table_ablation.csv", C.SUBSET, [C.PROPOSED] + C.ABLATIONS, C.LEVELS_H)
    # the readout control: the two strongest earlier methods without and with the thesis method's readout
    ctl = [C.PROPOSED] + [v for x in C.READOUT_CONTROLS for v in (x.split("x")[0], x) if v in C.VARIANT]
    simple_table("table_readout.csv", C.SUBSET, ctl, C.LEVELS_H)
    # the PACE family: every method, and the endpoint (the width of the point with t = 0) against the exact treewidth
    pace_levels = sorted(set(h for ph in C.PHASES if ph["name"] == "P" for h in ph["levels_h"]))
    rows = []
    for h in pace_levels:
        for k, inst in enumerate(C.PACE, 1):
            vals = []
            for m in cols:
                if C.VARIANT[m].get("gpu") and h not in C.GPU_LEVELS_H:
                    vals.append("—")
                else:
                    vals.append(cell(by, inst, m, h))
            if any(v != "" and v != "—" for v in vals):
                rows.append([k, inst, C.PACE_TREEWIDTH.get(inst), h] + vals)
    write_csv(os.path.join(C.RESULTS, "table_pace.csv"),
              ["#", "instance", "treewidth", "level_h"] + [C.LABEL[m] for m in cols], rows)
    rows = []
    for h in pace_levels:
        for inst in C.PACE:
            vals = []
            for m in cols:
                r = by.get((inst, m))
                lv = None if r is None else r["levels"].get(h)
                vals.append("" if lv is None or lv.get("endpoint") is None else lv["endpoint"])
            if any(v != "" for v in vals):
                rows.append([inst, C.PACE_TREEWIDTH.get(inst), h] + vals)
    write_csv(os.path.join(C.RESULTS, "pace_endpoint.csv"),
              ["instance", "exact_treewidth", "level_h"] + [C.LABEL[m] for m in cols], rows)

    # the hard PACE family: every CPU method and every endpoint; no treewidth is published for these graphs
    hard_levels = sorted(set(h for ph in C.PHASES if ph["name"] == "H" for h in ph["levels_h"]))
    simple_table("table_hard.csv", C.HARD, cpu_cols, hard_levels)
    rows = []
    for h in hard_levels:
        for inst in C.HARD:
            vals = []
            for m in cpu_cols:
                r = by.get((inst, m))
                lv = None if r is None else r["levels"].get(h)
                vals.append("" if lv is None or lv.get("endpoint") is None else lv["endpoint"])
            if any(v != "" for v in vals):
                rows.append([inst, h] + vals)
    write_csv(os.path.join(C.RESULTS, "hard_endpoint.csv"), ["instance", "level_h"] + [C.LABEL[m] for m in cpu_cols], rows)

    # table_parts.csv: the hypervolume of a submission is a box, (n - w)n for its endpoint of width w, plus the staircase
    # of its narrower torsos. Both parts of the thesis method's lead over the best other method, at every level.
    rows = []
    for insts, levels, setname in ((C.DEV, C.LEVELS_H, "dev"), (C.TEST, C.LEVELS_H, "test"), (C.PACE, pace_levels, "pace"),
                                   (C.HARD, hard_levels, "hard")):
        for inst in insts:
            n = C.n_vertices(inst)
            for h in levels:
                own = by.get((inst, C.PROPOSED))
                lv = None if own is None else own["levels"].get(h)
                bo, bm, cnt = best_other(by, inst, h, [m for m in C.TABLE_METHODS if m != C.PROPOSED])
                lo = None if bo is None else by[(inst, bm)]["levels"][h]
                if lv is None or lo is None or lv.get("endpoint") is None or lo.get("endpoint") is None \
                        or not isinstance(lv["score"], (int, float)):
                    continue
                lead = lo["score"] - lv["score"]
                box = (lo["endpoint"] - lv["endpoint"]) * n
                rows.append([inst, setname, C.FAMILY[inst], h, lv["score"], lo["score"], C.LABEL.get(bm, bm), lv["endpoint"],
                             lo["endpoint"], lead, box, lead - box])
    write_csv(os.path.join(C.RESULTS, "table_parts.csv"),
              ["instance", "set", "family", "level_h", f"{C.NAME} score", "best other score", "best other method",
               f"{C.NAME} endpoint width", "best other endpoint width", "lead (hypervolume)", "lead from the endpoint",
               "lead from the staircase"], rows)

    # table_learning.csv: what the readout gives and what the learning adds. Per instance and level: the best other
    # method, the control (greedy rules with the readout, nothing learned) and the thesis method.
    rows = []
    for insts, levels, setname in ((C.DEV, C.LEVELS_H, "dev"), (C.TEST, C.LEVELS_H, "test"), (C.PACE, pace_levels, "pace"),
                                   (C.HARD, hard_levels, "hard")):
        for inst in insts:
            for h in levels:
                own, ctl_ = cell(by, inst, C.PROPOSED, h), cell(by, inst, C.LEARNING_CONTROL, h)
                if not isinstance(own, (int, float)) or not isinstance(ctl_, (int, float)):
                    continue
                bo, bm, cnt = best_other(by, inst, h, [m for m in C.TABLE_METHODS if m != C.PROPOSED])
                rows.append([inst, setname, C.FAMILY[inst], h, "" if bo is None else bo, C.LABEL.get(bm, bm), ctl_, own,
                             ctl_ - own, "" if bo is None else bo - ctl_])
    write_csv(os.path.join(C.RESULTS, "table_learning.csv"),
              ["instance", "set", "family", "level_h", "best other method", "by", C.LABEL[C.LEARNING_CONTROL], C.NAME,
               "learning adds (control - thesis method)", "readout alone adds (best other - control)"], rows)

    # table_start.csv: the thesis method before any learning (start_score), without the readout where the
    # no-extraction ablation ran, its own score and the best other method's at every level. How much of the
    # lead the classical starting orderings and the readout give before the network has learned anything.
    others = [m for m in C.TABLE_METHODS if m != C.PROPOSED]
    noext = f"{C.PROPOSED}-noextract"
    rows = []
    for inst in C.DEV + C.TEST + C.PACE + C.HARD:
        st0 = start_score(by, inst, C.PROPOSED)
        if st0 is None:
            continue
        st1 = start_score(by, inst, noext)
        lv_all = sorted(set(C.LEVELS_H + C.SUBSET_LEVELS_H))
        for h in lv_all:
            own = cell(by, inst, C.PROPOSED, h)
            bo, bm, cnt = best_other(by, inst, h, others)
            if own == "" and bo is None:
                continue
            rows.append([inst, "test" if inst in C.TEST else "pace" if inst in C.PACE else "hard" if inst in C.HARD else "dev",
                         C.FAMILY[inst], h,
                         st0, "" if st1 is None else st1, own, "" if bo is None else bo,
                         C.LABEL.get(bm, bm), cnt, "" if bo is None else ("yes" if st0 < bo else "no")])
    write_csv(os.path.join(C.RESULTS, "table_start.csv"),
              ["instance", "set", "family", "level_h", f"{C.NAME} start (readout, before learning)",
               f"{C.NAME} start without the readout", f"{C.NAME} at the level", "best other method at the level",
               "best other method", "other methods with the level", "start already better"], rows)

    # table_time.csv: time to target. At every level of the main table (and of phase P), the target is the best score
    # any other method has at that level; for every method, the time its anytime curve first reaches it, and the
    # thesis method's speed-up (the level divided by its time).
    rows = []
    for insts, levels, setname in ((C.TEST, C.LEVELS_H, "test"), (C.PACE, pace_levels, "pace"), (C.HARD, hard_levels, "hard")):
        for inst in insts:
            for h in levels:
                bo, bm, cnt = best_other(by, inst, h, others)
                if bo is None:
                    continue
                times = []
                for m in cols:
                    r = by.get((inst, m))
                    t = None if r is None else time_to(r["rows"], bo)
                    times.append("" if t is None else round(t, 1))
                rs = by.get((inst, C.PROPOSED))
                t_sp = None if rs is None else time_to(rs["rows"], bo)
                speed = "" if t_sp is None else round(h * 3600.0 / max(t_sp, 1.0), 1)
                rows.append([inst, setname, C.FAMILY[inst], h, bo, C.LABEL.get(bm, bm), cnt] + times + [speed])
    write_csv(os.path.join(C.RESULTS, "table_time.csv"),
              ["instance", "set", "family", "level_h", "target: best other method at the level", "by",
               "other methods with the level"] + [f"{C.LABEL[m]}: seconds to the target" for m in cols]
              + [f"{C.NAME}: speed-up (level / its time)"], rows)

    # table_anytime.csv: every method's score after 1, 10 and 30 minutes of its own budget, read from its anytime
    # curve (the best row at or before the mark; rows lag an improvement by at most max(5 s, 1 %), for every method)
    marks_s = [60, 600, 1800] if C.LEVELS_H[0] >= 1 else [round(h * 1800.0, 1) for h in C.LEVELS_H[:2]]  # test mode
    rows = []
    for insts, setname in ((C.TEST, "test"), (C.PACE, "pace"), (C.HARD, "hard")):
        for inst in insts:
            vals = []
            for m in cols:
                r = by.get((inst, m))
                for L in marks_s:
                    sc = None
                    if r is not None and r["budget_s"] >= L:
                        for bud, w, s_, kind in r["rows"]:
                            if bud <= L and s_ != 0:
                                sc = s_ if sc is None else min(sc, s_)
                    vals.append("" if sc is None else sc)
            if any(v != "" for v in vals):
                rows.append([inst, setname, C.FAMILY[inst]] + vals)
    write_csv(os.path.join(C.RESULTS, "table_anytime.csv"),
              ["instance", "set", "family"] + [f"{C.LABEL[m]}: {L / 60:g} min" for m in cols for L in marks_s],
              rows)

    # official_time.csv: the long runs on the ESA instances against every entry of the board and against the best
    # of the OLA 2027 campaign: when each was reached (CPU-hours of the run), and the score now
    rows = []
    for inst, variant in C.LONG_RUNS:
        r = by.get((inst, variant))
        if r is None:
            continue
        refs = [(sc, f"ESA board #{k}: {team}") for k, (sc, team) in enumerate(B.get(inst, []), 1)]
        if inst in OLA_BEST:
            sc, m, bud = OLA_BEST[inst]
            refs.append((sc, f"OLA 2027 best: {m} after {bud}"))
        for sc, lab in sorted(refs):
            t = time_to(r["rows"], sc)
            rows.append([inst, variant, lab, sc, "" if t is None else round(t / 3600.0, 4),
                         "" if r["score"] is None else r["score"], round(r["budget_s"] / 3600.0, 2)])
    write_csv(os.path.join(C.RESULTS, "official_time.csv"),
              ["instance", "variant", "reference", "reference score", "CPU-hours to reach it", "score now",
               "CPU-hours so far"], rows)

    # every seed of the thesis method on the whole test set
    allseeds = [C.PROPOSED] + [f"{C.PROPOSED}@{k}" for k in C.SEEDS_ALL]
    simple_table("table_seeds_all.csv", C.TEST, allseeds, C.LEVELS_H)
    seeds = []
    for m in [C.PROPOSED] + C.SEEDED:
        seeds += [m] + [v for v in C.SEED_VARIANTS if v.split("@")[0] == m]
    simple_table("table_seeds.csv", C.SUBSET, seeds, C.LEVELS_H)

    # official.csv: the thesis method on the ESA instances over CPU time
    marks = [1, 2, 4, 8, 24, 72, 168, 336, 718.5, 1000]
    rows = []
    for inst, variant in C.LONG_RUNS:
        r = by.get((inst, variant))
        if r is None:
            continue
        top = B.get(inst, [(None, "")])[0]
        for h in marks:
            if r["budget_s"] >= h * 3600 - EPS:
                sc = logged_score_at(r["rows"], r["ends"], h * 3600.0)
                rank = (1 + sum(1 for s, _ in B.get(inst, []) if s < sc)) if (sc is not None and inst in B) else ""
                rows.append([inst, variant, h, sc, rank, top[0], top[1]])
        if r["score"] is not None:
            rank = (1 + sum(1 for s, _ in B.get(inst, []) if s < r["score"])) if inst in B else ""
            rows.append([inst, variant, round(r["budget_s"] / 3600, 2), r["score"], rank, top[0], top[1]])
    write_csv(os.path.join(C.RESULTS, "official.csv"),
              ["instance", "variant", "cpu_h", "score", "esa_virtual_rank", "esa_top_score", "esa_top_team"], rows)

    # table_reference.csv: phase K, the treewidth solvers, beside the thesis method and the best other method at 1 h
    refs = references(time.time() + (1e9 if esa_seconds is None else esa_seconds))
    rows = []
    for inst, variant, res, chk in refs:
        bo, bm, _ = best_other(by, inst, C.REFERENCE_H, others)
        rows.append([inst, C.FAMILY[inst], C.LABEL[variant], res["td_width"], res["endpoint"], res["score_end"], res["score_readout"],
                     res["cpu_s"], chk["end"], chk["readout"], cell(by, inst, C.PROPOSED, C.REFERENCE_H), "" if bo is None else bo,
                     C.LABEL.get(bm, bm)])
    write_csv(os.path.join(C.RESULTS, "table_reference.csv"),
              ["instance", "family", "solver", "width of its decomposition", "endpoint width of its ordering",
               "score read at the end", "score read by the torso readout", "CPU-seconds", "end submission checked",
               "readout submission checked", f"{C.NAME} at {C.REFERENCE_H:g} h", f"best other method at {C.REFERENCE_H:g} h", "by"], rows)

    status_txt(runs, by, sup, B, refs)


def status_txt(runs, by, sup, B, refs):
    end = time.mktime(time.strptime(C.END, "%Y-%m-%dT%H:%M:%S"))
    out = [f"Thesis campaign (300 test instances) -- {time.strftime('%Y-%m-%d %H:%M')} (server time), "
           f"end {C.END.replace('T', ' ')} ({(end - time.time()) / 86400:.1f} days left)"]
    if os.path.exists(os.path.join(C.STATE, "STOP")):
        out.append("STOPPED (thesis300/state/STOP exists; thesis300/start300.sh --resume continues)")
    unlock = read_json(os.path.join(C.STATE, C.UNLOCK), None)
    if sup:
        out.append(f"supervisor pid {sup.get('pid')}, updated {sup.get('updated')}; {len(sup.get('running', {}))} CPU runs active; "
                   f"GPU: {sup.get('gpu') or '-'}; phase {sup.get('phase') or '-'}"
                   + (f" at level {sup.get('phase_level_h'):g} h" if sup.get("phase_level_h") else ""))
    if unlock:
        out.append(f"test set: UNLOCKED on {unlock.get('when')} at commit {str(unlock.get('commit'))[:12]}"
                   + (" (working tree had uncommitted changes)" if unlock.get("dirty") else ""))
    else:
        out.append("test set: LOCKED (every phase but A and E, and the GPU, waits for the selection and the unlock, which "
                   "follow phase A automatically)")
    if (sup or {}).get("test_paused"):
        out.append(f"TEST SET PAUSED: {sup['test_paused']} (no new test-set run starts until the code is the frozen commit)")
    out.append("configuration: " + (f"{C.SELECTED['decision']}, chosen {C.SELECTED['when']} by the rule of PROTOCOL.md, section 8"
                                    if C.SELECTED else "chosen by select300.py when phase A is complete"))
    out.append("")
    out.append("PHASES: runs that have reached each level")
    refdone = {(i, v) for i, v, _, _ in refs}
    for ph in C.PHASES:
        lv = ph["levels_h"]
        if ph["name"] == "K":
            cnt = [sum(1 for k in ph["keys"] if k in refdone)]
        else:
            cnt = [sum(1 for k in ph["keys"] if k in by and h in by[k]["levels"]) for h in lv]
        done = ("   nothing to run: thesis300/install_ref.sh has not built the solvers" if not ph["keys"]
                else "   complete" if cnt[-1] == len(ph["keys"]) else "")
        out.append(f"  {ph['name']:<2} {len(ph['keys']):>5} runs   " + "  ".join(f"{h:g} h: {c}" for h, c in zip(lv, cnt))
                   + done + f"   ({ph['title']})")
    if C.GPU_KEYS:
        cnt = [sum(1 for k in C.GPU_KEYS if k in by and h in by[k]["levels"]) for h in C.GPU_LEVELS_H]
        out.append(f"  GPU {len(C.GPU_KEYS):>4} runs   " + "  ".join(f"{h:g} h: {c}" for h, c in zip(C.GPU_LEVELS_H, cnt))
                   + "   (cuda-torso on the test set)")
    if (sup or {}).get("jobs"):
        out.append("  jobs: " + ", ".join(f"{n} {st}" for n, st in sup["jobs"].items()))
    out.append("")

    def block(title, insts, variants, levels, by_family=False):
        keys = [(i, v) for i in insts for v in variants if not C.VARIANT[v].get("gpu")]
        L = complete_level(by, keys, levels)
        if L is None:
            out.append(f"{title}: no level complete yet")
            out.append("")
            return
        vs = [v for v in variants if not (C.VARIANT[v].get("gpu") and L not in C.GPU_LEVELS_H)]
        gpu_vs = [v for v in vs if C.VARIANT[v].get("gpu")]
        if gpu_vs and not all(((i, v) in by and L in by[(i, v)]["levels"]) for i in insts for v in gpu_vs):
            vs = [v for v in vs if v not in gpu_vs]
            note = " (GPU runs not all at this level yet: left out)"
        else:
            note = ""
        counted, wins, ranks = rank_stats(by, insts, vs, L)
        out.append(f"{title}, at {L:g} h per run, {counted} instances{note}: wins / mean rank")
        wide = max(len(C.LABEL[v]) for v in vs)
        for v in vs:
            rk = ranks[v]
            line = f"  {C.LABEL[v]:<{wide}} wins {wins[v]:>3}   mean rank {sum(rk) / len(rk):.2f}" if rk else f"  {C.LABEL[v]:<{wide}} -"
            if by_family and v == C.PROPOSED:
                parts = []
                for fam in C.FAMILIES:
                    fi = [i for i in insts if C.FAMILY[i] == fam]
                    c2, w2, _ = rank_stats(by, fi, vs, L)
                    parts.append(f"{fam} {w2[v]}/{c2}")
                line += "   (" + ", ".join(parts) + ")"
            out.append(line)
        out.append("")

    ctl = [C.PROPOSED] + [v for x in C.READOUT_CONTROLS for v in (x.split("x")[0], x) if v in C.VARIANT]
    block("DEVELOPMENT SET, the candidate configurations and the learning controls", C.DEV,
          list(C.CANDIDATES) + list(C.CONTROLS), C.SHORT_LEVELS_H)
    block("DEVELOPMENT SET, the parts of the configuration of 21 November", C.DEV, ["gbs"] + list(C.DEV_PARTS) + C.DEV_READOUT,
          C.SHORT_LEVELS_H)
    block("TEST SET, all methods", C.TEST, C.TABLE_METHODS, C.LEVELS_H, by_family=True)
    # the start anchor: does the thesis method's start alone (classical orderings with the readout, before
    # any learning) already beat the best of the other CPU methods? At the highest level complete for them.
    oth = [m for m in C.TABLE_METHODS if m != C.PROPOSED and not C.VARIANT[m].get("gpu")]
    L = None if not C.SELECTED else complete_level(by, [(i, v) for i in C.TEST for v in oth + [C.PROPOSED]], C.LEVELS_H)
    if L is not None:
        parts, tot, cnt = [], 0, 0
        for fam in C.FAMILIES:
            k = n = 0
            for i in C.TEST:
                if C.FAMILY[i] != fam:
                    continue
                s0 = start_score(by, i, C.PROPOSED)
                bo = best_other(by, i, L, oth)[0]
                if s0 is None or bo is None:
                    continue
                n += 1
                k += s0 < bo
            parts.append(f"{fam} {k}/{n}")
            tot += k
            cnt += n
        out.append(f"START ANCHOR: {C.NAME}'s start alone (classical orderings with the readout, before any learning) "
                   f"beats the best other CPU method at {L:g} h on {tot} of {cnt} test instances ({', '.join(parts)}); "
                   f"results/table_start.csv")
        out.append("")
        # time to target: how long the thesis method needs to reach the best other CPU method's score at L
        ts, fams = [], {f: [] for f in C.FAMILIES}
        for i in C.TEST:
            bo = best_other(by, i, L, oth)[0]
            r = by.get((i, C.PROPOSED))
            if bo is None or r is None:
                continue
            t = time_to(r["rows"], bo)
            ts.append(t)
            fams[C.FAMILY[i]].append(t)

        def med(v):
            v = sorted(x for x in v if x is not None)
            return "-" if not v else (f"{v[len(v) // 2] / 60:.1f} min" if v[len(v) // 2] < 7200 else f"{v[len(v) // 2] / 3600:.1f} h")
        within = sum(1 for t in ts if t is not None and t <= L * 3600 + 1)
        out.append(f"TIME TO TARGET: {C.NAME} reaches the best other CPU method's {L:g}-hour score within its own {L:g} hours "
                   f"on {within} of {len(ts)} test instances; median time {med(ts)} ("
                   + ", ".join(f"{f} {med(v)}" for f, v in fams.items()) + "); results/table_time.csv")
        out.append("")
    for title, insts, fams_, levels in (("DEVELOPMENT SET", C.DEV, C.FAMILIES, C.LEVELS_H), ("TEST SET", C.TEST, C.FAMILIES, C.LEVELS_H),
                                        ("PACE 2017 FAMILY", C.PACE, None, C.SUBSET_LEVELS_H),
                                        ("HARD PACE FAMILY", C.HARD, None, C.SUBSET_LEVELS_H)):
        L = None if not C.SELECTED else complete_level(by, [(i, v) for i in insts for v in (C.PROPOSED, C.LEARNING_CONTROL)], levels)
        if L is None:
            continue
        parts, tot, cnt, beats, cnt2 = [], 0, 0, 0, 0
        for fam in (fams_ or [None]):
            k = n = 0
            for i in insts:
                if fam is not None and C.FAMILY[i] != fam:
                    continue
                a_, b_ = cell(by, i, C.PROPOSED, L), cell(by, i, C.LEARNING_CONTROL, L)
                if not isinstance(a_, (int, float)) or not isinstance(b_, (int, float)):
                    continue
                n += 1
                k += a_ < b_
                bo = best_other(by, i, L, oth)[0]
                if bo is not None:
                    cnt2 += 1
                    beats += b_ < bo
            tot += k
            cnt += n
            if fam is not None:
                parts.append(f"{fam} {k}/{n}")
        line = (f"{title}, what learning adds at {L:g} h: {C.NAME} beats restarted greedy rules with the same readout on "
                f"{tot} of {cnt} instances" + (f" ({', '.join(parts)})" if parts else ""))
        if cnt2:
            line += f"; those rules with the readout alone beat the best other CPU method on {beats} of {cnt2}"
        out.append(line + "; results/table_learning.csv")
        out.append("")
    block("PACE 2017 FAMILY, all methods", C.PACE, C.TABLE_METHODS, C.SUBSET_LEVELS_H)
    block("HARD PACE FAMILY, the CPU methods", C.HARD, [m for m in C.TABLE_METHODS if not C.VARIANT[m].get("gpu")], C.SUBSET_LEVELS_H)
    block("TEST SUBSET, the thesis method and its ablations", C.SUBSET, [C.PROPOSED] + C.ABLATIONS, C.LEVELS_H)
    block("TEST SUBSET, the readout control", C.SUBSET, ctl, C.LEVELS_H)

    out.append(f"ESA INSTANCES, long runs ({C.LABEL[C.DEV_PROPOSED]}): score, CPU-hours, virtual rank; the board's top entry")
    for inst, variant in C.LONG_RUNS:
        r = by.get((inst, variant))
        top = B.get(inst, [(None, "")])[0]
        if r is None or r["score"] is None:
            out.append(f"  {inst:<14} -")
            continue
        rank = 1 + sum(1 for s, _ in B.get(inst, []) if s < r["score"])
        out.append(f"  {inst:<14} {r['score']:>12,}   {r['budget_s'] / 3600:>8.1f} h   #{rank}   "
                   f"top {top[0]:,} {top[1]}" if top[0] is not None else f"  {inst:<14} {r['score']:>12,}")
    out.append("")

    alerts = []
    n_lv = n_stored = n_eng = n_esa = 0
    for r in runs:
        for h, lv in r["levels"].items():
            n_lv += 1
            if lv["stored"]:
                n_stored += 1
                if lv.get("engine_ok"):
                    n_eng += 1
                if lv.get("esa_ok"):
                    n_esa += 1
                if lv.get("engine_ok") is False:
                    alerts.append(f"engine re-score MISMATCH: {r['instance']}/{r['variant']} at {h:g} h")
                if lv.get("esa_ok") is False:
                    alerts.append(f"esa_eval re-score MISMATCH: {r['instance']}/{r['variant']} at {h:g} h")
            else:
                alerts.append(f"level without a stored submission (logged score used): {r['instance']}/{r['variant']} at {h:g} h")
        if r.get("engine_ok") is False:
            alerts.append(f"engine re-score MISMATCH (current): {r['instance']}/{r['variant']}")
        if r.get("esa_ok") is False:
            alerts.append(f"esa_eval re-score MISMATCH (current): {r['instance']}/{r['variant']}")
        if (r["heartbeat_age_min"] or 0) > 30 and r["state"] in ("running", "periodic", "initial"):
            key = f"{r['instance']}/{r['variant']}"
            if key in (sup or {}).get("running", {}):
                alerts.append(f"no heartbeat for {r['heartbeat_age_min']:.0f} min: {key}")
    for p in (sup or {}).get("parked", []):
        alerts.append(f"parked after repeated failures, tried again later: {p}")
    for p, g in ((sup or {}).get("gave_up") or {}).items():
        alerts.append(f"given up at {g['budget_s'] / 3600:.2f} h after {g['failures']} failures ({g['why']}): {p}; its last submission stands")
    for inst, variant, res, chk in refs:
        if not (chk["end"] and chk["readout"]):
            alerts.append(f"reference solver's submission not confirmed: {inst}/{variant}")
    alerts = list((sup or {}).get("alerts", [])) + alerts
    out.append(f"checks: {n_lv} level scores, {n_stored} with a stored submission; engine confirmed {n_eng}, "
               f"esa_eval confirmed {n_esa} so far")
    out.append("ALERTS: " + ("none" if not alerts else f"{len(alerts)}"))
    out += ["  " + a for a in alerts[:40]]
    if len(alerts) > 40:
        out.append(f"  ... and {len(alerts) - 40} more")
    txt = "\n".join(out) + "\n"
    tmp = os.path.join(C.RESULTS, "STATUS.txt.tmp")
    with open(tmp, "w") as f:
        f.write(txt)
    os.replace(tmp, os.path.join(C.RESULTS, "STATUS.txt"))
    return txt


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="the closing pass: up to 30 minutes of esa_eval checks")
    ap.add_argument("--verify-all", action="store_true", help="esa_eval on every stored submission not yet checked")
    ap.add_argument("--esa-seconds", type=float, default=None, help="esa_eval time in this pass")
    ap.add_argument("--print", action="store_true", help="print STATUS.txt afterwards")
    a = ap.parse_args()
    import fcntl
    os.makedirs(C.STATE, exist_ok=True)
    with open(os.path.join(C.STATE, "aggregate.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        secs = None if a.verify_all else (a.esa_seconds if a.esa_seconds is not None
                                          else (ESA_SECONDS_FINAL if a.final else ESA_SECONDS))
        build(esa_seconds=secs)
    if a.print:
        print(open(os.path.join(C.RESULTS, "STATUS.txt")).read())


if __name__ == "__main__":
    main()
