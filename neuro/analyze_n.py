#!/usr/bin/env python3
"""
analyze_n.py -- the outcomes and tests of ADDENDUM-N.md, computed from the stored level submissions of neuro/runs/.

Written before any run of the addendum on a test instance and part of the registered commit. It can be run at any
time; a comparison whose runs are not all there is reported on the instances that are complete, with their number.

    python3 neuro/analyze_n.py            prints the outcomes; writes neuro/results/*.csv, outcomes_n.txt and the
                                          LaTeX tables of the thesis (neuro/results/tables/n_*.tex)
    python3 neuro/analyze_n.py --esa      also re-scores a fixed sample with esa_eval.py (slow)
    python3 neuro/analyze_n.py --runs DIR --results DIR [--tables DIR] [--prefix P]
                                          the same analysis of another set of runs (the development runs made while
                                          the method was designed: neuro/dev/README.md)

Conventions (those of thesis300/PROTOCOL.md): lower scores are better; a run without a valid ordering has score 0;
equal scores are ties and a win for nobody; a sign test drops ties; lead of A over B = (score of B - score of A) /
|score of B|; Holm's correction runs over one family of tests at a time.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "thesis300"))
sys.path.insert(0, os.path.join(REPO, "campaign"))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import ensure_built             # noqa: E402,F401  (builds the libraries if needed, before any campaign import)
import config300 as C           # noqa: E402
import run_addendum as R        # noqa: E402
import thr_engine as th         # noqa: E402

RESULTS = os.path.join(HERE, "results")
TABLES = os.path.join(RESULTS, "tables")
RUNS = R.RUNS
PREFIX = "n_"


def option(name, default):
    """--name VALUE on the command line (development use: --runs, --results, --tables, --prefix)."""
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1]
    return default
OUT = []
TESTS = {}

PAIRS = [("na", "rgxs", "one"),      # primary: the constrained network against the unlearned control
         ("na", "spk", "two"),       # what the constraints cost against the campaign's configuration
         ("na", "na-seq", "two"),    # what the adaptive threshold costs or gains
         ("spk", "rgxs", "one")]     # the campaign's configuration against the control, on this machine
LABEL = {"na": "SpikeTorso-N", "na-seq": "SpikeTorso-N one by one", "spk": "SpikeTorso", "rgxs": "control",
         "nm": "first design", "nm-seq": "first design one by one"}
GROUPS = [("dev", "development"), ("S", "small"), ("M", "medium"), ("L", "large"),
          ("test", "test set"), ("pace", "PACE exact"), ("hard", "PACE heuristic")]


def say(text=""):
    OUT.append(text)
    print(text)


def tail(k, n):
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0


def sign(win, lose, two_sided=False):
    n = win + lose
    return tail(win, n) if not two_sided else min(1.0, 2 * tail(max(win, lose), n))


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * rows[i]["p"]))
        rows[i]["p_holm"] = running


def group_of(inst):
    """The groups an instance counts in."""
    if inst in C.DEV:
        return ["dev"]
    if inst in C.PACE:
        return ["pace"]
    if inst in C.HARD:
        return ["hard"]
    return [inst[0], "test"]


# ---------------------------------------------------------------------------- reading the runs
def read_levels():
    rows = {}
    for f in sorted(glob.glob(os.path.join(RUNS, "*", "*", "levels", "L*s.json"))):
        parts = f.split(os.sep)
        inst, vdir = parts[-4], parts[-3]
        variant, _, seed = vdir.partition("@")
        lv = int(os.path.basename(f)[1:-6])
        try:
            d = json.load(open(f))
        except (OSError, ValueError):
            continue
        ex = d.get("extra", {})
        front = d.get("front", [])
        rows[(inst, variant, int(seed or 1), lv)] = {
            "instance": inst, "variant": variant, "seed": int(seed or 1), "level_s": lv, "score": int(d["score"]),
            "endpoint_width": (front[-1][0] if front and front[-1][1] == 0 else ""), "points": len(front),
            "work": ex.get("work", ""), "rounds_per_rollout": ex.get("rounds_per_rollout", ""),
            "steps_together": ex.get("time_steps_together", ""), "steps_one_by_one": ex.get("time_steps_one_by_one", ""),
            "evaluations": d.get("evaluations", ""), "file": f}
    return rows


def engine_score(path_gr, doc):
    """The score of a stored submission, recomputed by the campaign engine from its decision vectors."""
    import numpy as np
    import torso_engine as te
    eng = te.Engine(path_gr)
    pts = []
    for dv in doc["decisionVector"]:
        w = eng.fitness(np.asarray(dv[:-1], dtype=np.int32), int(dv[-1]))
        pts.append((w, int(dv[-1])))
    return -int(te.hv_points(pts, eng.n)) if pts else 0


def esa_score(path_gr, doc):
    import esa_eval
    import torso
    g = torso.Graph.load(path_gr)
    pts = [esa_eval.evaluate(dv[:-1], dv[-1], g.bits, g.n) for dv in doc["decisionVector"]]
    return -int(esa_eval.hypervolume_2d(pts, g.n))


# ---------------------------------------------------------------------------- comparisons
def compare(rows, a, b, lv, group, seed=1):
    """A against B at level lv on the instances of a group where both have the level."""
    win = tie = lose = 0
    leads = []
    for (inst, variant, s, level), r in rows.items():
        if variant != a or s != seed or level != lv or group not in group_of(inst):
            continue
        o = rows.get((inst, b, seed, lv))
        if o is None:
            continue
        sa, sb = r["score"], o["score"]
        win += sa < sb
        tie += sa == sb
        lose += sa > sb
        leads.append((sb - sa) / abs(sb) if sb else (1.0 if sa < 0 else 0.0))
    return win, tie, lose, leads


def pct(x, digits=3):
    return f"{100 * x:+.{digits}f}"


def tex_escape(s):
    return str(s).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")


def write_table(name, header, body, caption_note=""):
    """A booktabs tabular; the thesis and the paper \\input it."""
    os.makedirs(TABLES, exist_ok=True)
    cols = "l" + "r" * (len(header) - 1)
    lines = ["% written by neuro/analyze_n.py; do not edit", f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
             " & ".join(tex_escape(h) for h in header) + " \\\\", "\\midrule"]
    for row in body:
        if row is None:
            lines.append("\\midrule")
        else:
            lines.append(" & ".join(tex_escape(x) for x in row) + " \\\\")
    lines.append("\\bottomrule")
    if caption_note:                                    # where the numbers come from: a last row of the table
        lines.append(f"\\multicolumn{{{len(header)}}}{{@{{}}l}}{{\\itshape {tex_escape(caption_note)}}} \\\\")
    lines.append("\\end{tabular}")
    with open(os.path.join(TABLES, name), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    global RUNS, RESULTS, TABLES, PREFIX
    RUNS = os.path.abspath(option("--runs", RUNS))
    RESULTS = os.path.abspath(option("--results", RESULTS))
    TABLES = os.path.abspath(option("--tables", TABLES))
    PREFIX = option("--prefix", PREFIX)
    source = option("--source", "")
    os.makedirs(RESULTS, exist_ok=True)
    rows = read_levels()
    if not rows:
        say("no stored level submissions in neuro/runs/ yet")
        return 0
    levels = sorted({k[3] for k in rows})
    top = levels[-1]
    say(f"ADDENDUM-N outcomes, {len(rows)} stored level submissions, levels {levels} CPU-s")

    # ---- every score recomputed by the engine (and a sample by esa_eval)
    bad = checked = 0
    for key, r in rows.items():
        try:
            doc = json.load(open(r["file"]))
            e = engine_score(C.instance_path(r["instance"]), doc)
        except Exception as ex:                                   # a missing instance file is not a mismatch
            r["engine_check"] = f"not checked ({type(ex).__name__})"
            continue
        checked += 1
        r["engine_check"] = "ok" if e == r["score"] else f"MISMATCH {e}"
        bad += e != r["score"]
    say(f"engine re-score: {checked} submissions recomputed from their decision vectors, {bad} mismatches")
    if "--esa" in sys.argv:
        sample = [k for k in sorted(rows) if k[3] == top and (k[0] in C.OFFICIAL or k[0] in
                  {f"{x}{i:03d}" for x in "SML" for i in range(1, 11)} or k[0] in C.PACE[:10] or k[0] in C.HARD[:10]
                  or k[0] in C.DEV_SYNTH[:9])]
        mism = 0
        for k in sample:
            r = rows[k]
            e = esa_score(C.instance_path(r["instance"]), json.load(open(r["file"])))
            r["esa_check"] = "ok" if e == r["score"] else f"MISMATCH {e}"
            mism += e != r["score"]
        say(f"esa_eval re-score: {len(sample)} submissions of the fixed sample, {mism} mismatches")
    with open(os.path.join(RESULTS, "levels.csv"), "w", newline="") as f:
        cols = ["instance", "group", "variant", "seed", "level_s", "score", "endpoint_width", "points", "work",
                "rounds_per_rollout", "steps_together", "steps_one_by_one", "evaluations", "engine_check", "esa_check"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for key in sorted(rows):
            w.writerow({**rows[key], "group": "/".join(group_of(key[0]))})

    # ---- the comparisons
    comp = []
    for lv in levels:
        for g, gname in GROUPS:
            for a, b, sided in PAIRS:
                win, tie, lose, leads = compare(rows, a, b, lv, g)
                if not leads:
                    continue
                p = sign(win, lose, two_sided=(sided == "two"))
                comp.append({"level_s": lv, "group": g, "group_name": gname, "a": a, "b": b, "n": len(leads),
                             "a_better": win, "tie": tie, "b_better": lose, "p": p, "sided": sided,
                             "median_lead": st.median(leads), "min_lead": min(leads), "max_lead": max(leads)})
    for lv in levels:                                             # Holm over the tests of one level, primary apart
        fam = [c for c in comp if c["level_s"] == lv and not (c["a"] == "na" and c["b"] == "rgxs" and c["group"] == "test")]
        holm(fam)
    for c in comp:
        c.setdefault("p_holm", c["p"])
    with open(os.path.join(RESULTS, "compare.csv"), "w", newline="") as f:
        cols = ["level_s", "group", "a", "b", "n", "a_better", "tie", "b_better", "sided", "p", "p_holm",
                "median_lead", "min_lead", "max_lead"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(comp)

    say()
    prim = [c for c in comp if c["level_s"] == top and c["a"] == "na" and c["b"] == "rgxs" and c["group"] == "test"]
    if prim:
        c = prim[0]
        say(f"PRIMARY OUTCOME ({top} CPU-s, test set): SpikeTorso-N better than the learning control on "
            f"{c['a_better']} of {c['n']} instances ({c['tie']} ties, {c['b_better']} worse); exact one-sided sign "
            f"test p = {c['p']:.3g}; median lead {pct(c['median_lead'])} %"
            + ("" if c["n"] == 300 else f"  [INCOMPLETE: {c['n']} of 300 instances]"))
    else:
        say(f"PRIMARY OUTCOME: no test instance has both runs at {top} CPU-s yet")
    for lv in levels:
        say()
        say(f"--- {lv} CPU-s")
        for c in comp:
            if c["level_s"] != lv:
                continue
            say(f"{c['group_name']:<24} {LABEL[c['a']]} vs {LABEL[c['b']]}: {c['a_better']}/{c['tie']}/{c['b_better']} "
                f"of {c['n']}, median lead {pct(c['median_lead'])} % [{pct(c['min_lead'])}, {pct(c['max_lead'])}], "
                f"sign test ({c['sided']}-sided) p = {c['p']:.3g}, Holm {c['p_holm']:.3g}")

    # LaTeX: one table per level that has data, the top level first in the text
    for lv in levels:
        body = []
        last = None
        for c in comp:
            if c["level_s"] != lv:
                continue
            if last is not None and c["group"] != last:
                body.append(None)
            last = c["group"]
            body.append([c["group_name"], f"{LABEL[c['a']]} vs {LABEL[c['b']]}", c["n"],
                         f"{c['a_better']} / {c['tie']} / {c['b_better']}", pct(c["median_lead"]),
                         f"{c['p']:.2g}", f"{c['p_holm']:.2g}"])
        write_table(f"{PREFIX}compare_{lv}.tex",
                    ["Instances", "A vs B", "n", "A better / tie / B better", "Median lead of A (%)",
                     "Sign test p", "Holm"], body, source)

    # ---- the development instances one by one: score and width of the endpoint
    for lv in levels:
        have = [v for v in ("na", "na-seq", "spk", "rgxs") if any(k[1] == v and k[3] == lv and k[0] in C.DEV for k in rows)]
        body = []
        for inst in C.DEV:
            cell = [rows.get((inst, v, 1, lv)) for v in have]
            if any(cell):
                best = min(c["score"] for c in cell if c)
                body.append([inst] + [("--" if c is None else f"{c['score']:,} ({c['endpoint_width']})" + (" *" if c["score"] == best else ""))
                                      for c in cell])
        if body:
            write_table(f"{PREFIX}scores_{lv}.tex", ["Instance"] + [LABEL[v] for v in have], body, source)

    # ---- the time of a learning network: rounds and time steps per rollout, averaged over the rollouts of the last level
    say()
    body = []
    for g, gname in GROUPS:
        rr, tt, oo, ff = [], [], [], []
        for (inst, variant, s, level), r in rows.items():
            last = max(k[3] for k in rows if k[0] == inst and k[1] == variant and k[2] == s)        # the run's last level
            if variant == "na" and s == 1 and level == last and g in group_of(inst) and r["steps_together"] != "":
                n = C.n_vertices(inst)
                rr.append(float(r["rounds_per_rollout"]) / n)
                tt.append(float(r["steps_together"]) / n)
                oo.append(float(r["steps_one_by_one"]) / n)
                ff.append(th.sequential_steps(n) / float(r["steps_together"]))
        if rr:
            say(f"{gname:<24} SpikeTorso-N per rollout: rounds / n {st.median(rr):.3f} [{min(rr):.3f}, {max(rr):.3f}]; time steps / n "
                f"{st.median(tt):.1f} with the neurons of a round firing together, {st.median(oo):.1f} one after another; "
                f"{st.median(ff):.1f} times fewer than the same network under a winner-take-all [{min(ff):.1f}, {max(ff):.1f}] "
                f"({len(rr)} runs)")
            body.append([gname, len(rr), f"{st.median(rr):.2f}", f"{st.median(tt):.1f}", f"{st.median(oo):.1f}",
                         f"{st.median(ff):.1f}", f"{min(ff):.1f} to {max(ff):.1f}"])
    if body:
        write_table(PREFIX + "time.tex", ["Instances", "Runs", "Rounds / n", "Steps / n", "one by one", "Fewer steps than WTA (x)",
                                           "Range"], body, source)

    # ---- seeds of SpikeTorso-N on the subset
    seeds = sorted({k[2] for k in rows if k[1] == "na"})
    if len(seeds) > 1:
        spread, all_beat = [], 0
        insts = sorted({k[0] for k in rows if k[1] == "na" and k[2] > 1 and k[3] == top})
        for inst in insts:
            sc = [rows[(inst, "na", s, top)]["score"] for s in seeds if (inst, "na", s, top) in rows]
            ctl = rows.get((inst, "rgxs", 1, top))
            if len(sc) > 1:
                spread.append((max(sc) - min(sc)) / abs(min(sc)))
                if ctl is not None:
                    all_beat += max(sc) < ctl["score"]
        if spread:
            say()
            say(f"seeds of SpikeTorso-N at {top} CPU-s on {len(spread)} instances: median spread "
                f"{100 * st.median(spread):.4f} % of the score; every seed better than the control on {all_beat}")
            write_table(PREFIX + "seeds.tex", ["Instances", "Seeds", "Median spread (% of score)", "Every seed beats the control"],
                        [[len(spread), len(seeds), f"{100 * st.median(spread):.4f}", f"{all_beat} of {len(spread)}"]])

    with open(os.path.join(RESULTS, "outcomes_n.txt"), "w") as f:
        f.write("\n".join(OUT) + "\n")
    wrapped = []                                                  # the same text for Appendix B of the thesis
    for line in OUT:
        line = line.encode("ascii", "replace").decode("ascii")
        while len(line) > 100:
            cut = line.rfind(" ", 0, 100)
            cut = cut if cut > 40 else 100
            wrapped.append(line[:cut])
            line = "      " + line[cut:].lstrip()
        wrapped.append(line)
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(TABLES, PREFIX + "outcomes.txt"), "w") as f:
        f.write("\n".join(wrapped) + "\n")
    with open(os.path.join(RESULTS, "outcomes_n.json"), "w") as f:
        json.dump({"levels": levels, "comparisons": comp}, f, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
