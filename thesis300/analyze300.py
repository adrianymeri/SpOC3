#!/usr/bin/env python3
"""
analyze300.py -- the outcomes and tests of PROTOCOL.md, section 6, computed from the stored level submissions.

Part of the commit that is frozen before the first test-set run, so that the analysis, like the campaign, was
written before any result was seen. It can be run at any time; a comparison whose runs are not all there yet is
printed as incomplete and tested on nothing.

    python3 thesis300/analyze300.py            prints the outcomes, writes results/outcomes.txt and results/outcomes.json

Conventions (PROTOCOL.md): lower scores are better; a run without a valid ordering has score 0 and ranks last; equal
best scores are ties and a win for nobody; a sign test drops ties; Holm's correction runs over one family of tests at
a time: "secondary", "ablations at 4 h", "ablations at 1 h", "frozen networks".
"""
from __future__ import annotations

import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aggregate300 as A  # noqa: E402
import config300 as C  # noqa: E402

OUT, DATA, TESTS = [], {}, {}


def say(text=""):
    OUT.append(text)
    print(text)


# ------------------------------------------------------------------- tests

def tail(k, n):
    """P(X >= k) for X ~ Binomial(n, 1/2)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0


def sign(win, lose, two_sided=False):
    n = win + lose
    if not two_sided:
        return tail(win, n)
    return min(1.0, 2 * tail(max(win, lose), n))


def wilcoxon(d, two_sided=False):
    """Signed-rank test on paired relative differences (positive: the first is better); None if all are zero."""
    d = [x for x in d if x != 0]
    if not d:
        return None
    from scipy.stats import wilcoxon as w
    return float(w(d, alternative="two-sided" if two_sided else "greater").pvalue)


def register(family, name, p):
    """A p-value that belongs to a family of tests; its Holm-corrected value is filled in at the end."""
    TESTS.setdefault(family, []).append([name, p, None])


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i][1])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * rows[i][1]))
        rows[i][2] = running


# ------------------------------------------------------------------- scores

BY = {}


def score(inst, variant, h):
    """The level's score; 0 without a valid ordering; None if the run has not reached the level."""
    r = BY.get((inst, variant))
    lv = None if r is None else r["levels"].get(h)
    if lv is None:
        return None
    return 0 if lv["score"] == A.NO_VALID else lv["score"]


def gpu_score(inst, h):
    """cuda-torso at level h, or at the highest level below it that it has reached (PROTOCOL.md, primary outcome)."""
    for x in sorted([x for x in C.GPU_LEVELS_H if x <= h], reverse=True):
        s = score(inst, C.GPU_METHOD, x)
        if s is not None:
            return s, x
    return None, None


def gpu_skipped():
    """The instances that state/gpu_skip leaves out (a run the GPU cannot hold)."""
    try:
        with open(os.path.join(C.STATE, "gpu_skip")) as f:
            return {x.strip() for x in f if x.strip()}
    except OSError:
        return set()


GPU_KEYS = set(C.GPU_KEYS)
SKIPPED = gpu_skipped()
OVER = os.path.exists(os.path.join(C.STATE, "STOP"))       # the campaign has stopped: nothing missing will come any more


def others(inst, h):
    """({method: score} of the methods SpikeTorso is compared with at level h, or None if one is missing; how
    cuda-torso stands there: "" at the level, "lower" at a lower level, "absent" without any)."""
    out, gpu = {}, ""
    for m in C.TABLE_METHODS:
        if m == C.PROPOSED:
            continue
        if C.VARIANT[m].get("gpu"):
            if h > max(C.GPU_LEVELS_H) or (inst, m) not in GPU_KEYS:
                continue
            s, x = gpu_score(inst, h)
            if s is None and (OVER or inst in SKIPPED):
                gpu = "absent"
                continue
            if s is not None and x != h:
                gpu = "lower"
        else:
            s = score(inst, m, h)
        if s is None:
            return None, ""
        out[m] = s
    return out, gpu


def rel(a, b):
    """How much better a is than b, relative to b."""
    return (b - a) / abs(b) if b else (0.0 if a == b else 1.0)


def pct(x):
    return f"{100 * x:+.4f}%"


def compare(pairs, name, family=None, two_sided=False, test_name=None):
    """pairs: [(a, b)] scores, a against b. Prints and returns the counts, the tests and the median difference."""
    win, lose = sum(a < b for a, b in pairs), sum(a > b for a, b in pairs)
    tie, d = len(pairs) - win - lose, [rel(a, b) for a, b in pairs]
    p, w = sign(win, lose, two_sided), wilcoxon(d, two_sided)
    if family:
        register(family, test_name or name, p)
    r = {"n": len(pairs), "better": win, "equal": tie, "worse": lose, "p_sign": p, "p_wilcoxon": w,
         "median": st.median(d) if d else None, "min": min(d) if d else None, "max": max(d) if d else None}
    say(f"  {name}: better {win}, equal {tie}, worse {lose} of {len(pairs)}; median {pct(r['median'])} "
        f"(from {pct(r['min'])} to {pct(r['max'])}); sign test p = {p:.3g}" + (f", signed-rank p = {w:.3g}" if w is not None else ""))
    return r


def groups(insts):
    fams = [f for f in C.FAMILIES + ["pace", "hard"] if any(C.FAMILY[i] == f for i in insts)]
    return ([("all", insts)] if len(fams) > 1 else []) + [(f, [i for i in insts if C.FAMILY[i] == f]) for f in fams]


# ----------------------------------------------------------------- outcomes

def main_comparison(title, insts, h, key, primary=False):
    rows = {i: others(i, h) for i in insts}
    own = {i: score(i, C.PROPOSED, h) for i in insts}
    ok = [i for i in insts if own[i] is not None and rows[i][0] is not None]
    say(f"\n{title}, {h:g} h: {len(ok)} of {len(insts)} instances complete")
    if len(ok) < len(insts):
        say("  incomplete: not tested")
        return
    sub = [i for i in ok if rows[i][1]]
    for what, text in (("lower", "stands at a lower level"), ("absent", "has no level, and is left out,")):
        k = sum(rows[i][1] == what for i in ok)
        if k:
            say(f"  cuda-torso {text} on {k} instances")
    res = {}
    for f, ii in groups(insts):
        res[f] = compare([(own[i], min(rows[i][0].values())) for i in ii], f"{f}: {C.NAME} against the best other method",
                         None if primary and f == "all" else "secondary", test_name=f"{title}, {h:g} h, {f}")
        ranks = {}
        for i in ii:
            v = {**rows[i][0], C.PROPOSED: own[i]}
            for m, s in v.items():
                ranks.setdefault(m, []).append(1 + sum(1 for x in v.values() if x < s))
        res[f]["mean_rank"] = {m: sum(r) / len(r) for m, r in ranks.items()}
        say("     mean rank: " + ", ".join(f"{C.LABEL[m]} {r:.2f}" for m, r in sorted(res[f]["mean_rank"].items(), key=lambda x: x[1])))
    if sub:
        rest = [i for i in ok if not rows[i][1]]
        if rest:
            res["all methods at the level"] = compare([(own[i], min(rows[i][0].values())) for i in rest], "only instances where all methods have the level")
    DATA.setdefault(key, {})[f"{h:g}"] = res


def pairwise(title, insts, a, b, h, key, family="secondary", two_sided=False, by_family=True):
    """Variant a against variant b at level h, per family."""
    v = {i: (score(i, a, h), score(i, b, h)) for i in insts}
    if any(None in x for x in v.values()):
        n = sum(None not in x for x in v.values())
        say(f"  {title}, {h:g} h: incomplete ({n} of {len(insts)})")
        return None
    out = {}
    for f, ii in (groups(insts) if by_family else [("all", insts)]):
        if by_family and f == "all":
            continue
        out[f] = compare([v[i] for i in ii], f"{title}, {h:g} h, {f}", family, two_sided)
    DATA.setdefault(key, {})[f"{a} / {b} / {h:g} h"] = out
    return out


def ablations(h, key):
    say(f"\nABLATIONS at {h:g} h: the full method against each variant on the {len(C.SUBSET)} instances (better: the full method)")
    fam = f"ablations at {h:g} h"
    for v in C.ABLATIONS:
        pairwise(C.LABEL[v], C.SUBSET, C.PROPOSED, v, h, key, fam, two_sided=True)
    if len(TESTS.get(fam, [])) != 3 * len(C.ABLATIONS):
        say("  (the verdicts need every variant)")
        return
    holm(TESTS[fam])
    adds = {f"{C.PROPOSED}-{x}" for x in ("trees", "star", "rest")}
    say("  verdicts (Holm-corrected sign tests):")
    for v in C.ABLATIONS:
        words = []
        for f in C.FAMILIES:
            name = f"{C.LABEL[v]}, {h:g} h, {f}"
            p = next(t[2] for t in TESTS[fam] if t[0] == name)
            r = DATA[key][f"{C.PROPOSED} / {v} / {h:g} h"][f]
            full = r["better"] > r["worse"]
            word = "no measurable difference" if p >= 0.05 else ("helps" if full != (v in adds) else "hurts")
            words.append(f"{f}: {word} (p = {p:.3g})")
        say(f"    {C.LABEL[v]}: the part it changes " + "; ".join(words))


def seeds():
    say("\nSEEDS")
    for h in (4, 8):
        ii = [i for i in C.SUBSET if all(score(i, v, h) is not None for m in [C.PROPOSED] + C.SEEDED for v in (m, f"{m}@2"))]
        if len(ii) < len(C.SUBSET):
            say(f"  two seeds at {h} h: incomplete ({len(ii)} of {len(C.SUBSET)})")
            continue
        for m in C.SEEDED:
            k = sum(max(score(i, C.PROPOSED, h), score(i, f"{C.PROPOSED}@2", h)) < min(score(i, m, h), score(i, f"{m}@2", h)) for i in ii)
            say(f"  at {h} h the worse seed of {C.NAME} beats the better seed of {C.LABEL[m]} on {k} of {len(ii)}")
        for m in [C.PROPOSED] + C.SEEDED:
            d = [abs(rel(score(i, m, h), score(i, f"{m}@2", h))) for i in ii]
            say(f"     spread of {C.LABEL[m]}'s two seeds: median {100 * st.median(d):.4f}%, largest {100 * max(d):.4f}%")
    names = [C.PROPOSED] + [f"{C.PROPOSED}@{k}" for k in C.SEEDS_ALL]
    for h in C.SHORT_LEVELS_H:
        for hh in (h, 4, 8):
            rows = [(max(score(i, v, h) for v in names), others(i, hh)[0]) for i in C.TEST
                    if all(score(i, v, h) is not None for v in names) and others(i, hh)[0] is not None]
            if len(rows) < len(C.TEST):
                say(f"  three seeds at {h:g} h against the others at {hh:g} h: incomplete ({len(rows)} of {len(C.TEST)})")
                continue
            k = sum(a < min(b.values()) for a, b in rows)
            say(f"  every seed of {C.NAME} at {h:g} h beats the best other method at {hh:g} h on {k} of {len(rows)}")
            DATA.setdefault("seeds", {})[f"{h:g} against {hh:g}"] = k


def frozen_networks():
    say("\nFROZEN NETWORKS (phase Z): as many rollouts of the networks as of the control, no learning")
    folder = os.path.join(C.RESULTS, "zeroshot")
    R = {i: A.read_json(os.path.join(folder, i + ".json")) for i in C.TEST + C.PACE + C.HARD}
    for f, ii in groups(C.TEST + C.PACE + C.HARD):
        if f == "all":
            continue
        ii = [i for i in ii if R[i]]
        if not ii:
            say(f"  {f}: nothing yet")
            continue
        DATA.setdefault("frozen", {})[f] = compare([(R[i]["local"]["score"], R[i]["control"]["score"]) for i in ii], f"{f}: networks against control",
                                                   "frozen networks", two_sided=True)
        for h in (1, 4):
            b = [(R[i]["local"]["score"], others(i, h)[0]) for i in ii if others(i, h)[0] is not None]
            if len(b) == len(ii):
                say(f"     ahead of the best other method at {h} h on {sum(a < min(x.values()) for a, x in b)} of {len(b)}")


def reference_solvers():
    say("\nTREEWIDTH SOLVERS (phase K), 1 CPU-hour each, against SpikeTorso's 1-hour level")
    refs = {(i, v): r for i, v, r, _ in A.references(0)}
    for v in C.REFERENCES:
        for key, what in (("score_end", "read at the end"), ("score_readout", "read by the torso readout")):
            for f, ii in groups(C.TEST + C.PACE + C.HARD):
                if f == "all":
                    continue
                ii = [i for i in ii if (i, v) in refs and score(i, C.PROPOSED, C.REFERENCE_H) is not None]
                if len(ii) == sum(C.FAMILY[i] == f for i in C.TEST + C.PACE + C.HARD):
                    DATA.setdefault("solvers", {})[f"{v} / {key} / {f}"] = compare(
                        [(score(i, C.PROPOSED, C.REFERENCE_H), refs[(i, v)][key]) for i in ii], f"{C.LABEL[v]}, {what}, {f}",
                        "secondary" if key == "score_readout" else None)
                else:
                    say(f"  {C.LABEL[v]}, {what}, {f}: incomplete ({len(ii)})")


def ceilings():
    say("\nCERTIFIED CEILINGS: share of the room between SpikeTorso's start and the ceiling that is closed (median)")
    ceil = A.read_json(os.path.join(C.RESULTS, "ceilings.json"), {}) or {}
    for f, insts in groups(C.TEST + C.PACE + C.HARD):
        if f == "all":
            continue
        for h in (1, 2, 4, 8):
            own, best = [], []
            for i in insts:
                s0, s1, b = A.start_score(BY, i, C.PROPOSED), score(i, C.PROPOSED, h), others(i, h)[0]
                c = (ceil.get(i) or {}).get("ceiling")
                if None in (s0, s1, b, c) or s0 <= c:
                    continue
                own.append((s0 - s1) / (s0 - c))
                best.append((s0 - min(b.values())) / (s0 - c))
            if len(own) == len(insts):
                say(f"  {f}, {h} h: {C.NAME} {100 * st.median(own):.1f}%, best other method {100 * st.median(best):.1f}%")


def main():
    BY.update({(r["instance"], r["variant"]): r for r in A.collect(0)})
    say(f"Outcomes of PROTOCOL.md, section 6. Configuration: " + (C.SELECTED["decision"] if C.SELECTED else "not selected yet"))
    H = max(C.MAIN_LEVELS_H)
    say("\nPRIMARY OUTCOME")
    main_comparison("TEST SET", C.TEST, H, "test", primary=True)
    say("\nSECONDARY OUTCOMES")
    for h in C.LEVELS_H:
        if h != H:
            main_comparison("TEST SET", C.TEST, h, "test")
    for h in C.SUBSET_LEVELS_H:
        main_comparison("PACE 2017 FAMILY", C.PACE, h, "pace")
        main_comparison("HARD PACE FAMILY", C.HARD, h, "hard")
    ctl = C.LEARNING_CONTROL
    say(f"\nWHAT THE LEARNING ADDS: {C.NAME} against {C.LABEL[ctl]}")
    for insts, levels in ((C.TEST, C.LEVELS_H), (C.PACE, C.SUBSET_LEVELS_H), (C.HARD, C.SUBSET_LEVELS_H)):
        for h in levels:
            pairwise("learning", insts, C.PROPOSED, ctl, h, "learning")
    say("\nWHAT THE READOUT GIVES WITH NO LEARNING: the control against the best other method")
    for insts, levels in ((C.TEST, C.LEVELS_H), (C.PACE, C.SUBSET_LEVELS_H), (C.HARD, C.SUBSET_LEVELS_H)):
        for h in levels:
            for f, ii in groups(insts):
                v = [(score(i, ctl, h), others(i, h)[0]) for i in ii]
                if f != "all" and all(a is not None and b is not None for a, b in v):
                    DATA.setdefault("control", {})[f"{f} / {h:g} h"] = compare([(a, min(b.values())) for a, b in v], f"control, {h:g} h, {f}")
    for h in (H, C.LEVELS_H[0]):
        ablations(h, "ablations")
    say(f"\nTHE READOUT ON EARLIER METHODS at {H:g} h, {len(C.SUBSET)} instances")
    for x in C.READOUT_CONTROLS:
        m = x.split("x")[0]
        pairwise(f"{C.NAME} against {C.LABEL[x]}", C.SUBSET, C.PROPOSED, x, H, "readout")
        pairwise(f"{C.LABEL[x]} against {C.LABEL[m]}", C.SUBSET, x, m, H, "readout")
    seeds()
    frozen_networks()
    reference_solvers()
    ceilings()
    say("\nTESTS AFTER HOLM'S CORRECTION")
    for fam, rows in TESTS.items():
        holm(rows)
        say(f"  {fam}: {len(rows)} tests, {sum(r[2] < 0.05 for r in rows)} significant at 0.05")
        for name, p, q in rows:
            say(f"    {name}: p = {p:.3g}, corrected {q:.3g}" + ("  *" if q < 0.05 else ""))
    os.makedirs(C.RESULTS, exist_ok=True)
    with open(os.path.join(C.RESULTS, "outcomes.txt"), "w") as f:
        f.write("\n".join(OUT) + "\n")
    with open(os.path.join(C.RESULTS, "outcomes.json"), "w") as f:
        json.dump({"outcomes": DATA, "tests": {k: [{"name": n, "p": p, "p_holm": q} for n, p, q in v] for k, v in TESTS.items()}}, f, indent=1)


if __name__ == "__main__":
    main()
