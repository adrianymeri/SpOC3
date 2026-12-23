#!/usr/bin/env python3
"""Apply the phase-A rule of PROTOCOL.md section 8, exactly as it is written there.

    python3 thesis300/phase_a_rule.py            reads results/table_dev.csv, writes state/phase_a_rule.json

At 2 hours on the 33 development instances, a variant replaces the default when it is better than SpikeTorso on at
least 23 of them (exact one-sided sign test, p = 0.018) and its median relative difference is not negative in any of
the three families. The rule applies to boosted trees (switched on), to each part (switched off) and to weight
perturbation alone, which takes precedence over the single parts; boosted trees and restarts are switched on, strictly
local inputs replace all inputs. gbs-w8 is a hardware constraint and never changes the default; the variants without
the readout and without the fill inputs are reported only. With eight candidates the chance that at least one passes
by luck, if none is better, is at most 8 x 0.018 = 14 per cent. unlock_test.sh refuses to open the test set until this has been run.
"""
import csv
import json
import math
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config300 as C  # noqa: E402

NEED = 23
# the variants the rule names; the others (no extraction, no fill inputs, 8-bit weights) are printed for information
RULE = ["gbs-trees", "gbs-rest", "gbs-noplastic", "gbs-nogrow", "gbs-nopolish", "gbs-nospike", "gbs-local", "gbs-linear"]
LEVEL = float(os.environ.get("PHASE_A_LEVEL", 2))


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(C.RESULTS, "table_dev.csv"))) if float(r["level_h"]) == LEVEL]
    if len(rows) != len(C.DEV):
        raise SystemExit(f"phase A is not complete at {LEVEL:g} h: {len(rows)} of {len(C.DEV)} development instances")
    out, switch = {}, []
    base = C.LABEL[C.PROPOSED]
    print(f"phase A at {LEVEL:g} h on {len(rows)} development instances; a variant needs {NEED} wins and no negative family median\n")
    print(f"{'variant':<40}{'better':>7}{'equal':>7}{'worse':>7}{'p (1-sided)':>13}   median difference: small / medium / large")
    for v in C.ABLATIONS:
        d = []
        for r in rows:
            a, b = r[base], r[C.LABEL[v]]
            if a in ("", "no valid yet") or b == "":
                raise SystemExit(f"{v}: no level score on {r['instance']}")
            a, b = int(a), (0 if b == "no valid yet" else int(b))
            d.append((r["family"], (a - b) / abs(a)))                       # positive: the variant is better
        win, tie, lose = (sum(1 for _, x in d if x > 0), sum(1 for _, x in d if x == 0), sum(1 for _, x in d if x < 0))
        k = win + lose
        p = sum(math.comb(k, i) for i in range(win, k + 1)) / 2 ** k if k else 1.0
        med = {f: statistics.median([x for g, x in d if g == f]) for f in C.FAMILIES}
        meets = win >= NEED and all(m >= 0 for m in med.values())
        out[v] = {"better": win, "equal": tie, "worse": lose, "p_one_sided": p, "median_by_family": med, "meets_rule": meets}
        print(f"{C.LABEL[v]:<40}{win:>7}{tie:>7}{lose:>7}{p:>13.3g}   " + " / ".join(f"{100 * med[f]:+.4f}%" for f in C.FAMILIES)
              + (("   MEETS THE RULE" if v in RULE else "   (not in the rule)") if meets else ""))
        if meets and v in RULE:
            switch.append(v)
    if "gbs-linear" in switch:                                 # it replaces the three parts it leaves out
        switch = [v for v in switch if v not in ("gbs-noplastic", "gbs-nogrow", "gbs-nopolish")]
    verdict = "the default stays as it is" if not switch else "the default changes: " + ", ".join(C.LABEL[v] for v in switch)
    print(f"\nDECISION: {verdict}")
    os.makedirs(C.STATE, exist_ok=True)
    with open(os.path.join(C.STATE, "phase_a_rule.json"), "w") as f:
        json.dump({"when": time.strftime("%Y-%m-%d %H:%M:%S"), "level_h": LEVEL, "needed": NEED, "variants": out,
                   "changes": switch, "decision": verdict}, f, indent=1)
    if switch:
        print("Do not unlock yet: the change has to be made in the code, tested and committed first.")


if __name__ == "__main__":
    main()
