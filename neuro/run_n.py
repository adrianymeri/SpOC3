#!/usr/bin/env python3
"""
run_n.py -- run (or resume) one variant of the addendum on one instance: the campaign's run launcher with the
addendum's methods added (campaign/run_method.py and campaign/common.py are used unchanged).

    python3 neuro/run_n.py --variant na --instance data/synth-1.gr --run-dir neuro/runs/synth-1/na --until-budget 600

Variants (neuro/ADDENDUM-N.md): na, na-seq (neuro/methods_nm.py; nm, nm-seq, nm-fp are the first design, development only); spk (the configuration the campaign's
phase A picked: gbs with stars and restarts); rgxs (the learning control with stars); any campaign method by its
own key. --levels 60,180,600 stores the submission the run has at each of these CPU-seconds in
<run-dir>/levels/L<seconds>s.json, as the campaign's supervisor does at its levels.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "campaign"))
sys.path.insert(0, HERE)

import ensure_built             # noqa: E402,F401  (builds the libraries if needed, before any campaign import)
from common import Runner       # noqa: E402
import methods_nm               # noqa: E402

# variant -> (method key, parameters). spk and rgxs are the campaign's picks of 24 December 2026
# (thesis300/state/selection.json on the server; the workbook's tab Thesis300)
VARIANTS = {
    "na": ("na", {}),
    "na-seq": ("na-seq", {}),
    "nm": ("nm", {}),
    "nm-seq": ("nm-seq", {}),
    "nm-fp": ("nm-fp", {}),
    "spk": ("gbs", {"star": True, "restart": True}),
    "spk-local": ("gbs", {"star": True, "restart": True, "mask": methods_nm.LOCAL, "start": "network"}),
    "rgxs": ("rgx", {"star": True}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--until-budget", type=float, required=True, help="CPU-seconds of the run's own process")
    ap.add_argument("--levels", default="", help="comma-separated CPU-seconds at which the submission is stored")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--param", action="append", default=[], help="key=value (JSON) for development runs; not in the addendum")
    a = ap.parse_args()
    reg = methods_nm.registry()
    key, params = VARIANTS.get(a.variant, (a.variant, {}))
    params = dict(params)
    for kv in a.param:
        k, v = kv.split("=", 1)
        try:
            params[k] = json.loads(v)
        except ValueError:
            params[k] = v
    unknown = set(params) - set(reg[key].defaults) if key in reg else set()
    if unknown:
        raise SystemExit(f"{key} has no parameter {', '.join(sorted(unknown))}")
    if key not in reg:
        raise SystemExit(f"unknown variant {a.variant}; known: {', '.join(sorted(set(VARIANTS) | set(reg)))}")
    levels = sorted({float(x) for x in a.levels.split(",") if x} | {a.until_budget})
    levels = [x for x in levels if x <= a.until_budget]
    os.makedirs(os.path.join(a.run_dir, "levels"), exist_ok=True)
    reason = "slice-done"
    for lv in levels:
        out = os.path.join(a.run_dir, "levels", f"L{int(lv)}s.json")
        if os.path.exists(out):
            continue
        r = Runner(reg[key], a.run_dir, a.instance, seed=a.seed, params=dict(params), until_budget=lv, quiet=True)
        reason = r.run()
        if reason != "slice-done":
            break
        best = os.path.join(a.run_dir, "best.json")
        st = json.load(open(os.path.join(a.run_dir, "status.json")))
        doc = json.load(open(best))
        doc["level_s"] = lv
        doc["variant"] = a.variant
        doc["seed"] = a.seed
        doc["extra"] = st.get("extra", {})
        doc["front"] = st.get("front", [])
        tmp = out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(doc, f)
        os.replace(tmp, out)
        r.ctx._logf.close()
        r._lockf.close()
        if not a.quiet:
            print(f"{a.variant} on {os.path.basename(a.instance)} seed {a.seed}: {lv:.0f} CPU-s, score {doc['score']:,}",
                  flush=True)
    return 0 if reason == "slice-done" else 1


if __name__ == "__main__":
    sys.exit(main())
