"""The readout applied to the OLA 2027 methods' stored final submissions (snapshot of 11 Nov): markdown table."""
import json, os, sys
sys.path.insert(0, "/home/claude/work/dev/thesis300"); sys.path.insert(0, "/home/claude/work/dev/campaign")
import numpy as np
import torso_engine as te, gbs_engine as ge
import extract_control as X
SNAP = "/home/claude/snap/ola2027-20261111-2323/runs"
methods = ["fcmaes", "hri", "cuda_torso", "hc", "ea1", "ea2", "nsga2", "ne1", "ne2"]
label = {"fcmaes": "fcmaes", "hri": "Team HRI", "cuda_torso": "Spacekangaroos", "hc": "Hill Climbing", "ea1": "EA-1", "ea2": "EA-2",
         "nsga2": "EA-3", "ne1": "NE-1", "ne2": "NE-2"}
insts = sys.argv[1:] or ["small-graph", "synth-1", "medium-graph", "synth-4", "large-graph", "synth-6"]
res = {}
for inst in insts:
    eng = te.Engine(f"/home/claude/work/SpOC3/data/{inst}.gr")
    dec = ge.Decoder(eng, np.zeros((eng.n, 1), dtype=np.float32))
    for m in methods:
        p = f"{SNAP}/{inst}/{m}/best.json"
        if not os.path.exists(p): continue
        best = json.load(open(p)); best = best[0] if isinstance(best, list) else best
        r = X.with_extraction(eng, dec, best)
        if r is None: continue
        res[(inst, m)] = (r[0], r[1])
        print(inst, m, r[0], r[1], r[0] - r[1], flush=True)
json.dump({f"{k[0]}|{k[1]}": v for k, v in res.items()}, open("/home/claude/pilot/readout_table.json", "w"))
print("| Method | " + " | ".join(insts) + " |")
print("|---|" + "---:|" * len(insts))
for m in methods:
    cells = []
    for inst in insts:
        v = res.get((inst, m))
        cells.append("" if v is None else f"{v[0] - v[1]:+,}")
    print(f"| {label[m]} | " + " | ".join(cells) + " |")
