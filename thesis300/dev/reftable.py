"""Server reference table from a snapshot: score of each method on each instance at given CPU budgets (seconds)."""
import csv, json, os, sys
snap = sys.argv[1]
budgets = [int(x) for x in sys.argv[2:]] or [600, 3600, 7200, 14400, 28800, 57600]
methods = ["fcmaes", "hri", "cuda_torso", "hc", "ea1", "ea2", "nsga2", "ne1", "ne2"]
def curve(path):
    out = []
    try:
        rows = list(csv.reader(open(path)))
    except OSError:
        return out
    for r in rows[1:]:
        try:
            out.append((float(r[0]), int(r[2])))
        except (ValueError, IndexError):
            pass
    return out
def at(c, b):
    best = None
    for t, s in c:
        if t <= b + 0.5:
            best = s
    return best
insts = sorted(os.listdir(os.path.join(snap, "runs")), key=lambda s: (0 if not s.startswith("synth") else 1, int(s.split("-")[1]) if s.startswith("synth") else 0, s))
table = {}
for inst in insts:
    for m in methods:
        c = curve(os.path.join(snap, "runs", inst, m, "anytime.csv"))
        table[(inst, m)] = [at(c, b) for b in budgets]
json.dump({"budgets": budgets, "methods": methods, "insts": insts,
           "table": {f"{k[0]}|{k[1]}": v for k, v in table.items()}}, open("/home/claude/pilot/reftable.json", "w"))
for bi, b in enumerate(budgets):
    print(f"\n== budget {b} s ({b/3600:.2f} h)")
    print(f"{'instance':14}" + "".join(f"{m:>12}" for m in methods) + "   best-cpu   leader")
    for inst in insts:
        vals = [table[(inst, m)][bi] for m in methods]
        cpu = [(v, m) for v, m in zip(vals, methods) if v is not None and m != "cuda_torso"]
        bc = min(cpu) if cpu else (None, "")
        print(f"{inst:14}" + "".join(f"{(v if v is not None else 0):>12,}" for v in vals) + f"   {bc[0] if bc[0] else 0:>10,} {bc[1]}")
