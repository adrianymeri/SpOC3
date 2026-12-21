"""Time-to-target on the ESA instances: SpikeTorso (final dev runs) vs the nine OLA 2027 methods (snapshot 11 Nov)."""
import csv, json, os
SNAP = "/home/claude/snap/ola2027-20261111-2323/runs"
PIL = "/home/claude/pilot/runs"
BOARD = {"small-graph": [(-1829919, "Spacekangaroos"), (-1829917, "jakeforsey"), (-1829891, "fcmaes"), (-1829808, "Team HRI")],
         "medium-graph": [(-1745122, "Team HRI"), (-1736698, "jakeforsey"), (-1733729, "Spacekangaroos"), (-1732287, "anonymous3207")],
         "large-graph": [(-5493062, "Spacekangaroos"), (-5491042, "Team HRI"), (-5479264, "fcmaes"), (-5433672, "jakeforsey")]}
def rows(p):
    out = []
    if not os.path.exists(p): return out
    for r in csv.DictReader(open(p)):
        try:
            out.append((float(r["budget_s"]), int(float(r["score"]))))
        except Exception:
            pass
    return out
def t_to(rs, target):
    for b, s in rs:
        if s != 0 and s <= target:
            return b
    return None
def fmt_t(t, gpu=False):
    if t is None: return "not reached"
    u = "GPU-" if gpu else "CPU-"
    if t < 120: return f"{t:.0f} {u}s"
    if t < 7200: return f"{t/60:.1f} {u}min"
    return f"{t/3600:.1f} {u}h"
for inst in ("small-graph", "medium-graph", "large-graph"):
    print("=" * 30, inst)
    sp = sorted(rows(f"{PIL}/Z_base_s1/{inst}/gbs/anytime.csv") + ([] if inst == "small-graph" else []))
    sp600 = rows(f"{PIL}/Z600_s1/{inst}/gbs/anytime.csv")
    best_sp = min([s for _, s in sp + sp600 if s != 0])
    ola = {}
    for m in sorted(os.listdir(f"{SNAP}/{inst}")):
        rs = rows(f"{SNAP}/{inst}/{m}/anytime.csv")
        if rs:
            ola[m] = rs
    ola_best = min((min(s for _, s in rs if s != 0), m) for m, rs in ola.items() if any(s != 0 for _, s in rs))
    targets = BOARD[inst][:2] + [(ola_best[0], f"OLA best ({ola_best[1]})")]
    for tgt, lab in targets:
        a = t_to(sp, tgt); b = t_to(sp600, tgt)
        t = a if a is not None else b
        print(f"  target {tgt:,} ({lab}): SpikeTorso {fmt_t(t)}", end="")
        for m, rs in ola.items():
            tt = t_to(rs, tgt)
            if tt is not None:
                print(f" | {m} {fmt_t(tt, m == 'cuda_torso')}", end="")
        print()
    print(f"  SpikeTorso best: {best_sp:,}; OLA methods' final scores and budgets:")
    for m, rs in ola.items():
        fin = rs[-1]
        bb = min((b for b, s in rs if s == min(x for _, x in rs if x != 0)), default=None)
        print(f"    {m:10} final {fin[1]:>11,} at {fmt_t(fin[0], m=='cuda_torso')}; best reached at {fmt_t(bb, m=='cuda_torso')}")
