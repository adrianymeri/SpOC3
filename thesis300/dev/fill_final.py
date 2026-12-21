"""Numbers for thesis300/METHOD.md from the final development runs (tag Z, final code).
usage: fill_final.py <template> <out> [--checks <text file>] [--notes <json with texts>]
Without --notes the interpretive placeholders stay; the tables are filled and printed."""
import csv, json, os, subprocess, sys

args = sys.argv[1:]
src, dst = args[0], args[1]
opts = dict(zip(args[2::2], args[3::2]))
ref = json.load(open("reftable.json")); B = ref["budgets"]; M = ref["methods"]; T = ref["table"]
LAB = {"fcmaes": "CMA-ES stand-in", "hri": "Team HRI (re-impl.)", "cuda_torso": "cuda-torso (GPU)", "hc": "Hill Climbing",
       "ea1": "EA-1", "ea2": "EA-2", "nsga2": "EA-3", "ne1": "NE-1", "ne2": "NE-2"}
_LAB = {"EA-1 MEMETIC-PERM": "ea1", "EA-2 TORSO-QD": "ea2", "EA-3 NSGA-II": "nsga2", "NE-1 ANE": "ne1", "NE-2 AQD-NE": "ne2",
        "Team HRI": "hri", "Hill Climbing": "hc", "fcmaes": "fcmaes"}
OLA16 = {}
for r in csv.DictReader(open("/home/claude/snap/ola2027-20261111-2323/results/fair_synthetic.csv")):
    if r["level_h"] in ("16", "16.0"):
        for L, m in _LAB.items():
            if r.get(L):
                OLA16[(r["instance"], m)] = int(float(r[L]))


def refbest(inst, b):
    bi = B.index(b)
    vals = []
    for m in M:
        v = T.get(f"{inst}|{m}", [None] * len(B))[bi]
        if b == 57600 and (inst, m) in OLA16:
            v = OLA16[(inst, m)]
        if v:
            vals.append((v, m))
    return min(vals) if vals else (None, "")


def status(tag, inst, method="gbs"):
    p = f"runs/{tag}/{inst}/{method}/status.json"
    if not os.path.exists(p):
        return None
    s = json.load(open(p))
    return s if s.get("state") == "slice-done" else None


def score(tag, inst, method="gbs", need=None):
    s = status(tag, inst, method)
    if s is None or (need and s.get("budget_s", 0) < need - 1):
        return None
    return s["score"]


def endpoint(tag, inst, method="gbs"):
    s = status(tag, inst, method)
    if s is None:
        return None
    fr = s.get("front") or []
    return fr[-1][0] if fr else None


S = [1, 2, 3, 8, 9, 10, 11, 12, 13, 14]; Mm = [4, 5, 15, 16, 17, 18, 19, 20, 21, 22]; L = [6, 7, 23, 24, 25, 26, 27, 28, 29, 30]
fam = {"small-graph": "small", "medium-graph": "medium", "large-graph": "large"}
for i in S: fam[f"synth-{i}"] = "small"
for i in Mm: fam[f"synth-{i}"] = "medium"
for i in L: fam[f"synth-{i}"] = "large"
f = lambda x: "" if x is None else f"{x:,}"
out = {}

# ---- ESA instances
board = {"small-graph": (-1829919, "Spacekangaroos"), "medium-graph": (-1745122, "Team HRI"), "large-graph": (-5493062, "Spacekangaroos")}
ola_end = {"small-graph": (-1829665, "cuda-torso, 48 GPU-h"), "medium-graph": (-1746780, "NE-2, 621.6 CPU-h"),
           "large-graph": (-5495794, "NE-1, 621.5 CPU-h")}
esa = ["| Instance | SpikeTorso, 3 CPU-min | SpikeTorso, 10 CPU-min | Best of nine in the OLA 2027 campaign (11 Nov) | ESA leaderboard, first place (13 Oct 2026) |",
       "|---|---:|---:|---:|---:|"]
for inst in ("small-graph", "medium-graph", "large-graph"):
    a = score("Z_base_s1", inst); b = score("Z600_s1", inst, need=600)
    esa.append(f"| {inst} | {f(a)} | {f(b) if b is not None else 'not run'} | {f(ola_end[inst][0])} ({ola_end[inst][1]}) | "
               f"{f(board[inst][0])} ({board[inst][1]}) |")
out["@@ESA_TABLE@@"] = "\n".join(esa)

# ---- the 33 development instances
dev = ["| Instance | Family | SpikeTorso, 3 CPU-min | Best of nine, 1 h | 8 h | 16 h | Lead over the 16 h best |",
       "|---|---|---:|---:|---:|---:|---:|"]
order = ["small-graph", "medium-graph", "large-graph"] + [f"synth-{i}" for i in range(1, 31)]
stats = {}
csvrows = []
for inst in order:
    sc = score("Z_base_s1", inst)
    if sc is None:
        continue
    r1, r8, r16 = refbest(inst, 3600), refbest(inst, 28800), refbest(inst, 57600)
    dev.append(f"| {inst} | {fam[inst]} | {f(sc)} | {f(r1[0])} | {f(r8[0])} | {f(r16[0])} ({LAB[r16[1]]}) | {r16[0] - sc:+,} |")
    stats.setdefault(fam[inst], []).append((sc, r1[0], r8[0], r16[0]))
    csvrows.append([inst, fam[inst], sc, r1[0], r1[1], r8[0], r8[1], r16[0], r16[1], r16[0] - sc])
with open("devtable_final.csv", "w") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "family", "spiketorso_180s", "best9_1h", "by", "best9_8h", "by", "best9_16h", "by", "lead_vs_16h"])
    w.writerows(csvrows)
summ, tot = [], [0, 0, 0, 0]
for k in ("small", "medium", "large"):
    rr = stats.get(k, [])
    if not rr:
        continue
    leads = sorted(r[3] - r[0] for r in rr)
    w = [sum(1 for r in rr if r[0] < r[j]) for j in (1, 2, 3)]
    tot[0] += len(rr); tot[1] += w[0]; tot[2] += w[1]; tot[3] += w[2]
    summ.append(f"- {k}: {len(rr)} instances; SpikeTorso after 3 minutes is better than the best of the nine after 1 h "
                f"on {w[0]}, after 8 h on {w[1]}, after 16 h on {w[2]}; its lead over the 16 h best is {leads[0]:+,} to "
                f"{leads[-1]:+,} (median {leads[len(leads) // 2]:+,}).")
out["@@DEV_TABLE@@"] = "\n".join(dev) + "\n\n" + "\n".join(summ) + \
    f"\n\nIn all: {tot[0]} instances, better than the 16-hour best of nine on {tot[3]}."

# ---- ablations, controls, seeds on one instance per family
I3 = ("synth-1", "synth-4", "synth-6")
var = [("base", "SpikeTorso"), ("trees", "with boosted trees"), ("noextract", "no torso extraction"),
       ("noplastic", "no plasticity"), ("nogrow", "no growth"), ("nopolish", "no polishing"),
       ("linear", "weight perturbation only"), ("nospike", "no spike timing"), ("nofill", "no fill inputs"),
       ("w8", "8-bit weights")]
abl = ["| Variant | synth-1 (small) | synth-4 (medium) | synth-6 (large) | endpoint widths |", "|---|---:|---:|---:|---|"]
for v, lab in var:
    cells = [f(score(f"Z_{v}_s1", i)) for i in I3]
    eps = " / ".join(str(endpoint(f"Z_{v}_s1", i)) for i in I3)
    abl.append(f"| {lab} | " + " | ".join(cells) + f" | {eps} |")
base = [score("Z_base_s1", i) for i in I3]


def diff(tag):
    vals = [score(tag, i) for i in I3]
    return " / ".join(("n/a" if v is None or b is None else f"{b - v:+,}") for b, v in zip(base, vals))


out["@@ABLATION_DIFFS@@"] = "; ".join(f"{lab} {diff(f'Z_{v}_s1')}" for v, lab in var[1:])
s2 = [score("Z_base_s2", i) for i in I3]
out["@@SEED_SPREAD@@"] = " / ".join(("n/a" if a is None or b is None else f"{abs(a - b):,}") for a, b in zip(base, s2))
out["@@ABLATION_TABLE@@"] = "\n".join(abl)
ctl = ["| Method, 3 CPU-min here | synth-1 (small) | synth-4 (medium) | synth-6 (large) |", "|---|---:|---:|---:|"]
for m, lab in (("ne1", "NE-1"), ("ne1x", "NE-1 + readout"), ("ne2x", "NE-2 + readout")):
    ctl.append(f"| {lab} | " + " | ".join(f(score("E_ctl_s1", i, m)) for i in I3) + " |")
ctl.append("| SpikeTorso, no torso extraction | " + " | ".join(f(score("Z_noextract_s1", i)) for i in I3) + " |")
ctl.append("| SpikeTorso | " + " | ".join(f(x) for x in base) + " |")
out["@@CONTROL_TABLE@@"] = "\n".join(ctl)
ne1 = [score("E_ctl_s1", i, "ne1") for i in I3]; ne1x = [score("E_ctl_s1", i, "ne1x") for i in I3]
ne2x = [score("E_ctl_s1", i, "ne2x") for i in I3]
out["@@READOUT_LIFT@@"] = " / ".join(f"{a - b:,}" for a, b in zip(ne1, ne1x))
out["@@LEAD_OVER_CONTROLS@@"] = " / ".join(f"{min(a, b) - c:,}" for a, b, c in zip(ne1x, ne2x, base))
sd = ["| Seed | synth-1 (small) | synth-4 (medium) | synth-6 (large) |", "|---|---:|---:|---:|"]
for k in (1, 2):
    sd.append(f"| {k} | " + " | ".join(f(score(f"Z_base_s{k}", i)) for i in I3) + " |")
out["@@SEED_TABLE@@"] = "\n".join(sd)

# ---- the start: SpikeTorso before any learning (the "init" row of its anytime curve), with and without the readout
def start_of(tag, inst, method="gbs"):
    p = f"runs/{tag}/{inst}/{method}/anytime.csv"
    if not os.path.exists(p):
        return None
    for r in csv.DictReader(open(p)):
        if r["kind"] == "init" and int(r["score"]) != 0:
            return int(r["score"])
    return None


stt = ["| Instance | Family | Start, no readout | Start, with the readout | SpikeTorso, 3 CPU-min | Best of nine, 1 h | 16 h |",
       "|---|---|---:|---:|---:|---:|---:|"]
beats = {}
for inst in order:
    s0 = start_of("Z_base_s1", inst)
    sc = score("Z_base_s1", inst)
    if s0 is None or sc is None:
        continue
    s1 = start_of("Z_noextract_s1", inst)
    r1, r16 = refbest(inst, 3600), refbest(inst, 57600)
    if inst in I3 or s0 < r16[0] or inst in ("small-graph", "medium-graph", "large-graph"):
        stt.append(f"| {inst} | {fam[inst]} | {f(s1) if s1 is not None else ''} | {f(s0)} | {f(sc)} | {f(r1[0])} | {f(r16[0])} |")
    b = beats.setdefault(fam[inst], [0, 0, 0])
    b[0] += 1
    b[1] += s0 < r16[0]
    b[2] += s0 < r1[0]
summ_st = "; ".join(f"{k}: {v[1]} of {v[0]} (after 1 h: {v[2]})" for k, v in beats.items())
out["@@START_TABLE@@"] = ("Before it has learned anything SpikeTorso holds its starting orderings (min-degree with random "
                          "ties, the clique-quota constructions, the two classical rules as networks), each banked with "
                          "the readout: the \"init\" row of its anytime curve, at most a few CPU-seconds in. The table "
                          "lists the instances where that start alone already beats the best of the nine after 16 hours, "
                          "and for comparison the ESA instances and synth-1, synth-4 and synth-6; the start without the "
                          "readout is the same row of the `noextract` ablation, which ran on those three only.\n\n" + "\n".join(stt) +
                          f"\n\nThe start alone beats the best of the nine after 16 hours on: {summ_st}.")
out["@@START_SUMMARY@@"] = summ_st

# ---- speed on the ESA instances: CPU time to reach each reference (anytime curves; the T runs are short runs whose
#      final submissions were scored with ESA's own code)
SNAP = "/home/claude/snap/ola2027-20261111-2323/runs"


def curve(path):
    out = []
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            try:
                out.append((float(r["budget_s"]), int(float(r["score"]))))
            except ValueError:
                pass
    return out


def t_to(rows, target):
    for b, sc in rows:
        if sc != 0 and sc <= target:
            return b
    return None


def ft(t, unit="CPU"):
    if t is None:
        return "not reached"
    if t < 120:
        return f"{t:.0f} {unit}-s"
    if t < 7200:
        return f"{t / 60:.1f} {unit}-min"
    return f"{t / 3600:.1f} {unit}-h"


BOARD3 = {"small-graph": [(-1829919, "Spacekangaroos"), (-1829917, "jakeforsey")],
          "medium-graph": [(-1745122, "Team HRI"), (-1736698, "jakeforsey")],
          "large-graph": [(-5493062, "Spacekangaroos"), (-5491042, "Team HRI")]}
OLA = {"small-graph": (-1829665, "cuda-torso"), "medium-graph": (-1746780, "NE-2"), "large-graph": (-5495794, "NE-1")}
spd = ["| Instance | Target | SpikeTorso, one core here | The nine methods of the OLA 2027 campaign, one core (GPU for cuda-torso) |",
       "|---|---|---:|---|"]
for inst in ("small-graph", "medium-graph", "large-graph"):
    sp = curve(f"runs/Z_base_s1/{inst}/gbs/anytime.csv") + curve(f"runs/Z600_s1/{inst}/gbs/anytime.csv")
    ola = {m: curve(f"{SNAP}/{inst}/{m}/anytime.csv") for m in sorted(os.listdir(f"{SNAP}/{inst}"))}
    lab9 = {"cuda_torso": "cuda-torso", "ne1": "NE-1", "ne2": "NE-2", "ea1": "EA-1", "ea2": "EA-2", "hri": "Team HRI (re-impl.)",
            "fcmaes": "CMA-ES stand-in", "hc": "Hill Climbing", "nsga2": "EA-3"}
    for tgt, who in BOARD3[inst] + [OLA[inst]]:
        kind = "ESA board" if (tgt, who) in BOARD3[inst] else "best of the OLA 2027 campaign"
        t_sp = min([x for x in (t_to(sorted(curve(f"runs/Z_base_s1/{inst}/gbs/anytime.csv")), tgt),
                                t_to(sorted(curve(f"runs/Z600_s1/{inst}/gbs/anytime.csv")), tgt)) if x is not None],
                   default=None)
        reached = [f"{lab9.get(m, m)} after {ft(t_to(rs, tgt), 'GPU' if m == 'cuda_torso' else 'CPU')}"
                   for m, rs in ola.items() if t_to(rs, tgt) is not None]
        spd.append(f"| {inst} | {tgt:,} ({who}, {kind}) | {ft(t_sp)} | {'; '.join(reached) if reached else 'none of the nine'} |")
out["@@SPEED_TABLE@@"] = "\n".join(spd)

# ---- readout on the nine methods' stored submissions
rt = json.load(open("readout_table.json"))
insts = ["small-graph", "synth-1", "medium-graph", "synth-4", "large-graph", "synth-6"]
ro = ["| Method | " + " | ".join(insts) + " |", "|---|" + "---:|" * len(insts)]
for m in ["fcmaes", "hri", "cuda_torso", "hc", "ea1", "ea2", "nsga2", "ne1", "ne2"]:
    ro.append(f"| {LAB[m]} | " + " | ".join((f"{rt[f'{i}|{m}'][0] - rt[f'{i}|{m}'][1]:+,}" if f"{i}|{m}" in rt else "")
                                          for i in insts) + " |")
out["@@READOUT_TABLE@@"] = "\n".join(ro)

# ---- neuromorphic counts (probe/neuro_counts.py on the final runs)
if os.path.exists("neuro_counts_final.md"):
    out["@@NEURO_TABLE@@"] = open("neuro_counts_final.md").read().strip()
if "--checks" in opts:
    out["@@CHECKS_TEXT@@"] = open(opts["--checks"]).read().strip()
if "--notes" in opts:
    for k, v in json.load(open(opts["--notes"])).items():
        if k.endswith("_AFTER@@"):                      # a paragraph after a generated table
            base = k.replace("_AFTER@@", "@@")
            out[base] = out.get(base, base) + "\n\n" + v
        else:
            out[k] = v

s = open(src).read()
for k, v in out.items():
    s = s.replace(k, v)
left = sorted(set(x for x in s.split("@@")[1::2]))
open(dst, "w").write(s)
for k in ("@@ESA_TABLE@@", "@@ABLATION_TABLE@@", "@@CONTROL_TABLE@@", "@@SEED_TABLE@@"):
    print(out[k]); print()
print("\n".join(summ))
print("ablation diffs (positive = variant better):", out["@@ABLATION_DIFFS@@"])
print("seed spread:", out["@@SEED_SPREAD@@"], "| readout lifts NE-1:", out["@@READOUT_LIFT@@"], "| lead over controls:", out["@@LEAD_OVER_CONTROLS@@"])
print("start anchor:", out["@@START_SUMMARY@@"])
print("placeholders left:", left)
