"""Interpretive paragraphs for METHOD.md from the final runs (tag Z): writes notes_final.json for fill_final.py."""
import glob, json, os, statistics
os.chdir("/home/claude/pilot")
ver = []
for p in sorted(glob.glob("runs/Z*/*/gbs/status.json")):
    s = json.load(open(p))
    if s.get("state") != "slice-done":
        continue
    e = s.get("extra", {})
    ver.append((p.split("/")[1], p.split("/")[2], e.get("verifications", 0), e.get("phantoms", 0), e.get("work", 0.0)))
vx = [v for v in ver if "noextract" not in v[0] and "noplastic" not in v[0]]   # keys are verified by plasticity and sharing
nv = sum(v[2] for v in ver)
nph = sum(v[3] for v in ver)
share = max(v[2] / v[4] for v in ver if v[4] > 0)
with_ph = sorted({f"{v[1]}" for v in ver if v[3] > 0})
_large = {"large-graph"} | {f"synth-{i}" for i in (6, 7, 23, 24, 25, 26, 27, 28, 29, 30)}
fam_ph = ("instances of the large synthetic family (" + ", ".join(sorted(with_ph, key=lambda x: int(x.split("-")[1]))) + ")"
          if with_ph and all(x in _large and x != "large-graph" for x in with_ph) else ", ".join(with_ph))
med = statistics.median(v[2] for v in ver)
notes = {}
notes["@@KEYS_TEXT@@"] = (
    "The method therefore acts only on verified keys. Whenever a claim that beats its ordering's own end would become "
    "a key -- the reading a plasticity round starts from, the rollout a round keeps, a head the sharing step hands to "
    "another width -- the extracted ordering is written out and evaluated first (`te_gbs_torso_at`; one unit of work), "
    "and the key is what that evaluation gives. Only the fitness of a candidate network and the ranking of the rollouts "
    "inside a round still use claims: verifying those too was worse on five of six development runs, and a phantom there "
    "can mislead a ranking but never a key or the archive. "
    f"In the {len(vx)} final development runs of section 6 with the readout and plasticity on, this took {min(v[2] for v in vx)} "
    f"to {max(v[2] for v in vx):,} verifications per run (median {statistics.median(v[2] for v in vx):.0f}; at most "
    f"{100 * share:.1f} per cent of the run's work), and {nph} of the {nv:,} verified claims were phantoms"
    + (f", all on {fam_ph}." if with_ph else "."))
notes["@@NP_KEYS_TEXT@@"] = ("Both readings are verified keys (section 3.3): a round never starts from, and never keeps, a "
                             "head that only a claim holds.")
if os.path.exists("notes_after.json"):          # hand-written paragraphs after the generated tables
    notes.update(json.load(open("notes_after.json")))
json.dump(notes, open("notes_final.json", "w"), indent=1)
print(json.dumps(notes, indent=1))
print(len(ver), "runs", nv, "verifications", nph, "phantoms")

# every run of the final sweep, one row each (thesis300/dev/dev_results_final.csv)
import csv
rows = []
for p in sorted(glob.glob("runs/Z*/*/gbs/status.json")):
    s = json.load(open(p))
    d = os.path.dirname(p)
    init = None
    for r in csv.DictReader(open(os.path.join(d, "anytime.csv"))):
        if r["kind"] == "init" and int(r["score"]) != 0:
            init = int(r["score"])
            break
    e = s.get("extra", {})
    fr = s.get("front") or []
    rows.append([p.split("/")[1], p.split("/")[2], s.get("state"), s.get("score"), s.get("budget_s"), init,
                 fr[-1][0] if fr else "", s.get("evaluations"), round(e.get("work", 0)), e.get("verifications"),
                 e.get("phantoms"), e.get("extractions"), e.get("extract_gains")])
with open("dev_results_final.csv", "w") as fh:
    w = csv.writer(fh)
    w.writerow(["tag", "instance", "state", "score", "budget_s", "start_score", "endpoint_width", "evaluations",
                "work_units", "verifications", "phantoms", "extractions", "extraction_gains"])
    w.writerows(rows)
print(len(rows), "rows in dev_results_final.csv")
