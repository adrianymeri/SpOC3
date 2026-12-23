#!/usr/bin/env bash
# A miniature thesis campaign, end to end, in a temporary folder: levels of
# seconds, a handful of development instances (four of them play the test set and
# the PACE families: no method runs on a real test instance in any test). Nobody
# touches it after the start: phase A, the selection, the unlock, every phase, the
# single jobs and the daily copy have to follow by themselves. On the way the
# supervisor is killed once (power cut) and one run is made to crash for ever.
# Checks the lock on the test set, the stored level submissions, the tables, the
# given-up run, that every score is confirmed by the engine and by esa_eval, and
# what is computed once at the end (finish300.sh).
#     thesis300/tests/test_campaign300.sh
set -u
DIR="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(dirname "$DIR")"
cd "$REPO" || exit 1
PY="${CAMPAIGN_PYTHON:-python3}"
T=$(mktemp -d)
[ -n "${KEEP:-}" ] && echo "folder: $T" || trap 'kill $(cat "$T/state/supervisor.lock" 2>/dev/null) 2>/dev/null; sleep 1; rm -rf "$T"' EXIT
export THESIS300_TEST="$T" CAMPAIGN_FAKE_CORES="${FAKE_CORES:-6}"
export THESIS300_TEST_LEVELS_S="${LEVELS_S:-8,18,30}"
fail() { echo "FAIL: $*"; tail -n 40 "$T/state/supervisor.log" 2>/dev/null; tail -n 20 "$T/state/milestones.log" "$T/supervisor.out" 2>/dev/null; cat "$T/results/STATUS.txt" 2>/dev/null; exit 1; }
wait_for() {   # $1 pattern in STATUS.txt, $2 seconds
  local i
  for i in $(seq 1 "$2"); do
    if [ $((i % 5)) -eq 0 ]; then "$PY" thesis300/aggregate300.py --esa-seconds 0 >/dev/null 2>&1; fi
    grep -q "$1" "$T/results/STATUS.txt" 2>/dev/null && return 0
    sleep 1
  done
  return 1
}
begin() { (nohup setsid "$PY" thesis300/supervisor300.py >> "$T/supervisor.out" 2>&1 &); }
"$PY" thesis300/supervisor300.py --plan
# a run that crashes whenever it saves: its best.json is a folder
mkdir -p "$T/runs/synth-4/hc/best.json/x"
begin
echo "== phase A (development set), test set locked"
wait_for "^  A .*complete" 900 || fail "phase A did not complete"
echo "== the selection and the unlock follow by themselves"
wait_for "test set: UNLOCKED" 600 || fail "the test set was not opened"
"$PY" - "$T" <<'PYEOF' || fail "a run touched the test set before the unlock"
import os, sys, time
t = sys.argv[1]
u = os.path.getmtime(os.path.join(t, "state", "TEST_UNLOCKED"))
for i in ("synth-2", "synth-3", "synth-4", "synth-8"):
    for v in os.listdir(os.path.join(t, "runs", i)) if os.path.isdir(os.path.join(t, "runs", i)) else []:
        lg = os.path.join(t, "runs", i, v, "stdout.txt")
        assert not os.path.exists(lg) or os.path.getmtime(lg) >= u, (i, v)
PYEOF
wait_for "^  B  .*8 runs   0.00222222 h: [1-9]" 300
echo "== power cut: the supervisor dies, its runs are left behind; cron starts another one"
kill -9 "$(cat "$T/state/supervisor.lock")"; sleep 2; begin
for ph in B P H C R D G K B8 D8 E; do
  wait_for "^  $ph .*complete" 1500 || fail "phase $ph did not complete"
  echo "   phase $ph complete"
done
wait_for "jobs: zeroshot done, ceilings done" 1500 || fail "the single jobs did not finish"
grep -q "daily copy of the results written" "$T/state/supervisor.log" || fail "no daily copy"
ls "$T"/snapshots/daily-*.tgz >/dev/null || fail "no daily copy on disk"
echo "== stop"
echo stop > "$T/state/STOP"
for i in $(seq 1 600); do flock -n "$T/state/supervisor.lock" true 2>/dev/null && break; sleep 1; done
echo "== the end of the campaign (finish300.sh)"
CAMPAIGN_PYTHON="$PY" bash thesis300/finish300.sh || { tail -5 "$T"/state/{extract_control,analyze300}.log; fail "finish300.sh failed"; }
cat "$T/results/STATUS.txt"
grep -q "TEST SET, 0.005 h: 2 of 2 instances complete" "$T/results/outcomes.txt" || { head -20 "$T/results/outcomes.txt"; fail "the analysis lacks the primary outcome"; }
"$PY" - "$T" <<'PYEOF' || fail "the results are not what they should be"
import csv, json, os, sys
t = sys.argv[1]
def table(name):
    return list(csv.DictReader(open(os.path.join(t, "results", name))))
st = open(os.path.join(t, "results", "STATUS.txt")).read()
sel = json.load(open(os.path.join(t, "state", "selection.json")))
gave = json.load(open(os.path.join(t, "state", "gave_up.json")))
assert list(gave) == ["synth-4/hc"], gave
rows = table("levels.csv")
bad = [r for r in rows if r["source"] != "stored" or r["engine_check"] != "True" or r["esa_eval_check"] != "True"]
bad = [r for r in bad if (r["instance"], r["variant"]) != ("synth-4", "hc")]
assert rows and not bad, f"{len(bad)} of {len(rows)} level scores are not stored-and-verified: {bad[:3]}"
dead = [r for r in rows if (r["instance"], r["variant"]) == ("synth-4", "hc")]
assert len(dead) == 3 and len({r["score"] for r in dead}) == 1 and all(r["source"] == "logged" for r in dead), dead
tt = table("table_test.csv")
assert len(tt) == 6, f"table_test.csv has {len(tt)} rows, expected 2 instances x 3 levels"
assert all(r["SpikeTorso"] not in ("", None) for r in tt), "SpikeTorso column incomplete"
ctl = [c for c in tt[0] if c.endswith("(control)")]
assert len(ctl) == 1 and all(r[ctl[0]] not in ("", None) for r in tt), "the control's column is incomplete"
for name in ("table_pace.csv", "pace_endpoint.csv", "table_hard.csv", "hard_endpoint.csv", "table_ablation.csv", "table_readout.csv",
             "table_seeds.csv", "table_seeds_all.csv"):
    x = table(name)
    assert x and all(r["SpikeTorso"] not in ("", None) for r in x), f"{name} incomplete"
pt = table("table_parts.csv")
assert {r["set"] for r in pt} >= {"test", "pace", "hard"}, "table_parts.csv lacks a set"
assert all(int(r["lead (hypervolume)"]) == int(r["lead from the endpoint"]) + int(r["lead from the staircase"]) for r in pt)
tl = table("table_learning.csv")
assert {r["set"] for r in tl} >= {"dev", "test", "pace", "hard"}, "table_learning.csv lacks a set"
ts = table("table_start.csv")
assert ts and all(int(r["SpikeTorso start (readout, before learning)"]) < 0 for r in ts), "table_start.csv incomplete"
assert {r["set"] for r in ts} >= {"dev", "test", "pace", "hard"}, "table_start.csv lacks a set"
tt2 = table("table_time.csv")
assert tt2 and {r["set"] for r in tt2} >= {"test", "pace", "hard"}, "table_time.csv incomplete"
assert any(r["SpikeTorso: seconds to the target"] != "" for r in tt2), "table_time.csv has no SpikeTorso times"
ta = table("table_anytime.csv")
assert ta and {r["set"] for r in ta} >= {"test", "pace", "hard"}, "table_anytime.csv incomplete"
ot = table("official_time.csv")
assert ot and any(r["reference"].startswith("ESA board #1") for r in ot), "official_time.csv incomplete"
rf = table("table_reference.csv")
if rf:
    assert len(rf) == 8 and all(r["end submission checked"] == r["readout submission checked"] == "True" for r in rf), rf[:2]
else:
    print("  (the treewidth solvers are not built here: phase K not tested)")
au = table("audit.csv")
assert len(au) == 6 and all(r["same ordering"] == "True" for r in au), au
ct = table("control.csv")
assert {r["instance"] for r in ct} >= {"synth-2", "synth-3", "synth-4", "synth-8"} and all(int(r["with_extraction"]) <= int(r["stored"]) for r in ct), ct[:3]
snap = [f for f in os.listdir(os.path.join(t, "snapshots")) if f.endswith("-levels-long.tgz")]
import tarfile
names = tarfile.open(os.path.join(t, "snapshots", snap[-1])).getnames()
for want in ("results/outcomes.json", "results/audit.csv", "results/control.csv", "results/levels.csv", "state/selection.json",
             "runs/synth-2/spk/levels/L0.005h.json", "runs/synth-2/spk/anytime.csv"):
    assert want in names, f"{want} is not in the archive"
assert len(os.listdir(os.path.join(t, "results", "zeroshot"))) == 4 and len(json.load(open(os.path.join(t, "results", "ceilings.json")))) == 4
al = st[st.index("ALERTS:"):].splitlines()
assert all("synth-4/hc" in x for x in al[1:] if x.strip()), al
for want in ("START ANCHOR:", "TIME TO TARGET:", "TEST SET, what learning adds", "configuration: SpikeTorso on the test set is"):
    assert want in st, f"no '{want}' in STATUS.txt"
# a level's stored submission is the run's submission at that level
for r in rows[:6]:
    lf = os.path.join(t, "runs", r["instance"], r["variant"], "levels", f"L{float(r['level_h']):g}h.json")
    assert json.load(open(lf))["score"] == int(r["score"]), lf
# the frozen configuration ran on the test set with the selected parameters
log = open(os.path.join(t, "runs", "synth-2", "spk", "log.txt")).read()
for k, v in sel["params"].items():
    assert f"'{k}': {v}" in log, (k, v)
print(f"{len(rows)} level scores, stored and re-scored by the engine and by esa_eval; {sel['decision']}")
PYEOF
echo "miniature campaign passed"
