#!/usr/bin/env bash
# A miniature thesis campaign, end to end, in a temporary folder: levels of
# seconds, a handful of development instances (two of them play the test set:
# no method runs on a real test instance in any test). Checks the phases, the
# lock on the test set, the stored level submissions, the tables and the checks.
#     thesis300/tests/test_campaign300.sh
set -u
DIR="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(dirname "$DIR")"
cd "$REPO" || exit 1
PY="${CAMPAIGN_PYTHON:-python3}"
T=$(mktemp -d)
trap 'kill $(cat "$T/state/supervisor.lock" 2>/dev/null) 2>/dev/null; sleep 1; rm -rf "$T"' EXIT
export THESIS300_TEST="$T" CAMPAIGN_FAKE_CORES="${FAKE_CORES:-6}"
export THESIS300_TEST_LEVELS_S="${LEVELS_S:-6,12}"
fail() { echo "FAIL: $*"; tail -n 30 "$T/state/supervisor.log" 2>/dev/null; cat "$T/results/STATUS.txt" 2>/dev/null; exit 1; }
status() { "$PY" thesis300/aggregate300.py --esa-seconds 0 >/dev/null 2>&1; cat "$T/results/STATUS.txt"; }
wait_for() {   # $1 pattern in STATUS.txt, $2 seconds
  local i
  for i in $(seq 1 "$2"); do
    if [ $((i % 5)) -eq 0 ]; then "$PY" thesis300/aggregate300.py --esa-seconds 0 >/dev/null 2>&1; fi
    grep -q "$1" "$T/results/STATUS.txt" 2>/dev/null && return 0
    sleep 1
  done
  return 1
}
"$PY" thesis300/supervisor300.py --plan
(nohup setsid "$PY" thesis300/supervisor300.py > "$T/supervisor.out" 2>&1 &)
echo "== phase A (development set), test set locked"
wait_for "^  A .*complete" 600 || fail "phase A did not complete"
grep -q "test set: LOCKED" "$T/results/STATUS.txt" || fail "test set not locked"
ls "$T/runs" | grep -q "synth-2" && fail "a run touched the test set while it was locked"
ls "$T/runs" | grep -q "synth-3" && fail "a run touched the PACE family's stand-in while it was locked"
ls "$T/runs" | grep -q "synth-8" && fail "a run touched the hard PACE family's stand-in while it was locked"
echo "== phase E runs while the test set is locked; long runs hold their cores"
wait_for "^  E .*complete" 600 || fail "phase E did not complete while the test set was locked"
[ -f "$T/runs/small-graph/gbs/status.json" ] || fail "no long run on small-graph"
echo "== unlock"
echo '{"when": "test", "commit": null, "dirty": false}' > "$T/state/TEST_UNLOCKED"
wait_for "^  B .*complete" 900 || fail "phase B did not complete"
wait_for "^  P .*complete" 600 || fail "phase P (the PACE family's stand-in) did not complete"
wait_for "^  H .*complete" 600 || fail "phase H (the hard PACE family's stand-in) did not complete"
wait_for "^  C .*complete" 600 || fail "phase C did not complete"
wait_for "^  R .*complete" 600 || fail "phase R did not complete"
wait_for "^  D .*complete" 600 || fail "phase D did not complete"
wait_for "^  G .*complete" 600 || fail "phase G did not complete"
echo "== stop"
echo stop > "$T/state/STOP"
for i in $(seq 1 240); do flock -n "$T/state/supervisor.lock" true 2>/dev/null && break; sleep 1; done
"$PY" thesis300/aggregate300.py --verify-all --print || fail "final aggregation failed"
"$PY" - "$T" <<'PYEOF' || exit 1
import csv, json, os, sys
t = sys.argv[1]
rows = list(csv.DictReader(open(os.path.join(t, "results", "levels.csv"))))
bad = [r for r in rows if r["source"] != "stored" or r["engine_check"] != "True" or r["esa_eval_check"] != "True"]
assert rows and not bad, f"{len(bad)} of {len(rows)} level scores are not stored-and-verified: {bad[:3]}"
tt = list(csv.DictReader(open(os.path.join(t, "results", "table_test.csv"))))
assert len(tt) == 4, f"table_test.csv has {len(tt)} rows, expected 2 instances x 2 levels"
assert all(r["SpikeTorso"] not in ("", None) for r in tt), "SpikeTorso column incomplete"
tp = list(csv.DictReader(open(os.path.join(t, "results", "table_pace.csv"))))
assert tp and all(r["SpikeTorso"] not in ("", None) for r in tp), "table_pace.csv incomplete"
pe = list(csv.DictReader(open(os.path.join(t, "results", "pace_endpoint.csv"))))
assert pe and all(r["SpikeTorso"] not in ("", None) for r in pe), "pace_endpoint.csv incomplete"
th = list(csv.DictReader(open(os.path.join(t, "results", "table_hard.csv"))))
assert th and all(r["SpikeTorso"] not in ("", None) for r in th), "table_hard.csv incomplete"
he = list(csv.DictReader(open(os.path.join(t, "results", "hard_endpoint.csv"))))
assert he and all(r["SpikeTorso"] not in ("", None) for r in he), "hard_endpoint.csv incomplete"
pt = list(csv.DictReader(open(os.path.join(t, "results", "table_parts.csv"))))
assert {r["set"] for r in pt} >= {"test", "pace", "hard"}, "table_parts.csv lacks a set"
assert all(int(r["lead (hypervolume)"]) == int(r["lead from the endpoint"]) + int(r["lead from the staircase"]) for r in pt)
tl = list(csv.DictReader(open(os.path.join(t, "results", "table_learning.csv"))))
assert {r["set"] for r in tl} >= {"dev", "test", "pace", "hard"}, "table_learning.csv lacks a set"
assert all(r["Restarted greedy + torso readout (control)"] not in ("", None) for r in tt), "the control's column is incomplete"
ts = list(csv.DictReader(open(os.path.join(t, "results", "table_start.csv"))))
assert ts and all(int(r["SpikeTorso start (readout, before learning)"]) < 0 for r in ts), "table_start.csv incomplete"
assert {r["set"] for r in ts} >= {"dev", "test", "pace", "hard"}, "table_start.csv lacks a set"
tt2 = list(csv.DictReader(open(os.path.join(t, "results", "table_time.csv"))))
assert tt2 and {r["set"] for r in tt2} >= {"test", "pace", "hard"}, "table_time.csv incomplete"
assert any(r["SpikeTorso: seconds to the target"] != "" for r in tt2), "table_time.csv has no SpikeTorso times"
ta = list(csv.DictReader(open(os.path.join(t, "results", "table_anytime.csv"))))
assert ta and {r["set"] for r in ta} >= {"test", "pace", "hard"}, "table_anytime.csv incomplete"
ot = list(csv.DictReader(open(os.path.join(t, "results", "official_time.csv"))))
assert ot and any(r["reference"].startswith("ESA board #1") for r in ot), "official_time.csv incomplete"
st = open(os.path.join(t, "results", "STATUS.txt")).read()
assert "ALERTS: none" in st, "alerts in STATUS.txt"
assert "START ANCHOR:" in st, "no start anchor in STATUS.txt"
assert "TIME TO TARGET:" in st, "no time to target in STATUS.txt"
assert "TEST SET, what learning adds" in st, "no learning control in STATUS.txt"
# a level's stored submission is the run's submission at that level
for r in rows[:6]:
    lf = os.path.join(t, "runs", r["instance"], r["variant"], "levels", f"L{float(r['level_h']):g}h.json")
    assert json.load(open(lf))["score"] == int(r["score"]), lf
print(f"{len(rows)} level scores, all stored and re-scored by the engine and by esa_eval")
PYEOF
echo "miniature campaign passed"
