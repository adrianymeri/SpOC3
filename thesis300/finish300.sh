#!/usr/bin/env bash
# The end of the campaign: everything that is computed once, after the last run, and one archive with all of it.
# Run it when the campaign has stopped (by itself on its end date, or by thesis300/stop300.sh):
#     thesis300/finish300.sh
#   1  the tables once more, with every esa_eval check that is still missing        (aggregate300.py --verify-all)
#   2  every stored submission of every method read by torso extraction, all cores  (extract_control.py)
#   3  the neuromorphic audit: two decoders, the same orderings, the event counts   (audit300.py)
#   4  frozen networks spike by spike on S001, S002, M001, M002, if brian2 is there (snn/spiking_elimination.py)
#   5  every outcome and test of PROTOCOL.md, section 6                             (analyze300.py)
#   6  the archive to copy to the Mac: thesis300/snapshots/thesis300-<date>-levels-long.tgz
# An hour or two in all. It starts no run and changes none; it can be run again, and what is done is not done twice.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$DIR")"
[ -f "$REPO/campaign/state/env.sh" ] && . "$REPO/campaign/state/env.sh"
[ -f "$DIR/state/env.sh" ] && . "$DIR/state/env.sh"
PY="${CAMPAIGN_PYTHON:-python3}"
T="${THESIS300_TEST:-$DIR}"                                          # the miniature campaign of the tests
cd "$REPO" || exit 1
if ! flock -n "$T/state/supervisor.lock" true 2>/dev/null; then
  echo "the campaign is still running: wait for its end date, or stop it first (thesis300/stop300.sh)"; exit 1
fi
[ -f "$T/state/TEST_UNLOCKED" ] || { echo "the test set was never opened: there is nothing to finish"; exit 1; }
if [ ! -f "$T/state/STOP" ]; then echo "finishing $(date '+%F %T')" > "$T/state/STOP"; fi     # cron must not start it again
mkdir -p "$T/results"
FAILED=""
step() { echo "== $*"; }
bad()  { echo "  [FAIL] $*"; FAILED=1; }
step "1. tables and checks"
"$PY" "$DIR/aggregate300.py" --verify-all || bad "aggregate300.py"
step "2. stored submissions read by torso extraction"
CORES=$(( $(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l) - 1 )); [ "$CORES" -ge 1 ] || CORES=1
# each process prints its own rows only; the pass at the end reads what they stored and writes the whole table
find "$T/runs" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort \
  | OMP_NUM_THREADS=1 xargs -r -P "$CORES" -n 4 bash -c '"$0" "$1" --no-table --instances "$(IFS=,; shift; echo "$*")"' "$PY" "$DIR/extract_control.py" \
  > "$T/state/extract_control.log" 2>&1 || bad "extract_control.py: see state/extract_control.log"
"$PY" "$DIR/extract_control.py" || bad "extract_control.py"
step "3. neuromorphic audit"
"$PY" "$DIR/audit300.py" || bad "audit300.py: a difference between the decoders, or no checkpoints"
step "4. frozen networks spike by spike (Brian2)"
if [ -n "${THESIS300_TEST:-}" ]; then
  echo "  skipped in the miniature campaign"
elif "$PY" -c 'import brian2' 2>/dev/null; then
  "$PY" "$DIR/snn/spiking_elimination.py" --instance small:S001:0 --instance small:S002:0 --instance medium:M001:0 \
        --instance medium:M002:0 --out "$T/results/snn_test.json" || bad "spiking_elimination.py"
else
  echo "  brian2 is not installed here: this step runs anywhere (it needs only the instances and thesis300/frozen/)"
fi
step "5. outcomes and tests"
"$PY" "$DIR/analyze300.py" > "$T/state/analyze300.log" 2>&1 && echo "  results/outcomes.txt" || bad "analyze300.py: see state/analyze300.log"
step "6. archive"
bash "$DIR/snapshot300.sh" --level all --long || bad "snapshot300.sh"
[ -z "$FAILED" ] && echo "Finished. Copy the archive above to the Mac." || { echo "Finished with failures (above); the archive holds what there is."; exit 1; }
