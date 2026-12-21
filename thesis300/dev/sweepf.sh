#!/usr/bin/env bash
# usage: sweepd.sh <core> <jobs file>   like sweep.sh, but runs the development copy (/home/claude/work/dev)
# job line: <tag> <instance> <budget_s> [--param k=v ...] [--seed n]
core=$1; jobs=$2
while read -r tag inst budget rest; do
  [ -z "$tag" ] && continue
  case "$tag" in \#*) continue;; esac
  d=/home/claude/pilot/runs/$tag/$inst/gbs
  mkdir -p "$d"
  done_already=$(python3 - "$d" "$budget" <<'PY'
import json, sys
try:
    s = json.load(open(sys.argv[1] + "/status.json"))
    print(1 if s.get("state") == "slice-done" and s.get("budget_s", 0) >= float(sys.argv[2]) - 1 else 0)
except Exception:
    print(0)
PY
)
  [ "$done_already" = "1" ] && continue
  rm -f "$d/lock"
  cd /home/claude/work/final
  CAMPAIGN_CKPT_EVERY=45 taskset -c $core python3 campaign/run_method.py --method gbs --instance data/$inst.gr --run-dir "$d" --until-budget $budget --quiet $rest >> "$d/stdout.txt" 2>&1
done < "$jobs"
echo "SWEEP DONE $(date)" >> "/home/claude/pilot/$jobs.done"
