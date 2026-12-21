#!/usr/bin/env bash
# validate.py (esa_eval port + independent set-based walk) on every finished final run
# usage: validate_all.sh [tag glob, default Z*] [log name, default validate_final]
cd /home/claude/work/SpOC3
G="${1:-Z*}"
out=/home/claude/pilot/logs/${2:-validate_final}.log
: > "$out"
for d in /home/claude/pilot/runs/$G/*/gbs; do
  tag=$(echo "$d" | awk -F/ '{print $(NF-2)}'); inst=$(echo "$d" | awk -F/ '{print $(NF-1)}')
  st=$(python3 -c "import json;s=json.load(open('$d/status.json'));print(s.get('state'), s.get('score'))" 2>/dev/null)
  case "$st" in slice-done*) ;; *) echo "SKIP $tag $inst (not finished)" >> "$out"; continue;; esac
  res=$(OMP_NUM_THREADS=1 python3 validate.py --instance data/$inst.gr --submission $d/best.json 2>&1)
  ok=$(echo "$res" | grep -c "all checks passed")
  agree=$(echo "$res" | grep "claimed by the submission" | sed 's/.*-> //')
  sc=$(echo "$res" | grep "^score:" | sed 's/score: //')
  echo "$tag $inst status=${st#slice-done } validate=$sc checks_passed=$ok $agree" >> "$out"
done
echo "DONE $(date)" >> "$out"
