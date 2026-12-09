#!/usr/bin/env bash
# Stop the OLA 2027 study (both parts): no watchdog restarts, drivers and runs stop after a checkpoint.
# campaign/study/run.sh (and run_gpu.sh) start it again; every run resumes from its checkpoint.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$DIR/state"; touch "$DIR/state/STOP"
for f in study.pid study_gpu.pid; do
  [ -f "$DIR/state/$f" ] && kill -TERM "$(cat "$DIR/state/$f")" 2>/dev/null && echo "stopping $f"
done
pkill -TERM -f "run_method.py .*campaign/study/runs/" 2>/dev/null
pkill -TERM -f "cuda_torso.py .*campaign/study/runs/" 2>/dev/null
echo "stopped (runs checkpoint first); campaign/study/run.sh resumes"
