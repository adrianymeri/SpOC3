#!/usr/bin/env bash
# Start the OLA 2027 seed and ablation study in the background (survives closing the terminal).
# 150 runs in rounds of equal CPU time: 1, then 4, then 16 CPU-hours each (about 3.5 days on 31 cores).
#   campaign/study/run.sh            all physical cores but one
#   campaign/study/run.sh -j 8       only 8 parallel runs (when something else uses the server)
# Progress: campaign/study/status.sh. Starting it again resumes interrupted runs and skips finished ones.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
CAMPAIGN="$(dirname "$DIR")"
REPO="$(dirname "$CAMPAIGN")"
[ -f "$CAMPAIGN/state/env.sh" ] && . "$CAMPAIGN/state/env.sh"
PY="${CAMPAIGN_PYTHON:-python3}"
mkdir -p "$DIR/state"
if [ -f "$DIR/state/study.pid" ] && kill -0 "$(cat "$DIR/state/study.pid")" 2>/dev/null; then
  echo "the study is already running (pid $(cat "$DIR/state/study.pid")); see campaign/study/status.sh"; exit 0
fi
if pgrep -f "campaign/supervisor.py" >/dev/null; then
  echo "the campaign supervisor is running; stop it first (campaign/stop.sh)"; exit 1
fi
load=$(cut -d' ' -f1 /proc/loadavg)
echo "current load: $load (about 0 when the server is free)"
make -s -C "$CAMPAIGN/engine" || { echo "engine build failed"; exit 1; }   # once, before the runs start
(cd "$REPO" && "$PY" "$DIR/study.py" --dry-run "$@" | head -n 1)
(cd "$REPO" && exec nohup setsid "$PY" "$DIR/study.py" "$@" >> "$DIR/state/study.out" 2>&1 < /dev/null) &
sleep 2
echo "study started in the background; progress: campaign/study/status.sh"
