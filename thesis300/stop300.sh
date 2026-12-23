#!/usr/bin/env bash
# Stop the thesis campaign cleanly: every run writes a final checkpoint and the
# results are aggregated one last time. Nothing is lost:
# 'thesis300/start300.sh --resume' continues every run from where it stopped.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$DIR")"
mkdir -p "$DIR/state"
[ -f "$REPO/campaign/state/env.sh" ] && . "$REPO/campaign/state/env.sh"
[ -f "$DIR/state/env.sh" ] && . "$DIR/state/env.sh"
echo "stop requested $(date '+%F %T')" > "$DIR/state/STOP"
echo "stopping (runs checkpoint first, then up to 30 minutes of checks; this can take a while)..."
for i in $(seq 1 6000); do
  if flock -n "$DIR/state/supervisor.lock" true 2>/dev/null; then break; fi
  sleep 1
done
if ! flock -n "$DIR/state/supervisor.lock" true 2>/dev/null; then
  echo "supervisor still busy after 100 minutes; check thesis300/state/supervisor.log"; exit 1
fi
cd "$REPO" && "${CAMPAIGN_PYTHON:-python3}" "$DIR/aggregate300.py" --esa-seconds 0 --print
echo "stopped. Results: thesis300/results/ (make a copy with thesis300/snapshot300.sh)"
