#!/usr/bin/env bash
# Print the campaign status (refreshed every 15 minutes by the supervisor).
#   thesis300/status300.sh            the latest STATUS.txt
#   thesis300/status300.sh --refresh  re-aggregate first
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$DIR")"
[ -f "$REPO/campaign/state/env.sh" ] && . "$REPO/campaign/state/env.sh"
[ -f "$DIR/state/env.sh" ] && . "$DIR/state/env.sh"
if [ "${1:-}" = "--refresh" ] || [ ! -f "$DIR/results/STATUS.txt" ]; then
  (cd "$REPO" && "${CAMPAIGN_PYTHON:-python3}" "$DIR/aggregate300.py" --esa-seconds 0) || true
fi
if flock -n "$DIR/state/supervisor.lock" true 2>/dev/null; then
  if [ -f "$DIR/state/STOP" ]; then echo "SUPERVISOR: stopped (STOP file present)"; else echo "SUPERVISOR: NOT RUNNING -- run thesis300/start300.sh"; fi
else
  echo "SUPERVISOR: running (pid $(cat "$DIR/state/supervisor.lock" 2>/dev/null))"
fi
cat "$DIR/results/STATUS.txt"
