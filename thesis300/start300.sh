#!/usr/bin/env bash
# Start the thesis campaign's supervisor if it is not running.
#   thesis300/start300.sh            used by cron at boot and every 5 minutes; does
#                                    nothing while thesis300/state/STOP exists
#   thesis300/start300.sh --resume   remove STOP first (start, or restart a stopped campaign)
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$DIR")"
mkdir -p "$DIR/state"
[ -f "$REPO/campaign/state/env.sh" ] && . "$REPO/campaign/state/env.sh"
[ -f "$DIR/state/env.sh" ] && . "$DIR/state/env.sh"
if [ "${1:-}" = "--resume" ]; then rm -f "$DIR/state/STOP"; fi
if [ -f "$DIR/state/STOP" ]; then
  [ -t 1 ] && echo "campaign is stopped (thesis300/state/STOP); 'thesis300/start300.sh --resume' starts it"
  exit 0
fi
if flock -n "$DIR/state/supervisor.lock" true 2>/dev/null; then
  (cd "$REPO" && exec nohup setsid "${CAMPAIGN_PYTHON:-python3}" "$DIR/supervisor300.py" >> "$DIR/state/supervisor.out" 2>&1 < /dev/null) &
  [ -t 1 ] && echo "supervisor started (log: thesis300/state/supervisor.log)"
else
  [ -t 1 ] && echo "supervisor already running (pid $(cat "$DIR/state/supervisor.lock" 2>/dev/null))"
fi
exit 0
