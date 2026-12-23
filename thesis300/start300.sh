#!/usr/bin/env bash
# Start the thesis campaign's supervisor if it is not running.
#   thesis300/start300.sh            used by cron at boot and every 5 minutes; does
#                                    nothing while thesis300/state/STOP exists; replaces a
#                                    supervisor that has written no status for 30 minutes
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
LOCK="$DIR/state/supervisor.lock"; ST="$DIR/state/supervisor_status.json"
if ! flock -n "$LOCK" true 2>/dev/null && [ -f "$ST" ]; then
  # a supervisor holds the lock: is it alive? It writes its status every 10 s. The lock file dates from its start,
  # so that a supervisor that has just started (it first stops orphans and reads every run) is left alone.
  T=$(date +%s); A=$(( T - $(stat -c %Y "$ST") )); B=$(( T - $(stat -c %Y "$LOCK") ))
  if [ "$A" -gt 1800 ] && [ "$B" -gt 1800 ]; then
    PID=$(cat "$LOCK" 2>/dev/null)
    echo "$(date '+%F %T') supervisor $PID has written no status for $((A / 60)) minutes: replacing it" | tee -a "$DIR/state/supervisor.log"
    [ -n "$PID" ] && kill -9 "$PID" 2>/dev/null
    for _ in $(seq 1 30); do flock -n "$LOCK" true 2>/dev/null && break; sleep 1; done
  fi
fi
if flock -n "$LOCK" true 2>/dev/null; then
  (cd "$REPO" && exec nohup setsid "${CAMPAIGN_PYTHON:-python3}" "$DIR/supervisor300.py" >> "$DIR/state/supervisor.out" 2>&1 < /dev/null) &
  [ -t 1 ] && echo "supervisor started (log: thesis300/state/supervisor.log)"
else
  [ -t 1 ] && echo "supervisor already running (pid $(cat "$LOCK" 2>/dev/null))"
fi
exit 0
