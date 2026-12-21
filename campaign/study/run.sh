#!/usr/bin/env bash
# Start (or resume) the CPU part of the OLA 2027 seed and ablation study in the background:
# 150 runs in rounds of equal CPU time, 1, then 4, then 16 CPU-hours each (about 3.5 days on 31 cores).
#   campaign/study/run.sh            all physical cores but one
#   campaign/study/run.sh -j 8       only 8 parallel runs (when something else uses the server)
# It also installs a watchdog in cron (every 5 minutes and at boot) that restarts the study after a reboot, a
# crash or a closed session; runs resume from their checkpoints. Progress: campaign/study/status.sh.
# Stop everything: campaign/study/stop.sh.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
CAMPAIGN="$(dirname "$DIR")"
REPO="$(dirname "$CAMPAIGN")"
[ -f "$CAMPAIGN/state/env.sh" ] && . "$CAMPAIGN/state/env.sh"
PY="${CAMPAIGN_PYTHON:-python3}"
mkdir -p "$DIR/state"
if pgrep -f "campaign/supervisor.py" >/dev/null; then
  echo "the campaign supervisor is running; stop it first (campaign/stop.sh)"; exit 1
fi
make -s -C "$CAMPAIGN/engine" || { echo "engine build failed"; exit 1; }   # once, before any run starts
echo "current load: $(cut -d' ' -f1 /proc/loadavg) (about 0 when the server is free)"
printf '%s ' "$@" > "$DIR/state/cpu_args"
rm -f "$DIR/state/STOP"
if [ -z "${STUDY_NO_CRON:-}" ]; then
  (crontab -l 2>/dev/null | grep -v "campaign/study/watchdog.sh"
   echo "*/5 * * * * $DIR/watchdog.sh >> $DIR/state/watchdog.log 2>&1"
   echo "@reboot sleep 90; $DIR/watchdog.sh >> $DIR/state/watchdog.log 2>&1") | crontab - \
    && echo "watchdog installed in cron (every 5 minutes and at boot)"
fi
(cd "$REPO" && "$PY" "$DIR/study.py" --dry-run "$@" | head -n 1)
"$DIR/watchdog.sh" >> "$DIR/state/watchdog.log" 2>&1
tail -n 2 "$DIR/state/watchdog.log" 2>/dev/null
running() {   # $1 pid file, $2 script name
  local p; p="$(cat "$1" 2>/dev/null)"
  [ -n "$p" ] && [ -d "/proc/$p" ] && ! grep -q '^State:[[:space:]]*Z' "/proc/$p/status" 2>/dev/null \
    && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "$2"
}
sleep 3
if running "$DIR/state/study.pid" study.py; then
  echo "CPU part running (pid $(cat "$DIR/state/study.pid")); progress: campaign/study/status.sh"
else
  echo "CPU part not running: all levels complete, or see campaign/study/state/study.out"
fi
