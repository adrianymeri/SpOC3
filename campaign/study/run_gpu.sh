#!/usr/bin/env bash
# Start (or resume) the GPU part of the OLA 2027 study in the background: cuda-torso under seeds 11-15 on the
# three ESA instances, one run at a time, to 1 and then 4 GPU-hours each (about 60 hours). It runs alongside the
# CPU part and is kept going by the same cron watchdog. Progress: campaign/study/status.sh.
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
if pgrep -f "cuda_torso.py" >/dev/null && ! pgrep -f "cuda_torso.py .*campaign/study/runs/" >/dev/null; then
  echo "a cuda_torso process outside the study is using the GPU"; exit 1
fi
if [ -f "$CAMPAIGN/state/NO_GPU" ]; then
  echo "campaign/state/NO_GPU says: $(cat "$CAMPAIGN/state/NO_GPU")"; exit 1
fi
if [ -z "${STUDY_NO_GPU_CHECK:-}" ]; then
  nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader || { echo "nvidia-smi failed"; exit 1; }
fi
printf '%s ' "$@" > "$DIR/state/gpu_args"
rm -f "$DIR/state/STOP"
if [ -z "${STUDY_NO_CRON:-}" ]; then
  (crontab -l 2>/dev/null | grep -v "campaign/study/watchdog.sh"
   echo "*/5 * * * * $DIR/watchdog.sh >> $DIR/state/watchdog.log 2>&1"
   echo "@reboot sleep 90; $DIR/watchdog.sh >> $DIR/state/watchdog.log 2>&1") | crontab - \
    && echo "watchdog installed in cron (every 5 minutes and at boot)"
fi
(cd "$REPO" && "$PY" "$DIR/study_gpu.py" --dry-run "$@" | head -n 1)
"$DIR/watchdog.sh" >> "$DIR/state/watchdog.log" 2>&1
tail -n 2 "$DIR/state/watchdog.log" 2>/dev/null
running() {   # $1 pid file, $2 script name
  local p; p="$(cat "$1" 2>/dev/null)"
  [ -n "$p" ] && [ -d "/proc/$p" ] && ! grep -q '^State:[[:space:]]*Z' "/proc/$p/status" 2>/dev/null \
    && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "$2"
}
sleep 3
if running "$DIR/state/study_gpu.pid" study_gpu.py; then
  echo "GPU part running (pid $(cat "$DIR/state/study_gpu.pid")); progress: campaign/study/status.sh"
else
  echo "GPU part not running: all levels complete, or see campaign/study/state/study_gpu.out"
fi
