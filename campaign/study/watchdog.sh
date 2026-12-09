#!/usr/bin/env bash
# Keeps the OLA 2027 study going. cron runs it every 5 minutes and at boot (run.sh and run_gpu.sh install the
# two lines). For each part -- CPU: study.py; GPU: study_gpu.py, once run_gpu.sh has been started -- if its driver
# is not running and its levels are not all complete, runs left without their driver are stopped first (they
# checkpoint on SIGTERM) and the driver is started again; every run resumes from its checkpoint.
# Nothing happens while campaign/study/state/STOP exists (campaign/study/stop.sh) or the campaign supervisor runs.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
CAMPAIGN="$(dirname "$DIR")"
REPO="$(dirname "$CAMPAIGN")"
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"
[ -f "$CAMPAIGN/state/env.sh" ] && . "$CAMPAIGN/state/env.sh"
PY="${CAMPAIGN_PYTHON:-python3}"
mkdir -p "$DIR/state"
# The lock is on its own file and closed (9>&-) in every process the watchdog starts, so a running driver never
# holds it (the first version let the CPU driver inherit it, which kept later checks from starting the GPU part).
exec 9>"$DIR/state/watchdog2.lock"
flock -n 9 || exit 0
[ -f "$DIR/state/STOP" ] && exit 0
pgrep -f "campaign/supervisor.py" >/dev/null && exit 0
say() { echo "$(date '+%F %T') $*"; }
alive() {   # $1 pid file, $2 script name: a live (not zombie) process running that script
  [ -f "$1" ] || return 1
  local p; p="$(cat "$1")"
  [ -n "$p" ] && [ -d "/proc/$p" ] || return 1
  grep -q '^State:[[:space:]]*Z' "/proc/$p/status" 2>/dev/null && return 1
  tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "$2"
}
stop_orphans() {   # $1: pattern of this part's run processes
  pgrep -f "$1" >/dev/null || return 0
  say "stopping $(pgrep -fc "$1") runs left without their driver (they checkpoint and resume)"
  pkill -TERM -f "$1"
  for _ in $(seq 1 90); do pgrep -f "$1" >/dev/null || return 0; sleep 2; done
  say "runs still alive after 180 s; trying again at the next check"; return 1
}
CPU_ARGS="$(cat "$DIR/state/cpu_args" 2>/dev/null)"
if [ -f "$DIR/state/cpu_args" ] && ! alive "$DIR/state/study.pid" study.py \
   && ! (cd "$REPO" && "$PY" "$DIR/study.py" --check-done $CPU_ARGS); then
  if stop_orphans "run_method.py .*campaign/study/runs/"; then
    say "starting the CPU part"
    (cd "$REPO" && exec nohup setsid "$PY" "$DIR/study.py" $CPU_ARGS >> "$DIR/state/study.out" 2>&1 < /dev/null 9>&-) &
    for _ in $(seq 1 30); do alive "$DIR/state/study.pid" study.py && break; sleep 1; done
  fi
fi
GPU_ARGS="$(cat "$DIR/state/gpu_args" 2>/dev/null)"
if [ -f "$DIR/state/gpu_args" ] && ! alive "$DIR/state/study_gpu.pid" study_gpu.py \
   && ! (cd "$REPO" && "$PY" "$DIR/study_gpu.py" --check-done $GPU_ARGS); then
  if stop_orphans "cuda_torso.py .*campaign/study/runs/"; then
    say "starting the GPU part"
    (cd "$REPO" && exec nohup setsid "$PY" "$DIR/study_gpu.py" $GPU_ARGS >> "$DIR/state/study_gpu.out" 2>&1 < /dev/null 9>&-) &
    for _ in $(seq 1 30); do alive "$DIR/state/study_gpu.pid" study_gpu.py && break; sleep 1; done
  fi
fi
exit 0
