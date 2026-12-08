#!/usr/bin/env bash
# Start the cuda-torso part of the OLA 2027 seed study in the background (survives closing the terminal):
# 15 runs, one at a time on the GPU, to 1 and then 4 GPU-hours each (about 60 hours). It can run alongside
# campaign/study/run.sh. Progress: campaign/study/status.sh. Starting it again resumes and skips what is done.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
CAMPAIGN="$(dirname "$DIR")"
REPO="$(dirname "$CAMPAIGN")"
[ -f "$CAMPAIGN/state/env.sh" ] && . "$CAMPAIGN/state/env.sh"
PY="${CAMPAIGN_PYTHON:-python3}"
mkdir -p "$DIR/state"
if [ -f "$DIR/state/study_gpu.pid" ] && kill -0 "$(cat "$DIR/state/study_gpu.pid")" 2>/dev/null; then
  echo "the GPU part is already running (pid $(cat "$DIR/state/study_gpu.pid")); see campaign/study/status.sh"; exit 0
fi
if pgrep -f "campaign/supervisor.py" >/dev/null; then
  echo "the campaign supervisor is running; stop it first (campaign/stop.sh)"; exit 1
fi
if pgrep -f "gpu/cuda_torso.py" >/dev/null; then
  echo "a cuda_torso process is already using the GPU"; exit 1
fi
if [ -f "$CAMPAIGN/state/NO_GPU" ]; then
  echo "campaign/state/NO_GPU says: $(cat "$CAMPAIGN/state/NO_GPU")"; exit 1
fi
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader || { echo "nvidia-smi failed"; exit 1; }
(cd "$REPO" && "$PY" "$DIR/study_gpu.py" --dry-run "$@" | head -n 1)
(cd "$REPO" && exec nohup setsid "$PY" "$DIR/study_gpu.py" "$@" >> "$DIR/state/study_gpu.out" 2>&1 < /dev/null) &
sleep 2
echo "GPU part started in the background; progress: campaign/study/status.sh"
