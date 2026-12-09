#!/usr/bin/env bash
# Progress of the OLA 2027 seed and ablation study: runs done at each level, and the median score of each
# method at the highest level reached so far.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
CAMPAIGN="$(dirname "$DIR")"
[ -f "$CAMPAIGN/state/env.sh" ] && . "$CAMPAIGN/state/env.sh"
"${CAMPAIGN_PYTHON:-python3}" - "$DIR" <<'PY'
import glob, json, os, statistics, sys
d = sys.argv[1]
pid = os.path.join(d, "state", "study.pid")
def running(pidfile, name):   # a live (not zombie) process running that script
    try:
        p = int(open(pidfile).read())
        st = open(f"/proc/{p}/status").read()
        cmd = open(f"/proc/{p}/cmdline", "rb").read().decode(errors="replace")
    except (OSError, ValueError):
        return False
    return "State:\tZ" not in st and name in cmd
alive = running(pid, "study.py")
by_level = {}
for f in glob.glob(os.path.join(d, "runs", "*", "*", "done_*")):
    b = int(os.path.basename(f).split("_")[1])
    rd = os.path.dirname(f); inst = os.path.basename(os.path.dirname(rd)); cfg = os.path.basename(rd).rsplit("_s", 1)[0]
    by_level.setdefault(b, {}).setdefault(inst, {}).setdefault(cfg, []).append(json.load(open(f)).get("score"))
galive = running(os.path.join(d, "state", "study_gpu.pid"), "study_gpu.py")
print(f"study {'RUNNING' if alive else 'not running'} (CPU part); GPU part (cuda-torso) {'RUNNING' if galive else 'not running'}")
count = lambda b, gpu: sum(len(v) for inst in by_level[b].values() for c, v in inst.items() if (c == "cuda") == gpu)
for b in sorted(by_level):
    n, g = count(b, False), count(b, True)
    print(f"  level {b / 3600:g} h: {n} of 150 CPU runs done" + (f", {g} of 15 cuda-torso runs done" if g else ""))
if by_level:
    b = max(b for b in by_level if count(b, False) or count(b, True))
    print(f"median scores at {b / 3600:g} h (runs done so far; cuda-torso in GPU-hours):")
    for inst in sorted(by_level[b]):
        print(" ", inst)
        for cfg, v in sorted(by_level[b][inst].items(), key=lambda kv: statistics.median(kv[1])):
            print(f"     {cfg:11s} n={len(v)}  median {statistics.median(v):>12,.0f}")
if 16 * 3600 in by_level and count(16 * 3600, False) >= 150:
    print("CPU part all done" + ("; GPU part all done" if 4 * 3600 in by_level and count(4 * 3600, True) >= 15 else "")
          + ": run ola_up and send the link")
PY
tail -n 3 "$DIR/state/study.log" 2>/dev/null
tail -n 2 "$DIR/state/study_gpu.log" 2>/dev/null
