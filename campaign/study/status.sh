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
alive = False
if os.path.exists(pid):
    try:
        os.kill(int(open(pid).read()), 0); alive = True
    except (OSError, ValueError):
        pass
by_level = {}
for f in glob.glob(os.path.join(d, "runs", "*", "*", "done_*")):
    b = int(os.path.basename(f).split("_")[1])
    rd = os.path.dirname(f); inst = os.path.basename(os.path.dirname(rd)); cfg = os.path.basename(rd).rsplit("_s", 1)[0]
    by_level.setdefault(b, {}).setdefault(inst, {}).setdefault(cfg, []).append(json.load(open(f)).get("score"))
print(f"study {'RUNNING' if alive else 'not running'}")
for b in sorted(by_level):
    n = sum(len(v) for inst in by_level[b].values() for v in inst.values())
    print(f"  level {b / 3600:g} h: {n} of 150 runs done")
if by_level:
    b = max(by_level)
    print(f"median scores at {b / 3600:g} h (runs done so far):")
    for inst in sorted(by_level[b]):
        print(" ", inst)
        for cfg, v in sorted(by_level[b][inst].items(), key=lambda kv: statistics.median(kv[1])):
            print(f"     {cfg:11s} n={len(v)}  median {statistics.median(v):>12,.0f}")
if 16 * 3600 in by_level and sum(len(v) for inst in by_level[16 * 3600].values() for v in inst.values()) >= 150:
    print("all done: run ola_up and send the link")
PY
tail -n 3 "$DIR/state/study.log" 2>/dev/null
