#!/usr/bin/env bash
# Progress of the OLA 2027 seed and ablation study, and the median score of each method so far.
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
done = glob.glob(os.path.join(d, "runs", "*", "*", "done_*"))
runs = glob.glob(os.path.join(d, "runs", "*", "*"))
print(f"study {'RUNNING' if alive else 'not running'}: {len(done)} of 150 runs done, {len(runs) - len(done)} started and not done")
tab = {}
for f in done:
    rd = os.path.dirname(f); inst = os.path.basename(os.path.dirname(rd)); cfg = os.path.basename(rd).rsplit("_s", 1)[0]
    tab.setdefault(inst, {}).setdefault(cfg, []).append(json.load(open(f)).get("score"))
for inst in sorted(tab):
    print(inst)
    for cfg, v in sorted(tab[inst].items(), key=lambda kv: statistics.median(kv[1])):
        print(f"   {cfg:11s} n={len(v)}  median {statistics.median(v):>12,.0f}")
if len(done) >= 150:
    print("all done: run ola_up and send the link")
PY
tail -n 3 "$DIR/state/study.log" 2>/dev/null
