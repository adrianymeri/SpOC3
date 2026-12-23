#!/usr/bin/env bash
# Pack the current results into one archive to copy to the Mac
# (SpOC3/thesis300-results/ there):
#   thesis300/snapshot300.sh              tables, status and every run's small files
#   thesis300/snapshot300.sh --level 4    ... and the stored submissions of the 4 h level
#                                         (about 200 MB per level; --level all: every level)
#   thesis300/snapshot300.sh --long       ... and the current submissions of the long runs
# -> thesis300/snapshots/thesis300-YYYYmmdd-HHMM[-L4h][-long].tgz
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$DIR")"
[ -f "$REPO/campaign/state/env.sh" ] && . "$REPO/campaign/state/env.sh"
[ -f "$DIR/state/env.sh" ] && . "$DIR/state/env.sh"
CODE="$DIR"
if [ -n "${THESIS300_TEST:-}" ]; then DIR="$THESIS300_TEST"; fi      # the miniature campaign of the tests
LEVEL=""; LONG=""; TAG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --level) LEVEL="$2"; if [ "$2" = all ]; then TAG="$TAG-levels"; else TAG="$TAG-L${2}h"; fi; shift 2 ;;
    --long) LONG=1; TAG="$TAG-long"; shift ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done
(cd "$REPO" && "${CAMPAIGN_PYTHON:-python3}" "$CODE/aggregate300.py" --esa-seconds 0) || true
mkdir -p "$DIR/snapshots"
OUT="$DIR/snapshots/thesis300-$(date +%Y%m%d-%H%M)$TAG.tgz"
cd "$DIR" || exit 1
LIST=$(mktemp)
find results -maxdepth 1 -type f 2>/dev/null >> "$LIST"
find runs -maxdepth 3 -type f \( -name status.json -o -name anytime.csv -o -name log.txt \) 2>/dev/null >> "$LIST"
[ "$LEVEL" = all ] && LEVEL='*'
[ -n "$LEVEL" ] && find runs -path "*/levels/L${LEVEL}h.json" -type f 2>/dev/null >> "$LIST"
find results/zeroshot results/ceilings_cert results/reference -type f -name '*.json' 2>/dev/null >> "$LIST"    # phases Z and K, the ceilings
if [ -n "$LONG" ]; then
  find runs/small-graph runs/medium-graph runs/large-graph -maxdepth 2 -path '*/gbs*/best.json' -type f 2>/dev/null >> "$LIST"
fi
for f in state/supervisor_status.json state/supervisor.log state/TEST_UNLOCKED state/selection.json state/gave_up.json state/milestones.log \
         state/generate300.log state/smoke300.log; do [ -f "$f" ] && echo "$f" >> "$LIST"; done
find results/verify -type f 2>/dev/null > "$LIST.v"
# the per-file check records are many small files: one summary instead
"${CAMPAIGN_PYTHON:-python3}" - "$LIST.v" > results/verify_summary.csv <<'PYEOF'
import json, sys
print("instance,variant,tag,claimed,engine,engine_ok,esa,esa_ok,esa_checked")
for line in open(sys.argv[1]):
    p = line.strip()
    try:
        v = json.load(open(p))
    except Exception:
        continue
    inst, variant, tag = p.split("/")[-1][:-5].split("__")
    print(",".join(str(x) for x in (inst, variant, tag, v.get("claimed"), v.get("engine"), v.get("engine_ok"),
                                    v.get("esa"), v.get("esa_ok"), v.get("esa_checked"))))
PYEOF
echo "results/verify_summary.csv" >> "$LIST"
rm -f "$LIST.v"
sort -u "$LIST" -o "$LIST"
tar czf "$OUT" -T "$LIST"
rm -f "$LIST"
echo "$OUT ($(du -h "$OUT" | cut -f1))"
