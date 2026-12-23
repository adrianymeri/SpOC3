#!/usr/bin/env bash
# A dated copy of everything small that the thesis's tables are made from (every run's status, anytime curve and
# log, the tables, the decisions and the certificates), in thesis300/snapshots/daily-YYYYmmdd.tgz. The supervisor
# runs it once a day; the last 7 are kept. The stored submissions themselves stay in runs/; copy them to another
# machine with the rsync line of README.md.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${THESIS300_TEST:-}" ]; then DIR="$THESIS300_TEST"; fi
cd "$DIR" || exit 1
mkdir -p snapshots state
OUT="snapshots/daily-$(date +%Y%m%d).tgz"
LIST=$(mktemp)
{ find results -type f -not -path 'results/verify/*' -not -path 'results/zeroshot/*' 2>/dev/null
  find runs -maxdepth 3 -type f \( -name status.json -o -name anytime.csv -o -name log.txt \) 2>/dev/null
  find state -maxdepth 1 -type f \( -name '*.json' -o -name 'supervisor.log' -o -name TEST_UNLOCKED -o -name milestones.log \) 2>/dev/null
} | sort -u > "$LIST"
nice -n 10 tar czf "$OUT.part" --ignore-failed-read --warning=no-file-changed --warning=no-file-removed -T "$LIST"
RC=$?
rm -f "$LIST"
# 1: a file changed while it was read (the campaign is running); the archive is good
if [ "$RC" -gt 1 ] || ! gzip -t "$OUT.part"; then echo "$(date '+%F %T') tar ended with $RC"; rm -f "$OUT.part"; exit 1; fi
mv -f "$OUT.part" "$OUT"
ls -1t snapshots/daily-*.tgz | tail -n +8 | xargs -r rm -f
echo "$(date '+%F %T') $OUT ($(du -h "$OUT" | cut -f1))" | tee state/backup.ok
