#!/usr/bin/env bash
# run1h.sh <fc|tamaki> <instance> <seconds> <core>: one PACE 2017 heuristic pinned to one core for a fixed time.
# SIGTERM at the limit makes the solver print its best tree decomposition; `times` then gives the child's CPU time.
set -u
S=$1; I=$2; T=$3; C=$4; D=/home/claude/twrun; O=$D/runs/${S}_${I}
date -u +%s.%N > $O.start
if [ "$S" = fc ]; then
  timeout -s TERM -k 120 $T taskset -c $C /home/claude/twbin/flow_cutter_pace17 -s 1 < $D/$I.pace.gr > $O.td
else
  timeout -s TERM -k 120 $T taskset -c $C java -XX:ActiveProcessorCount=1 -XX:+UseSerialGC -Xmx2500m -Xss512m \
    -cp /home/claude/twbin/tamaki tw.heuristic.MainDecomposer -s 42 < $D/$I.pace.gr > $O.td 2> $O.err
fi
echo "exit $?" > $O.done; date -u +%s.%N >> $O.done; times >> $O.done
