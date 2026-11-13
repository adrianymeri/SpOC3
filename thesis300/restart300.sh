#!/usr/bin/env bash
# Restart the supervisor so that it reads config300.py again. The old one is
# removed without touching its runs; the new one has them checkpoint and
# starts them again from their checkpoints. Each run loses a few seconds.
# Not to be used after thesis300/unlock_test.sh with changed code: the test
# set is run with the frozen commit only.
#     thesis300/restart300.sh
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$DIR/state/STOP" ]; then
  echo "the campaign is stopped (thesis300/state/STOP); thesis300/start300.sh --resume restarts it"
  exit 1
fi
OLD=$(cat "$DIR/state/supervisor.lock" 2>/dev/null)
if ! flock -n "$DIR/state/supervisor.lock" true 2>/dev/null; then
  [ -n "$OLD" ] && kill -9 "$OLD" 2>/dev/null
  for _ in $(seq 1 30); do flock -n "$DIR/state/supervisor.lock" true 2>/dev/null && break; sleep 1; done
fi
bash "$DIR/start300.sh" > /dev/null
NEW=""
for _ in $(seq 1 30); do
  NEW=$(cat "$DIR/state/supervisor.lock" 2>/dev/null)
  [ -n "$NEW" ] && [ "$NEW" != "$OLD" ] && break
  sleep 1
done
echo "supervisor restarted (pid $NEW): every run resumes from its checkpoint"
