"""Time course of a PACE 2017 heuristic run: the best width found by each time.

    python3 pace_progress.py <fc|tamaki> <run .td> [<run .start>]

FlowCutter prints `c status <largest bag> <unix ms>` whenever it improves (the run's .start file holds the start time
in unix seconds); Tamaki's heuristic prints `c width = <w>` followed by `c time = <ms since start> ms`. Prints, as
one JSON line, every improvement as (seconds, width) and the best width after 1, 5, 10, 30 and 60 minutes.
"""
import json
import sys

solver, td = sys.argv[1], sys.argv[2]
steps = []
lines = [l.split() for l in open(td) if l.startswith('c ')]
if solver == 'fc':
    t0 = float(open(sys.argv[3]).read())
    for s in lines:
        if len(s) == 4 and s[1] == 'status':
            steps.append((round(int(s[3]) / 1000 - t0, 1), int(s[2]) - 1))       # largest bag minus one
else:
    w = None
    for s in lines:
        if s[1] == 'width':
            w = int(s[3])
        elif s[1] == 'time' and w is not None:
            steps.append((round(int(s[3]) / 1000, 1), w)); w = None
best, at = [], {}
for sec, w in steps:
    if not best or w < best[-1][1]:
        best.append((sec, w))
for m in (1, 5, 10, 30, 60):
    ws = [w for sec, w in best if sec <= 60 * m]
    at[m] = min(ws) if ws else None
print(json.dumps({'td': td, 'improvements': best, 'best_after_min': at}))
