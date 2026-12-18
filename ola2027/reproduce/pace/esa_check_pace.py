"""ESA's own evaluation code on the PACE orderings and on the merged small-graph submissions -> pace/esa_check.txt.

    python3 -I esa_check_pace.py <esacheck dir> <pace dir> <merged dir: small-graph/<method>/best.json>

<esacheck dir> holds check_with_esa.py with ESA's published files (see its HOW_TO_RUN.txt). For each ordering the
points at t = 0 and at the next two staircase thresholds must equal pace_eval's; for each merged submission ESA's
combined score must equal the score merge_submissions.py computed.
"""
import json
import os
import sys

esadir, pace, merged = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, esadir)
os.chdir(esadir)                                       # ESA's modules read data/spoc3/torso/*.gr from here
import check_with_esa as C                             # noqa: E402

lines, bad = [], 0
for inst in ('medium-graph', 'small-graph'):
    mod, udp = C.esa_for(inst, os.path.join(esadir, 'repo_data'))
    for solver in ('fc', 'tamaki'):
        run = os.path.join(pace, 'runs', f'{solver}_{inst}')
        ev = json.load(open(run + '.json'))
        order = json.load(open(run + '.order.json'))
        want = [tuple(p) for p in sorted(ev['staircase'], key=lambda p: p[1])[:1]]          # the endpoint (W, 0)
        want += [tuple(p) for p in sorted(ev['staircase'], key=lambda p: -p[0])[1:3]]       # the next two widths
        got = [tuple(int(v) for v in udp.fitness(order + [t])) for w, t in want]
        ok = got == want
        bad += not ok
        lines.append(f"{'ok' if ok else 'MISMATCH'} {solver}_{inst} ordering: ESA {got} pace_eval {want}")
for m in sorted(os.listdir(os.path.join(merged, 'small-graph'))):
    r = C.check((os.path.join(esadir, 'repo_data'), 'small-graph', m, os.path.join(merged, 'small-graph', m, 'best.json')))
    inst, method, n, nv, claimed, esa, fmt, capped, sec = r
    ok = fmt and capped == 0 and int(round(esa)) == claimed
    bad += not ok
    lines.append(f"{'ok' if ok else 'MISMATCH'} merged small-graph {method}: {nv} vectors, ESA {int(round(esa))}, expected {claimed}")
lines.append(f"DONE {len(lines)} checks with ESA's code, {bad} problems")
open(os.path.join(pace, 'esa_check.txt'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
