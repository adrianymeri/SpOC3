"""PACE 2017 comparison: validate the four decompositions, read their time courses, merge them into the final
submissions, and write pace/pace_numbers.json (read by checknums.py).

    python3 pace/make_pace.py          (from the package folder; needs the instances in pace/graphs/)

Runs (one hour each, one core): FlowCutter (Strasser) and the heuristic of Tamaki et al., the runner-up and the
winner of the PACE 2017 heuristic treewidth track, on ESA's small and medium instances (pace/runs/).
"""
import json
import os
import subprocess
import sys

H = os.path.dirname(os.path.abspath(__file__))
out = {}
for inst in ('small-graph', 'medium-graph'):
    staircases = []
    for solver in ('fc', 'tamaki'):
        run = os.path.join(H, 'runs', f'{solver}_{inst}')
        ev = json.loads(subprocess.run([sys.executable, os.path.join(H, 'pace_eval.py'), os.path.join(H, 'graphs', inst + '.gr'),
                                        run + '.td', '--order', run + '.order.json'], capture_output=True, text=True, check=True).stdout)
        args = [sys.executable, os.path.join(H, 'pace_progress.py'), solver, run + '.td'] + ([run + '.start'] if solver == 'fc' else [])
        pr = json.loads(subprocess.run(args, capture_output=True, text=True, check=True).stdout)
        done = open(run + '.done').read().split('\n')
        user, sys_ = done[3].split()                      # `times`: second line = the solver's user and system time
        cpu = sum(float(x.split('m')[0]) * 60 + float(x.split('m')[1].rstrip('s')) for x in (user, sys_))
        json.dump(ev, open(run + '.json', 'w'))
        out[f'{solver}_{inst}'] = dict(td_width=ev['td_width'], elimination_width=ev['elimination_width'],
                                      improvements=pr['improvements'], best_after_min=pr['best_after_min'], cpu_s=round(cpu))
        staircases.append(run + '.json')
    mg = json.loads(subprocess.run([sys.executable, os.path.join(H, 'pace_merge.py'), inst,
                                    os.path.join(H, '..', 'data', inst + '.txt')] + staircases,
                                   capture_output=True, text=True, check=True).stdout)
    out[f'merge_{inst}'] = mg
json.dump(out, open(os.path.join(H, 'pace_numbers.json'), 'w'), indent=1)
for k, v in out.items():
    print(k, {x: y for x, y in v.items() if x not in ('improvements', 'methods')} if not k.startswith('merge') else
          {m: r['gain'] for m, r in v['methods'].items()})
