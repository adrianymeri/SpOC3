"""every CPU variant of config300 on a real graph outside the locked families: start, stop at a level, resume"""
import json, os, subprocess, sys, time
sys.path.insert(0, '/home/claude/spoc3_clone/thesis300')
import config300 as C
graph, out, untils = sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3].split(',')]
only = sys.argv[4].split(',') if len(sys.argv) > 4 else None
name = os.path.basename(graph)[:-3]
py = '/tmp/claude-0/s/542816192557/scratchpad/py310/bin/python'
for v, d in C.VARIANT.items():
    if d.get('gpu') or d.get('ref') or '@' in v or (only and v not in only): continue
    rd = os.path.join(out, name, v)
    if os.path.exists(os.path.join(rd, 'ok')): continue
    os.makedirs(rd, exist_ok=True)
    cmd = [py, 'campaign/run_method.py', '--method', d['method'], '--instance', graph, '--run-dir', rd, '--seed', '1', '--quiet']
    for k, val in sorted(d['params'].items()): cmd += ['--param', f'{k}={json.dumps(val)}']
    t0 = time.time(); ok = True; init = None
    for u in untils:
        log = open(os.path.join(rd, 'out.txt'), 'w')
        q = subprocess.Popen(cmd + ['--until-budget', str(u)], stdout=log, stderr=log, cwd='/home/claude/spoc3_clone')
        _, status, ru = os.wait4(q.pid, 0); q.returncode = os.waitstatus_to_exitcode(status); peak = ru.ru_maxrss // 1024
        if q.returncode != 0:
            ok = False; print(v, 'FAILED', open(os.path.join(rd, 'out.txt')).read()[-1500:], flush=True); break
    rows = open(os.path.join(rd, 'anytime.csv')).read().splitlines() if os.path.exists(os.path.join(rd, 'anytime.csv')) else ['', '0,,0']
    st = json.load(open(os.path.join(rd, 'status.json'))) if os.path.exists(os.path.join(rd, 'status.json')) else {}
    print(f"{name:8} {v:22} {'ok' if ok else 'FAIL':5} score {st.get('score')} budget {st.get('budget_s')} init at {rows[1].split(',')[0]} s, peak {peak} MB, wall {time.time()-t0:.0f} s", flush=True)
    if ok: open(os.path.join(rd, 'ok'), 'w').write('x')
