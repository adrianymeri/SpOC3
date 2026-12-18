"""Seed and ablation study (campaign/study; run on the campaign server, 9-13 Dec 2026, after the campaign).
ESA's three instances, seeds 11-15 (the campaign ran seed 1):
  * the eight CPU methods with their campaign parameters, in rounds of 1, 4 and 16 CPU-hours per run;
  * two ablations of NE-1, same seeds and rounds: 'ne1-degree' (only the current degree and its excess over the
    target stay live) and 'ne1-static' (all live inputs frozen, so a policy is a fixed vertex order);
  * cuda-torso, same seeds, in rounds of 1 and 4 GPU-hours.
Reads <snapshot>/study/runs/<instance>/<config>_s<seed>/done_<seconds> (the run's status at the end of that round),
re-computes every score from its (width, t) points, prints the statistics, and writes study_numbers.json here and
../tex/tab_study.tex.
    python3 study_analysis.py <snapshot dir>
Tests: exact one-sided Mann-Whitney (5 against 5 runs; ties count 1/2), Vargha-Delaney A12 (the probability that
a run of the first method scores better than one of the second), Holm's correction within each (round, instance,
reference) group: NE-2 against the seven others, NE-1 against the seven others, and the three ablation contrasts."""
import glob, json, os, statistics, sys
from itertools import combinations
HERE = os.path.dirname(os.path.abspath(__file__))
snap = sys.argv[1]
INST = ['small-graph', 'medium-graph', 'large-graph']
NNODES = {'small-graph': 1357, 'medium-graph': 1399, 'large-graph': 2426}
LEVELS = [3600, 14400, 57600]                       # CPU runs; cuda-torso has 3600 and 14400 (GPU-seconds)
OTHERS = ['hc', 'hri', 'fcmaes', 'cuda', 'nsga2', 'ea1', 'ea2']
NE = ['ne1', 'ne2']
ABL = ['ne1-degree', 'ne1-static']
CFG = OTHERS + NE + ABL
LAB = {'hc': 'Hill Climbing', 'hri': 'Team HRI (re-run)', 'fcmaes': 'CMA-ES (fcmaes)', 'cuda': 'cuda-torso (GPU)',
       'nsga2': 'EA-3 NSGA-II', 'ea1': 'EA-1 Memetic', 'ea2': 'EA-2 Torso-QD', 'ne1': 'NE-1 ANE',
       'ne2': 'NE-2 AQD-NE', 'ne1-degree': 'NE-1, degree only', 'ne1-static': 'NE-1, frozen'}
SEEDS = [11, 12, 13, 14, 15]


def hv_score(front, n):
    """-HV of the (w, t) points w.r.t. (n, n), from scratch (boxes [w, n] x [t, n]; widths above 500 count as 501)."""
    pts = sorted({(min(int(w), 501), int(t)) for w, t in front})
    hv, best_t = 0, n
    for i, (w, t) in enumerate(pts):
        best_t = min(best_t, t)
        w_next = pts[i + 1][0] if i + 1 < len(pts) else n
        hv += (w_next - w) * (n - best_t)
    return -hv


D, problems = {}, []
for f in sorted(glob.glob(os.path.join(snap, 'study', 'runs', '*', '*', 'done_*'))):
    b = int(os.path.basename(f).split('_')[1])
    rd = os.path.dirname(f); inst = os.path.basename(os.path.dirname(rd)); cfg, seed = os.path.basename(rd).rsplit('_s', 1)
    st = json.load(open(f))
    if st.get('budget_s', 0) < b - 1:
        problems.append(f"{f}: budget {st.get('budget_s')}")
    front = [(int(w), int(t)) for w, t in st['front']]
    if len(front) > 20:
        problems.append(f"{f}: {len(front)} points")
    if hv_score(front, NNODES[inst]) != int(st['score']):
        problems.append(f"{f}: score {st['score']} but its points give {hv_score(front, NNODES[inst])}")
    W = max((w for w, t in front if t == 0), default=None)
    D.setdefault(b, {}).setdefault(inst, {}).setdefault(cfg, {})[int(seed)] = dict(
        score=int(st['score']), W=W, evals=st.get('evaluations'), budget=st.get('budget_s'))


def mw_p(a, b):
    """one-sided exact Mann-Whitney p for 'a tends to be lower (better) than b'; ties count 1/2"""
    stat = lambda x, y: sum((p > q) + 0.5 * (p == q) for p in x for q in y)   # small = x lower
    u = stat(a, b); allv = a + b; n = len(a); cnt = tot = 0
    for idx in combinations(range(len(allv)), n):
        s = set(idx)
        cnt += stat([allv[i] for i in idx], [allv[i] for i in range(len(allv)) if i not in s]) <= u + 1e-9; tot += 1
    return cnt / tot


def a12(a, b):
    return sum((x < y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b))


out = {'n': {}, 'level': {}, 'problems': problems}
tests = []
for b in LEVELS:
    out['n'][b] = {i: {c: len(D.get(b, {}).get(i, {}).get(c, {})) for c in CFG} for i in INST}
    out['level'][b] = {}
    for inst in INST:
        R = D.get(b, {}).get(inst, {})
        row = {}
        for c in CFG:
            v = [x['score'] for x in R.get(c, {}).values()]
            if not v:
                continue
            row[c] = dict(n=len(v), median=statistics.median(v), lo=min(v), hi=max(v), spread=max(v) - min(v),
                          W=sorted(x['W'] for x in R[c].values() if x['W'] is not None),
                          empty=sum(x['score'] == 0 for x in R[c].values()), seeds={s: x['score'] for s, x in R[c].items()})
        main = [c for c in OTHERS + NE if c in row]
        order = sorted(main, key=lambda c: row[c]['median'])
        for k, c in enumerate(order):
            row[c]['rank'] = k + 1
        out['level'][b][inst] = row
        for ref in NE:
            if ref not in R:
                continue
            a = [x['score'] for x in R[ref].values()]
            for c in OTHERS:
                if c not in R:
                    continue
                bb = [x['score'] for x in R[c].values()]
                tests.append(dict(level=b, inst=inst, ref=ref, other=c, group=ref, a12=a12(a, bb), p=mw_p(a, bb),
                                  wins=sum(x < y for x in a for y in bb), pairs=len(a) * len(bb),
                                  diff_median=statistics.median(bb) - statistics.median(a)))
        for x, y in (('ne1', 'ne1-static'), ('ne1', 'ne1-degree'), ('ne1-degree', 'ne1-static')):
            if x in R and y in R:
                a = [v['score'] for v in R[x].values()]; bb = [v['score'] for v in R[y].values()]
                pairs_seed = [(R[x][s]['score'], R[y][s]['score']) for s in R[x] if s in R[y]]
                tests.append(dict(level=b, inst=inst, ref=x, other=y, group='ablation', a12=a12(a, bb), p=mw_p(a, bb),
                                  wins=sum(p < q for p in a for q in bb), pairs=len(a) * len(bb),
                                  diff_median=statistics.median(bb) - statistics.median(a),
                                  seed_wins=sum(p < q for p, q in pairs_seed), seed_pairs=len(pairs_seed)))
groups = {}
for i, t in enumerate(tests):
    groups.setdefault((t['level'], t['inst'], t['group']), []).append(i)
for key, idx in groups.items():
    order = sorted(idx, key=lambda i: tests[i]['p']); m = len(order); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * tests[i]['p'])); tests[i]['p_holm'] = run; tests[i]['m'] = m
out['tests'] = tests

# ------------------------------------------------------------------ summaries used in the text
summ = {}
for b in LEVELS:
    for inst in INST:
        row = out['level'][b].get(inst, {})
        if not row:
            continue
        T = [t for t in tests if t['level'] == b and t['inst'] == inst]
        s = {}
        for ref in NE:
            tt = [t for t in T if t['ref'] == ref and t['group'] == ref]
            s[ref] = dict(sig_holm=sorted(t['other'] for t in tt if t['p_holm'] < 0.05),
                          beats_all_runs_of=sorted(t['other'] for t in tt if t['wins'] == t['pairs']),
                          a12_min=min((t['a12'] for t in tt), default=None))
        best_other = min((c for c in OTHERS if c in row), key=lambda c: row[c]['median'], default=None)
        s['best_other'] = best_other
        s['best_ne'] = min((c for c in NE if c in row), key=lambda c: row[c]['median'], default=None)
        s['leader'] = min((c for c in OTHERS + NE if c in row), key=lambda c: row[c]['median'])
        if best_other and s['best_ne']:
            s['ne_lead_hv'] = row[best_other]['median'] - row[s['best_ne']]['median']
            s['ne_lead_pct'] = 100 * s['ne_lead_hv'] / abs(row[best_other]['median'])
        summ[f"{b}:{inst}"] = s
out['summary'] = summ

# campaign run (seed 1) at the same CPU time, official instances (data/anytime_official.csv), for context
camp = {}
p = os.path.join(HERE, '..', 'data', 'anytime_official.csv')
if os.path.exists(p):
    import csv
    for r in csv.DictReader(open(p)):
        for b in LEVELS:
            if float(r['budget_h']) * 3600 <= b + 1:
                camp.setdefault(b, {}).setdefault(r['instance'], {})[r['method'].replace('cuda_torso', 'cuda')] = int(r['score'])
    within = []
    for b in LEVELS:
        for inst in INST:
            for c, v in camp.get(b, {}).get(inst, {}).items():
                r = out['level'][b].get(inst, {}).get(c)
                if r and not (c == 'cuda' and b > 14400):
                    within.append(dict(level=b, inst=inst, cfg=c, campaign=v, lo=r['lo'], hi=r['hi'],
                                       inside=r['lo'] <= v <= r['hi'], better_than_all=v < r['lo']))
    out['campaign_seed1'] = within

# ------------------------------------------------------------------ print
for b in LEVELS:
    print(f"==== level {b / 3600:g} h")
    for inst in INST:
        row = out['level'][b].get(inst, {})
        print(' ', inst)
        for c in sorted(row, key=lambda c: row[c]['median']):
            r = row[c]
            print(f"    {LAB[c]:20s} n={r['n']} median {r['median']:>12,.0f}  range {r['lo']:>11,}..{r['hi']:>11,} "
                  f"(spread {r['spread']:>6,})  W {r['W']}")
    for t in tests:
        if t['level'] == b:
            extra = f" seed-matched {t['seed_wins']}/{t['seed_pairs']}" if 'seed_wins' in t else ''
            print(f"  {t['inst']:13s} {t['ref']:10s} vs {t['other']:10s} A12 {t['a12']:.2f} wins {t['wins']:2d}/{t['pairs']} "
                  f"dmed {t['diff_median']:>9,.0f}  p {t['p']:.4f} holm {t['p_holm']:.4f}{extra}")
print('problems:', len(problems))
for x in problems[:20]:
    print('  ', x)
json.dump(out, open(os.path.join(HERE, 'study_numbers.json'), 'w'), indent=1, default=str)

# ------------------------------------------------------------------ LaTeX table (16 CPU-hours; cuda-torso 4 GPU-hours)
def num(x):
    s = f"{abs(int(round(x))):,}".replace(',', '{,}')
    return f"$-{s}$" if x < 0 else f"${s}$"


TOP = LEVELS[-1]
T = [r"\begin{table}[t]", r"\centering",
     r"\caption{Seed study on ESA's instances: median of five further seeds per method after 16 CPU-hours (cuda-torso: "
     r"4 GPU-hours) and spread (largest minus smallest). Last two rows: NE-1 with only the current degree (and its excess "
     r"over the target) live, and with all live inputs frozen. Best median in bold.}",
     r"\label{tab:study}", r"\setlength{\tabcolsep}{3pt}\footnotesize",
     r"\begin{tabular}{@{}l rr rr rr@{}}", r"\toprule",
     r" & \multicolumn{2}{c}{small-graph} & \multicolumn{2}{c}{medium-graph} & \multicolumn{2}{c}{large-graph}\\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
     r"Method & median & spread & median & spread & median & spread\\", r"\midrule"]


def cell(c, inst):
    lv = 14400 if c == 'cuda' else TOP
    return out['level'][lv].get(inst, {}).get(c)


best = {}
for inst in INST:
    meds = [cell(c, inst)['median'] for c in OTHERS + NE if cell(c, inst)]
    best[inst] = min(meds) if meds else None
for c in CFG:
    if c in ('nsga2', 'ne1', 'ne1-degree'):
        T.append(r"\midrule")
    cells = []
    for inst in INST:
        r = cell(c, inst)
        if not r:
            cells += ['--', '--']; continue
        t = num(r['median'])
        if r['median'] == best[inst] and c not in ABL:
            t = r"{\boldmath" + t + "}"
        cells += [t, f"{r['spread']:,}".replace(',', '{,}')]
    T.append(f"{LAB[c]} & " + " & ".join(cells) + r"\\")
T += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
os.makedirs(os.path.join(HERE, '..', 'tex'), exist_ok=True)
open(os.path.join(HERE, '..', 'tex', 'tab_study.tex'), 'w').write("\n".join(T) + "\n")
print("wrote tex/tab_study.tex")
