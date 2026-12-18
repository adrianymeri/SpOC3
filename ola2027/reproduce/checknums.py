"""Every number the paper quotes, recomputed from the data and looked up in the PDF text (tex/main.txt)."""
import json, csv, re, statistics, bisect
from collections import defaultdict
T = open('tex/main.txt').read()
T = re.sub(r'\s*\x0c\s*(?:Neuroevolution of Adaptive Elimination Policies\s+\d+|\d+\s+A\. Ymeri and K\. Sylejmani)\s+', ' ', T)  # drop running heads at page breaks
Tn = re.sub(r'\s+', ' ', T.replace('−', '-').replace('ﬁ', 'fi')).replace(' )', ')')
Tj = Tn.replace('- ', '-')                         # compounds broken at a line end (CPU-|minute)
N = json.load(open('data/numbers.json'))
S = {(r['instance'], r['method']): r for r in csv.DictReader(open('data/summary.csv'))}
OFF = ['small-graph', 'medium-graph', 'large-graph']
fails = []; checks = 0
def has(s, why):
    global checks; checks += 1
    if s not in Tn and s not in Tj: fails.append((s, why))
def c(x): return f"{x:,}"
def pct(x, d=2): return f"{x:.{d}f}%"
sc = {g: N[g]['scores'] for g in OFF}; top = {g: N[g]['top'] for g in OFF}; bd = {g: N[g]['bound'] for g in OFF}
# official
has(c(abs(sc['large-graph']['ne1'])), 'NE-1 large'); has(c(top['large-graph'] - sc['large-graph']['ne1']), 'NE-1 large lead over top')
has(c(abs(sc['large-graph']['ne2'])), 'NE-2 large'); has(c(abs(sc['medium-graph']['ne2'])), 'NE-2 medium')
has(c(top['medium-graph'] - sc['medium-graph']['ne2']), 'NE-2 medium lead'); has(c(abs(sc['medium-graph']['ne1'])), 'NE-1 medium')
assert N['medium-graph']['ranks']['ne1'] == 2 and N['large-graph']['ranks']['ne1'] == 1 and N['medium-graph']['ranks']['ne2'] == 1
has(c(N['large-graph']['best_ref'] - N['large-graph']['best_ours']), 'large lead over best re-run')
has(c(N['medium-graph']['best_ref'] - N['medium-graph']['best_ours']), 'medium lead over best re-run')
has(c(abs(sc['small-graph']['ne1'])), 'NE-1 small'); has(c(sc['small-graph']['ne1'] - top['small-graph']), 'small behind top')
has(c(sc['small-graph']['ne1'] - sc['small-graph']['cuda']), 'cuda ahead of NE-1 small')
four = sorted(sc['small-graph'].values())[:4]; assert max(100 * (s - top['small-graph']) / abs(top['small-graph']) for s in four) < 0.07; has('within 0.07%', 'four best within 0.07%')
has(pct(100 * (bd['small-graph'] - top['small-graph']) / bd['small-graph']), 'ESA best to bound small')
has(pct(100 * (bd['small-graph'] - sc['small-graph']['ne1']) / bd['small-graph']), 'ours to bound small')
has(pct(100 * (bd['large-graph'] - sc['large-graph']['ne1']) / bd['large-graph']), 'large to bound')
has(pct(100 * (bd['medium-graph'] - sc['medium-graph']['ne2']) / bd['medium-graph']), 'medium to bound')
# main table and levels
m = N['main16']; RV = N['review']
has(f"NE-2 beats the best re-run on {RV['ne2']['ahead']} of the {RV['ne2']['n']} instances", 'NE-2 ahead 32 of 33')
assert RV['ne2']['behind_on'] == ['small-graph']
has(f"median lead {RV['ne2']['median_lead_pct']:.2f}%", 'median lead'); assert f"{RV['ne2']['p']:.1e}" == '4.0e-09'
has("4.0 · 10-9", "p main")
fp = RV['ne2']['family']; has(f"per family {fp['small']['ahead']}/{fp['small']['n']}, {fp['medium']['ahead']}/{fp['medium']['n']} and {fp['large']['ahead']}/{fp['large']['n']}", 'per family counts')
assert max(v['p'] for v in fp.values()) <= 0.006; has("p ≤ 0.006", 'per family p')
has(f"NE-1 on {RV['ne1']['ahead']}, also trailing on synth-28", 'NE-1 alone'); assert RV['ne1']['behind_on'] == ['small-graph', 'synth-28']
FR = RV['friedman']; has(f"= {FR['chi2']:.0f}", 'Friedman chi2'); assert FR['df'] == 8 and FR['p'] < 1e-30; has("p < 10-30", 'Friedman p')
has(f"NE-2 (mean rank {FR['avg_rank']['ne2']:.2f}, best score", 'NE-2 mean rank')   # Table 2 falls inside this sentence
has(f"on {m['wins']['ne2']} instances) and NE-1 ({FR['avg_rank']['ne1']:.2f}, {m['wins']['ne1']})", 'wins and NE-1 mean rank')
assert abs(FR['avg_rank']['ne2'] - m['mean_rank']['ne2']) < 0.005 and abs(FR['avg_rank']['ne1'] - m['mean_rank']['ne1']) < 0.005
assert len(FR['ne1_differs_from']) == 7 and len(FR['ne2_differs_from']) == 7
has(f"critical difference {FR['nemenyi_cd']:.2f}", 'Nemenyi CD')
has(f"sign test, p = {RV['ne1_vs_ne2']['p_two_sided']:.2f}", 'NE-1 vs NE-2')
has(f"beats the best re-run on only {RV['best_ea_vs_ref']['ahead']}", 'best EA vs best re-run')
assert m['wins']['cuda'] == 1
assert m['ne_ahead_of_all_eas'] == 33
L = N['levels']; LV = RV['ne2_levels']
def pt(p): mm, e = f"{p:.1e}".split('e'); return f"p = {mm} · 10-{abs(int(e))}"
has(f"NE-2 beats the best re-run on {LV['1']['ahead']} synthetic instances after one CPU-hour, on {LV['2']['ahead']} after two and on all 30 from four hours on", 'levels ahead'); assert LV['4']['ahead'] == 30
assert all(LV[k]['ahead'] == 30 and LV[k]['n'] == 30 for k in ['4', '8', '12', '16'])
LVL = ['1', '2', '4', '8', '12', '16']; rng = lambda x: (min(L[k]['mean_rank'][x] for k in LVL), max(L[k]['mean_rank'][x] for k in LVL))
assert rng('ne2')[1] < rng('ea1')[0] and rng('ne1')[1] < rng('ea1')[0]  # NE ranks first at every budget (abstract)
assert all(L[k]['mean_rank']['ea1'] < min(L[k]['mean_rank'][x] for x in ['fcmaes', 'hri', 'cuda', 'hc', 'ea2', 'nsga2']) for k in LVL)
assert LV['20']['ahead'] == LV['20']['n'] == 12
F16 = RV['ne2_family16']
pass  # family leads: README only
# endpoints and evaluations
E = {mm: int(S[('medium-graph', mm)]['endpoint_width']) for mm in ['ne1', 'ne2', 'ea1', 'ea2', 'fcmaes', 'cuda_torso', 'hri', 'hc', 'nsga2']}
assert (E['ne2'], E['ne1'], E['ea2'], E['ea1'], E['fcmaes']) == (228, 231, 247, 249, 250) and min(E['cuda_torso'], E['hri'], E['hc'], E['nsga2']) == 257 and max(E.values()) == 265
assert all(int(S[('large-graph', mm)]['endpoint_width']) == 499 for mm in E)
ev = lambda g, mm: int(S[(g, mm)]['evaluations'])
has(f"decoded {ev('large-graph', 'ne1') / 1e6:.0f}, {ev('medium-graph', 'ne1') / 1e6:.0f} and {ev('small-graph', 'ne1') / 1e6:.0f} million", 'NE-1 decodings')
has(f"EA-1 evaluated {ev('large-graph', 'ea1') / 1e9:.1f}, {ev('medium-graph', 'ea1') / 1e9:.1f} and {ev('small-graph', 'ea1') / 1e9:.1f} billion", 'EA-1 evaluations')
# time course (from anytime)
A = defaultdict(list)
for row in csv.DictReader(open('data/anytime_official.csv')):
    A[(row['instance'], row['method'])].append((float(row['budget_h']), int(row['score'])))
first = lambda g, mm: next(b for b, s in sorted(A[(g, mm)]) if s < top[g])
pass  # pass times: README only
def stepper(seq):                                  # best score logged up to h hours (inf before the first log)
    seq = sorted(seq); xs = [x for x, _ in seq]; pm = []
    for _, s_ in seq: pm.append(s_ if not pm else min(pm[-1], s_))
    return lambda h: pm[i - 1] if (i := bisect.bisect_right(xs, h)) else float('inf')
def ne_leads(g):                                   # better NE run vs best re-run at every logged time from 0.02 h; cuda-torso on GPU-hours
    f = {mm: stepper(A[(g, mm)]) for mm in ('ne1', 'ne2', 'hri', 'fcmaes', 'cuda_torso')}
    hs = sorted({x for (gg, _), v in A.items() if gg == g for x, _ in v if x >= 0.02})
    return [min(f['ne1'](h), f['ne2'](h)) < min(f['hri'](h), f['fcmaes'](h), f['cuda_torso'](h)) for h in hs]
assert all(ne_leads('large-graph')) and all(ne_leads('medium-graph')) and not any(ne_leads('small-graph'))
has("led every re-run at every logged time from the second CPU", 'anytime lead')       # pdftotext drops the hyphen of CPU-|minute
has("minute to the end (cuda-torso at equal GPU-hours)", 'anytime lead, cuda-torso on GPU-hours')
has("On small-graph a re-run led over the same span", 'anytime small')
cpu = [float(S[(g, mm)]['budget_h']) for g in OFF for mm in ['ea1', 'ea2', 'nsga2', 'ne1', 'ne2', 'hri', 'hc', 'fcmaes']]
has(f"{min(cpu):.2f}–{max(cpu):.2f} CPU-hours", 'official CPU-hours')
# seed study (study/study_numbers.json from study_analysis.py; study/esa_check.txt from check_with_esa.py)
SN = json.load(open('study/study_numbers.json')); LVs = ['3600', '14400', '57600']
lev = lambda b, g: SN['level'][b][g]
T = SN['tests']; tt = lambda **k: [t for t in T if all(str(t[x]) == str(v) for x, v in k.items())]
ESA = open('study/esa_check.txt').read()
assert "DONE 165 submissions scored with ESA's code, 0 problems" in ESA and ESA.count('\nok ') + ESA.startswith('ok ') == 165
assert SN['problems'] == [] and all(SN['n'][b][g][c] == 5 for b in LVs for g in OFF for c in SN['n'][b][g] if c != 'cuda' or b != '57600')
has("all 165 final submissions match ESA’s code", 'study ESA re-score')
for g in ['medium-graph', 'large-graph']:          # NE-2: every run beats every run of the seven others at every budget
    for b in LVs:
        x = tt(level=b, inst=g, ref='ne2', group='ne2'); assert len(x) == (7 if b != '57600' else 6) and all(t['wins'] == t['pairs'] for t in x)
for b in LVs:                                      # medium: NE-1 too
    x = tt(level=b, inst='medium-graph', ref='ne1', group='ne1'); assert all(t['wins'] == t['pairs'] for t in x)
pm = max(t['p_holm'] for b in LVs for r in ('ne1', 'ne2') for t in tt(level=b, inst='medium-graph', ref=r, group=r))
assert pm <= 0.028; has("(A12 = 1, p ≤ 0.028)", 'medium study p')
M16 = lev('57600', 'medium-graph'); C4 = lev('14400', 'medium-graph')['cuda']
oth = {c: M16[c] for c in ['hc', 'hri', 'fcmaes', 'nsga2', 'ea1', 'ea2']}; oth['cuda'] = C4
nb = min(oth, key=lambda c: oth[c]['median']); assert nb == 'fcmaes'
d = oth['fcmaes']['median'] - M16['ne2']['median']
pass  # medium study lead: README only
sp = {x: v['spread'] for x, v in oth.items()}; sp.update({x: M16[x]['spread'] for x in ('ne1', 'ne2')})
rest = [v for x, v in sp.items() if x not in ('ea2', 'hc')]; assert sp['ea2'] > max(rest) and sp['hc'] > max(rest)
pass  # medium spreads: README only
L16 = lev('57600', 'large-graph'); has(f"NE-1, whose seeds spread by {c(L16['ne1']['spread'])} HV", 'NE-1 large spread')
odd = [(str(t['level']), t['other']) for b in LVs for t in tt(level=b, inst='large-graph', ref='ne1', group='ne1') if t['wins'] < t['pairs']]
assert odd == [('3600', 'fcmaes'), ('57600', 'ea2')], odd
t1 = tt(level='3600', inst='large-graph', ref='ne1', other='fcmaes')[0]; t2 = tt(level='57600', inst='large-graph', ref='ne1', other='ea2')[0]
has(f"overlaps CMA-ES after one hour (A12 = {t1['a12']:.2f}) and EA-2 after 16 (A12 = {t2['a12']:.2f}, p = {t2['p_holm']:.3f})", 'NE-1 large overlaps')
gaps = []
for b in LVs:
    S_ = lev(b, 'small-graph')
    for r in ('ne1', 'ne2'):
        for o in ('hc', 'hri', 'nsga2', 'ea1', 'ea2'):
            t = tt(level=b, inst='small-graph', ref=r, other=o)[0]; assert t['wins'] == t['pairs']
        for o in ('fcmaes', 'cuda'):
            x = tt(level=b, inst='small-graph', ref=r, other=o)
            if x:
                assert x[0]['wins'] == 0 and x[0]['a12'] == 0.0
                gaps.append((S_[r]['median'] - S_[o]['median'], 100 * (S_[r]['median'] - S_[o]['median']) / abs(S_[o]['median'])))
has(f"by {c(int(min(gaps)[0]))} to {c(int(max(gaps)[0]))} HV in median ({min(g[1] for g in gaps):.2f}–{max(g[1] for g in gaps):.2f}%)", 'small static lead')
assert max(g[1] for g in gaps) < 0.1; has("by less than 0.1%", 'abstract small')
Wne = [w for x in ('ne1', 'ne2') for w in M16[x]['W']]; Woth = [w for x in ('hc', 'hri', 'fcmaes', 'nsga2', 'ea1', 'ea2') for w in M16[x]['W']] + C4['W']
pass  # study widths: README only
for b in LVs:                                      # ablation
    for g in OFF:
        t = tt(level=b, inst=g, ref='ne1', other='ne1-static')[0]; assert t['wins'] == t['pairs'] and t['seed_wins'] == t['seed_pairs'] == 5
loss = {g: lev('57600', g)['ne1-static']['median'] - lev('57600', g)['ne1']['median'] for g in OFF}
WF, W1 = M16['ne1-static']['W'], M16['ne1']['W']
has(f"loss was {c(int(loss['medium-graph']))} HV on medium-graph, where every frozen run ended at width {min(WF)} to {max(WF)} against {min(W1)} to {max(W1)}", 'ablation medium')
has(f"{c(int(loss['large-graph']))} HV on large-graph and {c(int(loss['small-graph']))} HV on small-graph", 'ablation large small')
rec = {g: 100 * (lev('57600', g)['ne1-static']['median'] - lev('57600', g)['ne1-degree']['median']) / loss[g] for g in OFF}
has(f"recovers {rec['medium-graph']:.0f}% and {rec['large-graph']:.0f}% of the loss", 'degree-only recovery')
below = lev('57600', 'small-graph')['ne1-degree']['median'] - lev('57600', 'small-graph')['ne1-static']['median']; assert below > 0
pass  # degree-only small: README only
assert round(loss['medium-graph'], -3) == 46000 and round(loss['large-graph'], -3) == 31000
# restart rules: Hill Climbing flat on all three official instances, Team HRI flat on large-graph, until about 13.7 CPU-hours
def flat(g, m, a, b):
    best = None; ch = []
    for h, s_ in sorted(A[(g, m)]):
        if best is None or s_ < best: ch.append(h); best = s_
    return not [h for h in ch if a < h < b]
assert all(flat(g, 'hc', 1.7, 13.7) for g in OFF) and flat('large-graph', 'hri', 0.5, 13.7); has("13.7 CPU-hours", 'restart time')
# PACE 2017 heuristics (pace/pace_numbers.json from pace/make_pace.py; ESA's code on them: pace/esa_check.txt)
PN = json.load(open('pace/pace_numbers.json')); EP = open('pace/esa_check.txt').read()
assert EP.rstrip().endswith(', 0 problems') and EP.count('ok ') == 13, 'ESA check of the PACE orderings and merges'
for k in ('fc_medium-graph', 'tamaki_medium-graph', 'fc_small-graph', 'tamaki_small-graph'):
    assert PN[k]['elimination_width'] == PN[k]['td_width'] and 3400 <= PN[k]['cpu_s'] <= 3600, k   # about one CPU-hour
tkm, fcm = PN['tamaki_medium-graph']['elimination_width'], PN['fc_medium-graph']['elimination_width']
ne1h = [w for x in ('ne1', 'ne2') for w in lev('3600', 'medium-graph')[x]['W']]
assert len(ne1h) == 10 and max(ne1h) < min(tkm, fcm)
assert all(PN['merge_medium-graph']['methods'][x]['gain'] == 0 for x in ('ne1', 'ne2'))
has(f"Tamaki et al.’s solver and FlowCutter reach {tkm} and {fcm} on medium-graph, above all ten NE runs after one CPU-hour ({min(ne1h)} to {max(ne1h)})", 'PACE medium')
MS = PN['merge_small-graph']['methods']; assert min(r['endpoint'] for r in MS.values()) == 15
tks = PN['tamaki_small-graph']; t15 = next(s_ for s_, w in tks['improvements'] if w <= 15)
if tks['elimination_width'] < 15:
    has(f"best endpoint, 15, within {t15:.0f} seconds and {tks['elimination_width']} within the hour, which would add {c(MS['ne1']['gain'])} HV to NE-1", 'PACE small')
else:
    assert MS['ne1']['gain'] == 0; has(f"matches the best endpoint of any method, 15, within {t15:.0f} seconds", 'PACE small')
print(f"{checks} checks, {len(fails)} not found")
for f in fails: print('  NOT FOUND:', f)
