"""All numbers the paper quotes, computed from the final campaign data (snapshot ola2027-20261119-2328).
usage: python3 analyze.py  -> prints and writes data/numbers.json"""
import json, csv, statistics
from math import comb
F = json.load(open('data/fill_final2.json'))
M = ['fcmaes', 'hri', 'cuda', 'hc', 'ea1', 'ea2', 'nsga2', 'ne1', 'ne2']          # column order of the fill
LAB = {'fcmaes': 'CMA-ES (fcmaes stand-in)', 'hri': 'Team HRI MO-LNS', 'cuda': 'cuda-torso (jakeforsey)', 'hc': 'Hill Climbing',
       'ea1': 'EA-1 MEMETIC-PERM', 'ea2': 'EA-2 TORSO-QD', 'nsga2': 'EA-3 NSGA-II', 'ne1': 'NE-1 ANE', 'ne2': 'NE-2 AQD-NE'}
OURS = ['ea1', 'ea2', 'nsga2', 'ne1', 'ne2']; REF = ['fcmaes', 'hri', 'cuda']; EAS = ['ea1', 'ea2', 'nsga2']; NES = ['ne1', 'ne2']
OFF = ['small-graph', 'medium-graph', 'large-graph']
fam = {}
for l in open('data/bounds.txt'):
    p = l.split()
    if len(p) >= 4 and p[0] != 'DONE':
        n = int(p[1].replace(',', '')); fam[p[0]] = {1357: 'sparse', 1399: 'medium', 2426: 'dense'}[n]
bound = {l.split()[0]: int(l.split()[3].replace(',', '')) for l in open('data/bounds.txt') if l.strip() and not l.startswith('DONE')}
LB = [r for r in csv.DictReader(open('data/esa_leaderboard.csv'))]
board = {g: sorted([int(r['score']) for r in LB if r['problem'] == g]) for g in OFF}
top = {g: min(board[g]) for g in OFF}
holder = {g: [r['username'] for r in LB if r['problem'] == g and int(r['rank']) == 1][0] for g in OFF}
def vrank(g, s):  # where score s would place on the board (ties count as equal: rank = 1 + #entries strictly better)
    return 1 + sum(1 for b in board[g] if b < s)
def sign_p(k, n):  # one-sided sign test P(X >= k), X ~ Bin(n, 1/2)
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
out = {}
# ---------------- official instances
off = {g: dict(zip(M, F['main'][i])) for i, g in enumerate(OFF)}
S = {(r['instance'], r['method'] if r['method'] != 'cuda_torso' else 'cuda'): r for r in csv.DictReader(open('data/summary.csv'))}
print('OFFICIAL (final):')
for g in OFF:
    row = off[g]; best_ours = min(row[m] for m in OURS); bo = [m for m in OURS if row[m] == best_ours][0]
    best_ref = min(row[m] for m in REF); br = [m for m in REF if row[m] == best_ref][0]
    print(f"  {g}: ESA top {top[g]:,} ({holder[g]}), bound {bound[g]:,}")
    for m in M:
        print(f"    {LAB[m]:28s} {row[m]:>12,d}  gap to top {100*(row[m]-top[g])/abs(top[g]):+.3f}%  board rank {vrank(g,row[m])}  endpoint W {S[(g,m)]['endpoint_width']:>4s}  evals {int(S[(g,m)]['evaluations']):>15,d}  budget {S[(g,m)]['budget_h']}")
    print(f"    best ours {LAB[bo]} {best_ours:,}: {top[g]-best_ours:+,} HV vs top; vs best re-run {LAB[br]} {best_ref:,}: lead {best_ref-best_ours:+,}; to bound {100*(best_ours-bound[g])/abs(bound[g]):.2f}%")
    out[g] = dict(scores=row, top=top[g], holder=holder[g], bound=bound[g], best_ours=best_ours, best_ours_m=bo, best_ref=best_ref, best_ref_m=br,
                  ranks={m: vrank(g, row[m]) for m in M}, endpoint={m: int(S[(g, m)]['endpoint_width']) for m in M},
                  evals={m: int(S[(g, m)]['evaluations']) for m in M})
# ---------------- 33-row table: synthetic at level L + official final (the OLA2027 tab's conventions, model5.py)
NUM = lambda x: isinstance(x, int)
def counted(v): return all(NUM(x) or x == 'no valid yet' for x in v.values())
def rank_of(m, r):                       # min-rank for ties; an empty submission ("no valid yet") ranks last
    x = r[m]
    if NUM(x): return 1 + sum(1 for y in r.values() if NUM(y) and y < x)
    return 1 + sum(1 for y in r.values() if NUM(y))
def table(L):
    rows = {g: off[g] for g in OFF}
    for inst, v in F['synth'][str(L)].items():
        rows[inst] = dict(zip(M, v))
    return {k: v for k, v in rows.items() if counted(v)}
def stats(rows, label):
    n = len(rows)
    rk = {m: statistics.mean(rank_of(m, r) for r in rows.values()) for m in M}
    wins = {m: sum(1 for r in rows.values() if NUM(r[m]) and r[m] == min(y for y in r.values() if NUM(y))) for m in M}
    ne_all_ea = sum(1 for r in rows.values() if max(r['ne1'], r['ne2']) < min(r[m] for m in EAS))
    ladder = sum(1 for r in rows.values() if min(r['ne1'], r['ne2']) < min(r[m] for m in EAS) < r['hc'])
    leads = []
    for inst, r in rows.items():
        bo = min(r[m] for m in OURS); br = min(r[m] for m in REF if NUM(r[m]))
        leads.append((br - bo) / abs(br))
    a = sum(x > 0 for x in leads); b = sum(x < 0 for x in leads); t = n - a - b
    p = sum(comb(a + b, k) for k in range(0, b + 1)) / 2 ** (a + b)
    res = dict(n=n, mean_rank={m: round(rk[m] + 1e-12, 2) for m in M}, wins=wins, ne_ahead_of_all_eas=ne_all_ea, ladder=ladder,
               ahead=a, tied=t, behind=b, median_lead_pct=100 * statistics.median(leads), min_lead_pct=100 * min(leads), max_lead_pct=100 * max(leads), sign_p=p)
    print(f"{label}: n={n} ahead {a}/{n} behind {b} (p={p:.1e}) median lead {100*statistics.median(leads):.2f}% [{100*min(leads):.3f}, {100*max(leads):.3f}]; NEs ahead of all EAs {ne_all_ea}/{n}; ladder {ladder}/{n}")
    print('   mean ranks', {LAB[m].split()[0]: res['mean_rank'][m] for m in M}); print('   wins', {LAB[m].split()[0]: wins[m] for m in M if wins[m]})
    return res
print(); out['main16'] = stats(table(16), 'MAIN TABLE (synthetic 16 h + official final)')
print(); out['levels'] = {}
for L in [1, 2, 4, 8, 12, 16, 20]:
    syn = {inst: dict(zip(M, v)) for inst, v in F['synth'][str(L)].items()}
    syn = {k: v for k, v in syn.items() if counted(v)}
    out['levels'][L] = stats(syn, f'SYNTHETIC {L:>2} h')
# ---------------- per family at 16 h (synthetic only): best NE vs best re-run, median lead
print(); out['family16'] = {}
syn16 = {inst: dict(zip(M, v)) for inst, v in F['synth']['16'].items()}
for f in ['sparse', 'medium', 'dense']:
    insts = [i for i in syn16 if fam[i] == f]
    leads = [100 * (min(syn16[i][m] for m in REF if isinstance(syn16[i][m], int)) - min(syn16[i]['ne1'], syn16[i]['ne2'])) / abs(min(syn16[i][m] for m in REF if isinstance(syn16[i][m], int))) for i in insts]
    eal = [100 * (min(syn16[i][m] for m in EAS) - min(syn16[i]['ne1'], syn16[i]['ne2'])) / abs(min(syn16[i][m] for m in EAS)) for i in insts]
    out['family16'][f] = dict(n=len(insts), median_lead_ref=round(statistics.median(leads), 2), range_ref=(round(min(leads), 2), round(max(leads), 2)),
                              median_lead_ea=round(statistics.median(eal), 2))
    print(f"  {f}: n={len(insts)} best NE vs best re-run median {statistics.median(leads):.2f}% (range {min(leads):.2f}..{max(leads):.2f}); vs best EA median {statistics.median(eal):.2f}%")
# ---------------- statistics the reviews asked for (added 8 Dec 2026)
# (a) one method at a time against the best re-run, overall and per family; (b) NE-2 at every level;
# (c) NE-1 vs NE-2; (d) the best EA against the best re-run; (e) Friedman test with Nemenyi's critical difference
print(); rv = {}
FAM3 = {'sparse': 'small', 'medium': 'medium', 'dense': 'large'}
def vs_ref(rows, who):
    a = b = 0; fams = {}; leads = []
    for inst, r in rows.items():
        br = min(r[m] for m in REF if NUM(r[m])); x = min(r[m] for m in who)
        leads.append((br - x) / abs(br)); f = FAM3[fam[inst]]; fams.setdefault(f, [0, 0, 0])
        fams[f][2] += 1
        if x < br: a += 1; fams[f][0] += 1
        elif x > br: b += 1; fams[f][1] += 1
    p = sum(comb(a + b, k) for k in range(0, b + 1)) / 2 ** (a + b)
    fp = {f: dict(ahead=v[0], behind=v[1], n=v[2], p=sum(comb(v[0] + v[1], k) for k in range(0, v[1] + 1)) / 2 ** (v[0] + v[1])) for f, v in fams.items()}
    return dict(ahead=a, behind=b, n=len(rows), p=p, median_lead_pct=100 * statistics.median(leads),
                min_lead_pct=100 * min(leads), max_lead_pct=100 * max(leads), family=fp,
                behind_on=[i for i, r in rows.items() if min(r[m] for m in who) > min(r[m] for m in REF if NUM(r[m]))])
R16 = table(16)
for who in (['ne2'], ['ne1']):
    rv[who[0]] = vs_ref(R16, who)
    print(f"{who[0]} alone vs best re-run (main table): {rv[who[0]]['ahead']}/33, p={rv[who[0]]['p']:.1e}, median {rv[who[0]]['median_lead_pct']:.2f}%, behind on {rv[who[0]]['behind_on']}; per family {[(f, v['ahead'], v['n'], round(v['p'], 4)) for f, v in rv[who[0]]['family'].items()]}")
rv['ne2_levels'] = {}
for Lv in [1, 2, 4, 8, 12, 16, 20]:
    syn = {inst: dict(zip(M, v)) for inst, v in F['synth'][str(Lv)].items()}
    syn = {k: v for k, v in syn.items() if counted(v)}
    rv['ne2_levels'][Lv] = vs_ref(syn, ['ne2'])
    print(f"   NE-2 at {Lv:>2} h: {rv['ne2_levels'][Lv]['ahead']}/{len(syn)} p={rv['ne2_levels'][Lv]['p']:.1e} leads {rv['ne2_levels'][Lv]['min_lead_pct']:.2f}..{rv['ne2_levels'][Lv]['max_lead_pct']:.2f}%")
S16 = {k: v for k, v in R16.items() if k not in OFF}
rv['ne2_family16'] = {}
for f in ['small', 'medium', 'large']:
    v = [100 * (min(r[m] for m in REF if NUM(r[m])) - r['ne2']) / abs(min(r[m] for m in REF if NUM(r[m]))) for i, r in S16.items() if FAM3[fam[i]] == f]
    rv['ne2_family16'][f] = dict(median=round(statistics.median(v), 2), lo=round(min(v), 2), hi=round(max(v), 2))
print('   NE-2 per family at 16 h:', rv['ne2_family16'])
a = sum(1 for r in R16.values() if r['ne1'] < r['ne2']); b = sum(1 for r in R16.values() if r['ne1'] > r['ne2'])
rv['ne1_vs_ne2'] = dict(ne1_better=a, ne2_better=b, p_two_sided=min(1.0, 2 * sum(comb(a + b, k) for k in range(0, min(a, b) + 1)) / 2 ** (a + b)))
a = sum(1 for r in R16.values() if min(r[m] for m in EAS) < min(r[m] for m in REF if NUM(r[m])))
b = sum(1 for r in R16.values() if min(r[m] for m in EAS) > min(r[m] for m in REF if NUM(r[m])))
rv['best_ea_vs_ref'] = dict(ahead=a, behind=b, tied=len(R16) - a - b)
k = len(M); Nn = len(R16); avg = {m: 0.0 for m in M}
for r in R16.values():
    vals = [(r[m] if NUM(r[m]) else 10 ** 12) for m in M]; order = sorted(range(k), key=lambda i: vals[i]); rk = [0.0] * k; i = 0
    while i < k:
        j = i
        while j + 1 < k and vals[order[j + 1]] == vals[order[i]]: j += 1
        for q in range(i, j + 1): rk[order[q]] = (i + j) / 2 + 1
        i = j + 1
    for idx, m in enumerate(M): avg[m] += rk[idx] / Nn
chi2 = 12 * Nn / (k * (k + 1)) * (sum(v * v for v in avg.values()) - k * (k + 1) ** 2 / 4)
from scipy import stats as _st
CD = 3.102 * (k * (k + 1) / (6 * Nn)) ** 0.5            # Nemenyi, alpha 0.05, k = 9 (Demsar 2006, Table 5)
sep = {m: [o for o in M if o != m and abs(avg[o] - avg[m]) > CD] for m in ('ne1', 'ne2')}
rv['friedman'] = dict(chi2=chi2, df=k - 1, p=_st.chi2.sf(chi2, k - 1), avg_rank={m: round(avg[m], 2) for m in M}, nemenyi_cd=CD,
                      ne1_differs_from=sep['ne1'], ne2_differs_from=sep['ne2'])
print(f"   NE-1 vs NE-2: {rv['ne1_vs_ne2']}; best EA vs best re-run: {rv['best_ea_vs_ref']}")
print(f"   Friedman chi2({k-1}) = {chi2:.1f}, p = {rv['friedman']['p']:.1e}; Nemenyi CD {CD:.2f}; NE-2 differs from {len(sep['ne2'])} methods, NE-1 from {len(sep['ne1'])}")
out['review'] = rv
json.dump(out, open('data/numbers.json', 'w'), indent=1, default=str)
