"""LaTeX tables for the paper, generated from data/numbers.json (analyze.py) - nothing typed by hand."""
import json
from decimal import Decimal, ROUND_HALF_UP
N = json.load(open('data/numbers.json'))
def num(x):  # -1829919 -> $-1{,}829{,}919$
    s = f"{abs(x):,}".replace(',', '{,}')
    return f"$-{s}$" if x < 0 else f"${s}$"
def r2(x): return str(Decimal(str(x)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
def ptex(p):
    if p >= 0.01: return r2(p)
    m, e = f"{p:.1e}".split('e'); return f"${m}{{\\cdot}}10^{{{int(e)}}}$"
OFF = ['small-graph', 'medium-graph', 'large-graph']
ROWS = [('hc', r'Hill Climbing~\cite{ymeri2026}'), ('hri', 'Team HRI (re-run)'), ('fcmaes', 'CMA-ES (fcmaes)'),
        ('cuda', 'cuda-torso (GPU)'), None,
        ('nsga2', 'EA-3 NSGA-II'), ('ea1', 'EA-1 Memetic'), ('ea2', 'EA-2 Torso-QD'), ('ne1', 'NE-1 ANE'), ('ne2', 'NE-2 AQD-NE')]
# ------------------------------------------------------------------ Table 1: official instances
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Final scores on ESA's instances (minus the hypervolume; lower is better) after about 718.5 CPU-hours per "
     r"run (cuda-torso: 60 GPU-hours). \#: place on ESA's leaderboard (14, 10 and 10 entries). $W$: width at $t=0$, the "
     r"elimination width of the ordering (499 for every method on large-graph). Best of the nine methods in bold; "
     r"$^\dagger$ better than ESA's best known score.}",
     r"\label{tab:official}", r"\setlength{\tabcolsep}{2.6pt}\footnotesize",
     r"\begin{tabular}{@{}l r r r r r r r r@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{small-graph} & \multicolumn{3}{c}{medium-graph} & \multicolumn{2}{c}{large-graph}\\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-9}",
     r"Method & score & \# & $W$ & score & \# & $W$ & score & \#\\", r"\midrule"]
b = [N[g]['bound'] for g in OFF]; t = [N[g]['top'] for g in OFF]
L.append(f"Bound (best possible) & {num(b[0])} & & & {num(b[1])} & & & {num(b[2])} & \\\\")
L.append(f"ESA best known & {num(t[0])} & 1 & & {num(t[1])} & 1 & & {num(t[2])} & 1\\\\")
L.append(r"\midrule")
best = {g: min(N[g]['scores'][m] for m in N[g]['scores']) for g in OFF}
for row in ROWS:
    if row is None: L.append(r"\midrule"); continue
    m, lab = row; cells = []
    for g in OFF:
        s = N[g]['scores'][m]; txt = num(s)
        if s == best[g]: txt = r"{\boldmath" + txt + "}"
        if s < N[g]['top']: txt += r"$^\dagger$"
        cells.append(txt); cells.append(str(N[g]['ranks'][m]))
        if g != 'large-graph': cells.append(str(N[g]['endpoint'][m]))
    L.append(f"{lab} & " + " & ".join(cells) + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open('tex/tab_official.tex', 'w').write("\n".join(L) + "\n")
# ------------------------------------------------------------------ Table 2: synthetic instances by CPU time
LV = ['1', '2', '4', '8', '12', '16']
T = [r"\begin{table}[t]", r"\centering",
     r"\caption{The 30 synthetic instances after equal time per run (GPU-hours for cuda-torso): mean rank of each method "
     r"(1 = best of nine; ties share the better rank, an empty submission ranks last), and the number of instances on which "
     r"NE-2 beats the best of the three re-run leaderboard methods, with a one-sided sign test.}",
     r"\label{tab:synth}", r"\setlength{\tabcolsep}{4pt}\footnotesize",
     r"\begin{tabular}{@{}l " + "r" * len(LV) + r"@{}}", r"\toprule",
     r"Hours per run & " + " & ".join(LV) + r"\\", r"\midrule"]
for row in ROWS:
    if row is None: T.append(r"\midrule"); continue
    m, lab = row
    T.append(f"{lab} & " + " & ".join(r2(N['levels'][l]['mean_rank'][m]) for l in LV) + r"\\")
T.append(r"\midrule")
RV = N['review']['ne2_levels']
T.append(r"NE-2 ahead & " + " & ".join(f"{RV[l]['ahead']}/{RV[l]['n']}" for l in LV) + r"\\")
T.append(r"Sign test $p$ & " + " & ".join(ptex(RV[l]['p']) for l in LV) + r"\\")
T += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open('tex/tab_synth.tex', 'w').write("\n".join(T) + "\n")
print(open('tex/tab_official.tex').read()); print(open('tex/tab_synth.tex').read())
