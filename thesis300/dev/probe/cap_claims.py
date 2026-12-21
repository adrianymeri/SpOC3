"""How often does a head claimed by torso extraction break the cap of 500 (head steps), and how much of a rollout's
claimed front is then not real? For orderings from a finished run (the lin incumbent decoded at the endpoint, the
specialists, the archive's elites): every distinct subtree torso the readout finds is written out, evaluated exactly
(cap included), and compared with its claim at each selected width.
usage: cap_claims.py <run dir> <instance>"""
import pickle, sys
import numpy as np
import os
sys.path.insert(0, os.environ.get("CAMPAIGN_DIR", "/home/claude/work/final/campaign"))
import torso_engine as te, gbs_engine as ge, structure
from common import staircase_t_at
run, inst = sys.argv[1], sys.argv[2]
d = pickle.load(open(run + "/ckpt.pkl", "rb"))
ms0 = d["method_state"]; ms = ms0["S"]["lin"]; spec = ms0.get("spec", {})
eng = te.Engine(f"/home/claude/work/SpOC3/data/{inst}.gr"); n = eng.n
S_ = structure.load(eng)
rw = S_["spec"][:, :8].astype(np.float64) / np.sqrt(np.maximum(eng.deg0, 1))[:, None]
sd = rw.std(0); rw = (rw - rw.mean(0)) / np.where(sd > 0, sd, 1.0)
stat = np.ascontiguousarray(np.hstack([S_["stat"][:, :4], rw]).astype(np.float32))
dec = ge.Decoder(eng, stat, S_["twin"], S_["clique"])
arch = te.Archive.restore(d["archive"])
ws, ts = arch.selected(); ws = [int(x) for x in ws]
strip = {w: ((ws[j + 1] - w) if j + 1 < len(ws) else (n - w)) for j, w in enumerate(ws)}
pol0 = ge.Policy.from_state(ms["best_struct"]).with_vector(np.asarray(ms["best_theta"]))
orderings = []
perm, deg, bad = dec.decode(pol0, ws[-1]); orderings.append(("lin@end", perm, deg))
for w, sp in sorted(spec.items())[:12]:
    perm, deg, bad = dec.decode(ge.Policy.from_state(sp["pol"]), int(sp.get("tgt", w)), sp["bias"])
    orderings.append((f"spec{w}", perm, deg))
for w in ws:
    el = arch.get_perm(w)
    if el is not None:
        dg = np.asarray(eng.eval(el, abort_cap=False)[0], dtype=np.int32)
        orderings.append((f"elite{w}", np.asarray(el, dtype=np.int32), dg))
tot_claims = tot_bad = 0; hv_claim = hv_real = 0
none = np.full(te.MAX_TW + 1, n, dtype=np.int32)
rows = []
for name, perm, deg in orderings:
    perm = np.asarray(perm, dtype=np.int32); deg = np.asarray(deg, dtype=np.int32)
    if deg.max() > 500:
        continue
    cands, tstar = dec.torsos(perm, deg, none, 600)
    groups = sorted([(w0, t, q) for q, w0, t in cands])          # by the width each subtree holds from
    valid = []
    for w0, t, q in groups:
        d2, first = eng.eval(q, abort_cap=False)
        d2 = np.asarray(d2)
        ok = first < 0 and (t >= n or int(d2[t:].max(initial=0)) <= w0)
        valid.append(ok)
    sw, st = eng.staircase(deg)
    c_ord = b_ord = 0
    for w in ws:
        tsuf = staircase_t_at(sw, st, w, n)
        claim = min(tsuf, int(tstar[w]))
        real = tsuf
        for (w0, t, q), ok in zip(groups, valid):
            if w0 <= w and ok:
                real = min(real, t)
        if claim < tsuf:
            tot_claims += 1; c_ord += 1
            if real > claim:
                tot_bad += 1; b_ord += 1
        hv_claim += strip[w] * (n - claim); hv_real += strip[w] * (n - real)
    rows.append((name, len(groups), sum(1 for v in valid if not v), c_ord, b_ord))
print(f"{inst}: {len(rows)} orderings; distinct subtree torsos per ordering: median {int(np.median([r[1] for r in rows]))}; "
      f"written-out orderings that break the cap: {sum(r[2] for r in rows)} of {sum(r[1] for r in rows)}")
print(f"   selected widths where the readout claims more than the ordering's end: {tot_claims}; of those not real: {tot_bad}")
print(f"   front HV of these orderings at the selected widths: claimed {hv_claim:,}, real {hv_real:,}, overstated by {hv_claim - hv_real:,} "
      f"({(hv_claim - hv_real) / max(1, hv_claim - sum(strip[w] * (n - n) for w in ws)):.2e} of the claimed)")
for r in rows[:6]:
    print("   ", r)
