"""Neuromorphic plausibility: how much does a rollout's front lose when every neuron's threshold carries noise?
The learned linear network (unit scale: largest weight 1) is decoded with independent Gaussian threshold noise of
standard deviation sigma; reported: mean front hypervolume over 10 noisy rollouts relative to the noise-free one,
and the width of the whole ordering. usage: noise_probe.py <run dir> <instance>"""
import pickle, sys
import numpy as np
import os
sys.path.insert(0, os.environ.get("CAMPAIGN_DIR", "/home/claude/work/final/campaign"))
import torso_engine as te, gbs_engine as ge, structure
from common import staircase_t_at
run, inst = sys.argv[1], sys.argv[2]
d = pickle.load(open(run + "/ckpt.pkl", "rb"))
ms = d["method_state"]["S"]["lin"]
eng = te.Engine(f"/home/claude/work/SpOC3/data/{inst}.gr"); n = eng.n
S_ = structure.load(eng)
rw = S_["spec"][:, :8].astype(np.float64) / np.sqrt(np.maximum(eng.deg0, 1))[:, None]
sd = rw.std(0); rw = (rw - rw.mean(0)) / np.where(sd > 0, sd, 1.0)
stat = np.ascontiguousarray(np.hstack([S_["stat"][:, :4], rw]).astype(np.float32))
dec = ge.Decoder(eng, stat, S_["twin"], S_["clique"])
arch = te.Archive.restore(d["archive"])
pol = ge.Policy.from_state(ms["best_struct"]).with_vector(np.asarray(ms["best_theta"]))
pol.lw = (pol.lw / np.abs(pol.lw).max()).astype(np.float32)
ws, ts = arch.selected(); ws = [int(x) for x in ws]
strip = {w: ((ws[j + 1] - w) if j + 1 < len(ws) else (n - w)) for j, w in enumerate(ws)}
def front(bias):
    perm, deg, bad = dec.decode(pol, ws[-1], bias)
    if bad >= 0: return 0, 501
    _, tstar = dec.torsos(perm, deg, None, 0)
    sw, st = eng.staircase(deg)
    return sum(strip[w] * (n - min(int(tstar[w]), staircase_t_at(sw, st, w, n))) for w in ws), int(deg.max())
hv0, w0 = front(None)
g = np.random.default_rng(1)
print(f"{inst}: noise-free rollout: front HV {hv0:,}, width {w0}")
for sigma in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
    r = [front(g.normal(0, sigma, n).astype(np.float32)) for _ in range(10)]
    hv = np.mean([x[0] for x in r]); wd = [x[1] for x in r]
    print(f"   threshold noise {sigma:<6}: front HV {100 * (hv - hv0) / hv0:+.3f} % (mean of 10), widths {min(wd)} to {max(wd)}")
