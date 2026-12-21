"""Neuromorphic plausibility: how much does the network lose when its synaptic weights are quantised to b bits?
The learned linear network of a finished run is decoded once (full precision and quantised), read by extraction at
the archive's selected widths; reported: the hypervolume of that single ordering's front (as a share of the box n^2),
the endpoint width and the share of steps on which the quantised network fires the same neuron... (prefix agreement).
usage: quant_probe.py <run dir> <instance>"""
import pickle, sys
import numpy as np
import os
sys.path.insert(0, os.environ.get("CAMPAIGN_DIR", "/home/claude/work/final/campaign"))
import torso_engine as te, gbs_engine as ge, structure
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
pol0 = ge.Policy.from_state(ms["best_struct"]).with_vector(np.asarray(ms["best_theta"]))
ws, ts = arch.selected(); ws = [int(x) for x in ws]
strip = {w: ((ws[j + 1] - w) if j + 1 < len(ws) else (n - w)) for j, w in enumerate(ws)}
def front(pol):
    perm, deg, bad = dec.decode(pol, ws[-1])
    _, tstar = dec.torsos(perm, deg, None, 0)
    sw, st = eng.staircase(deg)
    from common import staircase_t_at
    hv = 0
    for w in ws:
        t = min(int(tstar[w]), staircase_t_at(sw, st, w, n))
        hv += strip[w] * (n - t)
    return hv, int(deg.max()), np.array(perm), dec.stats()
hv0, wmax0, perm0, st0 = front(pol0)
print(f"{inst}: n={n}; one rollout of the learned linear network: front HV {hv0:,} ({hv0 / n**2:.4%} of the box), width {wmax0}")
print(f"   events per rollout: {st0['neuron_updates']:,} neuron updates, {st0['synaptic_events']:,} spikes delivered "
      f"({st0['synaptic_events'] / n:.0f} per neuron)")
for bits in (16, 12, 10, 8, 6, 5, 4, 3):
    q = pol0.copy()
    w = q.lw[: q.nl].astype(np.float64)
    scale = np.abs(w).max() / (2 ** (bits - 1) - 1)
    q.lw[: q.nl] = (np.rint(w / scale) * scale).astype(np.float32)
    hv, wmax, perm, _ = front(q)
    same = int(np.argmax(perm != perm0)) if (perm != perm0).any() else n
    print(f"   {bits:>2}-bit weights: front HV {hv:,} ({(hv - hv0) / hv0:+.4%}), width {wmax}, identical firing order for the first {same} of {n} spikes")
