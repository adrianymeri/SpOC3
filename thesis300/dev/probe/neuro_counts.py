"""What one rollout of the learned network costs in neuromorphic terms, on the instances given.
For the learned linear network of a finished run (decoded at the endpoint): spikes (= n), synaptic events (spikes
delivered to live neighbours, = sum of step degrees), neuron updates, synapses created by the fill-in (structural
plasticity events, = sum of step degrees - m), the largest fan-in a neuron ever has (largest current degree when it
fires, bounded by the score's cap), and the final synapse count against the dense n x n crossbar a chip without
synapse creation would have to provision.
usage: neuro_counts.py <run root> <instance>..."""
import pickle, sys
import numpy as np
import os
sys.path.insert(0, os.environ.get("CAMPAIGN_DIR", "/home/claude/work/final/campaign"))
import torso_engine as te, gbs_engine as ge, structure
root = sys.argv[1]
print("| Instance | n | edges | spikes delivered | per neuron | neuron updates | synapses created (fill) | largest fan-in at firing | largest fan-in at any time | directed synapses at the end / n^2 |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")


def fanin_any_time(eng, perm):
    """Largest number of live neighbours any neuron has at any time of the rollout (bitset simulation of the
    elimination: a firing neuron's live neighbours become pairwise connected)."""
    n = eng.n
    adj = [0] * n
    for v in range(n):
        for u in eng.neighbours(v):
            adj[v] |= 1 << int(u)
    alive = (1 << n) - 1
    best = max(bin(a).count("1") for a in adj)
    for v in perm:
        v = int(v)
        alive &= ~(1 << v)
        N = adj[v] & alive
        touched = []
        x = N
        while x:
            low = x & -x
            u = low.bit_length() - 1
            adj[u] = (adj[u] | N) & ~(1 << u)
            touched.append(u)
            x ^= low
        for u in touched:
            c = bin(adj[u] & alive).count("1")
            if c > best:
                best = c
    return best
for inst in sys.argv[2:]:
    d = pickle.load(open(f"{root}/{inst}/gbs/ckpt.pkl", "rb"))
    ms = d["method_state"]["S"]["lin"]
    eng = te.Engine(f"/home/claude/work/SpOC3/data/{inst}.gr"); n = eng.n; m = eng.m
    S_ = structure.load(eng)
    rw = S_["spec"][:, :8].astype(np.float64) / np.sqrt(np.maximum(eng.deg0, 1))[:, None]
    sd = rw.std(0); rw = (rw - rw.mean(0)) / np.where(sd > 0, sd, 1.0)
    stat = np.ascontiguousarray(np.hstack([S_["stat"][:, :4], rw]).astype(np.float32))
    dec = ge.Decoder(eng, stat, S_["twin"], S_["clique"])
    arch = te.Archive.restore(d["archive"])
    ws, ts = arch.selected()
    pol = ge.Policy.from_state(ms["best_struct"]).with_vector(np.asarray(ms["best_theta"]))
    perm, deg, bad = dec.decode(pol, int(ws[-1]))
    st = dec.stats()
    deg = np.asarray(deg, dtype=np.int64)
    total = int(deg.sum())                       # edges of the filled graph
    fill = total - m
    anytime = fanin_any_time(eng, perm)
    print(f"| {inst} | {n:,} | {m:,} | {st['synaptic_events']:,} | {st['synaptic_events'] / n:.0f} | {st['neuron_updates']:,} | "
          f"{fill:,} | {int(deg.max())} | {anytime} | {2 * total / (n * n):.3f} |", flush=True)
