#!/usr/bin/env python3
"""
relay_counts.py -- the learned networks of finished runs decoded twice: by the C decoder, which keeps
the filled graph (synapse creation), and by the fixed-synapse relay decoder (campaign/relay_snn.py).
Checks that both give the same ordering and reports what each needs per rollout.

    python3 thesis300/dev/probe/relay_counts.py <run_dir> [<run_dir> ...]
"""
import os, pickle, sys, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "campaign"))
import numpy as np
import torso_engine as te, structure, gbs_engine as ge
from relay_snn import RelayDecoder


def main():
    rows = []
    for rd_path in sys.argv[1:]:
        d = pickle.load(open(os.path.join(rd_path, "ckpt.pkl"), "rb"))
        inst = d["instance"]
        eng = te.Engine(os.path.join(ROOT, "data", inst + ".gr"))
        S = structure.load(eng)
        dec = ge.Decoder(eng, np.ascontiguousarray(S["stat"][:, :12]), S["twin"], S["clique"])
        rdec = RelayDecoder(eng, dec)
        spec = d["method_state"]["spec"]
        widths = sorted(spec)
        pick = sorted(set([widths[0], widths[len(widths) // 2], widths[-1]]))
        for w in pick:
            sp = spec[w]
            pol = sp["pol"] if isinstance(sp["pol"], ge.Policy) else ge.Policy.from_state(sp["pol"])
            bias = sp["bias"]
            tgt = int(sp["tgt"]) if sp.get("tgt") is not None else int(w)
            t0 = time.time()
            perm, deg, bad = dec.decode(pol, tgt, bias)
            st = dec.stats()
            t1 = time.time()
            p2, d2, C = rdec.decode(pol, tgt, bias)
            t2 = time.time()
            same = p2 is not None and np.array_equal(perm, p2)
            # filled graph size: sum of step degrees = edges of the filled graph
            fill_edges = int(np.sum(deg))
            rows.append({
                "instance": inst, "width": int(w), "target": tgt, "n": eng.n, "m": eng.m,
                "same_ordering": bool(same),
                "fill_decoder": {"synaptic_events": st["synaptic_events"], "synapses_end": 2 * fill_edges,
                                 "synapses_created": 2 * (fill_edges - eng.m)},
                "relay_decoder": {**C, "synapses": 2 * eng.m},
                "seconds": {"c_decoder": round(t1 - t0, 3), "relay_emulator": round(t2 - t1, 1)},
            })
            r = rows[-1]
            print(f"{inst:13s} w={w:3d} same={same}  fill: syn-events {st['synaptic_events']:>10,} synapses at end {2*fill_edges:>9,}"
                  f" | relay: syn-events {C['synaptic_events']:>12,} (markers {C['marker_events']:>12,}) relay activations {C['relay_activations']:>11,}"
                  f" waves {C['waves']:>8,} slots {C['slots']:>8,} largest relay comp {C['largest_component']:>5,}"
                  f" | element: events {C['element_events']:>11,} writes {C['element_writes']:>9,} memory max {C['element_memory_max']:>7,}  ({t2-t1:.0f}s)", flush=True)
    json.dump(rows, open(os.path.join(HERE, "relay_counts.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
