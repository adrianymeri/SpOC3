"""Local work the P1 count left out: every firing makes each pair of its receivers test/create a synapse."""
import json, os, pickle, sys
R = '/home/claude/spoc3_clone'
sys.path.insert(0, R + '/campaign')
import numpy as np, torso_engine as te, structure, gbs_engine as ge
rc = json.load(open(R + '/thesis300/dev/probe/relay_counts.json'))
for inst in ('small-graph', 'medium-graph', 'large-graph'):
    eng = te.Engine(f'{R}/data/{inst}.gr')
    S = structure.load(eng)
    dec = ge.Decoder(eng, np.ascontiguousarray(S['stat'][:, :12]), S['twin'], S['clique'])
    d = pickle.load(open(f'/home/claude/runs/{inst}/gbs/ckpt.pkl', 'rb'))
    spec = d['method_state']['spec']
    ws = sorted(spec)
    for r in [x for x in rc if x['instance'] == inst]:
        # find the specialist whose decode reproduces the recorded event count
        hit = None
        for w in ws:
            sp = spec[w]
            pol = sp['pol'] if isinstance(sp['pol'], ge.Policy) else ge.Policy.from_state(sp['pol'])
            if w != r['width'] : continue
            for bias in (None, sp.get('bias')):
                for tg in (r['target'], w):
                    perm, deg, bad = dec.decode(pol, tg, bias)
                    if int(deg.sum()) == r['fill_decoder']['synaptic_events']:
                        hit = deg; break
                if hit is not None: break
        if hit is None:
            print(inst, r['width'], 'no match'); continue
        deg = hit.astype(np.int64)
        pairs = int((deg * (deg - 1) // 2).sum())
        P1, P2, P3 = r['fill_decoder']['synaptic_events'], r['relay_decoder']['synaptic_events'], r['relay_decoder']['element_events']
        wr = r['relay_decoder']['element_writes']
        print(f"{inst:<13} w={r['width']:>3} spikes={P1:>9,} pairs={pairs:>12,} P1 total={P1+pairs:>12,} | P2={P2:>15,} P3={P3+wr:>12,} | "
              f"P2/P1spk={P2/P1:>9,.0f} P2/P1tot={P2/(P1+pairs):>7,.0f} P3/P1spk={P3/P1:>6,.0f} P3/P1tot={(P3+wr)/(P1+pairs):>6.1f}")
