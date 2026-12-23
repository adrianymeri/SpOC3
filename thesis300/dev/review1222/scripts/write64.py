import json, statistics as st, re
D=json.load(open('/home/claude/runs/sheet_rows.json'))
rows=D['rows']; fam=D['fam']
p='/home/claude/spoc3_clone/thesis300/METHOD.md'
s=open(p).read()
i=s.index('### 6.4 The readout without the network'); j=s.index('### 6.5 Seeds')
old=s[i:j]
# keep the old 3-instance table, add the control's row
tab=[l for l in old.splitlines() if l.startswith('|')]
r={x[1]:x for x in rows}
rg=lambda inst: r[inst][4]
tab.insert(5, f"| Restarted greedy + readout (`rgx`, nothing learned) | {rg('synth-1')} | {rg('synth-4')} | {rg('synth-6')} |")
big=['| Instance | Family | SpikeTorso | `rgx` | Best of nine, 16 h | SpikeTorso - `rgx` | `rgx` - best of nine, 16 h |','|---|---|---:|---:|---:|---:|---:|']
for x in rows:
    if x[4]=='not run': continue
    big.append(f'| {x[1]} | {x[2]} | {x[3]} | {x[4]} | {x[5]} | {x[6]} | {x[7]} |')
def m(v): return f'{st.median(v):+,.0f}'
fs={k:v for k,v in fam.items()}
txt=f'''### 6.4 The readout without the network, and without learning

Two controls separate the readout from the rest of the method. NE-1 and NE-2 with the readout (`ne1x`, `ne2x`) keep
their own search and gain the readout. The learning control `rgx` (`campaign/methods/readout.py`) has no search and
learns nothing: min-fill and min-degree with small random priorities, restarted for the whole budget, every ordering
read by the readout, six rules and noise levels sharing the rollouts by a bandit on the hypervolume each gains. It is
the iterative greedy scheme of Kask, Gelfand, Otten and Dechter (2011), who also found min-fill the best rule inside
it, with SpikeTorso's readout added. Its noise levels were set on synth-1, synth-4 and synth-6: random ties or a little
noise on min-fill are best, and more noise ruins both rules.

{chr(10).join(tab)}

The readout lifts NE-1 by 319 / 20,137 / 60,538 at three minutes. SpikeTorso stays ahead of the better of the two
earlier methods with the readout by 1,416 / 15,893 / 7,706. Without its readout it is still ahead of them on synth-1 and
synth-4, but not on synth-6.

The learning control on the 18 development instances where it has run (three CPU-minutes each; phase A runs it on all 33 at 1 and 2 hours):

{chr(10).join(big)}

- small: SpikeTorso ahead of the control on {fs['small']['sp>g']} of {len(fs['small']['dsg'])} (median {m(fs['small']['dsg'])}); the control ahead of the 16-hour best of the nine on {fs['small']['g>b']} (median {m(fs['small']['dgb'])}).
- medium: SpikeTorso ahead on {fs['medium']['sp>g']} of {len(fs['medium']['dsg'])} (median {m(fs['medium']['dsg'])}); the control ahead of the 16-hour best on {fs['medium']['g>b']} (median {m(fs['medium']['dgb'])}).
- large: SpikeTorso ahead on {fs['large']['sp>g']} of {len(fs['large']['dsg'])} (median {m(fs['large']['dsg'])}); the control ahead of the 16-hour best on {fs['large']['g>b']} (median {m(fs['large']['dgb'])}).

@@CONCL64@@

'''
s=s[:i]+txt+s[j:]
open(p,'w').write(s)
print(txt[-1200:])
