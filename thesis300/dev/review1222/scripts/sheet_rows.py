"""Rows for the sheet (Thesis300 data from row 1255; Thesis300 from row 96) and the METHOD 6.4 table."""
import csv, json, os, statistics as st
R='/home/claude/spoc3_clone'
dev={r['instance']:r for r in csv.DictReader(open(R+'/thesis300/dev/devtable_final.csv'))}
order=['small-graph']+[f'synth-{i}' for i in (1,2,3,8,9,10,11,12,13,14)]+['medium-graph']+[f'synth-{i}' for i in (4,5,15,16,17,18,19,20,21,22)]+['large-graph']+[f'synth-{i}' for i in (6,7,23,24,25,26,27,28,29,30)]
# start anchor and ceiling from the sheet block of 21 Dec (copied here from the tab, verified against dev/)
ceil={}; start={}
for l in open('/tmp/claude-0/s/542816192557/scratchpad/sheet_dev_block.tsv'):
    c=l.rstrip('\n').split('\t'); ceil[c[1]]=int(c[16].replace(',','')); start[c[1]]=int(c[20].replace(',',''))
Z=json.load(open('/home/claude/runs/fill68.json'))['Z']
def rgx(i):
    d=f'/home/claude/runs/rgx180/{i}/rgx'
    return json.load(open(d+'/best.json'))['score'] if os.path.exists(d+'/done') else None
f=lambda x: f'{x:,}'
pct=lambda x: f'{100*x:.0f}%'
rows=[]; fam_stats={}
for k,i in enumerate(order,1):
    d=dev[i]; sp=int(d['spiketorso_180s']); b16=int(d['best9_16h']); g=rgx(i)
    z=Z.get(i)
    room=start[i]-ceil[i]
    c_sp=(start[i]-sp)/room; c_b=(start[i]-b16)/room
    row=[str(k),i,d['family'],f(sp),f(g) if g else 'not run',f(b16),
         f'{g-sp:+,}' if g else '', f'{b16-g:+,}' if g else '',
         f(z['local']['score']) if z else 'trained here', f(z['control']['score']) if z else '', f(z['full']['score']) if z else '',
         f"{z['local']['cpu_s']:.1f}" if z else '',
         ('yes' if z['local']['score']<z['control']['score'] else 'no') if z else '',
         ('yes' if z['local']['score']<b16 else 'no') if z else '',
         pct(c_sp), pct(c_b)]
    rows.append(row)
    fs=fam_stats.setdefault(d['family'],{'n':0,'sp>g':0,'g>b':0,'dsg':[],'dgb':[],'zl>c':0,'zn':0,'cs':[],'cb':[]})
    fs['n']+=1; fs['cs'].append(c_sp); fs['cb'].append(c_b)
    if g:
        fs['sp>g']+=sp<g; fs['g>b']+=g<b16; fs['dsg'].append(g-sp); fs['dgb'].append(b16-g)
    if z:
        fs['zn']+=1; fs['zl>c']+=z['local']['score']<z['control']['score']
json.dump({'rows':rows,'fam':fam_stats},open('/home/claude/runs/sheet_rows.json','w'))
for fam,s in fam_stats.items():
    print(fam, s['n'], 'with control', len(s['dsg']), 'SpikeTorso ahead of control', s['sp>g'], 'median', st.median(s['dsg']) if s['dsg'] else None,
          '| control ahead of 16h best', s['g>b'], 'median', st.median(s['dgb']) if s['dgb'] else None, '| room closed SpikeTorso', pct(st.median(s['cs'])), 'best9', pct(st.median(s['cb'])))
