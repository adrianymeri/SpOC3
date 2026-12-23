"""Tables for METHOD 6.4 (learning control) and 6.8 (frozen networks) from the runs of 22 December 2026."""
import csv, json, os, glob, statistics as st, sys
R='/home/claude/spoc3_clone'
dev={r['instance']:r for r in csv.DictReader(open(R+'/thesis300/dev/devtable_final.csv'))}
FAM={k:v['family'] for k,v in dev.items()}
def rgx(inst):
    p=f'/home/claude/runs/rgx180/{inst}/rgx/best.json'
    if not os.path.exists(p) or not os.path.exists(f'/home/claude/runs/rgx180/{inst}/rgx/done'): return None
    return json.load(open(p))['score']
order=['small-graph','medium-graph','large-graph']+[f'synth-{i}' for i in range(1,31)]
rows=[]
for i in order:
    d=dev[i]; g=rgx(i)
    rows.append((i,d['family'],int(d['spiketorso_180s']),g,int(d['best9_16h']),d['by.2'] if 'by.2' in d else ''))
def fmt(x): return f'{x:,}'.replace(',', ',')
out=['| Instance | Family | SpikeTorso, 3 CPU-min | Restarted greedy + readout (`rgx`), 3 CPU-min | Best of nine, 16 h | SpikeTorso - control | control - best of nine |','|---|---|---:|---:|---:|---:|---:|']
for i,f,sp,g,b9,_ in rows:
    if g is None: out.append(f'| {i} | {f} | {sp:,} | not run | {b9:,} | | |'); continue
    out.append(f'| {i} | {f} | {sp:,} | {g:,} | {b9:,} | {g-sp:+,} | {b9-g:+,} |')
summ=[]
for fam in ('small','medium','large'):
    R_=[r for r in rows if r[1]==fam and r[3] is not None]
    if not R_: continue
    w=sum(r[2]<r[3] for r in R_); l=sum(r[2]>r[3] for r in R_)
    cb=sum(r[3]<r[4] for r in R_)
    md=st.median(r[3]-r[2] for r in R_); mc=st.median(r[4]-r[3] for r in R_)
    summ.append((fam,len(R_),w,l,md,cb,mc))
print('\n'.join(out)); print()
for s in summ: print(s)
json.dump({'rows':rows,'summ':summ},open('/home/claude/runs/fill64.json','w'))
# ---------- 6.8
Z={}
for p in glob.glob('/home/claude/runs/z2/*.json'):
    r=json.load(open(p)); Z[r['instance']]=r
print(len(Z),'frozen-network results')
zs=[]
for fam in ('small','medium','large'):
    R_=[(i,Z[i]) for i in order if i in Z and FAM.get(i)==fam and i not in ('small-graph','medium-graph','large-graph')]
    if not R_: continue
    def cnt(f): return sum(1 for i,z in R_ if f(i,z))
    lw=cnt(lambda i,z:z['local']['score']<z['control']['score']); ll=cnt(lambda i,z:z['local']['score']>z['control']['score'])
    ls=cnt(lambda i,z:z['local']['score']<z['start']['score'])
    l1=cnt(lambda i,z:z['local']['score']<int(dev[i]['best9_1h'])); l8=cnt(lambda i,z:z['local']['score']<int(dev[i]['best9_8h'])); l16=cnt(lambda i,z:z['local']['score']<int(dev[i]['best9_16h']))
    f1=cnt(lambda i,z:z['full']['score']<int(dev[i]['best9_1h'])); f16=cnt(lambda i,z:z['full']['score']<int(dev[i]['best9_16h']))
    c16=cnt(lambda i,z:z['control']['score']<int(dev[i]['best9_16h']))
    sp=cnt(lambda i,z:z['local']['score']<int(dev[i]['spiketorso_180s']))
    cpu=st.median(z['local']['cpu_s'] for i,z in R_); nets=R_[0][1]['networks']
    mlead=st.median((int(dev[i]['best9_16h'])-z['local']['score'])/abs(int(dev[i]['best9_16h']))*100 for i,z in R_)
    mctl=st.median(z['control']['score']-z['local']['score'] for i,z in R_)
    zs.append((fam,len(R_),nets,cpu,lw,ll,ls,l1,l8,l16,f1,f16,c16,sp,mlead,mctl))
for z in zs: print(z)
json.dump({'zs':zs,'Z':{k:{t:v[t] for t in ('local','control','full','start')} for k,v in Z.items()}},open('/home/claude/runs/fill68.json','w'))
