import sys, os, json, statistics as st
R='/home/claude/spoc3_clone'; sys.path.insert(0,R+'/campaign'); sys.path.insert(0,R+'/thesis300')
import zeroshot300 as z
O='/tmp/claude-0/s/542816192557/scratchpad/pace_small'
z.instance_path=lambda name: f'{O}/{name}.gr'
idx=json.load(open(O+'/index.json')); out='/home/claude/runs/z2_pace'
os.makedirs(out,exist_ok=True)
rows=[]
import io, contextlib
for name,n,m,tw in idx:
    p=f'{out}/{name}.json'
    if not os.path.exists(p):
        with contextlib.redirect_stdout(io.StringIO()): z.run(name,out)
    r=json.load(open(p)); r['tw']=tw; r['n']=n; rows.append(r)
for tag in ('local','control','full','start'):
    d=[r[tag]['endpoint']-r['tw'] for r in rows]
    print(f"{tag:<8} exact {sum(x==0 for x in d):>3}/{len(d)}  within 1 {sum(x<=1 for x in d):>3}  mean gap {st.mean(d):.2f}  max {max(d)}  cpu median {st.median(r[tag]['cpu_s'] for r in rows)}")
def cmp(a,b,key):
    w=sum(key(r[a])<key(r[b]) for r in rows); l=sum(key(r[a])>key(r[b]) for r in rows); return w,l,len(rows)-w-l
print('local vs control: endpoint better/worse/equal', cmp('local','control',lambda x:x['endpoint']), 'score', cmp('local','control',lambda x:x['score']))
print('full  vs control: score', cmp('full','control',lambda x:x['score']))
import collections
b=collections.defaultdict(list)
for r in rows:
    k='tw<=10' if r['tw']<=10 else 'tw 11-30' if r['tw']<=30 else 'tw 31-100' if r['tw']<=100 else 'tw>100'
    b[k].append(r)
for k,v in b.items(): print(k,len(v),'score better/worse', sum(r['local']['score']<r['control']['score'] for r in v), sum(r['local']['score']>r['control']['score'] for r in v), 'mean gap local', round(st.mean(r['local']['endpoint']-r['tw'] for r in v),2),'control',round(st.mean(r['control']['endpoint']-r['tw'] for r in v),2))
json.dump([{k:v for k,v in r.items() if k!='decisionVector'} for r in rows],open('/home/claude/runs/z2_pace.json','w'))
