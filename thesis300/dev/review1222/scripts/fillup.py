"""How much does filling the central set up to w+1 add to the one-part readout (Proposition 2)?"""
import sys, json
R='/home/claude/spoc3_clone'; sys.path.insert(0,R+'/campaign'); sys.path.insert(0,R+'/thesis300')
sys.path.insert(0,'/tmp/claude-0/s/542816192557/scratchpad')
import numpy as np, torso_engine as te, zeroshot300 as z
from multi_readout import filled
from multi2 import parts_size
src,inst=sys.argv[1],sys.argv[2]
eng=te.Engine(z.instance_path(inst)); n=eng.n
dv=json.load(open(src))['decisionVector']
arch=te.Archive(n); a2=te.Archive(n)
for x in dv:
    p=np.array(x[:-1],dtype=np.int32); arch.eval_add(eng,p); a2.eval_add(eng,p)
W=list(range(0,501))
seen=set(); gains=[]
for x in dv:
    perm=np.array(x[:-1],dtype=np.int32)
    if perm.tobytes() in seen: continue
    seen.add(perm.tobytes())
    deg,first=eng.eval(perm,abort_cap=False); d=np.empty(n,int); d[perm]=deg
    pos,hn,parent=filled(eng,perm); order=[int(v) for v in perm]
    sub=np.ones(n,int)
    for v in order:
        if parent[v]>=0: sub[parent[v]]+=sub[v]
    children=[[] for _ in range(n)]
    for v in range(n):
        if parent[v]>=0: children[parent[v]].append(v)
    for w in range(0,int(d.max())+1):
        ok=d<=w
        if not ok.any(): continue
        S=parts_size(n,order,ok,parent)
        c=[v for v in range(n) if ok[v]]
        v1=max(c,key=lambda v:S[v]+d[v]); v2=max(c,key=lambda v:S[v]+min(w+1,n-sub[v]))
        a,b=S[v1]+d[v1],S[v2]+min(w+1,n-sub[v2])
        if b>a and n-b<int(a2.best_t(w)):
            # build [V-X][part][U]: U = hn(v2) + filler outside sub(v2)
            part=np.zeros(n,bool); st=[v2]
            while st:
                y=st.pop(); part[y]=True; st+=[q for q in children[y] if ok[q]]
            insub=np.zeros(n,bool); st=[v2]
            while st:
                y=st.pop(); insub[y]=True; st+=children[y]
            U=set(hn[v2]); k=w+1-len(U)
            for y in reversed(order):              # filler: the latest vertices outside the subtree
                if k<=0: break
                if not insub[y] and y not in U: U.add(y); k-=1
            u=np.zeros(n,bool); u[list(U)]=True
            head=[y for y in order if not part[y] and not u[y]]
            q=np.array(head+[y for y in order if part[y]]+[y for y in order if u[y]],dtype=np.int32)
            dq,fb=eng.eval(q,abort_cap=False); t=len(head); mx=int(dq[t:].max()) if t<n else 0
            assert mx<=w and t==n-b,(w,mx,t,n-b)
            if fb<0: a2.eval_add(eng,q)
        gains.append(b-a)
print(inst,'orderings',len(seen),'mean gain per width',round(float(np.mean(gains)),2),'max',max(gains),' score',arch.score(),'>',a2.score(),f'({arch.score()-a2.score():+,})')
