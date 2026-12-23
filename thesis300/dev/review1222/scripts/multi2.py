"""Central-bag extraction, corrected: tops v_1..v_m form an antichain of E, hn(v_i) in U, |U|<=w+1, no vertex of U below any top."""
import sys, json, time
R='/home/claude/spoc3_clone'; sys.path.insert(0,R+'/campaign'); sys.path.insert(0,R+'/thesis300'); sys.path.insert(0,R)
sys.path.insert(0,'/tmp/claude-0/s/542816192557/scratchpad')
import numpy as np, torso_engine as te, structure, gbs_engine as ge, zeroshot300 as z
from multi_readout import filled

def parts_size(n,order,ok,parent):
    S=np.zeros(n,int)
    for v in order:
        if ok[v]:
            S[v]+=1; p=parent[v]
            if p>=0 and ok[p]: S[p]+=S[v]
    return S

def central(n,order,hn,parent,d,w,starts=('empty','single')):
    ok=d<=w
    S=parts_size(n,order,ok,parent)
    cand=[v for v in range(n) if ok[v]]
    if not cand: return 0,(0,None)
    vs=max(cand,key=lambda x:S[x]+d[x]); best_single=int(S[vs]+d[vs])
    best=(0,None)
    for start in starts:
        U=set(); below=np.zeros(n,int)     # below[v] = vertices of U in the subtree of v (v included)
        top_of=np.zeros(n,bool)            # chosen tops
        under=np.zeros(n,int)              # chosen tops in the subtree of v (v included)
        chosen=[]; tot=0
        def addU(us):
            for u in us:
                U.add(u); x=u
                while x>=0: below[x]+=1; x=parent[x]
        def under_top(u):                  # is u in the subtree of a chosen top?
            x=u
            while x>=0:
                if top_of[x]: return True
                x=parent[x]
            return False
        def choose(v):
            top_of[v]=True; chosen.append(v); x=v
            while x>=0: under[x]+=1; x=parent[x]
        if start=='single': addU(hn[vs]); choose(vs); tot+=S[vs]
        while True:
            bv=None; br=-1.0; badd=None
            for v in cand:
                if below[v] or under[v]: continue       # U below v, or a chosen top below or at v
                add=hn[v]-U
                if len(U)+len(add)>w+1: continue
                r=1e9+S[v] if not add else S[v]/len(add)
                if r>br:
                    if under_top(v) or any(under_top(u) for u in add): continue
                    br=r; bv=v; badd=add
            if bv is None: break
            addU(badd); choose(bv); tot+=S[bv]
        val=tot+len(U)
        if val>best[0]: best=(val,(set(U),list(chosen)))
    return best_single,best

def build(n,perm,parent,d,w,U,chosen):
    ok=d<=w; children=[[] for _ in range(n)]
    for v in range(n):
        if parent[v]>=0: children[parent[v]].append(v)
    part=np.zeros(n,bool)
    for v in chosen:
        st=[v]
        while st:
            x=st.pop(); part[x]=True; st+=[y for y in children[x] if ok[y]]
    u=np.zeros(n,bool); u[list(U)]=True
    head=[int(v) for v in perm if not part[v] and not u[v]]
    q=np.array(head+[int(v) for v in perm if part[v]]+[int(v) for v in perm if u[v]],dtype=np.int32)
    return q,len(head)

if __name__=='__main__':
    src,inst=sys.argv[1],sys.argv[2]; W=[int(x) for x in sys.argv[3].split(',')] if len(sys.argv)>3 else [5,20,50,80,120,160,200,240]
    eng=te.Engine(z.instance_path(inst)); n=eng.n
    dv=json.load(open(src))['decisionVector']
    arch=te.Archive(n)
    for x in dv: arch.eval_add(eng,np.array(x[:-1],dtype=np.int32))
    print(inst,'n',n,'score',arch.score())
    a2=te.Archive(n)
    for x in dv: a2.eval_add(eng,np.array(x[:-1],dtype=np.int32))
    seen=set()
    for k in range(len(dv)):
        perm=np.array(dv[k][:-1],dtype=np.int32)
        if perm.tobytes() in seen: continue
        seen.add(perm.tobytes())
        deg,first=eng.eval(perm,abort_cap=False); d=np.empty(n,int); d[perm]=deg
        pos,hn,parent=filled(eng,perm); order=[int(v) for v in perm]
        line=[]
        for w in W:
            s,(c,det)=central(n,order,hn,parent,d,w)
            q,t=build(n,perm,parent,d,w,*det); dq,fb=eng.eval(q,abort_cap=False); mx=int(dq[t:].max()) if t<n else 0
            assert mx<=w and t==n-c, (w,mx,t,n-c)
            if fb<0: a2.eval_add(eng,q)
            line.append(f'{w}:{n-s}>{t}')
        print(f'  {k:>2}',' '.join(line),flush=True)
    print('best head per width, before > after:',' '.join(f'{w}:{int(arch.best_t(w))}>{int(a2.best_t(w))}' for w in W),' score',arch.score(),'>',a2.score())
