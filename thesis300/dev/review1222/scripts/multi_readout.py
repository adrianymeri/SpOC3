"""Prototype: central-bag extraction. For an ordering's elimination tree and a width w choose U (|U| <= w+1) and keep U plus
every part of E_w that hangs on U only (hn(top) subset of U). Compare with the single-component readout."""
import sys, json, heapq, time
R='/home/claude/spoc3_clone'; sys.path.insert(0,R+'/campaign'); sys.path.insert(0,R+'/thesis300'); sys.path.insert(0,R)
import numpy as np, torso_engine as te, structure, gbs_engine as ge, zeroshot300 as z

def filled(eng,perm):
    n=eng.n; pos=np.empty(n,int); pos[perm]=np.arange(n)
    adj=[set(int(x) for x in eng.neighbours(v)) for v in range(n)]
    hn=[None]*n; parent=np.full(n,-1)
    for v in perm:
        v=int(v); N=[u for u in adj[v] if pos[u]>pos[v]]
        s=set(N); hn[v]=frozenset(s)
        for a in N:
            adj[a]|=s; adj[a].discard(a)
        if N: parent[v]=min(N,key=lambda u:pos[u])
    return pos,hn,parent

def central(n,perm,pos,hn,parent,d,w):
    """greedy: U grows by the best ratio of newly freed vertices per added bag vertex"""
    order=[int(v) for v in perm]
    ok=np.array([d[v]<=w for v in range(n)])
    S=np.zeros(n,int)                      # size of the E_w part below v (v included), 0 if v not in E_w
    for v in order:
        if ok[v]:
            S[v]+=1
            p=parent[v]
            if p>=0 and ok[p]: S[p]+=S[v]
    # candidates: every v in E_w, value S[v], cost hn(v)
    best_single=max((S[v]+d[v] for v in range(n) if ok[v]),default=0)
    U=set(); taken=np.zeros(n,bool)        # taken: v lies in a chosen part
    children=[[] for _ in range(n)]
    for v in order:
        if parent[v]>=0: children[parent[v]].append(v)
    chosen=[]
    def valid(v):                          # v's part must be disjoint from U and from chosen parts, no chosen part above
        return ok[v] and not taken[v]
    cand=[v for v in range(n) if ok[v]]
    total=0
    # start from several seeds: the best single part and the empty set
    best=(0,None)
    for start in ('empty','single'):
        U=set(); tk=np.zeros(n,bool); chosen=[]; tot=0
        def take(v):
            st=[v]; c=0
            while st:
                x=st.pop(); tk[x]=True; c+=1
                st+= [y for y in children[x] if ok[y]]
            return c
        if start=='single':
            v=max((x for x in range(n) if ok[x]),key=lambda x:S[x]+d[x]); U|=hn[v]; tot+=take(v); chosen.append(v)
        while True:
            # free parts first
            bestv=None; br=-1
            for v in cand:
                if tk[v] or v in U: continue
                add=len(hn[v]-U)
                if len(U)+add>w+1: continue
                # nothing of v's part may be in U or taken (a lower part already chosen is absorbed: count what is new)
                # collect new vertices
                gain=S[v]
                r=1e9+gain if add==0 else gain/add
                if r>br:
                    # exact check
                    st=[v]; new=0; clash=False
                    while st:
                        x=st.pop()
                        if x in U: clash=True; break
                        if not tk[x]: new+=1
                        st+=[y for y in children[x] if ok[y]]
                    if clash or new==0: continue
                    r=1e9+new if add==0 else new/add
                    if r>br: br=r; bestv=v
            if bestv is None: break
            # hn(v) may contain vertices of chosen parts? they are ancestors of v; a chosen part above v contains v, so no
            if any(tk[u] for u in hn[bestv]-U): 
                tk[bestv]=True; continue
            U|=hn[bestv]; tot+=take(bestv); chosen.append(bestv)
        X=set(np.nonzero(tk)[0].tolist())
        val=0
        # recount X exactly from chosen parts
        X=set()
        for v in chosen:
            st=[v]
            while st:
                x=st.pop(); X.add(x); st+=[y for y in children[x] if ok[y]]
        X|=U
        # fill U up to w+1 with arbitrary vertices next in the ordering (highest degrees stay out)
        if len(X)>best[0]: best=(len(X),(X,set(U),list(chosen)))
    return best_single,best

if __name__=='__main__':
    src,inst=sys.argv[1],sys.argv[2]
    eng=te.Engine(z.instance_path(inst)); n=eng.n
    dv=json.load(open(src))['decisionVector']
    arch=te.Archive(n)
    for x in dv: arch.eval_add(eng,np.array(x[:-1],dtype=np.int32))
    ws,ts=arch.selected(); print(inst,'n',n,'score',arch.score(),'selected',list(zip(ws.tolist(),ts.tolist())))
    tot=0
    for k in range(0,len(dv),max(1,len(dv)//4)):
        perm=np.array(dv[k][:-1],dtype=np.int32); deg,first=eng.eval(perm,abort_cap=False); d=np.empty(n,int); d[perm]=deg
        pos,hn,parent=filled(eng,perm)
        assert all(len(hn[v])==d[v] for v in range(n))
        for w in (2,5,10,20,30,50,80,120,160,200):
            t0=time.time(); s,(c,det)=central(n,perm,pos,hn,parent,d,w)
            # verify exactly
            X,U,ch=det
            inX=np.zeros(n,bool); inX[list(X)]=True
            head=[int(v) for v in perm if not inX[v]]; parts=[int(v) for v in perm if inX[v] and v not in U]; tail=[int(v) for v in perm if v in U]
            q=np.array(head+parts+tail,dtype=np.int32); dq,fb=eng.eval(q,abort_cap=False); mx=int(dq[len(head):].max())
            print(f'  ordering {k:>2} w={w:<3} best head so far {int(arch.best_t(w))}  single: {n-s}  central: {n-c}  |U|={len(U)} parts={len(ch)}  verified width {mx}  capbreak {fb}  {time.time()-t0:.1f}s',flush=True)
