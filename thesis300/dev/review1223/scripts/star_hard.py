# check of the hardness reduction: for small F and k, the largest X whose torso has treewidth <= k-1 in G(F) has
# k + max_{|S|=k} e_F(S) vertices, and a star reaches it
import itertools, random, functools
def torso(adj, X, n):
    X=set(X); out={x:set() for x in X}
    seen=set()
    for x in X: out[x]|=(adj[x]&X)
    for s in range(n):
        if s in X or s in seen: continue
        comp={s}; st=[s]; nb=set()
        while st:
            v=st.pop()
            for u in adj[v]:
                if u in X: nb.add(u)
                elif u not in comp: comp.add(u); st.append(u)
        seen|=comp
        for a in nb: out[a]|=nb-{a}
    return out
def tw_le(adj, w):
    vs=tuple(sorted(adj)); idx={v:i for i,v in enumerate(vs)}
    N=[sum(1<<idx[u] for u in adj[v]) for v in vs]; n=len(vs)
    @functools.lru_cache(None)
    def ok(S):  # S eliminated; can the rest be eliminated with steps <= w
        rest=[i for i in range(n) if not S>>i&1]
        if len(rest)<=w+1: return True
        for i in rest:
            # degree of i through S
            seen=1<<i; fr=N[i]; q=0
            stack=[i]; vis={i}; nb=set()
            while stack:
                a=stack.pop()
                m=N[a]
                for b in range(n):
                    if m>>b&1 and b not in vis:
                        vis.add(b)
                        if S>>b&1: stack.append(b)
                        else: nb.add(b)
            if len(nb)<=w and ok(S|1<<i): return True
        return False
    return ok(0)
random.seed(3); cnt=0
for trial in range(60):
    nf=random.choice([4,5]); F=[e for e in itertools.combinations(range(nf),2) if random.random()<random.choice([.4,.6,.8])]
    if len(F)>6: F=F[:6]
    for k in (3,4):
        if k>nf: continue
        n=nf+len(F); adj=[set() for _ in range(n)]
        for a,b in itertools.combinations(range(nf),2): adj[a].add(b); adj[b].add(a)
        for i,(a,b) in enumerate(F):
            adj[nf+i]|={a,b}; adj[a].add(nf+i); adj[b].add(nf+i)
        want=k+max(sum(1 for e in F if set(e)<=set(S)) for S in itertools.combinations(range(nf),k))
        best=0
        for r in range(n,0,-1):
            if any(tw_le(torso(adj,X,n),k-1) for X in itertools.combinations(range(n),r)): best=r; break
        assert best==want,(nf,F,k,best,want); cnt+=1
print('reduction checked on',cnt,'pairs (F, k)')
