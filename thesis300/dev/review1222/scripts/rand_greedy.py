"""Control: as many rollouts as the frozen set, but classical rules with random tie-breaking (same decoder, same readout)."""
import sys, os, json, time
R='/home/claude/spoc3_clone'; sys.path.insert(0,R+'/campaign'); sys.path.insert(0,R+'/thesis300')
import numpy as np, torso_engine as te, structure, gbs_engine as ge, zeroshot300 as z, config300 as C
K=289
def pols(ns):
    md=ge.Policy(ns,3); md.lw[ns]=-1.0
    mf=ge.Policy(ns,3); mf.lw[ns+8]=-1.0; mf.lw[ns]=-0.01
    return md,mf
mode=sys.argv[1]
rng=np.random.default_rng(7)
if mode=='pace':
    O='/tmp/claude-0/s/542816192557/scratchpad/pace_small'
    rows=json.load(open('/home/claude/runs/pace_small.json')); out=[]
    for r in rows:
        eng=te.Engine(f"{O}/{r['name']}.gr"); S=structure.load(eng)
        dec=ge.Decoder(eng,np.ascontiguousarray(S['stat'][:,:12]),S['twin'],S['clique']); md,mf=pols(dec.ns)
        a=[];b=[]
        for k in range(K):
            a.append(int(dec.decode(md,0,1e-7*rng.random(eng.n))[1].max()))
            b.append(int(dec.decode(mf,0,1e-7*rng.random(eng.n))[1].max()))
        out.append((r['name'],r['tw'],min(a),min(b),min(r['local']),r['mindeg'],r['minfill'],min(r['full'])))
    json.dump(out,open('/home/claude/runs/pace_small_rand.json','w'))
    import statistics as st
    for lab,i in (('min-degree, 289 random ties',2),('min-fill, 289 random ties',3),('289 networks, live inputs',4),('one min-degree',5),('one min-fill',6),('289 networks, all inputs',7)):
        d=[o[i]-o[1] for o in out]; print(f"{lab:<30} exact {sum(x==0 for x in d):>3}/{len(d)}  within 1: {sum(x<=1 for x in d):>3}  mean gap {st.mean(d):.2f}  max {max(d)}")
    w=sum(o[4]<min(o[2],o[3]) for o in out); l=sum(o[4]>min(o[2],o[3]) for o in out); print('networks vs best of both randomized rules (578 rollouts): better',w,'worse',l,'equal',len(out)-w-l)
else:
    out={}
    for name in sys.argv[2].split(','):
        eng=te.Engine(z.instance_path(name)); S=structure.load(eng)
        dec=ge.Decoder(eng,np.ascontiguousarray(S['stat'][:,:12]),S['twin'],S['clique']); md,mf=pols(dec.ns)
        res=[]
        for lab,ps in (('mindeg',[md]),('minfill',[mf])):
            arch=te.Archive(eng.n); t=time.process_time(); ends=[]
            for k in range(K):
                p=ps[0]; perm,deg,bad=dec.decode(p,0,1e-7*rng.random(eng.n))
                if bad>=0: arch.eval_add(eng,perm); ends.append(999)
                else: z.bank(eng,dec,arch,perm,deg); ends.append(int(deg.max()))
            res.append((lab,min(ends),int(arch.score()),round(time.process_time()-t,2)))
        out[name]=res; print(name,res,flush=True)
    json.dump(out,open(sys.argv[3],'w'))
