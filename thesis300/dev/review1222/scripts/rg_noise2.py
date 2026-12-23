import sys, os, json, time
R='/home/claude/spoc3_clone'; sys.path.insert(0,R+'/campaign'); sys.path.insert(0,R+'/thesis300')
import numpy as np, torso_engine as te, structure, gbs_engine as ge, zeroshot300 as z
name=sys.argv[1]; sec=float(sys.argv[2])
eng=te.Engine(z.instance_path(name)); S=structure.load(eng)
dec=ge.Decoder(eng,np.ascontiguousarray(S['stat'][:,:12]),S['twin'],S['clique']); ns=dec.ns
def P(d,f):
    p=ge.Policy(ns,3); p.lw[ns]=-d; p.lw[ns+8]=-f; return p
rng=np.random.default_rng(3)
for rule,p in (('mindeg',P(1,0)),('minfill',P(.01,1)),('sum',P(1,1)),('fill+.3deg',P(.3,1))):
    for sig in (1e-7,1e-5,1e-4,1e-3,3e-3,1e-2,3e-2):
        arch=te.Archive(eng.n); t=time.process_time(); k=0; e=999
        while time.process_time()-t<sec:
            perm,deg,bad=dec.decode(p,0,(sig*rng.random(size=eng.n)).astype(np.float32)); k+=1
            if bad>=0: arch.eval_add(eng,perm)
            else: z.bank(eng,dec,arch,perm,deg,4); e=min(e,int(deg.max()))
        print(f'{name:<8} {rule:<10} {sig:<7g} rollouts {k:>5} endpoint {e} score {int(arch.score()):,}',flush=True)
