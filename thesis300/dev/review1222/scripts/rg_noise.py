"""How strong can randomized greedy + torso readout get? Noise scale sweep, equal CPU time per setting."""
import sys, os, json, time
R='/home/claude/spoc3_clone'; sys.path.insert(0,R+'/campaign'); sys.path.insert(0,R+'/thesis300')
import numpy as np, torso_engine as te, structure, gbs_engine as ge, zeroshot300 as z
name=sys.argv[1]; sec=float(sys.argv[2])
eng=te.Engine(z.instance_path(name)); S=structure.load(eng)
dec=ge.Decoder(eng,np.ascontiguousarray(S['stat'][:,:12]),S['twin'],S['clique']); ns=dec.ns
md=ge.Policy(ns,3); md.lw[ns]=-1.0
mf=ge.Policy(ns,3); mf.lw[ns+8]=-1.0; mf.lw[ns]=-0.01
rng=np.random.default_rng(3)
for rule,p in (('mindeg',md),('minfill',mf)):
    for sig in (1e-7,0.3,1,3,10,30):
        arch=te.Archive(eng.n); t=time.process_time(); k=0; e=999
        while time.process_time()-t<sec:
            perm,deg,bad=dec.decode(p,0,(sig*rng.gumbel(size=eng.n)).astype(np.float32)); k+=1
            if bad>=0: arch.eval_add(eng,perm)
            else: z.bank(eng,dec,arch,perm,deg,4); e=min(e,int(deg.max()))
        print(name,rule,sig,'rollouts',k,'endpoint',e,'score',int(arch.score()),flush=True)
