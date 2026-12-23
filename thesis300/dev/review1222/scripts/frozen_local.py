"""Frozen networks, strictly local: static inputs, twin share and clique quota cut (8 inputs a neuron measures from its own spikes)."""
import sys, os, pickle, json, time
R='/home/claude/spoc3_clone'; sys.path.insert(0,R+'/campaign'); sys.path.insert(0,R+'/thesis300')
import numpy as np, torso_engine as te, structure, gbs_engine as ge, zeroshot300 as z
ts=ge.LIVE_NAMES.index('twin share alive'); cq=ge.LIVE_NAMES.index('clique quota deficit')
out={}
for name in sys.argv[1].split(','):
    fam=z.family(name)
    nets=pickle.load(open(f'{R}/thesis300/frozen/{fam}.pkl','rb'))['networks']
    eng=te.Engine(z.instance_path(name)); S=structure.load(eng)
    dec=ge.Decoder(eng,np.ascontiguousarray(S['stat'][:,:12]),S['twin'],S['clique'])
    tg=z.TARGETS_CLIQUE if (S['clique']>=0).any() else z.TARGETS_PLAIN
    res=[]
    for mode in ('live','noquota','notwin','local1'):
        arch=te.Archive(eng.n); t=time.process_time(); k=0
        # without the quota input a linear network does not see the target: one rollout per network
        tgs=[0] if mode in ('noquota','local1') else tg
        for st in nets:
            pol=ge.Policy.from_state(st); pol.lw[:12]=0
            if mode in ('noquota','local1'): pol.lw[12+cq]=0
            if mode in ('notwin','local1'): pol.lw[12+ts]=0
            for x in tgs:
                perm,deg,bad=dec.decode(pol,x,None); k+=1
                if bad>=0: arch.eval_add(eng,perm)
                else: z.bank(eng,dec,arch,perm,deg)
        res.append((mode,int(arch.score()),k,round(time.process_time()-t,2)))
    out[name]=res; print(name,res,flush=True)
json.dump(out,open(sys.argv[2],'w'))
