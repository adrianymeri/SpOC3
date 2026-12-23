"""Every frozen network, live inputs only, one rollout each, on every development instance: endpoint and own front."""
import sys, os, pickle, json, time
R='/home/claude/spoc3_clone'; sys.path.insert(0,R+'/campaign'); sys.path.insert(0,R+'/thesis300')
import numpy as np, torso_engine as te, structure, gbs_engine as ge, zeroshot300 as z, config300 as C
nets=[]
for fam in ('small','medium','large'):
    for k,st in enumerate(pickle.load(open(f'{R}/thesis300/frozen/{fam}.pkl','rb'))['networks']):
        p=ge.Policy.from_state(st); p.lw[:12]=0; nets.append((fam,k,p))
names=sys.argv[2].split(',') if len(sys.argv)>2 else C.DEV
out={}
for name in names:
    eng=te.Engine(z.instance_path(name)); S=structure.load(eng)
    dec=ge.Decoder(eng,np.ascontiguousarray(S['stat'][:,:12]),S['twin'],S['clique'])
    t0=time.process_time(); ends=[]; sc=[]; allarch=te.Archive(eng.n)
    for fam,k,p in nets:
        perm,deg,bad=dec.decode(p,0,None)
        a=te.Archive(eng.n)
        if bad>=0: a.eval_add(eng,perm); allarch.eval_add(eng,perm); ends.append(999); sc.append(int(a.score())); continue
        z.bank(eng,dec,a,perm,deg); z.bank(eng,dec,allarch,perm,deg)
        ends.append(int(deg.max())); sc.append(int(a.score()))
    out[name]={'end':ends,'score':sc,'all':int(allarch.score()),'cpu':round(time.process_time()-t0,2)}
    print(name, 'best endpoint', min(ends), 'best single', min(sc), 'all together', out[name]['all'], 'cpu', out[name]['cpu'], flush=True)
json.dump({'nets':[(f,k,[float(x) for x in p.lw[12:22]]) for f,k,p in nets],'res':out}, open(sys.argv[1],'w'))
