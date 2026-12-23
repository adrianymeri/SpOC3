"""What transfers? The frozen networks decoded with the spectral weights set to zero, and with every static weight zero."""
import sys, os, pickle, json, time
R='/home/claude/spoc3_clone'; sys.path.insert(0,R+'/campaign'); sys.path.insert(0,R+'/thesis300')
import numpy as np, torso_engine as te, structure, gbs_engine as ge, zeroshot300 as z
Z={}
for l in open(R+'/thesis300/dev/zeroshot/zeroshot_dev.log'):
    if l.startswith('{'): r=json.loads(l); Z[r['instance']]=r['rescored']
fams=sys.argv[1].split(',')
for fam in fams:
    nets=pickle.load(open(f'{R}/thesis300/frozen/{fam}.pkl','rb'))['networks']
    names=[n for n in sorted(Z) if z.family(n)==fam]
    if fam=='large': names=names[:4]
    for name in names:
        eng=te.Engine(z.instance_path(name)); S=structure.load(eng)
        dec=ge.Decoder(eng,np.ascontiguousarray(S['stat'][:,:12]),S['twin'],S['clique'])
        tg=z.TARGETS_CLIQUE if (S['clique']>=0).any() else z.TARGETS_PLAIN
        out=[]
        for mode in ('nospectral','nostatic'):
            arch=te.Archive(eng.n)
            for st in nets:
                pol=ge.Policy.from_state(st)
                pol.lw[4 if mode=='nospectral' else 0:12]=0
                for t in tg:
                    perm,deg,bad=dec.decode(pol,t,None)
                    if bad>=0: arch.eval_add(eng,perm)
                    else: z.bank(eng,dec,arch,perm,deg)
            out.append(arch.score())
        print(name, 'frozen', Z[name], 'without spectral', out[0], f'({Z[name]-out[0]:+,})', 'without any static', out[1], f'({Z[name]-out[1]:+,})', flush=True)
