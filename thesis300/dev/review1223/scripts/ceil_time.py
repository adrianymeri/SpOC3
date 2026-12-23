import sys, time
sys.path.insert(0,'/home/claude/spoc3_clone')
from bound_width import per_width_bound, ceiling
from torso import Graph
for f in sys.argv[1:]:
    t=time.process_time(); g=Graph.load(f); L,lb,src,pk=per_width_bound(g); print(f.split('/')[-1], 'n',g.n,'L',L,'ceiling',-int(ceiling(g.n,lb)),'%.1f CPU-s'%(time.process_time()-t),flush=True)
