# same.py <tree> <instance> <steps> <params json>: fingerprint of a run after a number of steps
import sys, os, json, tempfile, hashlib
tree, inst, steps, params = sys.argv[1], sys.argv[2], int(sys.argv[3]), json.loads(sys.argv[4])
sys.path.insert(0, os.path.join(tree, 'campaign'))
import numpy as np
from common import Context
from methods.gbsnn import GBS
c = Context(tempfile.mkdtemp(), f'/home/claude/spoc3_clone/data/{inst}.gr', 'gbs', 1)
m = GBS(c, params); m.init()
for _ in range(steps): m.step()
h = hashlib.sha256(np.ascontiguousarray(c.arch.best_t_all()).tobytes()).hexdigest()[:16]
print(inst, json.dumps(params), c.arch.score(), c.evals, h, m.g.bit_generator.state['state']['state'] % 10**9)
