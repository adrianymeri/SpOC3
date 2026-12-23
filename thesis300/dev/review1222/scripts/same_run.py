"""The default method, stepped by work (not time), in the tree given: archive score and evaluations after every step."""
import sys, os, json
tree, inst, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, os.path.join(tree, 'campaign'))
os.chdir(tree)
import common
from methods.gbsnn import GBS
import tempfile
d = tempfile.mkdtemp()
ctx = common.Context(d, os.path.join('/home/claude/spoc3_clone/data', inst + '.gr'), 'gbs', 1)
m = GBS(ctx, {})
m.init()
out = [(ctx.arch.score(), ctx.evals)]
for k in range(steps):
    m.step()
    out.append((ctx.arch.score(), ctx.evals))
print(json.dumps(out))
