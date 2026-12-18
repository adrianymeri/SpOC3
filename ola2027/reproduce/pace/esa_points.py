"""Score an elimination ordering with ESA's own evaluation code at given thresholds.

    python3 -I esa_points.py <esacheck dir> <instance: small-graph|medium-graph|large-graph> <order.json> <t> [<t> ...]

Imports ESA's published module for the instance (as check_with_esa.py does) and prints ESA's (width, t) for the
decision vector (ordering, t) at each threshold, one JSON line.
"""
import importlib.util
import json
import os
import sys

esadir, inst, order_path = sys.argv[1], sys.argv[2], sys.argv[3]
ts = [int(x) for x in sys.argv[4:]]
name = {'small-graph': 'py_small', 'medium-graph': 'py_medium', 'large-graph': 'py_large'}[inst]
os.chdir(esadir)                                   # ESA's module reads data/spoc3/torso/<name>.gr relative to here
spec = importlib.util.spec_from_file_location('esa_' + name, os.path.join(esadir, 'esa', name + '.py'))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
order = json.load(open(order_path))
n = int(mod.udp.n_nodes)
assert sorted(order) == list(range(n))
print(json.dumps({'instance': inst, 'points': [[int(v) for v in mod.udp.fitness(order + [t])] for t in ts]}))
