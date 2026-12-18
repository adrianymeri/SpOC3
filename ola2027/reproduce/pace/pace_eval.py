"""Check a PACE 2017 tree decomposition of an ESA instance and turn it into a SpOC-3 elimination ordering.

    python3 pace_eval.py <instance .gr (ESA format, vertices 0..n-1)> <decomposition .td (PACE format, vertices 1..n)>

The decomposition is validated (vertices and edges covered, the bags of each vertex connected, the bag graph a tree)
and its width taken as the largest bag minus one. An elimination ordering is read off it by visiting the bags
children first and eliminating, at each bag, the vertices that do not occur in its parent: every later neighbour of
such a vertex lies in that bag, so no step degree exceeds the width. The ordering is then eliminated on the original
graph (fill-in included) to get every step degree, the elimination width (the width at t = 0) and the staircase
t*(w) = min{t : max_{i>t} d_i <= w}. Prints one JSON line; with --order FILE also writes the ordering (0-indexed).
"""
import json
import sys
from collections import defaultdict


def read_esa_graph(path):
    n, edges = 0, set()
    for line in open(path):
        s = line.split()
        if len(s) >= 2 and s[0].isdigit() and s[1].isdigit():
            a, b = int(s[0]), int(s[1])
            if a != b:
                edges.add((min(a, b), max(a, b)))
            n = max(n, a + 1, b + 1)
    return n, edges


def read_td(path):
    bags, tree, header, progress = {}, [], None, []
    for line in open(path):
        s = line.split()
        if not s:
            continue
        if s[0] == 'c':
            progress.append(line.rstrip('\n'))
        elif s[0] == 's':
            header = tuple(int(x) for x in s[2:5])
        elif s[0] == 'b':
            bags[int(s[1])] = [int(x) - 1 for x in s[2:]]          # PACE vertices are 1-based
        else:
            tree.append((int(s[0]), int(s[1])))
    return header, bags, tree, progress


def validate(n, edges, header, bags, tree):
    assert header is not None, 'no solution line'
    nb, maxbag, nv = header
    assert nv == n and nb == len(bags) and set(bags) == set(range(1, nb + 1)), 'header'
    assert max(len(b) for b in bags.values()) == maxbag, 'largest bag'
    assert all(0 <= v < n for b in bags.values() for v in b), 'vertex range'
    # the bag graph is a tree: nb - 1 edges and connected
    assert len(tree) == nb - 1, 'tree edge count'
    nbr = defaultdict(list)
    for a, b in tree:
        nbr[a].append(b); nbr[b].append(a)
    seen, stack = {1}, [1]
    while stack:
        x = stack.pop()
        for y in nbr[x]:
            if y not in seen:
                seen.add(y); stack.append(y)
    assert len(seen) == nb, 'bag graph not connected'
    where = defaultdict(set)
    for i, b in bags.items():
        for v in b:
            where[v].add(i)
    assert all(where[v] for v in range(n)), 'vertex in no bag'
    for a, b in edges:                                            # every edge inside some bag
        assert where[a] & where[b], f'edge {a}-{b} not covered'
    for v in range(n):                                            # bags holding v form a connected subtree
        S = where[v]; start = next(iter(S)); seen, stack = {start}, [start]
        while stack:
            x = stack.pop()
            for y in nbr[x]:
                if y in S and y not in seen:
                    seen.add(y); stack.append(y)
        assert seen == S, f'bags of vertex {v} not connected'
    return maxbag - 1, nbr


def ordering_from_td(n, bags, nbr):
    parent, order_bags, stack = {1: None}, [], [1]
    while stack:                                                  # iterative DFS from bag 1
        x = stack.pop(); order_bags.append(x)
        for y in nbr[x]:
            if y not in parent:
                parent[y] = x; stack.append(y)
    done, order = set(), []
    for x in reversed(order_bags):                                # children before parents
        up = set(bags[parent[x]]) if parent[x] is not None else set()
        for v in sorted(bags[x]):
            if v not in up and v not in done:
                done.add(v); order.append(v)
    assert len(order) == n and len(done) == n
    return order


def step_degrees(n, edges, order):
    adj = [set() for _ in range(n)]
    for a, b in edges:
        adj[a].add(b); adj[b].add(a)
    gone, deg = [False] * n, []
    for v in order:
        nb = [u for u in adj[v] if not gone[u]]
        deg.append(len(nb))
        for i in range(len(nb)):                                  # fill-in: the neighbours become a clique
            ai = adj[nb[i]]
            for j in range(i + 1, len(nb)):
                if nb[j] not in ai:
                    ai.add(nb[j]); adj[nb[j]].add(nb[i])
        gone[v] = True
    return deg


def staircase(deg):
    """(w, t*(w)) for every width w from the smallest reachable to the elimination width, with t*(w) the smallest
    threshold whose torso (steps t+1..n) has all step degrees <= w."""
    n = len(deg)
    suffix = [0] * (n + 1)                                        # suffix[t] = max degree of steps t+1..n
    for t in range(n - 1, -1, -1):
        suffix[t] = max(deg[t], suffix[t + 1])
    pts, W = {}, suffix[0]
    for t in range(n):
        w = suffix[t]
        if w not in pts:
            pts[w] = t
    return W, sorted(pts.items())


def main():
    gr, td = sys.argv[1], sys.argv[2]
    out_order = sys.argv[sys.argv.index('--order') + 1] if '--order' in sys.argv else None
    n, edges = read_esa_graph(gr)
    header, bags, tree, progress = read_td(td)
    width, nbr = validate(n, edges, header, bags, tree)
    order = ordering_from_td(n, bags, nbr)
    deg = step_degrees(n, edges, order)
    W, pts = staircase(deg)
    assert W <= width, (W, width)
    if out_order:
        json.dump(order, open(out_order, 'w'))
    print(json.dumps(dict(td=td, n=n, bags=len(bags), td_width=width, elimination_width=W, staircase=pts)))


if __name__ == '__main__':
    main()
