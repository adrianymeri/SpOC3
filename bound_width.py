#!/usr/bin/env python3
"""
bound_width.py -- a certified ceiling on the score from one lower bound per width.

bound.py uses one wall: every point (w, t) has w >= L - t, L a treewidth lower bound. That wall is
the right one at t = 0 and weak everywhere else. This script bounds the head t separately for every
width w, and the ceiling is the largest hypervolume 20 points can have above that staircase.

Why it is valid
---------------
A point (w, t) of any ordering has a torso X = V - S with |S| = t whose elimination after S reaches
width w. The torso contains G[X] as a subgraph, and an elimination width is at least the treewidth,
so tw(G - S) <= w. Deleting one vertex lowers the treewidth by at most one. So for any vertex-disjoint
subgraphs H_1, ..., H_k of G with treewidth lower bounds l_i,

        t = |S| >= sum_i |S and V(H_i)| >= sum_i max(0, l_i - w).

The subgraphs used here are cliques (l = size - 1, exact) found by a greedy packing, largest first,
and the rest of the graph after the packing (l = its degeneracy). Several packings are tried (each
stopping at a different smallest clique size) and the best bound per width is kept; together with
bound.py's wall max(0, L - w) this gives lb[w], non-increasing in w. Every clique of a packing is
written out by --certificate and can be checked independently.

Three further bounds, all valid for every ordering, are maxed in per width:

* connectivity: eliminating S first leaves the torso of X, which is connected on every connected
  component of G it meets. A torso of width 0 has no edges, so it keeps one vertex per component:
  lb[0] >= n - c(G).
* edge counting: G[X] is a subgraph of the torso, so it has at most w|X| - w(w+1)/2 edges, while
  deleting t vertices removes at most the t largest degrees' worth of edges. The smallest t that
  passes this test is a bound, on G and on the rest of each clique packing (the parts are disjoint).
* inseparable sets (METHOD.md section 6.9): if every two non-adjacent vertices of a set Y are joined
  by w+1 internally disjoint paths in G (Y is (w+1)-inseparable; the maximal such sets are the
  (w+1)-blocks of Carmesin, Diestel, Hamann and Hundertmark 2014), a torso of width <= w holds at most
  w+1 vertices of Y. That an inseparable set lies in one bag of a decomposition of small adhesion is the
  basic fact of that theory; what is used here is that it passes to torsos.
  (An adhesion of a tree decomposition of the torso has at most w vertices and separates in G what it
  separates in the torso; so every two vertices of X and Y share a bag, and by the Helly property one
  bag holds them all.) A 2-connected block is such a set for w = 1. For w = 2, 3 the script keeps the
  vertices of each (not too large) block whose degree is at least w+1 and prunes, with max-flow, the
  ones that fail the path count against the first w+1 of the set (that test is sufficient: a separator
  of size <= w misses one of the first w+1, which it separates from some other vertex of the set).
  Disjoint sets add up: t >= sum_i max(0, |Y_i| - w - 1).
* grid blocks: a block that induces the k x k grid (checked edge by edge from rebuilt coordinates) has
  treewidth exactly k, so the treewidth wall L is at least k. The small family is built from such grids.

The ceiling is then the exact maximum of the hypervolume of at most 20 points (w, t) with
t >= lb[w], by dynamic programming over widths (the points sit on the staircase without loss). A width
above 500 is scored as 501, so when the walls run past 501 the staircase is cut there with t = 0.
"""
from __future__ import annotations

import argparse
import json
import os

from bound import contraction_degeneracy, degeneracy, greedy_clique
from torso import Graph


def clique_packing(adj, n, min_size=2, tries=12):
    """Vertex-disjoint cliques, greedily, largest first, down to min_size. Returns (cliques, rest)."""
    alive = set(range(n))
    A = {v: set(adj[v]) for v in range(n)}
    cliques = []
    while True:
        best = []
        starts = sorted(alive, key=lambda v: -len(A[v]))[:tries]
        for s in starts:
            c, cand = [s], set(A[s])
            while cand:
                v = max(cand, key=lambda x: len(A[x] & cand))  if len(cand) < 400 else max(cand, key=lambda x: len(A[x]))
                c.append(v)
                cand &= A[v]
            if len(c) > len(best):
                best = c
        if len(best) < min_size:
            break
        cliques.append(sorted(best))
        for v in best:
            alive.discard(v)
            for u in A.pop(v):
                if u in A:
                    A[u].discard(v)
    return cliques, alive


def n_components(adj, n):
    seen = [False] * n
    c = 0
    for s in range(n):
        if seen[s]:
            continue
        c += 1
        seen[s] = True
        stack = [s]
        while stack:
            v = stack.pop()
            for u in adj[v]:
                if not seen[u]:
                    seen[u] = True
                    stack.append(u)
    return c


def edge_count_bound(adj, verts, wmax):
    """lb[w] = smallest t with m(H) - D_t <= f_w(|H| - t), H = G[verts], D_t the t largest degrees in H,
    f_w(x) the most edges a graph on x vertices of treewidth <= w can have."""
    vs = set(verts)
    degs = sorted((len(adj[v] & vs) for v in vs), reverse=True)
    k, m = len(degs), sum(degs) // 2
    pref = [0]
    for d in degs:
        pref.append(pref[-1] + d)
    out = []
    t = 0
    for w in range(wmax + 1):
        # the bound is non-increasing in w; start from the previous answer's lower side
        t = 0
        while t <= k:
            x = k - t
            f = w * x - w * (w + 1) // 2 if x >= w + 1 else x * (x - 1) // 2
            if m - pref[t] <= f:
                break
            t += 1
        out.append(t)
    return out


def biconnected_blocks(adj, n):
    """Vertex sets of the 2-connected blocks (iterative Hopcroft-Tarjan)."""
    disc = [-1] * n
    low = [0] * n
    blocks, estack = [], []
    timer = 0
    for root in range(n):
        if disc[root] >= 0:
            continue
        disc[root] = low[root] = timer
        timer += 1
        stack = [(root, -1, iter(adj[root]))]
        while stack:
            v, parent, it = stack[-1]
            advanced = False
            for u in it:
                if disc[u] < 0:
                    estack.append((v, u))
                    disc[u] = low[u] = timer
                    timer += 1
                    stack.append((u, v, iter(adj[u])))
                    advanced = True
                    break
                elif u != parent and disc[u] < disc[v]:
                    estack.append((v, u))
                    low[v] = min(low[v], disc[u])
            if advanced:
                continue
            stack.pop()
            if stack:
                p = stack[-1][0]
                low[p] = min(low[p], low[v])
                if low[v] >= disc[p]:
                    comp = set()
                    while True:
                        a, b = estack.pop()
                        comp.add(a)
                        comp.add(b)
                        if (a, b) == (p, v):
                            break
                    blocks.append(comp)
    return blocks


def _linked_core(adj, block, k):
    """Largest set found of vertices of `block` with pairwise k internally disjoint paths (non-adjacent
    pairs). Candidates: degree >= k inside the block; pruned with max-flow tests against the first k."""
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow
    verts = sorted(block)
    idx = {v: i for i, v in enumerate(verts)}
    nb = len(verts)
    rows, cols, caps = [], [], []
    big = nb + 1
    for v in verts:
        i = idx[v]
        rows.append(2 * i); cols.append(2 * i + 1); caps.append(1)           # v_in -> v_out
        for u in adj[v]:
            if u in idx:
                rows.append(2 * i + 1); cols.append(2 * idx[u]); caps.append(big)  # v_out -> u_in
    M = csr_matrix((np.array(caps, dtype=np.int32), (np.array(rows), np.array(cols))), shape=(2 * nb, 2 * nb))
    Y = [v for v in verts if len(adj[v] & block) >= k]
    cache = {}

    def kappa_ok(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            f = maximum_flow(M, 2 * idx[a] + 1, 2 * idx[b]).flow_value
            cache[key] = f >= k
        return cache[key]

    while len(Y) > k:
        anchors = Y[:k]
        Yset = set(Y)
        bad = None
        for a in anchors:
            for b in Y:
                if b == a or b in adj[a]:
                    continue
                if not kappa_ok(a, b):
                    bad = b if b not in anchors else a
                    break
            if bad is not None:
                break
        if bad is None:
            return Yset
        Y.remove(bad)
    return set()


def grid_side(adj, block):
    """k if the block induces exactly the k x k grid (coordinates rebuilt from three corners, then every
    edge checked), else 0. tw(k x k grid) = k, so such a block lifts the treewidth bound to k."""
    from collections import deque
    nb = len(block)
    k = int(round(nb ** 0.5))
    if k < 2 or k * k != nb:
        return 0
    deg = {v: len(adj[v] & block) for v in block}
    corners = [v for v in block if deg[v] == 2]
    if len(corners) != 4 or sum(deg.values()) != 4 * k * (k - 1):
        return 0

    def bfs(s):
        d = {s: 0}
        q = deque([s])
        while q:
            v = q.popleft()
            for u in adj[v]:
                if u in block and u not in d:
                    d[u] = d[v] + 1
                    q.append(u)
        return d
    c = corners[0]
    dc = bfs(c)
    if len(dc) != nb:
        return 0
    side = [x for x in corners[1:] if dc[x] == k - 1]
    if len(side) != 2:
        return 0
    da, db = bfs(side[0]), bfs(side[1])
    coord = {}
    for v in block:
        i2, j2 = dc[v] + da[v] - (k - 1), dc[v] + db[v] - (k - 1)
        if i2 % 2 or j2 % 2:
            return 0
        coord[v] = (i2 // 2, j2 // 2)
    if len(set(coord.values())) != nb or not all(0 <= i < k and 0 <= j < k for i, j in coord.values()):
        return 0
    for v in block:
        for u in adj[v]:
            if u in block:
                (i, j), (p, q) = coord[v], coord[u]
                if abs(i - p) + abs(j - q) != 1:
                    return 0
    return k


def linked_sets(adj, n, ks=(2, 3, 4), max_block=600):
    """Disjoint inseparable sets per k (k = w + 1): blocks for k = 2, pruned cores of blocks for k > 2."""
    blocks = sorted(biconnected_blocks(adj, n), key=len, reverse=True)
    owned, assigned = set(), []
    for b in blocks:
        mine = b - owned
        owned |= mine
        assigned.append((b, mine))
    out = {}
    for k in ks:
        sets = []
        for b, mine in assigned:
            if len(mine) <= k:
                continue
            if k == 2:
                Y = mine if len(b) >= 3 else set()
            elif len(b) <= max_block:
                Y = _linked_core(adj, b, k) & mine
            else:
                Y = set()
            if len(Y) > k:
                sets.append(sorted(Y))
        out[k] = sets
    return out


def per_width_bound(graph, wmax=None, sizes=(2, 3, 4, 6, 10, 20, 50, 100, 200), verbose=False):
    n = graph.n
    adj = [set(a) for a in graph.adj]
    L = max(degeneracy(adj, n), greedy_clique(adj, n) - 1, contraction_degeneracy(graph.adj, n))
    grids = [k for k in (grid_side(adj, b) for b in biconnected_blocks(adj, n)) if k]
    if grids:                                    # a k x k grid block: tw(G) >= k exactly
        L = max(L, max(grids))
    wmax = wmax if wmax is not None else max(L, 1)
    lb = [max(0, L - w) for w in range(wmax + 1)]
    src = ["wall"] * (wmax + 1)
    packings = {}
    allc, _ = clique_packing(adj, n, min_size=2)          # one greedy packing; each size cut is a prefix
    for s in sizes:
        cliques = []
        for c in allc:
            if len(c) < s:
                break
            cliques.append(c)
        if not cliques and s > 2:
            continue
        used = set(v for c in cliques for v in c)
        rest = [v for v in range(n) if v not in used]
        idx = {v: i for i, v in enumerate(rest)}
        radj = [set(idx[u] for u in adj[v] if u in idx) for v in rest]
        drest = degeneracy(radj, len(radj)) if radj else 0
        packings[s] = (cliques, drest)
        for w in range(wmax + 1):
            b = sum(max(0, len(c) - 1 - w) for c in cliques) + max(0, drest - w)
            if b > lb[w]:
                lb[w], src[w] = b, f"pack{s}"
        if rest:
            erest = edge_count_bound(adj, rest, wmax)
            for w in range(wmax + 1):
                b = sum(max(0, len(c) - 1 - w) for c in cliques) + erest[w]
                if b > lb[w]:
                    lb[w], src[w] = b, f"pack{s}+edges"
        if verbose:
            print(f"    cut at size {s}: {len(cliques)} cliques, sizes {[len(c) for c in cliques[:6]]}..., rest degeneracy {drest}")
    eall = edge_count_bound(adj, range(n), wmax)
    for w in range(wmax + 1):
        if eall[w] > lb[w]:
            lb[w], src[w] = eall[w], "edges"
    links = linked_sets(adj, n)
    packings["linked"] = {k: v for k, v in links.items()}
    for k, sets in links.items():
        for w in range(0, min(k - 1, wmax) + 1):
            b = sum(max(0, len(Y) - (w + 1)) for Y in sets)
            if b > lb[w]:
                lb[w], src[w] = b, f"linked{k}"
    c = n_components(adj, n)
    if n - c > lb[0]:
        lb[0], src[0] = n - c, "connected"
    for w in range(wmax - 1, -1, -1):            # t*(w) is non-increasing in w
        if lb[w + 1] > lb[w]:
            lb[w], src[w] = lb[w + 1], src[w + 1]
    return L, lb, src, packings


def ceiling(n, lb, kmax=20):
    """Max hypervolume of at most kmax points (w, t), t >= lb[w], against (n, n). lb is defined for
    w = 0..W and is 0 at W (a point with t = 0 exists at width W at best). Widths above W add nothing:
    the point (W, 0) dominates them."""
    if len(lb) > 502:                           # widths above 500 score as 501, with any t
        lb = list(lb[:501]) + [0]
    W = len(lb) - 1
    assert lb[W] == 0
    # f[k][j] = best hypervolume of the strips from width j on, using at most k points, the first at j
    NEG = float("-inf")
    prev = [(n - j) * (n - lb[j]) for j in range(W + 1)]      # one point at j covers up to n
    for _ in range(kmax - 1):
        cur = list(prev)
        # cur[j] = max(prev[j], max_{j2>j} (j2 - j) * (n - lb[j]) + prev[j2])
        best_tail = NEG
        # (j2 - j) * r + prev[j2] = (prev[j2] + j2 * r) - j * r: r depends on j, so plain O(W^2)
        for j in range(W, -1, -1):
            r = n - lb[j]
            b = (n - j) * r
            for j2 in range(j + 1, W + 1):
                c = (j2 - j) * r + prev[j2]
                if c > b:
                    b = c
            cur[j] = b
        prev = cur
    return max(prev)


def main():
    ap = argparse.ArgumentParser(description="Per-width certified ceiling on the score.")
    ap.add_argument("instances", nargs="+")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--json", default="")
    ap.add_argument("--certificate", default="", help="directory for the cliques of every packing")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    out = {}
    for name in a.instances:
        path = os.path.join(a.data_dir, name + ".gr")
        g = Graph.load(path)
        L, lb, src, packings = per_width_bound(g, verbose=a.verbose)
        c = ceiling(g.n, lb)
        from bound import ceiling as wall_ceiling
        cw = wall_ceiling(g.n, L)
        out[name] = {"n": g.n, "L": L, "lb": lb, "ceiling": int(c), "wall_ceiling": int(cw),
                     "source": src}
        print(f"{name:<14} n={g.n:5d} L={L:4d}  wall ceiling {-cw:>12,}  per-width ceiling {-c:>12,}"
              f"  lb[0]={lb[0]} lb[10]={lb[min(10, len(lb)-1)]} lb[100]={lb[min(100, len(lb)-1)]}", flush=True)
        if a.certificate:
            os.makedirs(a.certificate, exist_ok=True)
            with open(os.path.join(a.certificate, name + ".json"), "w") as f:
                cert = {str(s): {"cliques": cl, "rest_degeneracy": d} for s, v in packings.items() if s != "linked"
                        for (cl, d) in [v]}
                cert["linked"] = {str(k): sets for k, sets in packings.get("linked", {}).items()}
                json.dump(cert, f)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f)


if __name__ == "__main__":
    main()
