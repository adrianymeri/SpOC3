#!/usr/bin/env python3
"""bound_width.py against exhaustive search: no per-width bound may exceed the true optimum.

For every vertex set X of a small graph, the torso of X is built (two vertices of X are adjacent when a path whose
inner vertices lie outside X joins them) and its exact treewidth computed by dynamic programming over subsets; the
optimum t*(w) is n minus the largest X whose torso has treewidth at most w. Run: python3 thesis300/tests/test_bound_width.py
"""
import itertools
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from bound_width import per_width_bound, grid_side, biconnected_blocks  # noqa: E402
from torso import Graph  # noqa: E402


def tw_exact(nodes, adj):
    nodes = list(nodes)
    k = len(nodes)
    if k <= 1:
        return 0
    idx = {v: i for i, v in enumerate(nodes)}
    A = [0] * k
    for v in nodes:
        for u in adj[v]:
            if u in idx:
                A[idx[v]] |= 1 << idx[u]

    def q(S, v):
        seen, frontier, res = 1 << v, 1 << v, 0
        while frontier:
            i = (frontier & -frontier).bit_length() - 1
            frontier &= frontier - 1
            nb = A[i] & ~seen
            seen |= nb
            res |= nb & ~S
            frontier |= nb & S
        return bin(res).count("1")
    TW = {0: -1}
    for S in range(1, 1 << k):
        best, T = 10 ** 9, S
        while T:
            v = (T & -T).bit_length() - 1
            T &= T - 1
            S2 = S & ~(1 << v)
            best = min(best, max(TW[S2], q(S2, v)))
        TW[S] = best
    return TW[(1 << k) - 1]


def torso_adj(adj, X):
    Xs = set(X)
    out = {v: set() for v in X}
    for x in X:
        seen, st = {x}, [x]
        while st:
            v = st.pop()
            for u in adj[v]:
                if u not in seen:
                    seen.add(u)
                    if u in Xs:
                        out[x].add(u)
                    else:
                        st.append(u)
    return out


def tstar(n, adj, w):
    for r in range(n, -1, -1):
        for X in itertools.combinations(range(n), r):
            if tw_exact(X, torso_adj(adj, X)) <= w:
                return n - r
    return n


def check(name, n, edges):
    adj = [set() for _ in range(n)]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    L, lb, src, _ = per_width_bound(Graph(n, [sorted(a) for a in adj]))
    for w in range(len(lb)):
        t = tstar(n, adj, w)
        assert lb[w] <= t, f"{name}: width {w}: bound {lb[w]} ({src[w]}) above the optimum {t}"


def grid(k):
    e = []
    for i in range(k):
        for j in range(k):
            if i + 1 < k:
                e.append((i * k + j, (i + 1) * k + j))
            if j + 1 < k:
                e.append((i * k + j, i * k + j + 1))
    return k * k, e


def main():
    rng = random.Random(7)
    for trial in range(150):
        n = rng.randint(3, 8)
        p = rng.choice([0.2, 0.35, 0.5, 0.7])
        edges = [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < p]
        check(f"random {trial}", n, edges)
    petersen = [(i, (i + 1) % 5) for i in range(5)] + [(5 + i, 5 + (i + 2) % 5) for i in range(5)] + [(i, i + 5) for i in range(5)]
    named = {"grid 3x3": grid(3), "petersen": (10, petersen),
             "K3,3": (6, [(a, b) for a in range(3) for b in range(3, 6)]),
             "wheel 8": (8, [(0, i) for i in range(1, 8)] + [(i, i % 7 + 1) for i in range(1, 8)])}
    for name, (n, e) in named.items():
        check(name, n, e)
    for k in range(2, 7):
        n, e = grid(k)
        adj = [set() for _ in range(n)]
        for a, b in e:
            adj[a].add(b)
            adj[b].add(a)
        assert grid_side(adj, set(range(n))) == k
        adj[0].add(n - 1)
        adj[n - 1].add(0)
        assert grid_side(adj, set(range(n))) == 0
    print("bound_width: no bound above the exhaustive optimum (150 random graphs, 4 named graphs); grid check ok")


if __name__ == "__main__":
    main()
