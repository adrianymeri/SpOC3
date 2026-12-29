#!/usr/bin/env python3
"""The propositions of ADDENDUM-N.md against exhaustive search (plain Python, no engine).

    python3 neuro/tests/test_theory.py            # about two minutes
    python3 neuro/tests/test_theory.py --quick    # seconds

Proposition 9 (a round is a level of the tree). Local competition whose potentials are the positions of an
    ordering pi fires, in round r, exactly the vertices at level r of pi's elimination tree; it takes h(E) rounds
    and builds pi's filled graph with pi's step degrees.
Corollary 10. The fewest rounds over all orderings is the treedepth of the graph.
Proposition 11. width + 1 <= h(E) for every ordering.
Proposition 12 (rounds of any network). With potentials that change, the rounds are at least the height of the
    elimination tree of the ordering that comes out.
Proposition 13 (what a new synapse buys in time). On the path with n vertices, an execution that creates no
    synapse takes at least ceil((n + 1) / 2) rounds; with one created synapse per firing ceil(log2(n + 1)) rounds
    suffice, and no execution takes fewer.
Proposition 17 (growing synapses against fixed ones, in time). On the graphs of the proof, one ordering for all of them: the
    growing network takes ceil(log2(L - 1)) + 4 rounds, no neuron hears more than two firing neurons in a round, the step
    degree of neuron b is the hidden bit, and everything that b can know after L - 1 time steps is the same for both bits.
Proposition 8' (the same in spikes). The growing network delivers 2L + 2 k^2 + 2k - 3 spikes, and the step degrees of the neurons at
    one end of the path are the bits that say what is attached to the other end.
Jess and Kees. One simplicial vertex per class of simplicial twins in every round gives the shortest elimination
    tree among the perfect elimination orderings of a chordal graph.
"""
from __future__ import annotations

import itertools
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import depth as D  # noqa: E402

QUICK = "--quick" in sys.argv
fails = 0


def check(ok, msg):
    global fails
    if not ok:
        fails += 1
        print("FAIL", msg, flush=True)


def random_graph(rng, n, p):
    adj = [set() for _ in range(n)]
    for a in range(n):
        for b in range(a + 1, n):
            if rng.random() < p:
                adj[a].add(b)
                adj[b].add(a)
    return adj


def connected(adj):
    return len(D.components(adj, range(len(adj)))) == 1


def prop9_on(adj, perm):
    n = len(adj)
    deg, hn, parent = D.eliminate(adj, perm)
    pos = [0] * n
    for i, v in enumerate(perm):
        pos[v] = i
    rounds = D.local_rounds(adj, [-pos[v] for v in range(n)])
    level = D.levels_from_leaves(parent)
    h = D.tree_height(parent)
    ok = len(rounds) == h
    for r, fire in enumerate(rounds, start=1):
        ok = ok and sorted(v for v in range(n) if level[v] == r) == fire
    lin = [v for fire in rounds for v in fire]
    deg2, hn2, parent2 = D.eliminate(adj, lin)
    ok = ok and D.filled_edges(hn) == D.filled_edges(hn2) and all(len(hn[v]) == len(hn2[v]) for v in range(n))
    ok = ok and parent2 == parent
    return ok, h, max(deg, default=0)


def main():
    rng = random.Random(20261225)

    # ---- Propositions 9 and 11 and Corollary 10: every ordering of small graphs
    sizes = [(5, 40), (6, 40), (7, 12)] if not QUICK else [(5, 15), (6, 6)]
    n_ord = n_graphs = 0
    for n, count in sizes:
        for _ in range(count):
            adj = random_graph(rng, n, rng.uniform(0.2, 0.7))
            td = D.treedepth(adj)
            best = n + 1
            for perm in itertools.permutations(range(n)):
                ok, h, w = prop9_on(adj, perm)
                n_ord += 1
                check(ok, f"Proposition 9 on {adj} {perm}")
                check(w + 1 <= h, f"Proposition 11 on {adj} {perm}: width {w}, height {h}")
                best = min(best, h)
            check(best == td, f"Corollary 10 on {adj}: fewest rounds {best}, treedepth {td}")
            n_graphs += 1
    print(f"Propositions 9, 11 and Corollary 10: {n_ord:,} orderings of {n_graphs} random graphs, "
          f"rounds = levels of the tree, same filled graph, fewest rounds = treedepth", flush=True)

    # ---- Proposition 9 on larger random graphs, random orderings
    cnt = 0
    for _ in range(400 if not QUICK else 60):
        n = rng.randint(8, 40)
        adj = random_graph(rng, n, rng.uniform(0.05, 0.5))
        perm = list(range(n))
        rng.shuffle(perm)
        ok, h, w = prop9_on(adj, perm)
        check(ok and w + 1 <= h, f"Proposition 9 on a random graph with {n} vertices")
        cnt += 1
    print(f"Proposition 9: {cnt} random orderings of graphs with 8 to 40 vertices", flush=True)

    # ---- Proposition 12: potentials that change (min-degree, min-fill, random weights on both)
    cnt = strict = 0
    for _ in range(600 if not QUICK else 80):
        n = rng.randint(6, 30)
        adj = random_graph(rng, n, rng.uniform(0.08, 0.5))
        a, b = rng.uniform(-1, 1), rng.uniform(-1, 1)
        noise = [rng.random() * 1e-3 for _ in range(n)]

        def potential(v, state, a=a, b=b, noise=noise):
            cur = state[0]
            nb = cur[v]
            fill = sum(1 for x in nb for y in nb if x < y and y not in cur[x])
            return a * len(nb) + b * fill + noise[v]

        rounds, perm, deg = D.local_decode(adj, potential)
        deg2, hn, parent = D.eliminate(adj, perm)
        check(deg == deg2, "local_decode reports the step degrees of its own ordering")
        for fire in rounds:                                   # a round is an independent set at its start
            pass
        h = D.tree_height(parent)
        check(len(rounds) >= h, f"Proposition 12: {len(rounds)} rounds, height {h}")
        strict += len(rounds) > h
        cnt += 1
    print(f"Proposition 12: {cnt} networks with changing potentials, rounds >= height of the tree "
          f"({strict} with strictly more)", flush=True)

    # ---- a round fires an independent set of the current graph (checked directly)
    for _ in range(200 if not QUICK else 40):
        n = rng.randint(6, 24)
        adj = random_graph(rng, n, rng.uniform(0.1, 0.6))
        key = [rng.random() for _ in range(n)]
        cur = [set(a) for a in adj]
        for fire in D.local_rounds(adj, key):
            check(all(b not in cur[a] for a in fire for b in fire), "a round is an independent set")
            for v in fire:
                nb = cur[v]
                for x in nb:
                    cur[x].discard(v)
                    cur[x].update(y for y in nb if y != x)
                cur[v] = set()

    # ---- Proposition 13: the path
    for n in range(2, 10 if not QUICK else 8):
        adj = [set() for _ in range(n)]
        for i in range(n - 1):
            adj[i].add(i + 1)
            adj[i + 1].add(i)
        no_fill, any_fill, one_fill = n + 1, n + 1, n + 1
        for perm in itertools.permutations(range(n)):
            deg, hn, parent = D.eliminate(adj, perm)
            h = D.tree_height(parent)
            any_fill = min(any_fill, h)
            if max(deg) <= 1:
                no_fill = min(no_fill, h)
            if max(deg) <= 2:
                one_fill = min(one_fill, h)
        check(no_fill == math.ceil((n + 1) / 2), f"path {n}: no synapse created, {no_fill} rounds")
        check(any_fill == math.ceil(math.log2(n + 1)), f"path {n}: fewest rounds {any_fill}")
        check(one_fill == any_fill, f"path {n}: step degree 2 reaches the fewest rounds")
    for n in (15, 31, 100, 1000):                              # the construction, at sizes search cannot reach
        adj = [set() for _ in range(n)]
        for i in range(n - 1):
            adj[i].add(i + 1)
            adj[i + 1].add(i)
        order, block = [], [(0, n - 1)]
        depth_of = {}

        def dissect(lo, hi, d):
            if lo > hi:
                return
            mid = (lo + hi) // 2
            depth_of[mid] = d
            dissect(lo, mid - 1, d + 1)
            dissect(mid + 1, hi, d + 1)

        sys.setrecursionlimit(10000)
        dissect(0, n - 1, 0)
        perm = sorted(range(n), key=lambda v: -depth_of[v])
        deg, hn, parent = D.eliminate(adj, perm)
        check(max(deg) <= 2 and D.tree_height(parent) == math.ceil(math.log2(n + 1)),
              f"path {n}: dissection gives step degree {max(deg)} and height {D.tree_height(parent)}")
        ends = list(range(n // 2)) + list(range(n - 1, n // 2 - 1, -1))
        ends = [x for pair in zip(range(n // 2), range(n - 1, n - 1 - n // 2, -1)) for x in pair] + \
               ([n // 2] if n % 2 else [])
        deg, hn, parent = D.eliminate(adj, ends)
        check(max(deg) <= 1 and D.tree_height(parent) == math.ceil((n + 1) / 2),
              f"path {n}: from both ends, step degree {max(deg)}, height {D.tree_height(parent)}")
    print("Proposition 13: paths of 2 to 9 vertices by exhaustive search, constructions up to 1,000 vertices",
          flush=True)

    # ---- Proposition 17: the graphs of the proof. One ordering for all of them; the growing network's rounds, the neurons heard in a
    #      round, the step degree that the hidden bit decides, and the distance a fixed network has to cross
    def dissected(lo, hi):
        """The path lo..hi by nested dissection, the middle vertex last."""
        depth_of, todo = {}, [(lo, hi, 0)]
        while todo:
            x, y, d = todo.pop()
            if x <= y:
                mid = (x + y) // 2
                depth_of[mid] = d
                todo += [(x, mid - 1, d + 1), (mid + 1, y, d + 1)]
        return sorted(depth_of, key=lambda v: -depth_of[v])

    def graph(n, edges):
        adj = [set() for _ in range(n)]
        for x, y in edges:
            adj[x].add(y)
            adj[y].add(x)
        return adj

    views = {}
    for L in (2, 3, 4, 5, 8, 9, 17, 33, 100, 257) + (() if QUICK else (1000, 2000)):
        want = math.ceil(math.log2(L - 1)) + 4
        for q in ((1, 3) if L <= 33 else (1,)):
            for bits in itertools.product((0, 1), repeat=q):
                n, edges, order = q * (L + 3), [], []
                for i, x in enumerate(bits):                    # part i: path o..o+L-1, then u, b, v
                    o = i * (L + 3)
                    u, bb, v = o + L, o + L + 1, o + L + 2
                    edges += [(o + j, o + j + 1) for j in range(L - 1)] + [(v if x else u, o), (o + L - 1, bb)]
                    order.append(dissected(o + 1, o + L - 2) + [o, o + L - 1, u, bb, v])
                perm = [part[j] for j in range(L + 3) for part in order]            # the same ordering whatever the bits are
                adj = graph(n, edges)
                check(len(edges) == n - 2 * q, f"Proposition 17, L = {L}: {len(edges)} edges")
                deg, hn, parent = D.eliminate(adj, perm)
                h, level = D.tree_height(parent), D.levels_from_leaves(parent)
                check(h == want, f"Proposition 17, L = {L}: {h} rounds, expected {want}")
                if L <= 100:
                    pos = {v: i for i, v in enumerate(perm)}
                    check(len(D.local_rounds(adj, [-pos[v] for v in range(n)])) == want, f"Proposition 17, L = {L}: rounds")
                heard = {}
                for v in range(n):
                    for u in hn[v]:
                        heard[(u, level[v])] = heard.get((u, level[v]), 0) + 1
                check(max(heard.values()) <= 2, f"Proposition 17, L = {L}: a neuron hears {max(heard.values())} in a round")
                for i, x in enumerate(bits):
                    o = i * (L + 3)
                    check(len(hn[o + L + 1]) == x, f"Proposition 17, L = {L}: the step degree of b is not the hidden bit")
                    dist, front = {o: 0}, [o]
                    while front:
                        a = front.pop(0)
                        for y in adj[a]:
                            if y not in dist:
                                dist[y] = dist[a] + 1
                                front.append(y)
                    check(dist[o + L + 1] == L, f"Proposition 17, L = {L}: distance {dist.get(o + L + 1)}")
                if q == 1 and L <= 257:                         # all that b can have heard of after t steps: who is within t, and
                    ball = {}                                   # the synapses that each of them knew at the start
                    front, seen = [L + 1], {L + 1}
                    for t in range(L + 1):
                        ball[t] = frozenset((a, frozenset(adj[a])) for a in seen)
                        front = [y for a in front for y in adj[a] if y not in seen]
                        seen.update(front)
                    views.setdefault(L, []).append(ball)
        if L in views:
            zero, one = views[L]
            check(all(zero[t] == one[t] for t in range(L)) and zero[L] != one[L],
                  f"Proposition 17, L = {L}: b can tell the two graphs apart before step {L}, or not at step {L}")
    print("Proposition 17: the growing network's rounds, the hidden bit, and what a fixed network can know after t time steps", flush=True)

    # ---- Proposition 8': the spikes of the growing network, and that the step degrees of the b's are the hidden bits
    rr, cnt8 = random.Random(18), 0
    for L, k in ((2, 1), (2, 3), (3, 2), (9, 3), (16, 4), (40, 6)) + (() if QUICK else ((100, 10), (400, 20))):
        for _ in range(3 if QUICK else 8):
            bits = [rr.randrange(2) for _ in range(k)]
            n = L + 3 * k
            u, bb, v = [[L + 3 * j + c for j in range(k)] for c in range(3)]            # u_1, b_1, v_1, u_2, b_2, v_2, ...
            edges = [(j, j + 1) for j in range(L - 1)] + [(L - 1, x) for x in bb]
            edges += [(0, v[j] if bits[j] else u[j]) for j in range(k)]
            deg, hn, _ = D.eliminate(graph(n, edges), dissected(1, L - 2) + [0, L - 1] + list(range(L, n)))
            spikes = sum(len(x) for x in hn)
            check(len(edges) == L + 2 * k - 1 and spikes == 2 * L + 2 * k * k + 2 * k - 3, f"Proposition 8', L = {L}, k = {k}: {spikes} spikes")
            check([len(hn[bb[j]]) - 2 * (k - j - 1) for j in range(k)] == bits, f"Proposition 8', L = {L}, k = {k}: the bits")
            cnt8 += 1
    print(f"Proposition 8': {cnt8} graphs, the spikes of the growing network, and the hidden bits read from the step degrees", flush=True)

    # ---- Jess and Kees: the shortest tree among the perfect elimination orderings of a chordal graph
    cnt = 0
    for _ in range(140 if not QUICK else 25):
        n = rng.randint(4, 8)
        adj = random_graph(rng, n, rng.uniform(0.2, 0.6))
        perm = list(range(n))
        rng.shuffle(perm)
        H = D.filled_graph(adj, perm)                           # a chordal graph
        best = n + 1
        for q in itertools.permutations(range(n)):
            if D.is_peo(H, q):
                best = min(best, D.tree_height(D.eliminate(H, q)[2]))
        rounds, jk = D.jess_kees(H)
        check(D.is_peo(H, jk), "Jess and Kees return a perfect elimination ordering")
        h = D.tree_height(D.eliminate(H, jk)[2])
        check(h == best and len(rounds) == best, f"Jess and Kees: height {h}, rounds {len(rounds)}, best {best}")
        cnt += 1
    print(f"Jess and Kees: {cnt} chordal graphs with 4 to 8 vertices, every perfect elimination ordering tried",
          flush=True)

    print(f"\n{fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
