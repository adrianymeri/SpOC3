"""
depth.py -- parallel time of vertex elimination, written plainly (sets and lists, no engine).

Everything in this file is a reference: small, slow and easy to check by eye. The fast versions are in
par_engine.c; the tests compare the two and check the propositions of ADDENDUM-N.md against exhaustive search.

Notation. An ordering pi of a graph G gives the filled graph G+ (eliminating a vertex joins its remaining
neighbours). hn(v) are the neighbours of v in G+ that come after it, d(v) = |hn(v)| its step degree, and the
elimination tree E has the parent p(v) = the first vertex of hn(v). The height h(E) counts nodes on the longest
path from a root to a leaf.

Local competition. In a round, every remaining vertex whose potential is higher than that of each of its
remaining neighbours fires (ties: the lower index). The vertices that fire in one round are pairwise
non-adjacent, so their eliminations commute; a round is written out in index order.
"""
from __future__ import annotations

import itertools


# --------------------------------------------------------------------------- elimination, plainly
def eliminate(adj, perm):
    """Play the elimination game. Returns (deg, hn, parent): step degree per position, the higher neighbours of
    every vertex as a set, and the elimination tree (parent[v], -1 for a root)."""
    n = len(adj)
    cur = [set(a) for a in adj]
    pos = [0] * n
    for i, v in enumerate(perm):
        pos[v] = i
    deg, hn, parent = [], [None] * n, [-1] * n
    for v in perm:
        nb = cur[v]
        deg.append(len(nb))
        hn[v] = set(nb)
        if nb:
            parent[v] = min(nb, key=lambda u: pos[u])
        for a in nb:
            cur[a].discard(v)
            cur[a].update(b for b in nb if b != a)
        cur[v] = set()
    return deg, hn, parent


def filled_edges(hn):
    return {(min(v, u), max(v, u)) for v, s in enumerate(hn) for u in s}


def tree_height(parent):
    """Height of a forest in nodes (a single vertex has height 1; the empty forest 0)."""
    n = len(parent)
    depth = [0] * n

    def d(v):
        path = []
        while v >= 0 and depth[v] == 0:
            path.append(v)
            v = parent[v]
        base = depth[v] if v >= 0 else 0
        for u in reversed(path):
            base += 1
            depth[u] = base
        return base

    return max((d(v) for v in range(n)), default=0)


def levels_from_leaves(parent):
    """level[v] = 1 for a leaf of the elimination tree, else 1 + the largest level of its children: the round in
    which v fires when the tree is executed from its leaves."""
    n = len(parent)
    kids = [[] for _ in range(n)]
    for v, p in enumerate(parent):
        if p >= 0:
            kids[p].append(v)
    level = [0] * n
    order = []
    stack = [v for v in range(n) if parent[v] < 0]
    while stack:
        v = stack.pop()
        order.append(v)
        stack.extend(kids[v])
    for v in reversed(order):
        level[v] = 1 + max((level[c] for c in kids[v]), default=0)
    return level


# --------------------------------------------------------------------------- local competition
def local_rounds(adj, key):
    """Local competition with potentials that never change: key[v], larger fires first (ties: lower index).
    Returns the rounds, each a sorted list of the vertices that fire in it."""
    n = len(adj)
    cur = [set(a) for a in adj]
    alive = set(range(n))
    rounds = []
    while alive:
        fire = sorted(v for v in alive if all((key[v], -v) > (key[u], -u) for u in cur[v]))
        assert fire, "a maximum of the potential always fires"
        for v in fire:
            nb = cur[v]
            for a in nb:
                cur[a].discard(v)
                cur[a].update(b for b in nb if b != a)
            cur[v] = set()
            alive.discard(v)
        rounds.append(fire)
    return rounds


def local_decode(adj, potential, cap=None):
    """Local competition with potentials that change. potential(v, state) is called for every remaining vertex at
    the start of each round; state = (cur, round, fired so far). Returns (rounds, perm, deg)."""
    n = len(adj)
    cur = [set(a) for a in adj]
    alive = set(range(n))
    rounds, perm, deg = [], [], []
    while alive:
        ok = [v for v in alive if cap is None or len(cur[v]) <= cap]
        if not ok:                       # every remaining vertex is above the cap: the lowest degree goes
            ok = [min(alive, key=lambda v: (len(cur[v]), v))]
            fire = ok
        else:
            key = {v: potential(v, (cur, len(rounds), len(perm))) for v in ok}
            fire = sorted(v for v in ok if all(u not in key or (key[v], -v) > (key[u], -u) for u in cur[v]))
        assert fire
        for v in fire:
            nb = cur[v]
            perm.append(v)
            deg.append(len(nb))
            for a in nb:
                cur[a].discard(v)
                cur[a].update(b for b in nb if b != a)
            cur[v] = set()
            alive.discard(v)
        rounds.append(fire)
    return rounds, perm, deg


# --------------------------------------------------------------------------- exact parameters, tiny graphs only
def treedepth(adj, verts=None, memo=None):
    """Exact treedepth by its recursive definition (exponential; graphs of up to about 12 vertices)."""
    if verts is None:
        verts = frozenset(range(len(adj)))
    if memo is None:
        memo = {}
    if not verts:
        return 0
    if verts in memo:
        return memo[verts]
    comps = components(adj, verts)
    if len(comps) > 1:
        r = max(treedepth(adj, c, memo) for c in comps)
    elif len(verts) == 1:
        r = 1
    else:
        r = 1 + min(treedepth(adj, verts - {v}, memo) for v in verts)
    memo[verts] = r
    return r


def components(adj, verts):
    verts = set(verts)
    out = []
    while verts:
        s = [verts.pop()]
        comp = set(s)
        while s:
            x = s.pop()
            for y in adj[x]:
                if y in verts:
                    verts.discard(y)
                    comp.add(y)
                    s.append(y)
        out.append(frozenset(comp))
    return out


def all_orderings(n):
    return itertools.permutations(range(n))


# --------------------------------------------------------------------------- the shortest tree of one decomposition
def is_peo(adj, perm):
    """True if perm is a perfect elimination ordering of adj (eliminating in this order creates no edge)."""
    deg, hn, _ = eliminate(adj, perm)
    return filled_edges(hn) == {(min(v, u), max(v, u)) for v, a in enumerate(adj) for u in a}


def jess_kees(adj):
    """The shortest elimination tree among the perfect elimination orderings of a chordal graph (Jess and Kees
    1982; Liu and Mirzaian 1989): in every round, one simplicial vertex of each class of simplicial twins is
    eliminated. Returns (rounds, perm). adj must be chordal."""
    n = len(adj)
    cur = [set(a) for a in adj]
    alive = set(range(n))
    rounds, perm = [], []
    while alive:
        simp = [v for v in sorted(alive) if all(b in cur[a] for a in cur[v] for b in cur[v] if a < b)]
        assert simp, "a chordal graph has a simplicial vertex"
        fire, taken = [], set()
        for v in simp:                                   # adjacent simplicial vertices are twins: one of them
            if not (cur[v] & taken):
                fire.append(v)
                taken.add(v)
        for v in fire:
            for a in cur[v]:
                cur[a].discard(v)
            cur[v] = set()
            alive.discard(v)
            perm.append(v)
        rounds.append(fire)
    return rounds, perm


def filled_graph(adj, perm):
    """Adjacency sets of the filled graph of an ordering."""
    _, hn, _ = eliminate(adj, perm)
    out = [set() for _ in adj]
    for v, s in enumerate(hn):
        for u in s:
            out[v].add(u)
            out[u].add(v)
    return out
