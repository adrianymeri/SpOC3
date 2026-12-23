#!/usr/bin/env python3
"""
central_bag.py -- Proposition 6 of METHOD.md (section 3.4): torsos held by a star of parts around a central set.

For an ordering pi with elimination tree E, higher neighbours hn(v) and step degrees d(v) = |hn(v)|: take a width w,
a set U of at most w + 1 vertices, and tops v_1..v_m with d(v_i) <= w that are pairwise unrelated in E, with
hn(v_i) inside U and no vertex of U in the subtree of any v_i. T_i is v_i with every descendant reached from it
through nodes of step degree <= w. Then the ordering [V - X][T_1 .. T_m][U], X = U + T_1 + .. + T_m, has no step
above w after its head. Proposition 1 is the case m = 1, U = hn(v_1).

    python3 thesis300/dev/probe/central_bag.py --test 3000     # random graphs: random and greedy stars, all checked
    python3 thesis300/dev/probe/central_bag.py SUBMISSION.json INSTANCE.gr [widths]
        # the greedy star on every ordering of a stored submission, each result evaluated exactly

Not used by the campaign's method; a prototype for the thesis's readout chapter.
"""
import json
import random
import sys


def eliminate(n, adj, order):
    """Step degrees of an ordering by plain elimination (sets)."""
    g = [set(a) for a in adj]
    alive = [True] * n
    out = []
    for v in order:
        nb = [u for u in g[v] if alive[u]]
        out.append(len(nb))
        for a in nb:
            for b in nb:
                if a != b:
                    g[a].add(b)
        alive[v] = False
    return out


def tree(n, adj, perm):
    """Higher neighbours, parent in the elimination tree, subtree membership helpers."""
    pos = [0] * n
    for i, v in enumerate(perm):
        pos[v] = i
    g = [set(a) for a in adj]
    hn, parent = [None] * n, [-1] * n
    for v in perm:
        up = [u for u in g[v] if pos[u] > pos[v]]
        hn[v] = set(up)
        for a in up:
            g[a] |= hn[v]
            g[a].discard(a)
        if up:
            parent[v] = min(up, key=lambda u: pos[u])
    children = [[] for _ in range(n)]
    for v in range(n):
        if parent[v] >= 0:
            children[parent[v]].append(v)
    return pos, hn, parent, children


def subtree(children, v):
    out, st = set(), [v]
    while st:
        x = st.pop()
        out.add(x)
        st += children[x]
    return out


def part(children, d, w, v):
    out, st = set(), [v]
    while st:
        x = st.pop()
        out.add(x)
        st += [y for y in children[x] if d[y] <= w]
    return out


def star_ordering(perm, U, parts):
    X = set(U).union(*parts) if parts else set(U)
    inp = set().union(*parts) if parts else set()
    head = [v for v in perm if v not in X]
    return head + [v for v in perm if v in inp] + [v for v in perm if v in U], len(head)


def greedy_star(n, perm, hn, parent, children, d, w, rng=None):
    """Tops in order of value per new vertex of U (free ones first), then U filled up to w + 1."""
    sub = {v: subtree(children, v) for v in range(n) if d[v] <= w}
    U, tops, covered = set(), [], set()
    cand = list(sub)
    if rng:
        rng.shuffle(cand)
    while True:
        best, br = None, -1.0
        for v in cand:
            if v in covered or v in U or any(t in sub[v] for t in tops) or (U & sub[v]):
                continue
            add = hn[v] - U
            if len(U) + len(add) > w + 1 or any(u in covered for u in add):
                continue
            val = len(part(children, d, w, v))
            r = 1e9 + val if not add else val / len(add)
            if r > br:
                best, br = v, r
        if best is None:
            break
        U |= hn[best]
        tops.append(best)
        covered |= sub[best]
    for v in reversed(perm):                       # fill-up: the latest vertices outside every chosen subtree
        if len(U) >= w + 1:
            break
        if v not in covered:
            U.add(v)
    return U, [part(children, d, w, v) for v in tops]


def random_star(n, hn, children, d, w, rng):
    sub = {v: subtree(children, v) for v in range(n) if d[v] <= w}
    U, tops, covered = set(), [], set()
    cand = list(sub)
    rng.shuffle(cand)
    for v in cand:
        if rng.random() < 0.5:
            continue
        if v in covered or v in U or any(t in sub[v] for t in tops) or (U & sub[v]):
            continue
        add = hn[v] - U
        if len(U) + len(add) > w + 1 or any(u in covered for u in add):
            continue
        U |= hn[v]
        tops.append(v)
        covered |= sub[v]
    free = [v for v in range(n) if v not in covered and v not in U]
    rng.shuffle(free)
    while len(U) < w + 1 and free and rng.random() < 0.8:
        U.add(free.pop())
    return U, [part(children, d, w, v) for v in tops]


def test(count, seed=7):
    rng = random.Random(seed)
    checked = 0
    for _ in range(count):
        n = rng.randint(5, 14)
        p = rng.uniform(0.15, 0.6)
        adj = [set() for _ in range(n)]
        for a in range(n):
            for b in range(a + 1, n):
                if rng.random() < p:
                    adj[a].add(b)
                    adj[b].add(a)
        perm = list(range(n))
        rng.shuffle(perm)
        pos, hn, parent, children = tree(n, adj, perm)
        d = [len(hn[v]) for v in range(n)]
        assert eliminate(n, adj, perm) == [d[v] for v in perm]
        for w in range(0, max(d) + 1):
            for U, parts in [greedy_star(n, perm, hn, parent, children, d, w, rng)] + \
                    [random_star(n, hn, children, d, w, rng) for _ in range(4)]:
                q, t = star_ordering(perm, U, parts)
                deg = eliminate(n, adj, q)
                assert t >= n or max(deg[t:]) <= w, (n, perm, w, U, parts, deg, t)
                checked += 1
    print(f"Proposition 6: {checked} stars on {count} random graphs, every one within its width")


def main():
    if sys.argv[1] == "--test":
        test(int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
        return
    sub, gr = sys.argv[1], sys.argv[2]
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "campaign"))
    import torso_engine as te                     # the campaign's graph loader
    eng = te.Engine(gr)
    n = eng.n
    adj = [set(int(u) for u in eng.neighbours(v)) for v in range(n)]
    ws = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [5, 20, 50, 80, 120, 160, 200, 240]
    for k, dv in enumerate(json.load(open(sub))["decisionVector"]):
        perm = [int(x) for x in dv[:-1]]
        pos, hn, parent, children = tree(n, adj, perm)
        d = [len(hn[v]) for v in range(n)]
        row = []
        for w in ws:
            U, parts = greedy_star(n, perm, hn, parent, children, d, w)
            q, t = star_ordering(perm, U, parts)
            deg = eliminate(n, adj, q)
            assert t >= n or max(deg[t:]) <= w
            row.append(f"{w}:{t}")
        print(k, " ".join(row), flush=True)


if __name__ == "__main__":
    main()
