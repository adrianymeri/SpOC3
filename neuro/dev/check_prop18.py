#!/usr/bin/env python3
"""check_prop18.py -- Proposition 18 (a) on random graphs, without the engine: the growing network is replayed round by round with
sets, and the synapses that ever exist are compared with the filled graph from its path characterisation (an edge uv for
every path between u and v whose inner vertices all come before both). (b) on all graphs of the proof for n = 3 to 12."""
import random


def rounds(n, edges, order):
    pos = {v: i for i, v in enumerate(order)}
    adj = {v: set() for v in range(n)}
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    ever = {frozenset(e) for e in edges}
    spikes, alive, R = {}, set(range(n)), 0
    while alive:
        fire = [v for v in alive if all(pos[u] > pos[v] for u in adj[v])]
        R += 1
        new = []
        for v in fire:
            for u in adj[v]:
                e = frozenset((u, v))
                spikes[e] = spikes.get(e, 0) + 1
            new.append(set(adj[v]))
        for v in fire:
            alive.discard(v)
            for u in adj[v]:
                adj[u].discard(v)
            adj[v] = set()
        for rec in new:
            for a in rec:
                for b in rec:
                    if a < b and b not in adj[a]:
                        adj[a].add(b)
                        adj[b].add(a)
                        assert frozenset((a, b)) not in ever          # a pair is connected in one interval of rounds only
                        ever.add(frozenset((a, b)))
    return ever, spikes, R


def filled(n, edges, order):
    pos = {v: i for i, v in enumerate(order)}
    adj = {v: set() for v in range(n)}
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    out = set()
    for u in range(n):
        for v in range(u + 1, n):
            lim, seen, stack, hit = min(pos[u], pos[v]), {u}, [u], False
            while stack and not hit:
                x = stack.pop()
                for y in adj[x]:
                    if y == v:
                        hit = True
                        break
                    if y not in seen and pos[y] < lim:
                        seen.add(y)
                        stack.append(y)
            if hit:
                out.add(frozenset((u, v)))
    return out


def height(n, fill, order):
    pos = {v: i for i, v in enumerate(order)}
    level = {}
    for v in order:
        level[v] = 1 + max((level[next(iter(e - {v}))] for e in fill if v in e and pos[next(iter(e - {v}))] < pos[v]), default=0)
    return max(level.values())


random.seed(18)
bad = 0
for k in range(400):
    n = random.randint(2, 22)
    p = random.choice((0.08, 0.15, 0.3, 0.6))
    edges = [(a, b) for a in range(n) for b in range(a + 1, n) if random.random() < p]
    order = random.sample(range(n), n)
    ever, spikes, R = rounds(n, edges, order)
    fill = filled(n, edges, order)
    bad += not (ever == fill == set(spikes) and all(c == 1 for c in spikes.values()) and R == height(n, fill, order))
pairs = 0
for n in range(3, 13):
    for u in range(n):
        for v in range(u + 1, n):
            w = next(x for x in range(n) if x not in (u, v))
            order = [w, u] + [x for x in range(n) if x not in (w, u)]
            ever, spikes, R = rounds(n, [(u, w), (w, v)], order)
            bad += spikes.get(frozenset((u, v))) != 1
            pairs += 1
print(f"(a) 400 random graphs, (b) {pairs} pairs: {bad} failures")
