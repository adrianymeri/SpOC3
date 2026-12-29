"""
thr_spikes.py -- the network with one adaptive threshold, one time step at a time, from the local rules alone.

thr_engine.c computes a rollout event by event, with a priority queue. This file derives the same rollout from what a clocked
digital chip does: every neuron has integer counters and an integer potential; in every time step it compares its own potential
with the common threshold; spikes travel along live synapses; a synaptic site holds one enable bit and one fixed direction bit;
the only thing the whole network shares is one bit per time step (did any neuron bid?), from which every neuron keeps its own
copy of the threshold. No number is a floating-point number, and no potential is compared with another potential.

It is written independently of the C decoder and must agree with it in every neuron, round, degree, synapse, bid and time step
(tests/test_threshold.py). It also counts what a chip is charged for (energy.py).

    r = run(eng, W, B, res, step, jump)        # None if a neuron would have to fire above the cap
    r["perm"], r["deg"], r["round_of"], r["counts"]
"""
from __future__ import annotations

import math

CAP = 500
_M = (1 << 64) - 1


def priority(v):
    """The fixed priority of a neuron index (splitmix64); the smaller value has the higher priority."""
    x = (v + 0x9E3779B97F4A7C15) & _M
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _M
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _M
    return x ^ (x >> 31)


def nearest_root(b):
    r = math.isqrt(b)
    return r + 1 if b - r * r > r else r


def share(part, whole, res):
    return (200 * res * part + whole) // (2 * whole) if whole else 0


class Neuron:
    """What one neuron stores: its weights are shared, everything else is its own count or time."""
    __slots__ = ("offset", "original", "degree", "gone", "first", "last", "fill", "outside", "potential", "alive")


def run(eng, W, B, res, step, jump, target=0):
    n = eng.n
    W = [int(x) for x in W]
    one = 100 * res
    syn = [set(int(u) for u in eng.neighbours(v)) for v in range(n)]            # enabled synaptic sites
    original = [frozenset(s) for s in syn]
    rank = [(priority(v), v) for v in range(n)]                                 # behind every site's direction bit

    def potential(x):
        return (x.offset + W[0] * res * x.degree + W[1] * res * (x.degree - target)
                + W[2] * share(x.gone, x.original, res) + W[3] * res * (x.degree - (x.original - x.gone))
                + W[4] * x.first + W[5] * x.last + W[8] * nearest_root(x.fill * res * res) + W[9] * x.outside)

    neuron = []
    for v in range(n):
        x = Neuron()
        x.offset = 0 if B is None else int(B[v])
        x.original = x.degree = len(syn[v])
        x.gone, x.first, x.last, x.alive = 0, one, 0, True
        x.fill = sum(1 for a in syn[v] for b in syn[v] if a < b and b not in syn[a])      # the probe before the first cycle
        x.outside = one if x.fill else 0
        x.potential = potential(x)
        neuron.append(x)
    may = [v for v in range(n) if neuron[v].degree <= CAP]
    if not may:
        return None
    level, adapt = max(neuron[v].potential for v in may), jump                   # one bit-serial search at the start
    C = dict(rounds=0, steps_without_bid=0, elimination_deliveries=0, pair_operations=0, synapses_created=0, bids_sent=0,
             bids_delivered=0, live_rounds=0, live_steps_without_bid=0, live_firings=0, largest_round=0,
             echo_steps=0, live_echo_steps=0, echo_deliveries_crossbar=0)
    perm, deg, round_of = [], [], []
    live = n
    while live:
        threshold = level + adapt * step                                        # every neuron's own copy
        bidders = [v for v in range(n) if neuron[v].alive and neuron[v].degree <= CAP and neuron[v].potential >= threshold]
        if not bidders:                                                         # the shared bit is 0: the threshold falls
            if not any(x.alive and x.degree <= CAP for x in neuron):
                return None
            C["steps_without_bid"] += 1
            C["live_steps_without_bid"] += live
            if adapt:
                adapt >>= 1
            else:
                level -= step
            continue
        level, adapt = threshold, jump                                          # the shared bit is 1: the round is decided
        C["rounds"] += 1
        C["live_rounds"] += live
        C["bids_sent"] += len(bidders)
        bid = set(bidders)
        winners = []
        for v in bidders:                                                       # bids heard over v's enabled sites
            C["bids_delivered"] += len(syn[v])
            if not any(u in bid and rank[u] < rank[v] for u in syn[v]):
                winners.append(v)
        C["live_firings"] += live * len(winners)
        C["largest_round"] = max(C["largest_round"], len(winners))
        now = one * C["rounds"] // n
        receivers = {v: set(syn[v]) for v in winners}                           # the spikes carry their source
        heard = {}
        for v in winners:
            for a in receivers[v]:
                heard[a] = heard.get(a, 0) + 1
        most = max(heard.values(), default=1)                                   # a neuron echoes the winners it heard in turn
        C["echo_steps"] += most
        C["live_echo_steps"] += live * most
        for v in winners:
            perm.append(v)
            deg.append(len(receivers[v]))
            round_of.append(C["rounds"])
            neuron[v].alive = False
            live -= 1
            C["elimination_deliveries"] += len(receivers[v])
            C["pair_operations"] += len(receivers[v]) * (len(receivers[v]) - 1) // 2
            for a in original[v]:
                neuron[a].gone += 1
        C["echo_deliveries_crossbar"] += sum(len(receivers[v]) for v in winners) * (live - 1)    # every provisioned site of a row
        for v in winners:                                                       # a receiver handles its spikes in index order
            R = receivers[v]
            for a in R:
                syn[a].discard(v)
            for a in R:                                                         # a site both of whose ends echo the same source
                new = R - syn[a]
                new.discard(a)
                C["synapses_created"] += len(new)                                # each new pair is met once: it is connected at once
                for b in new:
                    syn[b].add(a)
                syn[a] |= new
            for a in R:                                                         # the receivers' own counters
                x = neuron[a]
                x.degree = len(syn[a])
                o = x.degree - len(syn[a] & R)                                  # its synapses minus the echoes it heard
                x.fill = o * (x.degree - o) + o * (o - 1) // 2
                x.outside = share(o, x.degree, res)
                if x.first == one:
                    x.first = now
                x.last = now
                x.potential = potential(x)
            syn[v] = set()
    return {"perm": perm, "deg": deg, "round_of": round_of, "counts": C}
