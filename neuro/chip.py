"""
chip.py -- the network with local competition at the level of single spikes and time steps.

The registered experiment uses run_execution() only: a known ordering, executed by counters. run() is the learning network of
the first design (25 December 2026; ADDENDUM-N.md, section 8); its successor is thr_spikes.py.

par_engine.c computes which neurons fire in a round by comparing potentials. This file derives the same decisions
from what a clocked digital neuromorphic chip does: integer words, binary spikes, one bit of state per synaptic
site, one inhibitory neuron, a global time step. Nothing is decided by a comparison of two potentials in the
program; every decision is the outcome of spikes. The firing order must equal the decoder's, and the counts say
what a rollout costs (tests/test_chip.py).

Words. A potential is a 32-bit floating-point number. Read as a sign-magnitude integer, its bit pattern orders
potentials exactly as their values do (IEEE 754), so bit-serial competition on that word is exact. The neuron
index is appended as priority bits (the lower index wins), so no two words are equal: B = 32 + ceil(log2 n) bits.

One round (window finite; with window = infinity phase G is skipped):

  L  1 step     every live neuron with at most CAP live synapses loads its word; its synaptic sites are marked
                undecided.
  G  64 steps   the highest potential in the network, by a common threshold that halves (two steps per bit of the
                32-bit potential, as in the campaign's winner-take-all): a neuron at or above the threshold spikes;
                if any did, the inhibitory neuron fires and the neurons that did not spike drop out of this phase.
                The inhibitory neuron's spikes spell the bits of the maximum M, which every neuron hears.
  W  1 step     every neuron that can fire compares its own potential with M - window: the candidates.
  C  B steps    local competition. Every candidate sends its word along its live synapses, most significant bit
                first, one bit per step. A site whose two ends differ in the current bit becomes decided; a
                candidate that hears a spike over an undecided site in a step in which it sends none has lost.
                Candidates keep sending after they have lost (their neighbours must still hear them).
  F  3 steps per winner, in index order (a one-bit token): the winner fires along its live synapses and falls
                silent for good; its receivers echo to their synaptic sites, and a site both of whose ends
                received the spike becomes a synapse (the fill-in); the receivers update their counters.

Counts returned by run(): time steps, spikes of each kind, deliveries (a spike crossing one synapse or site),
site operations, neuron updates of a clocked chip (every live neuron at every step).

run_execution() is a second protocol, for the execution of a known ordering (Proposition 9): with constant potentials
no comparison is needed at all, a counter per neuron suffices, and no spike is spent on competition.
"""
from __future__ import annotations

import math

import numpy as np

import par_engine as pe

if hasattr(int, "bit_count"):                       # Python 3.10+
    def popcount(x):
        return x.bit_count()
else:                                                # Python 3.9, as shipped with macOS command line tools
    def popcount(x):
        return bin(x).count("1")

ge, te = pe.ge, pe.te
CAP = te.MAX_TW


def word32(u):
    """The 32-bit pattern of float32 potentials as unsigned integers whose order is the order of the values."""
    b = np.asarray(u, dtype=np.float32).view(np.uint32).astype(np.int64)
    neg = b >> 31 == 1
    out = np.where(neg, (1 << 31) - 1 - (b & 0x7FFFFFFF), b + (1 << 31))
    # +0.0 and -0.0 are equal as values: give them the same word
    out = np.where(np.asarray(u, dtype=np.float32) == 0, 1 << 31, out)
    return out.astype(np.int64)


def unword32(w):
    """Inverse of word32 for one word."""
    w = int(w)
    b = w - (1 << 31) if w >= (1 << 31) else ((1 << 31) - 1 - w) | (1 << 31)
    return np.array([b], dtype=np.uint32).view(np.float32)[0]


def bits_of(mask):
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out


def run(eng, dec, pol, target, bias=None, window=float("inf"), inhibit_capped=False):
    """One rollout at the level of spikes. dec: a decoder of the same graph (for its static inputs, classes and
    fill values). inhibit_capped: a neuron above the cap still takes part in the local competition although it
    cannot fire (the rule for executing a given ordering; par_engine.c). Returns (perm, deg, round_of, counts),
    or None if a neuron has to fire above the cap or the round has no winner."""
    if inhibit_capped and not math.isinf(window):
        raise ValueError("inhibit_capped is modelled for pure local competition (window = infinity) only")
    n, ns = eng.n, dec.ns
    bi = max(1, math.ceil(math.log2(n)))
    B = 32 + bi
    nbr0 = [eng.neighbours(v).astype(np.int64).tolist() for v in range(n)]
    row = [sum(1 << int(u) for u in a) for a in nbr0]          # live synapses of each neuron, as a bitset
    alive_mask = (1 << n) - 1
    alive = np.ones(n, dtype=bool)
    d0 = eng.deg0.astype(np.float32)
    inv_d0 = np.where(d0 > 0, np.float32(1.0) / np.maximum(d0, 1), np.float32(0.0)).astype(np.float32)
    dci = eng.deg0.astype(np.int64).copy()
    el = np.zeros(n, dtype=np.int64)
    ft = np.ones(n, dtype=np.float32)
    lt = np.zeros(n, dtype=np.float32)
    fb = (np.sqrt(dec.fill0.astype(np.float32)) * np.float32(0.01)).astype(np.float32)
    osh = (dec.fill0 != 0).astype(np.float32)
    twin = np.arange(n, dtype=np.int32) if dec.twin is None else dec.twin
    clique = np.full(n, -1, dtype=np.int32) if dec.clique is None else dec.clique
    cls_size = np.bincount(twin, minlength=n).astype(np.float64)
    cls_alive = cls_size.copy()
    inv_cls = (np.float32(1.0) / np.maximum(cls_size, 1).astype(np.float32)).astype(np.float32)
    clq_alive = np.bincount(clique[clique >= 0], minlength=n).astype(np.float64)
    X = np.zeros((n, dec.nf), dtype=np.float32)
    X[:, :ns] = dec.stat
    inv_n = np.float32(1.0) / np.float32(n)
    prio = (1 << bi) - 1 - np.arange(n, dtype=np.int64)
    C = dict(rounds=0, time_steps=0, threshold_spikes=0, inhibitory_spikes=0, inhibitory_deliveries=0,
             competition_spikes=0, competition_deliveries=0, site_decisions=0, elimination_spikes=0,
             elimination_deliveries=0, echo_spikes=0, echo_deliveries_crossbar=0, pair_operations=0,
             synapses_created=0,
             neuron_updates_clocked=0, candidates=0, bits=B, largest_round=0)
    perm, degs, round_of = [], [], []

    def potentials():
        dcv = dci.astype(np.float32)
        X[:, ns + 0] = dcv * np.float32(0.01)
        X[:, ns + 1] = (dci - target).astype(np.float32) * np.float32(0.01)
        X[:, ns + 2] = el.astype(np.float32) * inv_d0
        X[:, ns + 3] = (dci - (eng.deg0.astype(np.int64) - el)).astype(np.float32) * np.float32(0.01)
        X[:, ns + 4] = ft
        X[:, ns + 5] = lt
        X[:, ns + 6] = (cls_alive[twin].astype(np.float32) * inv_cls[twin]) if dec.twin is not None else np.float32(1.0)
        X[:, ns + 7] = np.where(clique >= 0, (clq_alive[np.maximum(clique, 0)] - 1 - target).astype(np.float32)
                                * np.float32(0.01), np.float32(0.0))
        X[:, ns + 8] = fb
        X[:, ns + 9] = osh
        return pol.predict(X, bias)

    while len(perm) < n:
        live = int(alive.sum())
        steps0 = C["time_steps"]
        u = potentials()                                           # each neuron's own dendritic sum
        can = alive & (dci <= CAP)
        if not can.any():
            return None
        W32 = word32(u)
        C["time_steps"] += 1                                        # L: load
        # ---- G: the highest potential, by a falling common threshold; the inhibitory neuron spells it out
        if math.isinf(window):
            cand = np.flatnonzero(alive if inhibit_capped else can)
        else:
            comp = can.copy()
            M = 0
            rest = W32.copy()
            for k in range(31, -1, -1):
                theta = 1 << k
                bid = comp & (rest >= theta)
                nb_ = int(bid.sum())
                C["threshold_spikes"] += nb_
                if nb_:
                    rest[bid] -= theta
                    comp &= bid                                     # the others are silenced by the inhibitory neuron
                    M |= theta
                    C["inhibitory_spikes"] += 1
                    C["inhibitory_deliveries"] += live
                C["time_steps"] += 2
            # ---- W: who is within the window of M (each neuron's own subtraction and comparison)
            thr = np.float32(unword32(M)) - np.float32(window)
            cand = np.flatnonzero(can & (u >= thr))
            C["time_steps"] += 1
        C["candidates"] += len(cand)
        # ---- C: local competition among the candidates, bit by bit, along their live synapses
        words = {int(v): (int(W32[v]) << bi) | int(prio[v]) for v in cand}
        cmask = sum(1 << v for v in words)
        und = {v: row[v] & cmask for v in words}                    # undecided sites towards other candidates
        lost = {v: False for v in words}
        for k in range(B - 1, -1, -1):
            bidders = 0
            for v, wv in words.items():
                if (wv >> k) & 1:
                    bidders |= 1 << v
                    C["competition_spikes"] += 1
                    C["competition_deliveries"] += int(dci[v])
            if bidders:
                for v in words:
                    heard = und[v] & bidders
                    if (bidders >> v) & 1:
                        C["site_decisions"] += popcount(und[v] ^ heard)
                        und[v] = heard                              # the silent ends are beaten: decided
                    elif heard:
                        lost[v] = True                              # a spike over an undecided site, none sent
                        C["site_decisions"] += popcount(heard)
                        und[v] ^= heard
            C["time_steps"] += 1
        fire = sorted(v for v in words if not lost[v] and can[v])
        if not fire:                                               # only with inhibit_capped
            return None
        C["rounds"] += 1
        C["largest_round"] = max(C["largest_round"], len(fire))
        tp = np.float32(C["rounds"]) * inv_n
        # ---- F: the winners fire one after another (three steps each); coincidences create the fill-in
        for v in fire:
            R = row[v]                                              # receivers: v's live synapses
            d = popcount(R)
            if d > CAP:
                return None
            perm.append(v)
            degs.append(d)
            round_of.append(C["rounds"])
            alive[v] = False
            alive_mask &= ~(1 << v)
            C["elimination_spikes"] += 1
            C["elimination_deliveries"] += d
            C["echo_spikes"] += d
            C["echo_deliveries_crossbar"] += d * (int(alive.sum()) - 1)   # a provisioned crossbar: every site of the row
            C["pair_operations"] += d * (d - 1) // 2
            C["time_steps"] += 3
            for a in nbr0[v]:
                el[a] += 1
            cls_alive[twin[v]] -= 1
            if clique[v] >= 0:
                clq_alive[clique[v]] -= 1
            for a in bits_of(R):
                old = row[a] & ~(1 << v)                            # a's synapses without the one to v
                new_sites = R & ~old & ~(1 << a)                    # sites where both ends received the spike
                C["synapses_created"] += popcount(new_sites)
                row[a] = old | new_sites
                dv = popcount(row[a])
                dci[a] = dv
                o = popcount(row[a] & ~R)                       # its synapses outside the receivers
                fb[a] = np.sqrt(np.float32(o * (dv - o) + o * (o - 1) // 2)) * np.float32(0.01)
                osh[a] = np.float32(o) / np.float32(dv) if dv else np.float32(0.0)
                if ft[a] >= 1.0:
                    ft[a] = tp
                lt[a] = tp
            row[v] = 0
        C["neuron_updates_clocked"] += live * (C["time_steps"] - steps0)
    C["synapses_created"] //= 2
    return (np.array(perm, dtype=np.int32), np.array(degs, dtype=np.int32), np.array(round_of, dtype=np.int32), C)


def run_execution(eng, perm, tagged=False):
    """Execute a known ordering by local competition without any comparison of potentials: the counter protocol.

    With constant potentials (the positions of the ordering) a neuron beats all its live synaptic neighbours exactly
    when none of them comes earlier in the ordering. So every neuron keeps one counter, the number of its live
    synaptic neighbours that come earlier, and fires when the counter is zero:

      configuration   every synaptic site, provisioned or original, holds one direction bit: which of its two ends
                      comes earlier (the ordering is given, so this is loaded with it); a neuron's counter starts
                      at the number of its original synapses whose other end comes earlier
      round           D  1 step: every live neuron whose counter is zero is a winner
                      F  3 steps per winner, one winner after another (tagged=False: a crossbar that cannot tell two
                         winners' spikes apart); or all winners of the round together (tagged=True: spikes carry
                         their source, as address events do), which takes a step to fire, a step to update, and one
                         for every winner that a receiver has to echo, since it echoes one source at a time:
                           the winner fires along its live synapses; every receiver decrements its counter (the
                           winner came earlier than all of them);
                           the receivers echo to their sites; a site both of whose ends received the same winner's
                           spike becomes a synapse, and its later end increments its counter by one spike over it;
                           the receivers update their degree

    The neurons that fire in round r are the level r of the ordering's elimination tree (Proposition 9), with no
    spike spent on competition. Returns (perm, deg, round_of, counts) in firing order, a round in index order."""
    n = eng.n
    perm = np.asarray(perm, dtype=np.int64)
    pos = np.empty(n, dtype=np.int64)
    pos[perm] = np.arange(n)
    nbr0 = [eng.neighbours(v).astype(np.int64).tolist() for v in range(n)]
    row = [sum(1 << int(u) for u in a) for a in nbr0]
    cnt = np.array([sum(1 for u in a if pos[u] < pos[v]) for v, a in enumerate(nbr0)], dtype=np.int64)
    alive = np.ones(n, dtype=bool)
    C = dict(rounds=0, time_steps=0, threshold_spikes=0, inhibitory_spikes=0, inhibitory_deliveries=0,
             competition_spikes=0, competition_deliveries=0, site_decisions=0, elimination_spikes=0,
             elimination_deliveries=0, echo_spikes=0, echo_deliveries_crossbar=0, pair_operations=0,
             synapses_created=0, counter_spikes=0, neuron_updates_clocked=0, candidates=0, bits=0, largest_round=0,
             echo_steps=0)
    order, degs, round_of = [], [], []
    while len(order) < n:
        live = int(alive.sum())
        fire = np.flatnonzero(alive & (cnt == 0)).tolist()
        if not fire:
            return None                                             # cannot happen: the earliest live neuron has none
        C["rounds"] += 1
        C["candidates"] += len(fire)
        C["largest_round"] = max(C["largest_round"], len(fire))
        new, heard = [], {}
        for v in fire:                                              # the winners are pairwise unconnected
            R = row[v]
            d = popcount(R)
            order.append(v)
            degs.append(d)
            round_of.append(C["rounds"])
            alive[v] = False
            C["elimination_spikes"] += 1
            C["elimination_deliveries"] += d
            C["echo_spikes"] += d
            C["echo_deliveries_crossbar"] += d * (int(alive.sum()) - 1)
            C["pair_operations"] += d * (d - 1) // 2
            rec = bits_of(R)
            for a in rec:
                cnt[a] -= 1
                heard[a] = heard.get(a, 0) + 1
                row[a] &= ~(1 << v)
            for a in rec:
                missing = R & ~row[a] & ~(1 << a)                   # receivers of the same spike not yet connected
                for b in bits_of(missing):
                    if b > a:
                        new.append((a, b))
                row[a] |= missing
            row[v] = 0
        for a, b in new:                                            # one spike over each new synapse, to its later end
            cnt[a if pos[a] > pos[b] else b] += 1
        C["synapses_created"] += len(new)
        C["counter_spikes"] += len(new)
        most = max(heard.values(), default=1)                       # the winners that one receiver has to echo in turn
        C["echo_steps"] += most
        steps = 3 + most if tagged else 1 + 3 * len(fire)
        C["time_steps"] += steps
        C["neuron_updates_clocked"] += live * steps
    return (np.array(order, dtype=np.int32), np.array(degs, dtype=np.int32), np.array(round_of, dtype=np.int32), C)


def sequential_counts(eng, deg):
    """Time steps and deliveries of the campaign's protocol (one neuron per cycle, a winner-take-all over the whole
    network; thesis300/snn/spiking_elimination.py) for an ordering with step degrees deg: n cycles of 2B + 4 steps
    with B = 31 + ceil(log2 n) bits. The competition spikes of that protocol depend on the potentials and are
    measured by the Brian2 simulation, not here."""
    n = eng.n
    B = 31 + max(1, math.ceil(math.log2(n)))
    deg = np.asarray(deg, dtype=np.int64)
    live = np.arange(n, 0, -1, dtype=np.int64)
    return {"cycles": n, "bits": B, "time_steps": n * (2 * B + 4), "elimination_deliveries": int(deg.sum()),
            "pair_operations": int((deg * (deg - 1) // 2).sum()),
            "neuron_updates_clocked": int((live * (2 * B + 4)).sum())}
