"""
relay_snn.py -- vertex elimination in a spiking network whose synapses never change.

The decoder of engine/gbs_engine.c keeps the elimination game's filled graph: when a neuron fires,
synapses are created between its remaining neighbours (structural plasticity). Neuromorphic chips
such as Loihi 2 cannot create synapses at run time. This module computes the same rollout with the
original graph's synapses only, by the classical characterisation of the filled graph (Rose, Tarjan
and Lueker 1976): after some vertices are eliminated, two remaining vertices are adjacent exactly
when a path joins them whose inner vertices are all eliminated. So an eliminated neuron does not
leave the network; it switches into a relay mode in which it forwards every spike it receives to all
its synapses, once per wave. A remaining neuron receives a spike from another remaining neuron
exactly when they are adjacent in the filled graph.

Protocol for one elimination (v is the neuron that wins the race):
  slot 0     v emits a spike carrying its degree d(v). It reaches, through the relays, exactly the
             remaining vertices adjacent to v in the filled graph: N(v), |N(v)| = d(v). A receiver
             also learns whether the spike came over its own synapse with v (an original edge).
  slots 1..  every receiver b in N(v) in turn emits a marker (v is not a relay yet). A receiver a in
             N(v) counts the slots in which a marker reaches it: m(a) = |N(a) and N(v)|.
  then       v switches into relay mode. Every a in N(v) updates its degree from counts it holds:
             deg'(a) = deg(a) + d(v) - 2 - m(a), and the number of its neighbours outside N(v),
             o(a) = deg'(a) - (d(v) - 1), from which the fill-bound and outside-share inputs follow.
Every other input is a local count, a spike time, or a counter per twin class or planted clique.

Two implementations of the same protocol:
  literal=True   every wave is simulated spike by spike (breadth-first through the relays, a relay
                 forwarding once per wave); used to validate the second one on small graphs;
  literal=False  the waves' outcomes are computed from the connected components of the relays
                 (union-find with each component's set of remaining boundary vertices, the quotient
                 graph of sparse direct solvers), with the same reached sets and the same spike
                 counts, fast enough for every development instance.
The potentials and the winner are computed exactly as in tests/test_gbs_decoder.py's reference
decoder, so the returned ordering can be compared with the C decoder vertex by vertex.

Counters (per rollout): spikes over synapses (a spike crossing one synapse is one event), spikes
received by remaining neurons, relay activations, waves, time slots, the largest relay component.
"""
from __future__ import annotations

import numpy as np

import gbs_engine as ge
import torso_engine as te


class RelayDecoder:
    def __init__(self, eng, dec):
        self.eng, self.dec = eng, dec
        self.n = eng.n
        self.nbr = [eng.neighbours(v).astype(np.int64).tolist() for v in range(self.n)]
        self.deg0 = np.array([len(a) for a in self.nbr], dtype=np.int64)

    # ------------------------------------------------------------------ waves
    def _reach(self, a):
        """Remaining vertices a reaches through relays (the filled graph's neighbours), the spike
        count of the wave (a's own synapses plus every synapse of every relay it activates) and the
        number of relays it activates. adjc[a] holds the relay components adjacent to a."""
        cs = self.adjc[a]
        out = set(self.anb[a])
        ev = int(self.deg0[a])
        act = 0
        for c in cs:
            out |= self.bnd[c]
            ev += self.mass[c]
            act += self.size[c]
        out.discard(a)
        self._elem_ev = int(self.deg0[a]) + sum(len(self.bnd[c]) + 1 for c in cs)
        return out, ev, act

    def _reach_literal(self, a, relay):
        """The same wave spike by spike: breadth-first from a, relays forward once."""
        seen_relay = set()
        reached = set()
        ev = 0
        stack = [a]
        first = True
        while stack:
            x = stack.pop()
            for y in self.nbr[x]:
                ev += 1
                if relay[y]:
                    if y not in seen_relay:
                        seen_relay.add(y)
                        stack.append(y)
                elif y != a:
                    reached.add(y)
            first = False
        return reached, ev, len(seen_relay)

    # ------------------------------------------------------------------ rollout
    def decode(self, pol, target, bias=None, literal=False, check=False):
        eng, dec, n = self.eng, self.dec, self.n
        ns = dec.ns
        alive = np.ones(n, dtype=bool)
        relay = np.zeros(n, dtype=bool)
        self.bnd = {}                                    # relay component (root) -> remaining boundary
        self.mass = {}                                   # root -> synapses of its relays
        self.size = {}                                   # root -> number of relays
        self.adjc = [set() for _ in range(n)]            # remaining vertex -> adjacent relay components
        self.anb = [set(a) for a in self.nbr]            # remaining original neighbours
        self.elnb = [set() for _ in range(n)]            # eliminated original neighbours
        dc = self.deg0.astype(np.float32).copy()         # current degree, kept from counts only
        dci = self.deg0.copy()
        el = np.zeros(n)
        ft = np.ones(n, dtype=np.float32)
        lt = np.zeros(n, dtype=np.float32)
        fb = (np.sqrt(dec.fill0.astype(np.float32)) * np.float32(0.01)).astype(np.float32)
        osh = (dec.fill0 != 0).astype(np.float32)
        # a strictly local network loads no classes: every neuron is then its own twin class and in no clique
        twin = np.arange(n, dtype=np.int32) if dec.twin is None else dec.twin
        clique = np.full(n, -1, dtype=np.int32) if dec.clique is None else dec.clique
        cls_size = np.bincount(twin, minlength=n).astype(np.float64)
        cls_alive = cls_size.copy()
        clq_alive = np.bincount(clique[clique >= 0], minlength=n).astype(np.float64)
        X = np.zeros((n, dec.nf), dtype=np.float32)
        X[:, :ns] = dec.stat
        d0 = eng.deg0.astype(np.float32)
        inv_d0 = np.where(d0 > 0, np.float32(1.0) / np.maximum(d0, 1), np.float32(0.0)).astype(np.float32)
        inv_cls = (np.float32(1.0) / np.maximum(cls_size, 1).astype(np.float32)).astype(np.float32)
        perm, degs = [], []
        C = dict(synaptic_events=0, received=0, relay_activations=0, waves=0, slots=0, largest_component=0,
                 marker_events=0, element_events=0, element_writes=0, element_memory_max=0)
        mem = 0
        for i in range(n):
            dcv = dci.astype(np.float32)
            X[:, ns + 0] = dcv * np.float32(0.01)
            X[:, ns + 1] = (dcv - np.float32(target)) * np.float32(0.01)
            X[:, ns + 2] = el.astype(np.float32) * inv_d0
            X[:, ns + 3] = (dcv - (d0 - el.astype(np.float32))) * np.float32(0.01)
            X[:, ns + 4] = ft
            X[:, ns + 5] = lt
            X[:, ns + 6] = cls_alive[twin].astype(np.float32) * inv_cls[twin]
            X[:, ns + 7] = np.where(clique >= 0, (clq_alive[np.maximum(clique, 0)] - 1 - target).astype(np.float32)
                                    * np.float32(0.01), 0)
            X[:, ns + 8] = fb
            X[:, ns + 9] = osh
            X[:, ns + ge.NLIVE] = np.float32(i * np.float32(1.0 / n))
            X[:, ns + ge.NLIVE + 1] = np.float32(target / 500.0)
            ok = alive & (dci <= te.MAX_TW)
            if not ok.any():
                return None, None, C
            u = pol.predict(X, bias).copy()
            u[~ok] = -np.inf
            v = int(np.flatnonzero(u == u.max())[0])
            # slot 0: v's wave
            csv = set(self.adjc[v])
            nbv, ev, act = self._reach(v)
            if literal:
                r2, ev2, nrel = self._reach_literal(v, relay)
                assert r2 == nbv and ev2 == ev and nrel == act, (i, v)
            d = len(nbv)
            assert d == dci[v], (i, v, d, dci[v])
            C["waves"] += 1
            C["slots"] += 1 + d
            C["synaptic_events"] += ev
            C["element_events"] += self._elem_ev
            C["received"] += d
            C["relay_activations"] += act
            # slots 1..d: markers from every receiver; v is not a relay yet
            m = {}
            for b in nbv:
                rb, evb, actb = self._reach(b)
                if literal:
                    r3, ev3, n3 = self._reach_literal(b, relay)
                    assert r3 == rb and ev3 == evb and n3 == actb
                C["relay_activations"] += actb
                C["synaptic_events"] += evb
                C["marker_events"] += evb
                C["element_events"] += self._elem_ev
                C["waves"] += 1
                for a in rb & nbv:
                    m[a] = m.get(a, 0) + 1
                    C["received"] += 1
            # v becomes a relay: merge its relay neighbours' components into one rooted at v
            perm.append(v)
            degs.append(d)
            alive[v] = False
            relay[v] = True
            mass, size = int(self.deg0[v]), 1
            for c in csv:
                mass += self.mass.pop(c)
                C["element_writes"] += self.size[c]          # absorbed members re-point to v
                size += self.size.pop(c)
                mem -= len(self.bnd.pop(c))
            self.bnd[v] = set(nbv)
            mem += len(nbv)
            C["element_writes"] += len(nbv)                  # the new element's boundary list
            C["element_memory_max"] = max(C["element_memory_max"], mem)
            self.mass[v] = mass
            self.size[v] = size
            for a in nbv:                                # the merged component's boundary is N(v)
                self.adjc[a] -= csv
                self.adjc[a].add(v)
            C["largest_component"] = max(C["largest_component"], size)
            for a in self.nbr[v]:
                self.anb[a].discard(v)
                self.elnb[a].add(v)
                el[a] += 1
            cls_alive[twin[v]] -= 1
            if clique[v] >= 0:
                clq_alive[clique[v]] -= 1
            tp = np.float32((i + 1) * np.float32(1.0 / n))
            for a in nbv:
                dci[a] = dci[a] + d - 2 - m.get(a, 0)
                if ft[a] >= 1.0:
                    ft[a] = tp
                lt[a] = tp
                dv = int(dci[a])
                o = dv - (d - 1)
                fb[a] = np.sqrt(np.float32(o * (dv - o) + o * (o - 1) // 2)) * np.float32(0.01)
                osh[a] = np.float32(o) / np.float32(dv) if dv else np.float32(0.0)
            if check:
                for a in nbv:
                    ra, _, _ = self._reach(a)
                    assert len(ra) == dci[a], (i, a, len(ra), dci[a])
        return np.array(perm, dtype=np.int32), np.array(degs, dtype=np.int32), C
