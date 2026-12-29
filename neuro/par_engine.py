"""
par_engine.py -- Python bindings for neuro/libpar.so: the elimination network with local competition
(par_engine.c; ADDENDUM-N.md).

    dec = ParDecoder(eng, stat, twin, clique, window)  # a campaign Decoder whose rollouts use local competition
    perm, deg, bad = dec.decode(policy, target, bias)  # same call as the campaign's decoder
    dec.rounds, dec.round_of, dec.counts()             # of the last rollout

Everything else (the readout, the archive) is the campaign's own code: ParDecoder is a subclass of
gbs_engine.Decoder that replaces one method. Build the libraries first with neuro/build.sh.
"""
from __future__ import annotations

import ctypes
import os
import sys

import numpy as np
from numpy.ctypeslib import ndpointer

HERE = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN = os.path.join(os.path.dirname(HERE), "campaign")
if CAMPAIGN not in sys.path:
    sys.path.insert(0, CAMPAIGN)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ensure_built          # noqa: E402,F401  (builds the libraries if needed, before the campaign's bindings load)
import gbs_engine as ge      # noqa: E402
import torso_engine as te    # noqa: E402

LIB_PATH = os.path.join(HERE, "libpar.so")

_i32 = ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_f32 = ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
_i64 = ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
_vp, _int = ctypes.c_void_p, ctypes.c_int

lib = ctypes.CDLL(LIB_PATH)
lib.te_par_decode.restype = _int
lib.te_par_decode.argtypes = [_vp, _f32, _int, _f32, _vp, _vp, _vp, _vp, _int, _vp, _int, ctypes.c_float, _int,
                              _i32, _i32, _i32, _vp]
lib.te_par_stats.restype = None
lib.te_par_stats.argtypes = [_i64]
lib.te_par_height.restype = _int
lib.te_par_height.argtypes = [_vp, _i32, _vp]
lib.te_par_jk.restype = _int
lib.te_par_jk.argtypes = [_vp, _i32, _i32, _vp, _vp]

COUNT_NAMES = ["rounds", "spikes_delivered", "pair_operations", "synapses_created", "largest_round",
               "neuron_updates", "comparisons", "candidate_synapse_ends", "live_neuron_rounds",
               "candidates", "rounds_decided_by_default_rule"]


def height(eng, perm, levels=False):
    """Height of the elimination tree of an ordering (nodes on the longest root-to-leaf path) and, with levels,
    the round in which each vertex fires when the ordering is executed with local competition."""
    perm = te.as_perm(perm)
    if not levels:
        return int(lib.te_par_height(eng.g, perm, None))
    lv = np.zeros(eng.n, dtype=np.int32)
    h = int(lib.te_par_height(eng.g, perm, lv.ctypes.data))
    return h, lv


def shortest(eng, perm, deg=None):
    """The shortest elimination tree among the perfect elimination orderings of perm's filled graph (Jess and Kees):
    returns (rounds, ordering). On the graph itself the ordering creates no edge outside that filled graph, so it
    needs no more width, spikes or rounds than perm, and local competition executes it in at most `rounds` rounds."""
    perm = te.as_perm(perm)
    if deg is None:
        deg, _ = eng.eval(perm, abort_cap=False)
        eng.evaluations -= 1
    out = np.zeros(eng.n, dtype=np.int32)
    r = int(lib.te_par_jk(eng.g, perm, te.as_perm(deg), None, out.ctypes.data))
    if r < 0:
        raise RuntimeError("the filled graph of an ordering is chordal; this cannot happen")
    return r, out


class ParDecoder(ge.Decoder):
    """The campaign's decoder with local competition in place of the global winner-take-all.

    window: a neuron fires in a round if its potential is within `window` of the highest one in the network and no
    live neighbour has a higher one. inf (default): pure local competition, nothing shared by the whole network."""

    def __init__(self, eng, stat, twin=None, clique=None, window=float("inf")):
        super().__init__(eng, stat, twin, clique)
        self.window = float(window)
        self.round_of = np.zeros(self.n, dtype=np.int32)
        self.rounds = 0
        self._pstats = np.zeros(len(COUNT_NAMES), dtype=np.int64)
        self.total_rounds = 0          # over every rollout of this decoder
        self.total_rollouts = 0
        # False (default): a neuron above the cap of 500 is silent, as in the campaign's decoder. True: it still
        # inhibits its neighbours; the rule under which an ordering is executed exactly (Proposition 9)
        self.inhibit_capped = False

    def decode(self, pol, target, bias=None, xfire=None, forced=None, head=None):
        if forced is not None:                          # a replay of a given ordering: the campaign's decoder
            return super().decode(pol, target, bias, xfire, forced, head)
        if pol.ntrees:
            raise ValueError("local competition is implemented for networks without trees")
        perm = np.zeros(self.n, dtype=np.int32)
        deg = np.zeros(self.n, dtype=np.int32)
        b = None if bias is None else np.ascontiguousarray(bias, dtype=np.float32)
        h = None if head is None else np.ascontiguousarray(head, dtype=np.int32)
        bad = lib.te_par_decode(self.eng.g, self.stat, self.ns, pol.lw, self._ptr(b), self._ptr(self.twin),
                                self._ptr(self.clique), self._ptr(self.fill0), int(target),
                                self._ptr(h), 0 if h is None else len(h), self.window,
                                1 if self.inhibit_capped else 0,
                                perm, deg, self.round_of,
                                self._ptr(xfire))
        if bad == -2:
            raise ValueError("bad arguments for the decoder with local competition")
        lib.te_par_stats(self._pstats)
        self.rounds = int(self._pstats[0])
        if h is None:                                   # rollouts in which the network orders every vertex
            self.total_rounds += self.rounds
            self.total_rollouts += 1
        self.eng.evaluations += 1
        return perm, deg, int(bad)

    def counts(self):
        """Counters of the last rollout (par_engine.c)."""
        return {k: int(v) for k, v in zip(COUNT_NAMES, self._pstats)}
