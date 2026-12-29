"""
thr_engine.py -- Python bindings for neuro/libthr.so: the elimination network with one adaptive threshold
(thr_engine.c; ADDENDUM-N.md, section 3).

    net = chip_network(policy, bias, ns, res)          # the integers a chip holds: 8-bit weights, 16-bit threshold offsets
    dec = ThresholdDecoder(eng, stat, res, step, jump)  # a campaign Decoder whose rollouts run that network
    perm, deg, bad = dec.decode(policy, target, bias)
    dec.counts(), time_steps(dec.counts(), n)           # of the last rollout

ThresholdDecoder is a subclass of gbs_engine.Decoder that replaces one method; the readout and the archive are the
campaign's own code. The search keeps full-precision parameters, and every rollout runs the integers they round to.
"""
from __future__ import annotations

import ctypes
import os

import numpy as np
from numpy.ctypeslib import ndpointer

import par_engine as pe          # builds the libraries if needed

ge, te = pe.ge, pe.te
HERE = os.path.dirname(os.path.abspath(__file__))

_i32 = ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_i64 = ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
_vp, _int = ctypes.c_void_p, ctypes.c_int
lib = ctypes.CDLL(os.path.join(HERE, "libthr.so"))
lib.te_thr_decode.restype = _int
lib.te_thr_decode.argtypes = [_vp, _i32, _vp, _i32, _int, _vp, _int, _int, _int, _int, _int, _i32, _i32, _i32]
lib.te_thr_stats.restype = None
lib.te_thr_stats.argtypes = [_i64]

COUNT_NAMES = ["rounds", "elimination_deliveries", "pair_operations", "synapses_created", "largest_round",
               "potentials_recomputed", "steps_without_bid", "bids_delivered", "bids_sent", "live_rounds",
               "live_steps_without_bid", "live_firings", "echo_steps", "live_echo_steps"]
WEIGHT_MAX = 127                 # 8-bit weights, symmetric
OFFSET_MAX = 32767               # 16-bit threshold offsets
START_STEPS = 48                 # the first level is found once by the halving threshold: two steps per bit of a 24-bit potential
ROUND_STEPS = 4                  # bid, withdraw, fire, update; and one step per echo


def chip_network(pol, bias, ns, res):
    """(weights, offsets) of the integer network that runs for a policy: the shared synaptic weights with the largest one at
    127, and the neurons' threshold offsets on the same scale. The potential's unit is 1 / (127 res) of a synapse at the
    largest weight. bias may be None (no offsets)."""
    w = np.asarray(pol.lw[ns: ns + ge.NLIVE], dtype=np.float64)
    m = float(np.abs(w).max())
    if m == 0.0:
        m = 1.0
    W = np.rint(w / m * WEIGHT_MAX).astype(np.int32)
    if bias is None:
        return W, None
    B = np.rint(np.asarray(bias, dtype=np.float64) * (100.0 * WEIGHT_MAX * res / m))
    return W, np.clip(B, -OFFSET_MAX, OFFSET_MAX).astype(np.int32)


def time_steps(c, n, together=True):
    """Time steps of a rollout from its counts. together: spikes carry their source (address events), so the neurons of a round
    fire at once, and a neuron that heard several of them echoes one per time step; otherwise the neurons of a round fire one
    after another, three steps each (fire, echo, update)."""
    if together:
        return START_STEPS + c["steps_without_bid"] + ROUND_STEPS * c["rounds"] + c["echo_steps"]
    return START_STEPS + c["steps_without_bid"] + 2 * c["rounds"] + 3 * n


def live_updates(c, n):
    """Neuron updates of a clocked chip, every live neuron in every time step, for a rollout with tagged spikes."""
    return START_STEPS * n + c["live_steps_without_bid"] + ROUND_STEPS * c["live_rounds"] + c["live_echo_steps"]


def sequential_steps(n):
    """Time steps of the same integer network under a winner-take-all over the whole network, one neuron per cycle: n cycles of
    2 B + 4 steps, B = 24 bits of potential and ceil(log2 n) bits of index (thesis300/snn/spiking_elimination.py)."""
    return n * (2 * (24 + max(1, int(np.ceil(np.log2(n))))) + 4)


class ThresholdDecoder(ge.Decoder):
    """The integer network with one adaptive threshold (seq=False), or the same network decoded one neuron per round by a
    winner-take-all over the whole network (seq=True)."""

    def __init__(self, eng, stat, res, step, jump, seq=False):
        super().__init__(eng, stat, None, None)
        self.res, self.step, self.jump, self.seq = int(res), int(step), int(jump), bool(seq)
        self.round_of = np.zeros(self.n, dtype=np.int32)
        self._c = np.zeros(len(COUNT_NAMES), dtype=np.int64)
        self.total = np.zeros(len(COUNT_NAMES), dtype=np.int64)     # over the rollouts in which the network orders every vertex
        self.total_rollouts = 0

    def decode(self, pol, target, bias=None, xfire=None, forced=None, head=None):
        if forced is not None:                          # a replay of a given ordering: the campaign's decoder
            return super().decode(pol, target, bias, xfire, forced, head)
        if pol.ntrees or xfire is not None:
            raise ValueError("the integer network has no trees")
        if np.any(pol.lw[: self.ns]) or pol.lw[self.ns + 6] or pol.lw[self.ns + 7]:
            raise ValueError("the integer network has only inputs that a neuron measures itself")
        W, B = chip_network(pol, bias, self.ns, self.res)
        return self.decode_integers(W, B, target, head)

    def decode_integers(self, W, B, target, head=None):
        perm = np.zeros(self.n, dtype=np.int32)
        deg = np.zeros(self.n, dtype=np.int32)
        h = None if head is None else np.ascontiguousarray(head, dtype=np.int32)
        bad = lib.te_thr_decode(self.eng.g, W, self._ptr(B), self.fill0, int(target), self._ptr(h), 0 if h is None else len(h),
                                self.res, self.step, self.jump, 1 if self.seq else 0, perm, deg, self.round_of)
        if bad == -2:
            raise ValueError("bad arguments for the decoder with one adaptive threshold")
        lib.te_thr_stats(self._c)
        if h is None:
            self.total += self._c
            self.total_rollouts += 1
        self.eng.evaluations += 1
        return perm, deg, int(bad)

    def counts(self):
        """Counts of the last rollout (thr_engine.c)."""
        return {k: int(v) for k, v in zip(COUNT_NAMES, self._c)}

    def mean_counts(self):
        """Counts per rollout, averaged over every rollout of this decoder in which the network ordered every vertex."""
        k = max(1, self.total_rollouts)
        return {name: float(v) / k for name, v in zip(COUNT_NAMES, self.total)}
