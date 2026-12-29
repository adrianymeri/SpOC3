"""
methods_nm.py -- the neuromorphic configurations of SpikeTorso (neuro/ADDENDUM-N.md).

    na       SpikeTorso-N, the variant of the registered experiment: every constraint of a digital neuromorphic chip at once.
               strictly local inputs   a neuron sees the eight inputs it measures from its own spikes; nothing is
                                       computed from the whole graph, and the network makes its own first orderings
               integers only           8-bit shared weights, 16-bit threshold offsets, integer inputs; every candidate of the
                                       search is judged as the chip would run it
               one adaptive threshold  no winner-take-all and no comparison of two potentials: a common threshold falls until
                                       somebody bids, connected bidders are told apart by one fixed direction bit per synaptic
                                       site, many neurons fire per round, and every firing raises the threshold
                                       (neuro/thr_engine.c)
               network-only orderings  no local search on orderings (the polishing arm is off)
             Learning is the campaign's: weight perturbation (eight shared weights), threshold plasticity by node
             perturbation, restarts with fresh thresholds, growth; the readout reads stars of parts.
    na-seq   the same integer network decoded one neuron per round by a winner-take-all over the whole network: what the
             adaptive threshold costs or gains, everything else equal.

Development only (the first design of the addendum, 25 December 2026; not part of the registered experiment):

    nm       windowed local competition in place of the adaptive threshold (neuro/par_engine.c), 8-bit weights, potentials in
             floating point:
               strictly local inputs   a neuron sees the eight inputs it measures from its own spikes; nothing is
                                       computed from the whole graph, and the network makes its own first orderings
               local competition       no winner-take-all over the network: a neuron fires when its potential beats
                                       that of every live synaptic neighbour, many neurons per round
                                       (neuro/par_engine.c)
               8-bit synapses          every rollout runs with the shared synaptic weights rounded to 8 bits and the
                                       thresholds to 16 bits, and the search judges every candidate that way
               network-only orderings  no local search on orderings (the polishing arm is off): every ordering is
                                       one the network produced, or a part the readout took out of one
             Learning is unchanged: weight perturbation (eight shared weights), threshold plasticity by node
             perturbation, restarts with fresh thresholds, growth; the readout reads stars of parts.
    nm-seq   the same network decoded one neuron at a time by a winner-take-all over the whole network (the
             campaign's decoder): what local competition costs or gains, everything else equal.
    nm-fp    nm with full-precision weights: what 8 bits cost under local competition.

The class is the campaign's GBS with another decoder; campaign/methods/gbsnn.py is not modified.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN = os.path.join(os.path.dirname(HERE), "campaign")
for _p in (CAMPAIGN, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import par_engine as pe                         # noqa: E402
import thr_engine as th                         # noqa: E402
from methods.gbsnn import GBS, quantised        # noqa: E402

ge = pe.ge

LOCAL = ["static", "twin share alive", "clique quota deficit"]      # thesis300/config300.py, LOCAL
NM_PARAMS = {"star": True, "restart": True, "mask": LOCAL, "start": "network", "quant_bits": 8, "polish": False}


class NM(GBS):
    """SpikeTorso under the constraints of a digital neuromorphic chip. local_wta: local competition (True) or the
    campaign's network-wide winner-take-all (False)."""

    name = "nm"
    # window: a neuron fires when its potential is within `window` of the highest in the network and no live
    # neighbour beats it (weights are kept at unit scale, where one live synapse more or less moves a min-degree
    # potential by 0.01). float("inf"): pure local competition. 0.01 was chosen on nine development instances
    # (neuro/dev/first_design/window_sweep.csv)
    defaults = {**GBS.defaults, **NM_PARAMS, "local_wta": True, "window": 0.01}

    def _setup(self):
        q = self.p["quant_bits"]
        self.p["quant_bits"] = 0                 # the campaign's _setup wraps its own decoder; ours is wrapped below
        try:
            super()._setup()
        finally:
            self.p["quant_bits"] = q
        if self.p["local_wta"]:
            self.dec = pe.ParDecoder(self.eng, self.stat, self.dec.twin, self.dec.clique, float(self.p["window"]))
        self.raw = self.dec                      # the decoder itself, for its counters
        if q:
            self.dec.decode = quantised(self.dec.decode, int(q), self.ns + ge.NLIVE)

    def extra_status(self):
        out = super().extra_status()
        if self.p["local_wta"] and self.raw.total_rollouts:
            out["rounds_per_rollout"] = round(self.raw.total_rounds / self.raw.total_rollouts, 1)
            out["rollouts_with_local_competition"] = int(self.raw.total_rollouts)
        return out


class NMSeq(NM):
    name = "nm-seq"
    defaults = {**NM.defaults, "local_wta": False}


class NMFp(NM):
    name = "nm-fp"
    defaults = {**NM.defaults, "quant_bits": 0}


class NA(NM):
    """SpikeTorso-N: strictly local, integers only, one adaptive threshold, no search outside the network."""

    name = "na"
    # res: units per synapse of the integer inputs. step: how far the threshold falls in a time step without a bid, in units of
    # the potential (127 res = one synapse at the largest weight). jump: the adaptation after a firing, in steps; it halves
    # every time step. Chosen on nine development instances before any run on a test instance (neuro/dev/step_table.py;
    # ADDENDUM-N.md, section 3.5)
    defaults = {**NM.defaults, "local_wta": False, "quant_bits": 0, "res": 4, "step": 508, "jump": 16, "one_per_round": False}

    def _setup(self):
        super()._setup()                         # masked inputs, no classes, the campaign's decoder
        self.dec = self.raw = th.ThresholdDecoder(self.eng, self.stat, self.p["res"], self.p["step"], self.p["jump"],
                                                  self.p["one_per_round"])

    def extra_status(self):
        out = super().extra_status()
        if self.raw.total_rollouts:
            c, n = self.raw.mean_counts(), self.eng.n
            out["rollouts_counted"] = int(self.raw.total_rollouts)
            out["rounds_per_rollout"] = round(c["rounds"], 1)
            if not self.p["one_per_round"]:
                out["time_steps_together"] = round(th.time_steps(c, n), 1)
                out["time_steps_one_by_one"] = round(th.time_steps(c, n, together=False), 1)
            out["counts_per_rollout"] = {k: round(v, 1) for k, v in c.items()}
        return out


class NASeq(NA):
    name = "na-seq"
    defaults = {**NA.defaults, "one_per_round": True}


def registry():
    """The campaign's methods and the addendum's."""
    import run_method
    reg = run_method.registry()
    for c in (NA, NASeq, NM, NMSeq, NMFp):
        reg[c.name] = c
    return reg
