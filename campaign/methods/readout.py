"""
readout.py -- the torso readout as a control for the earlier methods.

Torso extraction (engine/gbs_engine.c, te_gbs_torsos) reads every torso that an ordering's tree
decomposition holds, not only the one at the ordering's end. It is part of the thesis method. To
separate what the readout contributes from what the network contributes, the classes here give the
same readout to earlier methods without changing a line of them: every ordering such a method banks
is also read by the extraction, and the orderings the extraction writes out are evaluated exactly and
banked in the method's archive. The method's own search (its fitness, its acceptance rule, its
operators) is untouched and still sees an ordering only at its end.

    ne1x   NE-1 (ANE) with the readout
    ne2x   NE-2 (AQD-NE) with the readout

Only orderings banked from Python pass through here; the engine's local searches bank inside the
library. NE-1 and NE-2 bank every rollout from Python.

With star=True (ne1xs, ne2xs) the readout also reads stars of parts, at the widths of the archive's best 20
points and four random ones per ordering, as the thesis method does.

The third control has no method behind the readout at all:

    rgx    restarted greedy rules with the readout: min-fill and min-degree, randomised, one rollout
           after another (the iterative greedy scheme of Kask, Gelfand, Otten and Dechter, AAAI 2011,
           who also found min-fill the best rule inside it), every ordering read by the extraction.
           Nothing is learned and nothing is searched. What the thesis method gains over it is what its
           learning is worth.
"""

from __future__ import annotations

import math

import numpy as np

import gbs_engine as ge
import seeding
import structure
import torso_engine as te
from common import Method
from methods.neuro import ANE, AQDNE


class Readout:
    """Mixin: place before the method class. Adds the readout to bank() and bank_deg()."""

    readout_max = 4                       # orderings written out per banked ordering, as in the thesis method
    extra_params = ("star",)              # read stars of parts too

    def _reader(self):
        r = getattr(self, "_readout_dec", None)
        if r is None:
            r = self._readout_dec = ge.Decoder(self.eng, np.zeros((self.n, 1), dtype=np.float32))
            self.readouts = getattr(self, "readouts", 0)
        return r

    def _read(self, perm, deg):
        dec = self._reader()
        ws = None
        if self.p.get("star"):
            # stars of parts at the archive's widths and four more. The four come from the ordering itself (the last
            # vertices eliminated, modulo the largest width): as good as random, and the method's generator is untouched
            ws = [int(x) for x in self.ctx.arch.selected()[0]]
            top = ws[-1] if ws else te.MAX_TW
            ws = np.unique(np.asarray(ws + [int(v) % (top + 1) for v in np.asarray(perm)[-4:]], dtype=np.int32))
        cands, _ = dec.torsos(perm, deg, dec.arch_best(self.ctx.arch), self.readout_max, ws)
        for q, w, t in cands:
            self.ctx.arch.eval_add(self.eng, q)
            self.ctx.evals += 1
            self.readouts += 1

    def bank(self, perm):
        out = super().bank(perm)
        self._read(perm, out[1])
        return out

    def bank_deg(self, perm, deg):
        out = super().bank_deg(perm, deg)
        self._read(perm, deg)
        return out

    def extra_status(self):
        out = dict(super().extra_status())
        out["readouts"] = getattr(self, "readouts", 0)
        return out


class ANEX(Readout, ANE):
    name = "ne1x"


class AQDNEX(Readout, AQDNE):
    name = "ne2x"


class RestartedGreedy(Method):
    """Randomised min-fill and min-degree with the readout, from the same start as the thesis method.

    The rules run on the thesis method's own decoder (min-fill on its fill input, an upper bound that is
    zero exactly for a neighbourhood known to be a clique), so a rollout costs the same. Randomisation is
    noise on each vertex's priority, redrawn for every rollout; its size decides how good the restarts are
    (development set, 22 December 2026: a little noise on min-fill beats ties alone, much noise ruins both
    rules). The control tunes itself: every rule and noise level is an arm, and an arm's share of the
    rollouts is proportional to the hypervolume it gained per rollout, with a floor.
    """

    name = "rgx"
    defaults = {"extract_max": 4, "star": False, "star_extra": 4, "min_share": 0.05, "credit_window": 4000.0,
                "arms": [["fill", 1e-4], ["fill", 0.01], ["fill", 0.03], ["fill", 0.1],
                         ["degree", 1e-4], ["degree", 0.01]]}

    def _setup(self):
        S = structure.load(self.eng)
        self.dec = ge.Decoder(self.eng, np.zeros((self.n, 1), dtype=np.float32), S["twin"], S["clique"])
        ns = self.dec.ns
        self.rules = []
        for rule, noise in self.p["arms"]:
            pol = ge.Policy(ns, 1)
            if rule == "fill":
                pol.lw[ns + ge.LIVE_NAMES.index("fill bound")] = -1.0
                pol.lw[ns + ge.LIVE_NAMES.index("degree")] = -0.01
            elif rule == "degree":
                pol.lw[ns + ge.LIVE_NAMES.index("degree")] = -1.0
            else:
                raise ValueError(f"unknown rule {rule!r}")
            self.rules.append((pol, float(noise)))

    def _read(self, perm, deg):
        self.bank_deg(perm, deg)
        ws = None
        if self.p["star"]:                    # stars of parts at the archive's widths and a few random ones
            ws = [int(x) for x in self.ctx.arch.selected()[0]]
            top = ws[-1] if ws else te.MAX_TW
            ws = np.unique(np.asarray(ws + [int(x) for x in self.g.integers(0, top + 1, size=self.p["star_extra"])],
                                      dtype=np.int32))
        cands, _ = self.dec.torsos(perm, deg, self.dec.arch_best(self.ctx.arch), self.p["extract_max"], ws)
        for q, w, t in cands:
            self.bank(q)
            self.readouts += 1

    def init(self):
        self.g = np.random.default_rng(self.ctx.seed)
        self._setup()
        self.readouts = 0
        self.rate = [[0.0, 0.0] for _ in self.rules]         # decayed [hypervolume gained, rollouts]
        self.pulls = [0 for _ in self.rules]
        crng = te.Rng(self.ctx.seed * 11 + 5)
        for perm, deg in seeding.portfolio(self.eng, crng, self.g):
            self._read(perm, deg)

    def step(self):
        k = len(self.rules)
        idle = [a for a in range(k) if self.rate[a][1] <= 0.0]
        if idle:
            a = idle[0]
        else:
            r = np.array([max(0.0, x[0]) / x[1] for x in self.rate])
            share = np.full(k, 1.0 / k) if r.sum() <= 0 else r / r.sum()
            share = np.maximum(share, self.p["min_share"])
            a = int(self.g.choice(k, p=share / share.sum()))
        pol, noise = self.rules[a]
        hv0 = self.ctx.arch.hv()
        for _ in range(8):
            perm, deg, bad = self.dec.decode(pol, 0, (noise * self.g.random(self.n)).astype(np.float32))
            self._read(perm, deg)
        self.pulls[a] += 1
        keep = math.exp(-8.0 / self.p["credit_window"])
        self.rate[a] = [keep * self.rate[a][0] + (self.ctx.arch.hv() - hv0), keep * self.rate[a][1] + 8.0]

    def get_state(self):
        return {"g": self.g.bit_generator.state, "rate": [list(x) for x in self.rate], "pulls": list(self.pulls),
                "readouts": self.readouts}

    def set_state(self, d):
        self.g = np.random.default_rng(0)
        self.g.bit_generator.state = d["g"]
        self._setup()
        self.rate = [list(x) for x in d["rate"]]
        self.pulls = list(d["pulls"])
        self.readouts = int(d["readouts"])

    def extra_status(self):
        return {"readouts": self.readouts, "pulls": list(self.pulls)}
