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
"""

from __future__ import annotations

import numpy as np

import gbs_engine as ge
from methods.neuro import ANE, AQDNE


class Readout:
    """Mixin: place before the method class. Adds the readout to bank() and bank_deg()."""

    readout_max = 4                       # orderings written out per banked ordering, as in the thesis method

    def _reader(self):
        r = getattr(self, "_readout_dec", None)
        if r is None:
            r = self._readout_dec = ge.Decoder(self.eng, np.zeros((self.n, 1), dtype=np.float32))
            self.readouts = getattr(self, "readouts", 0)
        return r

    def _read(self, perm, deg):
        dec = self._reader()
        cands, _ = dec.torsos(perm, deg, dec.arch_best(self.ctx.arch), self.readout_max)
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
