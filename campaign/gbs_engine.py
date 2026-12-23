"""
gbs_engine.py -- Python bindings for engine/libgbs.so: the event-driven
spiking decoder and the torso readout of the GBS method (see
engine/gbs_engine.c).

libgbs.so is built from gbs_engine.c, which includes the campaign engine's
source unchanged, so step degrees are computed by the same code as for every
other method. The decoder works on the graph handle of a torso_engine.Engine.

    dec  = Decoder(eng, stat, twin, clique)
    perm, deg, bad = dec.decode(policy, target, bias=None)
    X = dec.features(perm, target)          # (n, NF) inputs at elimination time
    orderings, tstar = dec.torsos(perm, deg, dec.arch_best(arch))   # the readout
"""

from __future__ import annotations

import ctypes
import os
import subprocess

import numpy as np
from numpy.ctypeslib import ndpointer

import torso_engine as te

HERE = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.path.join(HERE, "engine", "libgbs.so")

_i32 = ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_f32 = ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
_i64 = ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
_vp = ctypes.c_void_p
_int = ctypes.c_int


def _build_if_needed():
    srcs = [os.path.join(HERE, "engine", f) for f in ("gbs_engine.c", "torso_engine.c")]
    if (not os.path.exists(LIB_PATH)
            or os.path.getmtime(LIB_PATH) < max(os.path.getmtime(s) for s in srcs)):
        subprocess.run(["make", "-s", "-C", os.path.join(HERE, "engine"), "libgbs.so"], check=True)


_build_if_needed()
lib = ctypes.CDLL(LIB_PATH)
lib.te_gbs_nlive.restype = _int
lib.te_gbs_nglob.restype = _int
NLIVE = int(lib.te_gbs_nlive())
NGLOB = int(lib.te_gbs_nglob())
lib.te_gbs_decode.restype = _int
lib.te_gbs_decode.argtypes = [_vp, _f32, _int, _f32, _int, _int, _vp, _vp, _vp, _vp, _vp, _vp, _vp, _int, _vp, _i32, _i32, _vp]
lib.te_gbs_fill0.restype = None
lib.te_gbs_fill0.argtypes = [_vp, _i32]
lib.te_gbs_debug.restype = None
lib.te_gbs_debug.argtypes = [_int]
lib.te_gbs_stats.restype = None
lib.te_gbs_stats.argtypes = [_i64]
lib.te_gbs_etree.restype = None
lib.te_gbs_etree.argtypes = [_vp, _i32, _i32]
lib.te_gbs_torsos.restype = _int
lib.te_gbs_torsos.argtypes = [_vp, _i32, _i32, _vp, _int, _vp, _vp, _vp, _vp]
lib.te_gbs_arch_best.restype = None
lib.te_gbs_arch_best.argtypes = [_vp, _i32]
lib.te_gbs_torso_at.restype = _int
lib.te_gbs_torso_at.argtypes = [_vp, _i32, _i32, _int, _i32]
lib.te_gbs_read.restype = _int
lib.te_gbs_read.argtypes = [_vp, _i32, _i32, _vp, _int, _vp, _vp, _vp, _vp, _int, _vp]
lib.te_gbs_read_at.restype = _int
lib.te_gbs_read_at.argtypes = [_vp, _i32, _i32, _int, _i32]

FP = 16777216.0          # leaves are summed as integers in units of 2^-24 (engine: GBS_FP)

LIVE_NAMES = ["degree", "degree-target", "eliminated share", "fill gained", "first spike time",
              "last spike time", "twin share alive", "clique quota deficit", "fill bound", "outside share"]
GLOB_NAMES = ["progress", "target"]


class Policy:
    """Linear weights over the static and live inputs plus boosted trees.

    trees are complete binary trees of depth `depth` in heap order:
    feat (T, 2^depth - 1) int32, thr (T, 2^depth - 1) float32 (go right when
    x[feat] > thr; +inf marks an unused split), leaf (T, 2^depth) float32.
    """

    def __init__(self, ns, depth=3):
        self.ns = ns
        self.depth = depth
        self.nl = ns + NLIVE
        self.nf = self.nl + NGLOB
        self.lw = np.zeros(self.nf, dtype=np.float32)
        nint, nleaf = (1 << depth) - 1, 1 << depth
        self.feat = np.zeros((0, nint), dtype=np.int32)
        self.thr = np.zeros((0, nint), dtype=np.float32)
        self.leaf = np.zeros((0, nleaf), dtype=np.float32)

    @property
    def ntrees(self):
        return self.feat.shape[0]

    def copy(self):
        p = Policy(self.ns, self.depth)
        p.lw = self.lw.copy()
        p.feat, p.thr, p.leaf = self.feat.copy(), self.thr.copy(), self.leaf.copy()
        return p

    def add_tree(self, feat, thr, leaf):
        self.feat = np.ascontiguousarray(np.vstack([self.feat, np.asarray(feat, dtype=np.int32)[None]]))
        self.thr = np.ascontiguousarray(np.vstack([self.thr, np.asarray(thr, dtype=np.float32)[None]]))
        self.leaf = np.ascontiguousarray(np.vstack([self.leaf, np.asarray(leaf, dtype=np.float32)[None]]))

    def drop_tree(self, k):
        keep = [i for i in range(self.ntrees) if i != k]
        self.feat = np.ascontiguousarray(self.feat[keep])
        self.thr = np.ascontiguousarray(self.thr[keep])
        self.leaf = np.ascontiguousarray(self.leaf[keep])

    # ---- the evolution strategy's view: one flat vector of the linear
    # weights over static + live inputs, then every leaf value
    @property
    def dim(self):
        return self.nl + self.leaf.size

    def get_vector(self):
        return np.concatenate([self.lw[: self.nl].astype(np.float64), self.leaf.ravel().astype(np.float64)])

    def with_vector(self, vec):
        p = Policy(self.ns, self.depth)
        p.feat, p.thr = self.feat, self.thr
        p.lw = np.zeros(self.nf, dtype=np.float32)
        p.lw[: self.nl] = vec[: self.nl]
        p.leaf = np.ascontiguousarray(np.asarray(vec[self.nl:], dtype=np.float32).reshape(self.leaf.shape))
        return p

    def predict(self, X, bias=None):
        """Potentials for rows of dendritic inputs X (m, NF), computed as the decoder computes them:
        float32, static then live linear terms in input order, then the trees' leaves summed as
        integers in units of 2^-24."""
        X = np.asarray(X, dtype=np.float32)
        u = np.zeros(X.shape[0], dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32).copy()
        for k in range(self.nl):
            u = (u + self.lw[k] * X[:, k]).astype(np.float32)
        if not self.ntrees:
            return u
        nint = (1 << self.depth) - 1
        rows = np.arange(X.shape[0])
        its = np.zeros(X.shape[0], dtype=np.int64)
        ileaf = np.rint(self.leaf.astype(np.float32) * np.float32(FP)).astype(np.int64)
        for t in range(self.ntrees):
            idx = np.zeros(X.shape[0], dtype=np.int64)
            for _ in range(self.depth):
                idx = 2 * idx + 1 + (X[rows, self.feat[t][idx]] > self.thr[t][idx])
            its += ileaf[t][idx - nint]
        return (u + its.astype(np.float32) * np.float32(1.0 / FP)).astype(np.float32)

    def state(self):
        return {"ns": self.ns, "depth": self.depth, "lw": self.lw.copy(), "feat": self.feat.copy(),
                "thr": self.thr.copy(), "leaf": self.leaf.copy()}

    @classmethod
    def from_state(cls, d):
        p = cls(int(d["ns"]), int(d["depth"]))
        p.lw = np.asarray(d["lw"], dtype=np.float32).copy()
        p.feat = np.ascontiguousarray(d["feat"], dtype=np.int32)
        p.thr = np.ascontiguousarray(d["thr"], dtype=np.float32)
        p.leaf = np.ascontiguousarray(d["leaf"], dtype=np.float32)
        return p


def min_degree_policy(ns, depth=3):
    """Potential = -current degree: the neuron with the fewest live synapses fires first."""
    p = Policy(ns, depth)
    p.lw[ns + 0] = -1.0
    return p


class Decoder:
    def __init__(self, eng, stat, twin=None, clique=None):
        self.eng = eng
        self.n = eng.n
        self.stat = np.ascontiguousarray(stat, dtype=np.float32)
        self.ns = self.stat.shape[1]
        self.nf = self.ns + NLIVE + NGLOB
        self.twin = None if twin is None else np.ascontiguousarray(twin, dtype=np.int32)
        self.clique = None if clique is None else np.ascontiguousarray(clique, dtype=np.int32)
        self._stats = np.zeros(5, dtype=np.int64)
        self.fill0 = np.zeros(self.n, dtype=np.int32)       # fill of each vertex in the original graph
        lib.te_gbs_fill0(self.eng.g, self.fill0)
        self._xp = np.zeros((0, self.n), dtype=np.int32)
        self._xw = np.zeros(0, dtype=np.int32)
        self._xt = np.zeros(0, dtype=np.int32)
        self._bt = np.zeros(te.MAX_TW + 1, dtype=np.int32)

    @staticmethod
    def _ptr(a):
        return None if a is None else a.ctypes.data

    def decode(self, pol, target, bias=None, xfire=None, forced=None, head=None):
        """One rollout of the network. Returns (perm, deg, first_bad). xfire: optional (n, NF)
        float32 array that receives each neuron's inputs at the moment it fires. forced: an
        ordering to replay instead of letting the potentials decide. head: vertices to eliminate
        first, in this order; the network orders the rest (the set-space moves use this)."""
        perm = np.zeros(self.n, dtype=np.int32)
        deg = np.zeros(self.n, dtype=np.int32)
        b = None if bias is None else np.ascontiguousarray(bias, dtype=np.float32)
        if head is not None:
            f = np.full(self.n, -1, dtype=np.int32)
            f[: len(head)] = head
        else:
            f = None if forced is None else te.as_perm(forced)
        T = pol.ntrees
        bad = lib.te_gbs_decode(self.eng.g, self.stat, self.ns, pol.lw, T, pol.depth,
                                self._ptr(pol.feat) if T else None, self._ptr(pol.thr) if T else None,
                                self._ptr(pol.leaf) if T else None, self._ptr(b),
                                self._ptr(self.twin), self._ptr(self.clique), self._ptr(self.fill0),
                                int(target), self._ptr(f), perm, deg, self._ptr(xfire))
        if bad == -2:
            raise ValueError("too many inputs, too many trees or trees too deep for the decoder")
        self.eng.evaluations += 1
        return perm, deg, int(bad)

    def etree(self, perm):
        """The elimination tree of an ordering: parent[v], -1 for a root."""
        parent = np.zeros(self.n, dtype=np.int32)
        lib.te_gbs_etree(self.eng.g, te.as_perm(perm), parent)
        return parent

    def arch_best(self, arch):
        """The archive's best head size per width 0..MAX_TW (a view that the next call overwrites)."""
        lib.te_gbs_arch_best(arch.a, self._bt)
        return self._bt

    def torso_at(self, perm, deg, w, star=False):
        """The ordering behind the readout's claim for width w: (head size, ordering), or (n, None) when the
        decomposition holds no torso for w. Its suffix reaches w by the proposition; its head has to be
        evaluated for the cap. star: the full readout (stars of parts as well as single parts)."""
        out = np.zeros(self.n, dtype=np.int32)
        f = lib.te_gbs_read_at if star else lib.te_gbs_torso_at
        t = int(f(self.eng.g, te.as_perm(perm), te.as_perm(deg), int(w), out))
        return (t, out) if t < self.n else (self.n, None)

    def torsos(self, perm, deg, best_t=None, kmax=8, widths=None):
        """Torso extraction (engine/gbs_engine.c): the torsos the ordering's tree decomposition holds.
        Returns (orderings, tstar): tstar[w] is the smallest head for width w anywhere in the
        decomposition; orderings is a list of (perm, width, head size) for up to kmax of its torsos
        that beat best_t at some width (none when best_t is None). widths (ascending int32, or None):
        read stars of parts at these widths too (te_gbs_read), up to kmax more orderings."""
        tstar = np.zeros(te.MAX_TW + 1, dtype=np.int32)
        perm, deg = te.as_perm(perm), te.as_perm(deg)
        nw = 0 if widths is None else len(widths)
        ws = np.ascontiguousarray(widths, dtype=np.int32) if nw else None
        if best_t is None or kmax <= 0:
            if nw:
                lib.te_gbs_read(self.eng.g, perm, deg, None, 0, None, None, None, tstar.ctypes.data, nw, ws.ctypes.data)
            else:
                lib.te_gbs_torsos(self.eng.g, perm, deg, None, 0, None, None, None, tstar.ctypes.data)
            return [], tstar
        room = 2 * kmax if nw else kmax
        if self._xp.shape[0] < room:
            self._xp = np.zeros((room, self.n), dtype=np.int32)
            self._xw = np.zeros(room, dtype=np.int32)
            self._xt = np.zeros(room, dtype=np.int32)
        bt = np.ascontiguousarray(best_t, dtype=np.int32)
        if nw:
            k = lib.te_gbs_read(self.eng.g, perm, deg, bt.ctypes.data, int(kmax), self._xp.ctypes.data,
                                self._xw.ctypes.data, self._xt.ctypes.data, tstar.ctypes.data, nw, ws.ctypes.data)
        else:
            k = lib.te_gbs_torsos(self.eng.g, perm, deg, bt.ctypes.data, int(kmax), self._xp.ctypes.data,
                                  self._xw.ctypes.data, self._xt.ctypes.data, tstar.ctypes.data)
        return [(self._xp[j].copy(), int(self._xw[j]), int(self._xt[j])) for j in range(k)], tstar

    def stats(self):
        """Counters of the last decode: neuron updates, global events, spikes delivered."""
        lib.te_gbs_stats(self._stats)
        return {"neuron_updates": int(self._stats[0]), "global_events": int(self._stats[1]),
                "synaptic_events": int(self._stats[2]), "tree_walks": int(self._stats[3]),
                "bit_flips": int(self._stats[4])}

    def features(self, perm, target):
        """Inputs of each vertex at the moment perm eliminates it: (n, NF) float32 (a forced replay)."""
        out = np.zeros((self.n, self.nf), dtype=np.float32)
        if not hasattr(self, "_zero"):
            self._zero = Policy(self.ns)
        self.decode(self._zero, target, None, out, forced=perm)
        self.eng.evaluations -= 1
        return out
