"""
gbsnn.py -- SpikeTorso: a spiking elimination network read by torso extraction.

(`gbs` is the method's key in the code, from its first version, which had
gradient-boosted trees in every neuron's potential; they are now the option
`gbdt`, off by default.)

The network (engine/gbs_engine.c). One neuron per vertex. A neuron's membrane
potential is its threshold offset plus a linear function of its dendritic
inputs: static ones (degree, core number, twin-class size, clique size, eight
spectral coordinates) and live ones (current degree, its excess over the
target width, share of neighbours eliminated, fill gained, the times of the
first and of the last spike it received, share of its twin class alive, clique
quota deficit, a bound on the fill its own elimination would create, and the
share of its neighbours outside the clique left by the last spike). The neuron
with the highest potential fires; its vertex is eliminated, its neighbours
receive the spike and become pairwise connected (the fill-in). The decoder is
event-driven and exact. Min-degree and min-fill are two points of the weight
space.

The readout (torso extraction, te_gbs_torsos). An ordering is a tree
decomposition; every connected part of its elimination tree whose bags are
small is a torso, wherever in the ordering it lies, and the score reads only
the one at the ordering's end. Every ordering any arm evaluates is read for
all widths at once, and each torso that beats the archive is written out as
an ordering, evaluated exactly and banked. With star=True several such parts
around one central set of vertices are read too, at the widths of the archive's
best 20 points and a few random ones (te_gbs_read; METHOD.md, Proposition 6).
A claim that is not written out can
belong to an ordering whose head breaks the cap of 500 (on the large family 1
to 8 per cent of the claims); the keys the plasticity arm keeps are verified
(verified, te_gbs_torso_at), the fitness of a candidate uses the claims.

Learning. The arms work on the same archive, and a bandit gives each a share
of the work proportional to the hypervolume it gained per unit of work
(rollouts and exact evaluations, not seconds: the same seed gives the same
run), with a floor:

  lin    Weight perturbation. A separable CMA-ES tunes the 22 synaptic
         weights. The linear network sees the target width only through the
         clique-quota input (the difference degree - target shifts every
         potential equally), so a candidate is decoded once, at the endpoint,
         and its fitness is the hypervolume its own front, read by the extraction,
         earns on the strips the archive selects; at the endpoint a rollout
         that keeps the width earns up to one more unit for having fewer
         steps at the top widths. The first run starts at the better of
         min-degree and min-fill; BIPOP-style restarts alternate between the
         incumbent's neighbourhood and the two classical rules. Networks are
         kept at the scale of unit weights (the firing order is invariant to
         a positive factor).

  np     Intrinsic plasticity by node perturbation, one width at a time, on
         the best network found so far for that width (its specialist: a
         network, its thresholds and the target it is decoded at). Every
         neuron's threshold is perturbed with independent noise (mirrored
         pairs); the rollouts are ranked by the head they reach; the
         rank-weighted noise is a step on the thresholds. An improved
         specialist is read at every other width and replaces the specialists
         it beats there. On instances with large cliques the clique-quota
         input lets even the linear network see the target, so a specialist
         has two readings (decoded at the target of the rollout that made it
         the specialist, or at its own width); a round works on the better.

  grow   Set-space moves on one width's head: a vertex is taken out of the
         head, the network orders the rest, the move is kept if no step of
         the rest exceeds the width.

  ls     Polishing (support). The archive's elite orderings are improved by
         the engine's targeted local searches (the ones EA-1 and EA-2 use).

  rest   Optional (restart=True). Rollouts of min-fill, min-degree and the
         incumbent network with fresh random thresholds; one that beats a
         specialist becomes it, thresholds included.

  tree   Optional (gbdt=True). The same evolution strategy on a network that
         grows regression trees fitted to reward-weighted firing states
         (LightGBM by default), decoded at four targets because trees can
         split on the target; and a tree step in the plasticity arm that fits
         rank x noise over the firing states (a functional gradient).

The submission is the archive's exact best 20 points, as for every other
method. Start: the same structure-aware starting portfolio as EA-1, EA-2, NE-1
and NE-2, or with start="network" 16 rollouts of min-degree and min-fill as
networks.

Strictly local. mask=[...] hides dendritic inputs; a hidden input is no
dimension of the search. With the static inputs ("static": everything computed
before the run), the twin share and the clique quota hidden, a neuron sees only
the eight inputs it can measure from its own spikes, and nothing computed from
the whole graph is loaded.

The defaults below are the configuration of 21 November 2026. The one that runs
on the test set is picked by thesis300/select300.py among three candidates
(thesis300/config300.py).

Ablations (params): extract=False reads orderings at their end only;
plastic=False removes the plasticity arm; grow=False the growth arm;
polish=False the local searches; share=False the sharing of specialists;
gbdt=True adds the trees; mask=["first spike time", ...] single inputs;
learner="xgboost" or "random" changes the tree learner. Hardware precision:
quant_bits=b runs every rollout with the shared synaptic weights rounded to b
bits and the thresholds to 16 bits (quantised; variant gbs-w8).
"""

from __future__ import annotations

import math

import numpy as np

from common import Method, np_rng_state, np_rng_from_state, staircase_t_at
from methods.baselines import SepCMAES
import gbs_engine as ge
import seeding
import structure
import torso_engine as te


# ------------------------------------------------------------------ tree learners
# Each learner fits ONE regression tree of the given depth to (X, y) and returns it as complete
# heap-order arrays (feat, thr, leaf): node k has children 2k+1 (x[feat] <= thr) and 2k+2
# (x[feat] > thr); a leaf above the last level is padded with unused splits (thr = +inf).

def complete_tree(tree, depth):
    """Nested dicts (split_feature / threshold / left_child / right_child / leaf_value) -> arrays."""
    nint, nleaf = (1 << depth) - 1, 1 << depth
    feat = np.zeros(nint, dtype=np.int32)
    thr = np.full(nint, np.inf, dtype=np.float32)
    leaf = np.zeros(nleaf, dtype=np.float32)

    def fill(node, k, d):
        if d == depth:
            leaf[k - nint] = node["leaf_value"]
            return
        if "leaf_value" in node:
            fill(node, 2 * k + 1, d + 1)
            fill(node, 2 * k + 2, d + 1)
            return
        feat[k] = int(node["split_feature"])
        thr[k] = np.float32(node["threshold"])
        fill(node["left_child"], 2 * k + 1, d + 1)
        fill(node["right_child"], 2 * k + 2, d + 1)

    fill(tree, 0, 0)
    return feat, thr, leaf


def oblivious_arrays(feats, thrs, leaf, depth):
    """One split per level (level 0 = root = most significant bit of the leaf address) -> arrays."""
    nint = (1 << depth) - 1
    feat = np.zeros(nint, dtype=np.int32)
    thr = np.full(nint, np.inf, dtype=np.float32)
    for d in range(len(feats)):
        feat[(1 << d) - 1: (2 << d) - 1] = feats[d]
        thr[(1 << d) - 1: (2 << d) - 1] = thrs[d]
    return feat, thr, np.asarray(leaf, dtype=np.float32)


def _catboost_tree(X, y, depth, min_leaf, seed, feature_fraction):
    """CatBoost: one symmetric (oblivious) tree, the same split on every node of a level."""
    import json
    import os
    import tempfile
    import catboost as cb
    m = cb.CatBoostRegressor(iterations=1, depth=depth, learning_rate=1.0, l2_leaf_reg=1.0, loss_function="RMSE",
                             thread_count=1, random_seed=int(seed % (1 << 31)), verbose=False,
                             boost_from_average=False, border_count=32, bootstrap_type="No",
                             rsm=float(feature_fraction), min_data_in_leaf=int(min_leaf), allow_writing_files=False)
    m.fit(X, y)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.json")
        m.save_model(path, format="json")
        tr = json.load(open(path))["oblivious_trees"][0]
    k = len(tr["splits"])
    if k == 0:
        return None
    # CatBoost's leaf address has split i at bit i; our level d is bit depth-1-d
    feats = [0] * depth
    thrs = [np.inf] * depth
    for i, sp in enumerate(tr["splits"]):
        feats[depth - 1 - i] = int(sp["float_feature_index"])
        thrs[depth - 1 - i] = np.float32(sp["border"])
    leaf = np.zeros(1 << depth, dtype=np.float32)
    lv = np.asarray(tr["leaf_values"], dtype=np.float32)
    leaf[: len(lv)] = lv                                # fewer splits than depth: the high bits stay 0
    return oblivious_arrays(feats, thrs, leaf, depth)


def _oblivious_tree(X, y, depth, min_leaf, seed, feature_fraction, bins=32, l2=1.0):
    """Symmetric tree by least squares in numpy (no library): at each level the one split, over all
    inputs and quantile thresholds, that most reduces the squared error summed over the leaves."""
    rng = np.random.default_rng(seed)
    n, F = X.shape
    cols = [f for f in range(F) if rng.random() < feature_fraction] or list(range(F))
    sub = X if n <= 20000 else X[rng.choice(n, 20000, replace=False)]
    qs = np.linspace(0, 1, bins + 1)[1:-1]
    edges, binned = {}, {}
    for f in cols:
        e = np.unique(np.quantile(sub[:, f], qs).astype(np.float32))
        e = e[e < X[:, f].max()]                               # a threshold nothing exceeds splits nothing
        if len(e):
            edges[f] = e
            binned[f] = np.searchsorted(e, X[:, f], side="left")   # thresholds below x: x > e[j] <=> bin > j
    leaf_id = np.zeros(n, dtype=np.int64)
    feats, thrs = [], []
    for d in range(depth):
        L = 1 << d
        best = None
        for f, e in edges.items():
            nb = len(e) + 1
            key = leaf_id * nb + binned[f]
            S = np.bincount(key, weights=y, minlength=L * nb).reshape(L, nb)
            C = np.bincount(key, minlength=L * nb).reshape(L, nb).astype(np.float64)
            SL, CL = np.cumsum(S, 1)[:, :-1], np.cumsum(C, 1)[:, :-1]
            SR, CR = S.sum(1)[:, None] - SL, C.sum(1)[:, None] - CL
            gain = (SL ** 2 / (CL + l2) + SR ** 2 / (CR + l2)).sum(0)
            okc = (CL.sum(0) >= min_leaf) & (CR.sum(0) >= min_leaf)
            if not okc.any():
                continue
            gain = np.where(okc, gain, -np.inf)
            j = int(np.argmax(gain))
            if best is None or gain[j] > best[0]:
                best = (float(gain[j]), f, j)
        if best is None:
            break
        _, f, j = best
        feats.append(f)
        thrs.append(np.float32(edges[f][j]))
        leaf_id = leaf_id * 2 + (binned[f] > j)
    if not feats:
        return None
    k = len(feats)
    S = np.bincount(leaf_id, weights=y, minlength=1 << k)
    C = np.bincount(leaf_id, minlength=1 << k)
    vals = S / (C + l2)
    leaf = np.zeros(1 << depth, dtype=np.float32)
    # with fewer levels than depth the remaining (deeper) splits are unused: only the left child is reached
    for a in range(1 << k):
        leaf[a << (depth - k)] = vals[a]
    return oblivious_arrays(feats + [0] * (depth - k), thrs + [np.inf] * (depth - k), leaf, depth)


def _lgb_tree(X, y, depth, min_leaf, seed, feature_fraction):
    import lightgbm as lgb
    params = {"objective": "regression", "num_leaves": 1 << depth, "max_depth": depth,
              "min_data_in_leaf": int(min_leaf), "learning_rate": 1.0, "lambda_l2": 1.0,
              "verbosity": -1, "num_threads": 1, "seed": int(seed), "deterministic": True,
              "force_row_wise": True, "boost_from_average": False, "min_sum_hessian_in_leaf": 0.0,
              "feature_fraction": float(feature_fraction), "max_bin": 63}
    booster = lgb.train(params, lgb.Dataset(X, y, free_raw_data=False), num_boost_round=1)
    info = booster.dump_model()["tree_info"]
    if not info or "leaf_value" in info[0]["tree_structure"]:
        return None
    return complete_tree(info[0]["tree_structure"], depth)


def _xgb_tree(X, y, depth, min_leaf, seed, feature_fraction):
    import json
    import xgboost as xgb
    booster = xgb.train({"objective": "reg:squarederror", "max_depth": depth, "eta": 1.0, "lambda": 1.0,
                         "min_child_weight": float(min_leaf), "nthread": 1, "seed": int(seed % (1 << 31)),
                         "tree_method": "hist", "max_bin": 64, "base_score": 0.0,
                         "colsample_bytree": float(feature_fraction)},
                        xgb.DMatrix(X, label=y), num_boost_round=1)
    node = json.loads(booster.get_dump(dump_format="json")[0])
    if "leaf" in node:
        return None

    def conv(nd):
        if "leaf" in nd:
            return {"leaf_value": float(nd["leaf"])}
        kids = {c["nodeid"]: c for c in nd["children"]}
        # xgboost takes the yes-branch when x < split_condition; our trees go right when x > thr
        thr = np.nextafter(np.float32(nd["split_condition"]), np.float32(-np.inf))
        return {"split_feature": int(nd["split"][1:]), "threshold": float(thr),
                "left_child": conv(kids[nd["yes"]]), "right_child": conv(kids[nd["no"]])}

    return complete_tree(conv(node), depth)


def _random_tree(X, y, depth, min_leaf, seed, feature_fraction, l2=1.0):
    """A tree whose splits are drawn at random (Geurts et al.'s totally randomised trees): at every
    node an input that varies among the rows reaching it and a threshold between two of their
    values, both uniform. Leaves are the regularised mean utilities, as in the other learners. The
    ablation of the split search: everything else in the method stays the same."""
    rng = np.random.default_rng(seed)
    nint, nleaf = (1 << depth) - 1, 1 << depth
    feat = np.zeros(nint, dtype=np.int32)
    thr = np.full(nint, np.inf, dtype=np.float32)
    node_rows = {0: np.arange(len(y))}
    for k in range(nint):
        rows = node_rows.pop(k, None)
        if rows is None:
            continue
        left, right = rows, rows[:0]
        if len(rows) >= 2 * min_leaf:
            for _ in range(8):                                  # a few draws to find an input that varies here
                f = int(rng.integers(X.shape[1]))
                col = X[rows, f]
                lo, hi = float(col.min()), float(col.max())
                if hi > lo:
                    t = np.float32(rng.uniform(lo, hi))
                    go = col > t
                    if min_leaf <= int(go.sum()) <= len(rows) - min_leaf:
                        feat[k], thr[k] = f, t
                        left, right = rows[~go], rows[go]
                        break
        node_rows[2 * k + 1] = left
        if len(right):
            node_rows[2 * k + 2] = right
    if not np.isfinite(thr).any():
        return None
    leaf = np.zeros(nleaf, dtype=np.float32)
    for k, rows in node_rows.items():
        if k >= nint and len(rows):
            leaf[k - nint] = y[rows].sum() / (len(rows) + l2)
    return feat, thr, leaf


LEARNERS = {"catboost": _catboost_tree, "oblivious": _oblivious_tree, "lightgbm": _lgb_tree, "xgboost": _xgb_tree,
            "random": _random_tree}


def learner_version(name):
    """Library and version behind a tree learner, for the run's log."""
    mod = {"lightgbm": "lightgbm", "xgboost": "xgboost", "catboost": "catboost"}.get(name)
    if mod is None:
        return f"{name} (numpy {np.__version__})"
    try:
        return f"{mod} {__import__(mod).__version__}"
    except ImportError:
        return f"{mod} NOT INSTALLED: the numpy learner 'oblivious' is used instead"


def centred_ranks(v):
    """Utilities in [-0.5, 0.5]: the rank of each value (larger is better), ties share their mean rank."""
    v = np.asarray(v, dtype=np.float64)
    order = np.argsort(v, kind="stable")
    ranks = np.empty(len(v))
    ranks[order] = np.arange(len(v))
    for val in np.unique(v):
        m = v == val
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return ranks / max(1, len(v) - 1) - 0.5


def min_fill_policy(ns, depth=3):
    """Potential = -(bound on the fill the neuron's firing would create), ties to the fewest live
    synapses: the classical min-fill rule as a point of the network's weight space."""
    p = ge.Policy(ns, depth)
    p.lw[ns + ge.LIVE_NAMES.index("fill bound")] = -1.0
    p.lw[ns + ge.LIVE_NAMES.index("degree")] = -0.05
    return p


def quantised(decode, bits, nl):
    """Hardware precision (variant `gbs-w8`): every rollout runs the network as a digital chip with b-bit synapses
    would. The shared synaptic weights are rounded to b bits (one scale per network: its largest weight) and the
    neurons' thresholds to 16 bits on the same scale; inputs and potentials stay exact. The search keeps working on
    full-precision parameters, but every candidate is judged as the chip would run it (quantisation-aware)."""
    qmax = (1 << (int(bits) - 1)) - 1

    def run(pol, target, bias=None, xfire=None, forced=None, head=None):
        q = pol.copy()
        w = q.lw[:nl].astype(np.float64)
        m = float(np.abs(w).max())
        if m > 0:
            step = m / qmax
            q.lw[:nl] = (np.rint(w / step) * step).astype(np.float32)
            if bias is not None:
                step16 = m / 32767.0
                bias = (np.rint(np.asarray(bias, dtype=np.float64) / step16) * step16).astype(np.float32)
        return decode(q, target, bias, xfire, forced, head)

    return run


def unit_scale(vec, nl):
    """The same network with its largest synaptic weight at 1. The firing order depends only on the
    order of the potentials, so a network is defined up to a positive factor; an evolution strategy
    drifts along that direction, and the thresholds' noise is measured against the weights."""
    vec = np.asarray(vec, dtype=np.float64)
    c = float(np.abs(vec[:nl]).max())
    return vec / c if c > 0 else vec


class Search:
    """One evolution strategy over one network (linear, or linear + boosted trees)."""

    def __init__(self, owner, name, gbdt):
        self.o = owner
        self.name = name
        self.gbdt = gbdt
        p = owner.p
        # the strategy searches the weights of the inputs the network has: a hidden input is no dimension of it
        self.free = np.setdiff1d(np.arange(owner.nl), owner.mask_idx)
        self.nl = len(self.free)
        self.struct = ge.min_degree_policy(owner.ns, p["depth"])
        self.lam_mult = 1
        self.lam0 = 4 + int(3 * math.log(self.dim))
        self.lam = self.lam0
        self.regime = "global"
        self.es = SepCMAES(self.dim, p["sigma0"], owner.g, mean=self.vector(), lam=self.lam)
        self.best_struct = self.struct.state()
        self.best_theta = self.vector()
        self.run_best_theta = None
        self.best_fit = math.inf
        self.gen = self.restarts = self.stall = self.n_global = 0
        self.first = 0                                   # the classical rule the first run started from
        self.spent = {"local": 0, "global": 0}
        self.boosts = self.trees_added = self.trees_stepped = self.pruned = 0
        self.cpu_boost = 0.0
        self.cpu_es = 0.0
        self.rows_X, self.rows_y, self.n_rows = [], [], 0

    # ------------------------------------------------- the search vector: free weights, then the trees' leaves
    @property
    def dim(self):
        return self.nl + self.struct.dim - self.o.nl

    def vector(self):
        """The current structure's parameters as a search vector."""
        v = self.struct.get_vector()
        return np.concatenate([v[self.free], v[self.o.nl:]])

    @staticmethod
    def expand(struct, vec, free, nl):
        """A network of the given structure with the parameters of a search vector; hidden inputs weigh nothing."""
        full = np.zeros(struct.dim)
        full[free] = vec[: len(free)]
        full[nl:] = vec[len(free):]
        return struct.with_vector(full)

    def classical(self, k):
        """The two classical greedy rules as networks: 0 min-degree, 1 min-fill."""
        o = self.o
        return ge.min_degree_policy(o.ns, o.p["depth"]) if k % 2 == 0 else min_fill_policy(o.ns, o.p["depth"])

    def start(self):
        """Begin at the better of the two classical rules (a new run only; not on a restore)."""
        o = self.o
        targets, strip = o.targets()
        if not targets:
            return
        fits = [self.fitness(self.classical(k), targets, strip) for k in (0, 1)]
        self.first = int(np.argmin(fits))
        self.struct = self.classical(self.first)
        self.es = SepCMAES(self.dim, o.p["sigma0"], o.g, mean=self.vector(), lam=self.lam)
        self.best_struct = self.struct.state()
        self.best_theta = self.vector()

    # ------------------------------------------------------------------ helpers
    def pol(self, vec):
        return self.expand(self.struct, vec, self.free, self.o.nl)

    def incumbent(self):
        return self.expand(ge.Policy.from_state(self.best_struct), self.best_theta, self.free, self.o.nl)

    def my_targets(self, targets):
        """The linear network is blind to the target width (a shift of every potential) except through
        the clique-quota input, so it is decoded once, at the endpoint (or at every target where it sees
        the target and lin_aware is set); a network with trees is decoded at every target."""
        if self.gbdt or (self.o.sees_target and self.o.p["lin_aware"]):
            return targets
        return targets[:1]

    def fitness(self, pol, targets, strip):
        return -self.o.front_value(pol, self.my_targets(targets), strip)[0] / (self.o.n ** 2)

    # ---------------------------------------------------------------- one step
    def step(self):
        """One generation, or one boosting round when a table is ready."""
        o, p = self.o, self.o.p
        if (self.gbdt and self.n_rows >= p["min_rows"]
                and self.cpu_boost <= p["boost_share"] * (self.cpu_boost + self.cpu_es)):
            t0 = o.work
            self.boost()
            self.cpu_boost += o.work - t0
            return
        t0 = o.work
        targets, strip = o.targets()
        if not targets:
            return
        pop = self.es.ask()
        targets = self.my_targets(targets)
        vals = np.zeros((len(pop), len(targets)))
        fits = np.zeros(len(pop))
        take = min(p["rows_per_rollout"], o.n)
        picked = []

        def keep_rows(i):
            def f(j):
                rows = o.g.choice(o.n, size=take, replace=False)
                picked.append((i, j, o.xbuf[rows].copy()))
            return f

        for i, th in enumerate(pop):
            total, per = o.front_value(self.pol(th), targets, strip, keep_rows(i) if self.gbdt else None)
            vals[i] = per
            fits[i] = -total / (o.n * o.n)
        self.es.tell(fits)
        c = float(np.abs(self.es.mean[: self.nl]).max())
        if c > 4.0 or 0.0 < c < 0.25:                    # the same search, at the scale of unit weights
            self.es.mean = self.es.mean / c
            self.es.sigma = float(self.es.sigma / c)
        if self.gbdt:
            util = np.stack([centred_ranks(vals[:, j]) for j in range(len(targets))], 1)
            for i, j, X in picked:
                if util[i, j] != 0.0:
                    self.add_rows(X, util[i, j])
        self.gen += 1
        self.spent[self.regime] += len(pop)
        b = int(np.argmin(fits))
        if fits[b] < self.best_fit - 1e-12:
            self.best_fit = float(fits[b])
            self.run_best_theta = pop[b].copy()
            self.stall = 0
        else:
            self.stall += 1
        limit = max(20, math.ceil(p["stall_generations"] * self.lam0 / self.lam))
        if self.stall >= limit or self.es.sigma < 1e-4:
            self.restart()
        self.cpu_es += o.work - t0

    def add_rows(self, X, label):
        self.rows_X.append(X)
        self.rows_y.append(np.full(len(X), label, dtype=np.float32))
        self.n_rows += len(X)
        cap = 3 * self.o.p["min_rows"]
        while self.n_rows > cap and len(self.rows_X) > 1:
            self.n_rows -= len(self.rows_X[0])
            self.rows_X.pop(0)
            self.rows_y.pop(0)

    def restart(self):
        """BIPOP-style restarts (as NE-1): the regime that has used fewer evaluations runs next.
        Local: around the incumbent, default population, sigma0 * 10^(-2U). Global: from one of the
        two classical rules (min-degree and min-fill in turn, beginning with the one the first run
        did not start from), without trees, sigma0, population doubled each time."""
        o, p = self.o, self.o.p
        if self.run_best_theta is not None:
            targets, strip = o.targets()
            if targets and (self.fitness(self.pol(self.run_best_theta), targets, strip)
                            <= self.fitness(self.incumbent(), targets, strip)):
                self.best_struct = self.struct.state()
                self.best_theta = self.run_best_theta.copy()
        self.restarts += 1
        if self.spent["local"] < self.spent["global"]:
            self.regime = "local"
            self.lam_mult = 1
            self.struct = ge.Policy.from_state(self.best_struct)
            sigma = p["sigma0"] * 10.0 ** (-2.0 * o.g.random())
            mean = unit_scale(self.best_theta, self.nl)
        else:
            self.regime = "global"
            self.n_global += 1
            self.lam_mult = 2 ** min(self.n_global, p["max_doublings"])
            self.struct = self.classical(self.first + self.n_global)
            sigma = p["sigma0"]
            mean = self.vector() + o.g.normal(0.0, p["sigma0"], self.dim)
        self.lam0 = 4 + int(3 * math.log(self.dim))
        self.lam = self.lam0 * self.lam_mult
        self.es = SepCMAES(self.dim, sigma, o.g, mean=mean, lam=self.lam)
        self.stall = 0
        self.best_fit = math.inf
        self.run_best_theta = None
        self.rows_X, self.rows_y, self.n_rows = [], [], 0

    # ------------------------------------------------------- gradient boosting
    def boost(self):
        """A tree fitted to the utility of firing states, then a line search for its step on the
        true objective. Without an improving step the tree is added with zero leaves while there
        is room (its splits are capacity the evolution strategy may use); a full model takes a
        new tree only with an improving step, in place of the tree with the smallest leaf range."""
        o, p = self.o, self.o.p
        X = np.vstack(self.rows_X)
        y = np.concatenate(self.rows_y).astype(np.float64)
        self.rows_X, self.rows_y, self.n_rows = [], [], 0
        if len(o.mask_idx):
            X[:, o.mask_idx] = 0.0
        self.boosts += 1
        targets, strip = o.targets()
        if not targets:
            return
        nleaf = 1 << p["depth"]
        o.work += len(y) / o.n                      # a fit, in rollouts' worth of rows
        tree = o.fit_tree(X, y, max(50, len(y) // 200))
        if tree is None:
            return
        feat, thr, leaf = tree
        pol = self.pol(self.es.mean)
        f0 = self.fitness(pol, targets, strip)
        scale = float(self.es.sigma * np.sqrt(np.median(self.es.C)))
        best_eta, best_f = 0.0, f0
        for mult in p["line_search"]:
            cand = pol.copy()
            cand.add_tree(feat, thr, leaf * (mult * scale))
            f = self.fitness(cand, targets, strip)
            if f < best_f - 1e-15:
                best_eta, best_f = mult * scale, f
        full = self.struct.ntrees >= p["max_trees"]
        if best_eta == 0.0 and full:
            return
        if full:
            leaves = np.asarray(self.es.mean[self.nl:]).reshape(-1, nleaf)
            self.prune(int(np.argmin(leaves.max(1) - leaves.min(1))))
        if best_eta > 0.0:
            self.trees_stepped += 1
        self.grow(feat, thr, leaf * best_eta, init_std=scale)
        self.trees_added += 1

    def grow(self, feat, thr, leaf, init_std):
        old = self.es
        self.struct.add_tree(feat, thr, leaf)
        k = len(leaf)

        def ext(v, fill):
            return np.concatenate([np.asarray(v, dtype=np.float64), np.asarray(fill, dtype=np.float64)])

        self.lam0 = 4 + int(3 * math.log(self.dim))
        self.lam = self.lam0 * self.lam_mult
        es = SepCMAES(self.dim, old.sigma, self.o.g, mean=ext(old.mean, leaf), lam=self.lam)
        es.C = ext(old.C, np.full(k, max(1e-12, (init_std / max(old.sigma, 1e-12)) ** 2)))
        es.ps = ext(old.ps, np.zeros(k))
        es.pc = ext(old.pc, np.zeros(k))
        self.es = es
        if self.run_best_theta is not None:
            self.run_best_theta = ext(self.run_best_theta, np.zeros(k))

    def prune(self, k):
        nleaf = 1 << self.o.p["depth"]
        keep = np.ones(self.dim, dtype=bool)
        keep[self.nl + k * nleaf: self.nl + (k + 1) * nleaf] = False
        old = self.es
        self.struct.drop_tree(k)
        self.lam0 = 4 + int(3 * math.log(self.dim))
        self.lam = self.lam0 * self.lam_mult
        es = SepCMAES(self.dim, old.sigma, self.o.g, mean=old.mean[keep], lam=self.lam)
        es.C, es.ps, es.pc = old.C[keep], old.ps[keep], old.pc[keep]
        self.es = es
        if self.run_best_theta is not None:
            self.run_best_theta = self.run_best_theta[keep]
        self.pruned += 1

    # ------------------------------------------------------------- checkpoints
    def get_state(self):
        return {"es": self.es.get_state(), "struct": self.struct.state(), "best_struct": self.best_struct,
                "best_theta": self.best_theta, "run_best_theta": self.run_best_theta, "best_fit": self.best_fit,
                "gen": self.gen, "restarts": self.restarts, "stall": self.stall, "lam": self.lam, "first": self.first,
                "lam0": self.lam0, "lam_mult": self.lam_mult, "regime": self.regime, "n_global": self.n_global,
                "spent": dict(self.spent), "boosts": self.boosts, "trees_added": self.trees_added,
                "trees_stepped": self.trees_stepped, "pruned": self.pruned, "cpu_boost": self.cpu_boost,
                "cpu_es": self.cpu_es,
                "rows_X": (np.vstack(self.rows_X) if self.rows_X else None),
                "rows_y": (np.concatenate(self.rows_y) if self.rows_y else None)}

    def set_state(self, d):
        o = self.o
        self.struct = ge.Policy.from_state(d["struct"])
        self.best_struct = d["best_struct"]
        self.lam0, self.lam, self.lam_mult = int(d["lam0"]), int(d["lam"]), int(d["lam_mult"])
        if len(d["es"]["mean"]) == self.struct.dim:      # a run saved before 23 December 2026: hidden inputs were dimensions
            self.free = np.arange(o.nl)
            self.nl = o.nl
        self.es = SepCMAES(self.dim, o.p["sigma0"], o.g, mean=d["es"]["mean"], lam=self.lam)
        self.es.set_state(d["es"])
        self.best_theta = np.asarray(d["best_theta"], dtype=np.float64)
        rb = d["run_best_theta"]
        self.run_best_theta = None if rb is None else np.asarray(rb, dtype=np.float64)
        self.best_fit = d["best_fit"]
        for k in ("gen", "restarts", "stall", "regime", "n_global", "boosts", "trees_added", "trees_stepped",
                  "pruned", "cpu_boost", "cpu_es"):
            setattr(self, k, d[k])
        self.spent = dict(d["spent"])
        self.first = int(d.get("first", 0))
        self.rows_X = [] if d["rows_X"] is None else [np.asarray(d["rows_X"], dtype=np.float32)]
        self.rows_y = [] if d["rows_y"] is None else [np.asarray(d["rows_y"], dtype=np.float32)]
        self.n_rows = sum(len(x) for x in self.rows_X)


class GBS(Method):
    name = "gbs"
    defaults = {"sigma0": 0.3, "targets": 4, "n_spectral": 8, "depth": 3, "max_trees": 24,
                "stall_generations": 150, "max_doublings": 4,
                "gbdt": False, "learner": "lightgbm", "boost_share": 0.15, "line_search": [0.5, 2.0, 8.0],
                "rows_per_rollout": 160, "min_rows": 40000, "feature_fraction": 0.8,
                "polish": True, "ls_iters": 400, "ls_window": 24, "p_endpoint": 0.4,
                "plastic": True, "np_batch": 24, "np_sigma": 0.1, "np_trees": 6, "np_p_endpoint": 0.2,
                "grow": True, "grow_tries": 48,
                "extract": True, "extract_max": 4, "star": False, "star_extra": 4, "share": True, "lin_aware": False,
                "endpoint_shaping": True, "min_share": 0.05, "lin_share": 0.3, "credit_window": 4000.0, "mask": [],
                "quant_bits": 0, "np_sigma_min": 0.02, "start": "portfolio",
                "restart": False, "rest_batch": 8, "rest_rules": [["fill", 1e-4], ["fill", 0.01], ["fill", 0.03], ["fill", 0.1],
                                                                 ["degree", 1e-4], ["degree", 0.01],
                                                                 ["learned", 0.01], ["learned", 0.03]]}

    # ------------------------------------------------------------------ setup
    def _setup(self):
        # strictly local: every input that needs the whole graph is hidden. Then nothing computed from the whole
        # graph is even loaded: no features, no twin classes, no cliques
        self.local = all(x in self.p["mask"] for x in ("static", "twin share alive", "clique quota deficit"))
        if self.local:
            S = {"twin": None, "clique": None}
            self.stat = np.zeros((self.n, 1), dtype=np.float32)
        else:
            S = structure.load(self.eng)
            k = self.p["n_spectral"]
            # eigenvectors of the normalised Laplacian carry a sqrt(degree) factor; dividing it out
            # gives the smooth (random-walk) coordinates, along which a sweep is a linear potential
            rw = S["spec"][:, :k].astype(np.float64) / np.sqrt(np.maximum(self.eng.deg0, 1))[:, None]
            sd = rw.std(0)
            rw = (rw - rw.mean(0)) / np.where(sd > 0, sd, 1.0)
            self.stat = np.ascontiguousarray(np.hstack([S["stat"][:, :4], rw]).astype(np.float32))
        self.ns = self.stat.shape[1]
        self.dec = ge.Decoder(self.eng, self.stat, S["twin"], S["clique"])
        if self.p["quant_bits"]:
            self.dec.decode = quantised(self.dec.decode, int(self.p["quant_bits"]), self.ns + ge.NLIVE)
        # the linear network sees the target width only through the clique-quota input, which is zero
        # for every neuron unless the instance has large cliques
        self.sees_target = S["clique"] is not None and bool(np.any(np.asarray(S["clique"]) >= 0))
        self.nl = self.ns + ge.NLIVE
        self.nf = self.dec.nf
        self.inc = te.Inc(self.eng, 32)
        self.xbuf = np.zeros((self.n, self.nf), dtype=np.float32)
        idx = []
        for name in self.p["mask"]:
            if name == "spectral":
                idx += list(range(4, self.ns))
            elif name == "static":                       # everything computed before the run, off the network
                idx += list(range(self.ns))
            elif name in ge.LIVE_NAMES:
                idx.append(self.ns + ge.LIVE_NAMES.index(name))
            else:
                raise ValueError(f"unknown input {name!r}; known: spectral, static, {', '.join(ge.LIVE_NAMES)}")
        self.mask_idx = np.array(sorted(set(idx)), dtype=np.int64)
        if self.ns + ge.LIVE_NAMES.index("clique quota deficit") in idx:
            self.sees_target = False                     # with the quota input hidden no instance shows the target
        self.arms = ["lin"] + (["tree"] if self.p["gbdt"] else []) + (["ls"] if self.p["polish"] else []) \
            + (["np"] if self.p["plastic"] else []) + (["grow"] if self.p["grow"] else []) \
            + (["rest"] if self.p["restart"] else [])
        self._nbrs = None                      # original neighbour lists, built when the growth arm first runs
        self._rw, self._rw_age = None, 0       # widths read for stars (read_widths)
        self.pol_minfill = min_fill_policy(self.ns, self.p["depth"])

    def fit_tree(self, X, y, min_leaf):
        """One regression tree from the configured learner; leaves centred and scaled to max |leaf| = 1."""
        seed = int(self.g.integers(1 << 30))
        try:
            tree = LEARNERS[self.p["learner"]](X, y, self.p["depth"], min_leaf, seed, self.p["feature_fraction"])
        except ImportError:
            tree = _oblivious_tree(X, y, self.p["depth"], min_leaf, seed, self.p["feature_fraction"])
        if tree is None:
            return None
        feat, thr, leaf = tree
        leaf = leaf - leaf.mean()
        m = float(np.abs(leaf).max())
        if m <= 0:
            return None
        return feat, thr, leaf / m

    def strips(self):
        ws, ts = self.ctx.arch.selected()
        ws = [int(x) for x in ws]
        strip = {w: ((ws[j + 1] - w) if j + 1 < len(ws) else (self.n - w)) for j, w in enumerate(ws)}
        return ws, strip

    def targets(self):
        """The endpoint first, then K-1 interior widths, stratified over the selected ones."""
        ws, strip = self.strips()
        if not ws:
            return [], strip
        K = self.p["targets"]
        interior = ws[:-1]
        picks = [ws[-1]]
        if interior:
            for part in np.array_split(np.array(interior), max(1, K - 1)):
                if len(part):
                    picks.append(int(part[self.g.integers(len(part))]))
        return picks, strip

    @staticmethod
    def critical(deg, w):
        """How much of a rollout sits at the top two widths: 2 per step at width w, 1 per step at w-1."""
        return int(np.maximum(deg.astype(np.int64) - (int(w) - 2), 0).sum())

    def front_value(self, pol, targets, strip, record=None):
        """Hypervolume a network earns on the selected strips (larger is better), and its value per
        target. Each of its rollouts (one per target; targets[0] is the endpoint) is read at every
        selected width -- by torso extraction anywhere in its decomposition, without it at its end --
        and the smallest head counts. The endpoint rollout also earns the endpoint shaping."""
        n = self.n
        ws = sorted(strip)
        wsa = np.asarray(ws, dtype=np.int64)
        rw = self.read_widths(must=ws) if self.p["star"] else None
        tb = np.full(len(ws), n, dtype=np.int64)
        per, bonus = [], 0.0
        for j, w in enumerate(targets):
            perm, deg, bad = self.dec.decode(pol, int(w), None, self.xbuf if record is not None else None)
            self.work += 1
            tstar = self.bank_x(perm, deg, rw)
            if record is not None:
                record(j)
            sw, st = self.eng.staircase(deg)
            tsuf = np.array([staircase_t_at(sw, st, x, n) for x in ws], dtype=np.int64)
            tj = tsuf if tstar is None else np.minimum(tsuf, tstar[wsa])
            tb = np.minimum(tb, tj)
            k = ws.index(w) if w in strip else None
            tw = int(tj[k]) if k is not None else staircase_t_at(sw, st, w, n)
            s_w = strip.get(w, 1)
            v = s_w * (n - tw)
            if j == 0 and self.p["endpoint_shaping"]:
                b = s_w * (1.0 - min(self.critical(deg, w), 2 * n) / (2.0 * n + 1.0))
                v += b
                bonus = b
            per.append(v)
            if self.p["plastic"] or self.p["grow"]:
                if len(targets) == 1:                    # one rollout: it counts for every width
                    for kk, x in enumerate(ws):
                        self.note_specialist(pol, x, int(tj[kk]), deg, w)
                else:
                    self.note_specialist(pol, w, tw, deg, w)
        total = float(sum(strip[x] * (n - int(tb[kk])) for kk, x in enumerate(ws))) + bonus
        return total, per

    # ------------------------------------------------------------ the readout
    def read_widths(self, must=None, others=None):
        """The widths an ordering is read at for stars of parts (single parts are read at every width at no
        extra cost): the widths of the archive's best 20 points and a few drawn at random, so that every
        width is visited over the rollouts. must: widths the caller needs; with others = k only k of the
        archive's widths are added to them."""
        if self._rw is None or self._rw_age >= 32:
            ws = [int(x) for x in self.ctx.arch.selected()[0]]
            self._rw = ws if ws else [int(x) for x in np.unique(np.linspace(0, te.MAX_TW, 20).astype(int))]
            self._rw_age = 0
        self._rw_age += 1
        out = list(self._rw)
        if others is not None and len(out) > others:
            out = [out[int(i)] for i in self.g.integers(0, len(out), size=others)]
        if self.p["star_extra"] and others is None:
            out += [int(x) for x in self.g.integers(0, self._rw[-1] + 1, size=self.p["star_extra"])]
        if must is not None:
            out += [int(x) for x in must]
        return np.unique(np.asarray(out, dtype=np.int32))

    def bank_x(self, perm, deg, widths=None):
        """Bank an ordering and read its tree decomposition (torso extraction, engine/gbs_engine.c):
        every torso the decomposition holds that beats the archive is written out as an ordering,
        evaluated exactly and banked. Returns the smallest head per width the decomposition holds
        (None without extraction). widths: where stars of parts are read too (default: read_widths)."""
        self.bank_deg(perm, deg)
        if not self.p["extract"]:
            return None
        ws = None
        if self.p["star"]:
            ws = self.read_widths() if widths is None else widths
        cands, tstar = self.dec.torsos(perm, deg, self.dec.arch_best(self.ctx.arch), self.p["extract_max"], ws)
        for q, w, t in cands:
            imp = self.bank(q)[0]
            self.work += 1
            self.extractions += 1
            if imp:
                self.extract_gains += 1
        return tstar

    def roll(self, pol, w, bias=None, record=False, head=None, tgt=None):
        """One rollout, banked with its extracted torsos, read at width w. Returns the head size the
        readout claims for width w (the smallest among the torsos its decomposition holds and its own
        end), its step degrees, its heads for all widths, the ordering, and the head of its own end at
        width w. tgt is the target width the network is shown (default w). The two differ for a
        specialist: on instances with large cliques the clique-quota input makes even the linear
        network depend on the target, so a specialist is always decoded at the target of the rollout
        that made it the specialist, whatever the width it is read at."""
        perm, deg, bad = self.dec.decode(pol, int(w if tgt is None else tgt), bias, self.xbuf if record else None,
                                         head=head)
        self.work += 1
        tstar = self.bank_x(perm, deg, self.read_widths(must=[w], others=4) if self.p["star"] else None)
        sw, st = self.eng.staircase(deg)
        tsuf = staircase_t_at(sw, st, w, self.n)
        tw = tsuf
        if tstar is not None and tstar[w] < tw:
            tw = int(tstar[w])
        return tw, deg, tstar, perm, tsuf

    def verified(self, perm, deg, w, tw, tsuf):
        """The head a rollout really reaches at width w. tw is the readout's claim, tsuf the head of
        the rollout's own end (real whenever the rollout respects the cap). A torso found inside the
        rollout is real once the ordering that puts it at the end has been evaluated: the proposition
        bounds its suffix, but its head can break the cap of 500 although the rollout's did not (on the
        large family 1 to 6 per cent of the claims that beat the end). The plasticity arm verifies the
        reading of the specialist it works on and the rollout it keeps, and the sharing arm what it hands
        on, so the key a round leaves behind is a head that the archive has seen. A candidate network's
        fitness (lin) and the ranking within a round use the claims: verifying every one would cost an
        evaluation per rollout."""
        if tw >= tsuf:
            return int(tw)
        t, q = self.dec.torso_at(perm, deg, w, star=self.p["star"])
        if q is None:
            return int(tsuf)
        imp, d2, sw, st = self.bank(q)
        self.work += 1
        self.verifications += 1
        real = min(int(staircase_t_at(sw, st, w, self.n)) if len(sw) else self.n, int(tsuf))
        if real > tw:
            self.phantoms += 1
        return real

    # --------------------------------------------------------------- specialists
    def note_specialist(self, pol, w, tw, deg, tgt, bias=None, sigma=None):
        """Remember, per width, the network whose own rollout reached the smallest head (at the
        endpoint: no head and the least critical mass), and the target that rollout was decoded at.
        The plasticity arm starts there. The key can be a claim of the readout: the plasticity arm's first
        round on this width verifies it (verified). bias: the thresholds of a restart (arm rest), whose
        network must already be at unit scale."""
        if not (self.p["plastic"] or self.p["grow"]):
            return
        key = (tw, self.critical(deg, w) if tw == 0 else 0)
        cur = self.spec.get(w)
        if cur is not None and not key < cur["key"]:
            return
        if cur is None or key < cur["key"]:
            st = pol.state()
            c = float(np.abs(st["lw"]).max())
            if c > 0:                                    # unit scale: the thresholds' noise is relative to it
                st["lw"] = (st["lw"] / c).astype(np.float32)
                st["leaf"] = (st["leaf"] / c).astype(np.float32)
            self.spec[w] = {"pol": st, "key": key, "bias": None if bias is None else bias.copy(),
                            "sigma": self.p["np_sigma"] if sigma is None else sigma,
                            "rounds": 0, "steps": 0, "tgt": int(tgt)}

    # ------------------------------------------------------------------- start
    def init(self):
        self.g = np.random.default_rng(self.ctx.seed)
        self.crng = te.Rng(self.ctx.seed * 11 + 5)
        self._setup()
        if self.p["gbdt"]:
            self.ctx.log(f"tree learner: {learner_version(self.p['learner'])}")
        self.spec = {}
        self.work = 0.0                                       # rollouts and evaluations done: the bandit's clock
        self.extractions = self.extract_gains = self.shared = 0
        self.verifications = self.phantoms = 0
        if self.p["start"] == "network":
            self._first_rollouts()
        else:
            for perm, deg in seeding.portfolio(self.eng, self.crng, self.g):
                self.bank_x(perm, deg)
        self.S = {"lin": Search(self, "lin", False)}
        if self.p["gbdt"]:
            self.S["tree"] = Search(self, "tree", True)
        self.empty = not len(self.ctx.arch.selected()[0])
        for srch in self.S.values():
            srch.start()
        self.cpu = {a: 0.0 for a in self.arms}                # work spent per arm
        self.rate = {a: [0.0, 0.0] for a in self.arms}       # decayed [hypervolume gained, work]
        self.pulls = {a: 0 for a in self.arms}
        self.gains = {a: 0 for a in self.arms}
        self.polishes = self.polish_gains = 0
        self.np_rounds = self.np_steps = self.np_tree_steps = 0
        self.grow_moves = 0
        self.growth = {}
        self.rest_rate = [[0.0, 0.0] for _ in self.p["rest_rules"]]      # decayed [hypervolume gained, rollouts]

    def _first_rollouts(self, count=16, most=400):
        """A start that the network makes itself: the two classical rules as networks (min-degree and min-fill in
        turn), ties broken by random thresholds. If none of the first `count` rollouts respects the cap of 500,
        more follow with larger and larger noise until one does."""
        rules = (ge.min_degree_policy(self.ns, self.p["depth"]), self.pol_minfill)
        for k in range(most):
            if k >= count and len(self.ctx.arch.selected()[0]):
                break
            noise = 1e-4 if k < count else 0.003 * 2.0 ** min(6, (k - count) // 20)
            perm, deg, bad = self.dec.decode(rules[k % 2], 0, (noise * self.g.random(self.n)).astype(np.float32))
            self.work += 1
            self.bank_x(perm, deg)

    # --------------------------------------------------------------- one step
    def step(self):
        """One pull of one arm. The clock of the bandit is work (rollouts and exact evaluations; a
        local-search move counts as the part of an ordering it re-evaluates, a tree fit as its rows),
        not CPU time: the same seed gives the same run (same machine and libraries), however loaded the
        machine is, and a time budget only decides where it stops. An arm's share of the work is proportional to the hypervolume it gained per
        unit of work over about its last `credit_window` units, with a floor."""
        if self.empty:                           # no ordering within the cap yet: nothing to learn from
            self._first_rollouts(0, 20)
            self.empty = not len(self.ctx.arch.selected()[0])
            if not self.empty:
                for srch in self.S.values():
                    srch.start()
            return
        arm = None
        for a in self.arms:                      # every arm once before any comparison
            if self.rate[a][1] <= 0.0:
                arm = a
                break
        if arm is None:
            r = np.array([max(0.0, self.rate[a][0]) / self.rate[a][1] for a in self.arms])
            tot = r.sum()
            share = np.full(len(self.arms), 1.0 / len(self.arms)) if tot <= 0 else r / tot
            floor = np.array([self.p["lin_share"] if a == "lin" else self.p["min_share"] for a in self.arms])
            share = np.maximum(share, floor)
            # pulls differ in size: the probability of a pull that gives the arm its share of the work
            size = np.array([self.cpu[a] / max(1, self.pulls[a]) for a in self.arms])
            pr = share / np.maximum(size, 1e-9)
            pr = pr / pr.sum()
            arm = self.arms[int(self.g.choice(len(self.arms), p=pr))]
        hv0 = self.ctx.arch.hv()
        w0 = self.work
        if arm == "ls":
            self._polish()
        elif arm == "np":
            self._plastic()
        elif arm == "grow":
            self._grow()
        elif arm == "rest":
            self._restart()
        else:
            self.S[arm].step()
        dw = max(self.work - w0, 1e-3)
        gain = self.ctx.arch.hv() - hv0
        self.cpu[arm] += dw
        self.pulls[arm] += 1
        self.gains[arm] += int(gain)
        # credit over the arm's own recent work: an evolution strategy earns in bursts (when a run
        # converges), and a short memory would starve it between them
        v = self.rate[arm]
        keep = math.exp(-dw / self.p["credit_window"])
        v[0] = keep * v[0] + gain
        v[1] = keep * v[1] + dw

    # ------------------------------------------------------------------ restarts
    def _restart(self):
        """Random thresholds: rollouts of a fixed network, each with fresh noise on every threshold. The
        networks are the two classical rules (min-fill, min-degree) and the learned incumbent; the noise
        levels go from ties only to a tenth of the weight scale. Which rule and level pays depends on the
        graph, so each is an arm of its own small bandit (the learning control rgx runs the classical part
        alone). A rollout that reaches a smaller head than a width's specialist becomes that specialist,
        thresholds included, and the plasticity arm goes on from there."""
        rules, rate = self.p["rest_rules"], self.rest_rate
        idle = [a for a in range(len(rules)) if rate[a][1] <= 0.0]
        if idle:
            a = idle[0]
        else:
            r = np.array([max(0.0, x[0]) / x[1] for x in rate])
            share = np.full(len(rules), 1.0 / len(rules)) if r.sum() <= 0 else r / r.sum()
            share = np.maximum(share, 0.05)
            a = int(self.g.choice(len(rules), p=share / share.sum()))
        rule, noise = rules[a]
        if rule == "learned":
            pol = self.S["lin"].incumbent()
            c = float(np.abs(pol.lw).max())
            if c > 0:
                pol.lw[:] = (pol.lw / c).astype(np.float32)
        else:
            pol = self.pol_minfill if rule == "fill" else ge.min_degree_policy(self.ns, self.p["depth"])
        ws, _ = self.strips()
        hv0 = self.ctx.arch.hv()
        B = int(self.p["rest_batch"])
        for _ in range(B):
            b = (noise * self.g.random(self.n)).astype(np.float32)
            perm, deg, bad = self.dec.decode(pol, 0, b)
            self.work += 1
            tstar = self.bank_x(perm, deg, self.read_widths(must=ws) if self.p["star"] else None)
            if bad >= 0 or not (self.p["plastic"] or self.p["grow"]):
                continue
            sw, st = self.eng.staircase(deg)
            for x in ws:
                t = staircase_t_at(sw, st, x, self.n)
                if tstar is not None:
                    t = min(t, int(tstar[x]))
                self.note_specialist(pol, x, int(t), deg, 0, bias=b, sigma=max(self.p["np_sigma_min"], noise))
        keep = math.exp(-B / self.p["credit_window"])
        rate[a] = [keep * rate[a][0] + (self.ctx.arch.hv() - hv0), keep * rate[a][1] + B]

    # ----------------------------------------------------------------- polishing
    def _polish(self):
        arch = self.ctx.arch
        ws, ts = arch.selected()
        if len(ws) == 0:
            return
        endpoint = len(ws) == 1 or self.g.random() < self.p["p_endpoint"]
        w = int(ws[-1]) if endpoint else int(ws[self.g.integers(len(ws) - 1)])
        perm = arch.get_perm(w)
        if perm is None or self.inc.set(perm) >= 0:
            return
        iters = self.p["ls_iters"]
        if endpoint:
            _, better = te.ls_endpoint(self.eng, self.inc, arch, iters, self.crng, window=self.p["ls_window"])
        else:
            _, _, better = te.ls_target(self.eng, self.inc, arch, w, iters, self.crng, window=self.p["ls_window"])
        self.ctx.evals += iters
        self.work += iters * self.p["ls_window"] / self.n     # a move re-evaluates a window, not the ordering
        self.polishes += 1
        if better > 0:
            self.polish_gains += 1
            if self.p["extract"]:
                perm2, deg2 = self.inc.get()
                self.bank_x(perm2, deg2)

    # ------------------------------------------------------ intrinsic plasticity
    def _np_roll(self, pol, w, bias, endpoint, record=False, tgt=None, verify=False):
        """(key, evidence) of one rollout at width w; the key is the readout's claim unless verify."""
        tw, deg, _, perm, tsuf = self.roll(pol, w, bias, record, tgt=tgt)
        if verify:
            tw = self.verified(perm, deg, w, tw, tsuf)
        return (tw, self.critical(deg, w) if (endpoint and tw == 0) else 0), (perm, deg, tsuf, tw)

    def _plastic(self):
        """One round of node perturbation on the specialist of one target width."""
        p = self.p
        ws, strip = self.strips()
        cand = [w for w in ws if w in self.spec]
        if not cand:
            return
        if ws[-1] in self.spec and (len(cand) == 1 or self.g.random() < p["np_p_endpoint"]):
            w = ws[-1]
        else:
            inner = [x for x in cand if x != ws[-1]] or cand
            w = int(inner[self.g.integers(len(inner))])
        endpoint = w == ws[-1]
        sp = self.spec[w]
        pol = ge.Policy.from_state(sp["pol"])
        n, B, sigma = self.n, p["np_batch"], sp["sigma"]
        bias0 = sp["bias"] if sp["bias"] is not None else np.zeros(n, dtype=np.float32)
        tgt = sp.get("tgt", w)
        ref, _ = self._np_roll(pol, w, sp["bias"], endpoint, tgt=tgt, verify=True)
        if self.sees_target and tgt != w:
            # where the network sees the target there are two readings of a specialist: decoded at the
            # target of the rollout that made it the specialist, or at its own width. The round works
            # on whichever is better now (its own width on a tie)
            ref_w, _ = self._np_roll(pol, w, sp["bias"], endpoint, tgt=w, verify=True)
            if ref_w <= ref:
                ref, tgt = ref_w, int(w)
                sp["tgt"] = tgt
        sp["key"] = ref                                        # the specialist's own reading, verified
        half = self.g.normal(0.0, sigma, size=(B // 2, n)).astype(np.float32)
        xi = np.concatenate([half, -half])                       # mirrored sampling
        keys, evs, xs = [], [], []
        use_tree = p["gbdt"] and pol.ntrees < p["np_trees"] + sp.get("base_trees", pol.ntrees)
        sp.setdefault("base_trees", pol.ntrees)
        for b in range(len(xi)):
            k, ev = self._np_roll(pol, w, bias0 + xi[b], endpoint, record=use_tree, tgt=tgt)
            keys.append(k)
            evs.append(ev)
            if use_tree:
                xs.append(self.xbuf.copy())
        # utilities: centred ranks of (head, critical mass), smaller is better
        order = np.array([-(k[0] * (4 * n + 1) + k[1]) for k in keys], dtype=np.float64)
        util = centred_ranks(order)
        sp["rounds"] += 1
        self.np_rounds += 1
        best_key, best, best_ev = ref, None, None                 # best = ("bias", array) or ("tree", policy)
        b_star = min(range(len(keys)), key=lambda b: keys[b])
        if keys[b_star] < best_key:
            best_key, best, best_ev = keys[b_star], ("bias", (bias0 + xi[b_star]).astype(np.float32)), evs[b_star]
        evs = None
        if not np.any(util != 0.0):
            self._np_done(w, sp, best, best_key, ref, best_ev, endpoint)
            return
        # (b) thresholds: the reward-weighted noise
        gvec = (util[:, None] * xi).sum(0) / (len(xi) * sigma)
        m = float(np.abs(gvec).max())
        if m > 0:
            gvec = gvec / m
            for eta in (0.5, 1.0, 2.0, 4.0):
                cand_bias = (bias0 + eta * sigma * gvec).astype(np.float32)
                k, ev = self._np_roll(pol, w, cand_bias, endpoint, tgt=tgt)
                if k < best_key:
                    best_key, best, best_ev = k, ("bias", cand_bias), ev
        # (a) a tree fitted to reward x noise over the firing states: a functional gradient
        if use_tree:
            rows_X = [xs[b] for b in range(len(xi)) if util[b] != 0.0]
            rows_y = [util[b] * xi[b] / sigma for b in range(len(xi)) if util[b] != 0.0]
            X = np.vstack(rows_X)
            y = np.concatenate(rows_y).astype(np.float64)
            if len(self.mask_idx):
                X[:, self.mask_idx] = 0.0
            tree = self.fit_tree(X, y, max(50, len(y) // 200))
            if tree is not None:
                feat, thr, leaf = tree
                for eta in (0.25, 0.5, 1.0, 2.0, 4.0):
                    cand_pol = pol.copy()
                    cand_pol.add_tree(feat, thr, leaf * (eta * sigma))
                    k, ev = self._np_roll(cand_pol, w, sp["bias"], endpoint, tgt=tgt)
                    if k < best_key:
                        best_key, best, best_ev = k, ("tree", cand_pol), ev
        self._np_done(w, sp, best, best_key, ref, best_ev, endpoint)

    def _np_done(self, w, sp, best, best_key, ref, best_ev=None, endpoint=False):
        if best is not None and best_ev is not None:            # the winner's claim is verified before it is kept
            perm_b, deg_b, tsuf_b, tw_b = best_ev
            real = self.verified(perm_b, deg_b, w, tw_b, tsuf_b)
            if real != tw_b:
                best_key = (real, self.critical(deg_b, w) if (endpoint and real == 0) else 0)
                if not best_key < ref:
                    best = None
        if best is None:
            sp["sigma"] = max(self.p["np_sigma_min"], sp["sigma"] * 0.95)
            return
        if best[0] == "bias":
            sp["bias"] = best[1]
        else:
            sp["pol"] = best[1].state()
            self.np_tree_steps += 1
        sp["key"] = best_key
        sp["steps"] += 1
        sp["sigma"] = min(0.5, sp["sigma"] * 1.1)
        self.np_steps += 1
        if self.p["extract"] and self.p["share"]:
            self._share(w, sp)

    def _share(self, w, sp):
        """A specialist that just improved is read at every other selected width: where its
        decomposition holds a smaller head than that width's own specialist reaches, it becomes that
        width's specialist too (heads of neighbouring widths are nearly nested, so what was learned
        for one width is a start for the next)."""
        ws, _ = self.strips()
        tgt = int(sp.get("tgt", w))
        perm, deg, bad = self.dec.decode(ge.Policy.from_state(sp["pol"]), tgt, sp["bias"])
        self.work += 1
        tstar = self.bank_x(perm, deg, self.read_widths(must=ws) if self.p["star"] else None)
        if bad >= 0 or tstar is None:
            return
        sw, st = self.eng.staircase(deg)
        for x in ws[:-1]:
            if x == w:
                continue
            tsuf = staircase_t_at(sw, st, x, self.n)
            key = (min(int(tstar[x]), tsuf), 0)
            cur = self.spec.get(x)
            if cur is not None and not key < cur["key"]:
                continue
            key = (self.verified(perm, deg, x, key[0], tsuf), 0)
            if cur is None or key < cur["key"]:
                self.spec[x] = {"pol": sp["pol"], "key": key, "bias": None if sp["bias"] is None else sp["bias"].copy(),
                                "sigma": sp["sigma"], "rounds": 0, "steps": 0, "tgt": tgt}
                self.shared += 1

    # ------------------------------------------------------- set-space growth
    def _t_of(self, pol, w, bias=None, head=None, tgt=None):
        """Head size at width w of one rollout (n if it breaks the cap); the rollout is banked. tgt:
        the target the network is shown (default w; a specialist keeps its own, see roll)."""
        perm, deg, bad = self.dec.decode(pol, int(w if tgt is None else tgt), bias, head=head)
        self.work += 1
        if bad >= 0:
            return self.n, perm
        self.bank_x(perm, deg)
        sw, st = self.eng.staircase(deg)
        return staircase_t_at(sw, st, w, self.n), perm

    def _grow_start(self, w):
        """Where growth starts for width w: the smallest head among (a) the specialist's own rollout,
        (b) the archive's elite head with the rest ordered again by the specialist or (c) by the
        min-fill network, (d) the min-fill network's own rollout. The decoder that produced it is
        the one that orders the rest during growth."""
        options = []
        sp = self.spec.get(w)
        stgt = int(sp.get("tgt", w)) if sp is not None else int(w)
        if sp is not None:
            options.append((ge.Policy.from_state(sp["pol"]), sp["bias"], None, stgt))
        options.append((self.pol_minfill, None, None, int(w)))
        elite = self.ctx.arch.get_perm(w)
        if elite is not None:
            ehead = np.asarray(elite[: int(self.ctx.arch.best_t(w))], dtype=np.int32)
            if sp is not None:
                options.append((ge.Policy.from_state(sp["pol"]), sp["bias"], ehead, stgt))
            options.append((self.pol_minfill, None, ehead, int(w)))
        best = None
        for pol, bias, head, tgt in options:
            t, perm = self._t_of(pol, w, bias, head, tgt)
            if t < self.n and (best is None or t < best[0]):
                best = (t, pol, bias, perm, tgt)
        if best is None:
            return None
        t, pol, bias, perm, tgt = best
        return {"pol": pol.state(), "bias": bias, "head": np.asarray(perm[:t], dtype=np.int32), "queue": None,
                "done_t": None, "tgt": tgt}

    def _grow(self):
        """Grow the torso of one target width in set space. The head of a rollout (its first t
        vertices) can be eliminated in any order with the same result for the rest, so the front is
        a set problem per width: the largest vertex set whose torso can still be eliminated at
        width <= w. A move takes one vertex out of the head and lets the network order the larger
        rest again; it is kept when no step of that rest exceeds w, and the head is then one vertex
        shorter. Candidates with the fewest neighbours in the torso are tried first. (The move and
        its order-independence are those of torso deletion in the author's earlier work, where the
        rest was re-eliminated by min-fill; here the learned network does it.)"""
        p = self.p
        arch = self.ctx.arch
        ws, strip = self.strips()
        n = self.n
        cand = []
        for w in ws[:-1]:
            gr = self.growth.get(w)
            if gr is None or gr["done_t"] is None or int(arch.best_t(w)) < gr["done_t"]:
                cand.append(w)                           # not grown yet, or somebody found a smaller head since
        if not cand:
            return
        w = int(cand[self.g.integers(len(cand))])
        gr = self.growth.get(w)
        if gr is None or (gr["done_t"] is not None and int(arch.best_t(w)) < gr["done_t"]):
            gr = self._grow_start(w)
            if gr is None:
                self.growth[w] = {"pol": None, "bias": None, "head": None, "queue": None, "done_t": -1}
                return
            self.growth[w] = gr
        if self._nbrs is None:
            self._nbrs = [np.asarray(self.eng.neighbours(v), dtype=np.int64) for v in range(n)]
        head = gr["head"]
        t = len(head)
        if t == 0:
            gr["done_t"] = 0
            return
        pol = ge.Policy.from_state(gr["pol"])
        if gr["queue"] is None:                          # fewest torso neighbours first, ties at random
            in_torso = np.ones(n, dtype=bool)
            in_torso[head] = False
            cnt = np.array([int(in_torso[self._nbrs[v]].sum()) for v in head], dtype=np.float64)
            gr["queue"] = [int(x) for x in head[np.argsort(cnt + self.g.random(t) * 0.5, kind="stable")]]
        tries = 0
        while gr["queue"] and tries < p["grow_tries"]:
            v = gr["queue"].pop(0)
            tries += 1
            t2, perm = self._t_of(pol, w, gr["bias"], head[head != v], gr.get("tgt", w))
            if t2 < t:
                gr["head"] = np.asarray(perm[:t2], dtype=np.int32)
                gr["queue"] = None
                self.grow_moves += 1
                return
        if not gr["queue"]:
            gr["done_t"] = t                             # a full pass without a move

    # ------------------------------------------------------------- checkpoints
    def get_state(self):
        return {"g": np_rng_state(self.g), "crng": self.crng.state, "work": self.work,
                "S": {k: s.get_state() for k, s in self.S.items()}, "spec": self.spec,
                "cpu": dict(self.cpu), "rate": {a: list(v) for a, v in self.rate.items()},
                "pulls": dict(self.pulls), "gains": dict(self.gains), "polishes": self.polishes,
                "polish_gains": self.polish_gains, "np_rounds": self.np_rounds, "np_steps": self.np_steps,
                "np_tree_steps": self.np_tree_steps, "grow_moves": self.grow_moves, "growth": self.growth,
                "extractions": self.extractions, "extract_gains": self.extract_gains, "shared": self.shared,
                "verifications": self.verifications, "phantoms": self.phantoms,
                "rest_rate": [list(x) for x in self.rest_rate], "rw": self._rw, "rw_age": self._rw_age}

    def set_state(self, d):
        self.g = np_rng_from_state(d["g"])
        self.crng = te.Rng(0)
        self.crng.state = d["crng"]
        self._setup()
        self.spec = d["spec"]
        self.S = {}
        for k, st in d["S"].items():
            s = Search(self, k, k == "tree")
            s.set_state(st)
            self.S[k] = s
        self.cpu = dict(d["cpu"])
        self.work = float(d.get("work", 0.0))
        self.rate = {a: list(v) for a, v in d["rate"].items()}
        self.pulls = dict(d["pulls"])
        self.gains = dict(d["gains"])
        for k in ("polishes", "polish_gains", "np_rounds", "np_steps", "np_tree_steps"):
            setattr(self, k, d[k])
        self.grow_moves = d.get("grow_moves", 0)
        self.growth = d.get("growth", {})
        self.extractions = d.get("extractions", 0)
        self.extract_gains = d.get("extract_gains", 0)
        self.shared = d.get("shared", 0)
        self.verifications = d.get("verifications", 0)
        self.phantoms = d.get("phantoms", 0)
        self.rest_rate = [list(x) for x in d.get("rest_rate", [[0.0, 0.0] for _ in self.p["rest_rules"]])]
        self._rw, self._rw_age = d.get("rw"), int(d.get("rw_age", 0))
        self.empty = not len(self.ctx.arch.selected()[0])

    def extra_status(self):
        tot = max(1e-9, sum(self.cpu.values()))
        out = {"cpu_share": {a: round(v / tot, 3) for a, v in self.cpu.items()}, "work": round(self.work),
               "gain": dict(self.gains), "pulls": dict(self.pulls),
               "polish_gains": self.polish_gains, "np_rounds": self.np_rounds, "np_steps": self.np_steps,
               "np_tree_steps": self.np_tree_steps, "grow_moves": self.grow_moves, "specialists": len(self.spec),
               "extractions": self.extractions, "extract_gains": self.extract_gains, "shared": self.shared,
               "verifications": self.verifications, "phantoms": self.phantoms}
        for k, s in self.S.items():
            out[k] = {"generations": s.gen, "restarts": s.restarts, "sigma": s.es.sigma, "trees": s.struct.ntrees,
                      "trees_added": s.trees_added, "trees_stepped": s.trees_stepped}
        return out
