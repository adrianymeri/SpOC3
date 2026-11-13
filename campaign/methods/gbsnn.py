"""
gbsnn.py -- GBS: a gradient-boosted spiking elimination network.

The network (engine/gbs_engine.c). One neuron per vertex. A neuron's membrane
potential is a function of its dendritic inputs: static ones (degree, core
number, twin-class size, clique size, eight spectral coordinates), live ones
(current degree, its excess over the target width, share of neighbours
eliminated, fill gained, the times of the first and of the last spike it
received, share of its twin class alive, clique quota deficit, a bound on the
fill its own elimination would create, and the share of its neighbours outside
the clique left by the last spike) and two global signals (progress, target
width). The potential is a linear term plus, where they have been learned,
boosted regression trees, plus the neuron's threshold offset. The neuron with
the highest potential fires; its vertex is eliminated, its neighbours receive
the spike and become pairwise connected (the fill-in). The decoder is
event-driven and exact: only neurons that received a spike are updated, a
tree is re-evaluated only when one of its inputs crosses one of its
thresholds, and the next neuron to fire is read from a priority queue.

Learning. Four mechanisms work on the same network and the same archive, and a
bandit gives each the CPU time it earns (the hypervolume it gained per CPU
second over about its last minute of work; each keeps a small floor):

  lin    Weight perturbation. A separable CMA-ES tunes the synaptic weights of
         the linear network (22 numbers). A candidate is decoded at four
         target widths (the archive's endpoint always, three interior widths
         stratified) and earns, per target w, strip_w * (n - t_w): the
         hypervolume of the strip the score keeps (NE-1's fitness). At the
         endpoint a rollout that keeps the width earns up to one more unit for
         having fewer steps at the top widths, the direction in which the next
         smaller width lies. BIPOP-style restarts.

  tree   Gradient boosting of the potential. The same evolution strategy on a
         network that grows regression trees: every rollout reports the inputs
         each neuron had when it fired; rows are labelled with the rollout's
         centred rank among its generation; a tree fitted to that table
         (LightGBM by default) is added with the step a line search finds on
         the true objective, and its leaves join the search space.

  np     Intrinsic plasticity by node perturbation, one target width at a
         time, on the best network found so far for that width (its
         specialist). Every neuron's threshold is perturbed with independent
         noise (mirrored pairs); the rollouts are ranked by their outcome.
         From the same rollouts: (a) a regression tree fitted to rank x noise
         over the firing states -- a functional gradient of the outcome with
         respect to the potential -- is added with a line-searched step, and
         (b) the rank-weighted noise itself is a step on the thresholds. The
         better of the candidates is kept if it beats the specialist.

  ls     Polishing (support). The archive's elite orderings are improved by
         the engine's targeted local searches (the ones EA-1 and EA-2 use).

Every rollout of every arm is banked in the shared archive and the submission
is the archive's exact best 20 points, as for every other method. Start: the
min-degree network (potential = -current degree) and the same structure-aware
starting portfolio as EA-1, EA-2, NE-1 and NE-2.

Ablations (params): gbdt=False removes the tree arm and the tree step of the
plasticity arm; plastic=False removes the plasticity arm; polish=False the
local searches; mask=[...] hides dendritic inputs (their weights stay 0 and no
tree may split on them); learner="random" replaces the boosting learner's
split search by random splits; learner="xgboost" uses XGBoost.
"""

from __future__ import annotations

import math
import time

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


class Search:
    """One evolution strategy over one network (linear, or linear + boosted trees)."""

    def __init__(self, owner, name, gbdt):
        self.o = owner
        self.name = name
        self.gbdt = gbdt
        p = owner.p
        self.struct = ge.min_degree_policy(owner.ns, p["depth"])
        self.lam_mult = 1
        self.lam0 = 4 + int(3 * math.log(self.struct.dim))
        self.lam = self.lam0
        self.regime = "global"
        self.es = SepCMAES(self.struct.dim, p["sigma0"], owner.g, mean=self.struct.get_vector(), lam=self.lam)
        self.best_struct = self.struct.state()
        self.best_theta = self.struct.get_vector()
        self.run_best_theta = None
        self.best_fit = math.inf
        self.gen = self.restarts = self.stall = self.n_global = 0
        self.spent = {"local": 0, "global": 0}
        self.boosts = self.trees_added = self.trees_stepped = self.pruned = 0
        self.cpu_boost = 0.0
        self.cpu_es = 0.0
        self.rows_X, self.rows_y, self.n_rows = [], [], 0

    # ------------------------------------------------------------------ helpers
    def pol(self, vec):
        pol = self.struct.with_vector(vec)
        if len(self.o.mask_idx):
            pol.lw[self.o.mask_idx] = 0.0
        return pol

    def incumbent(self):
        pol = ge.Policy.from_state(self.best_struct).with_vector(self.best_theta)
        if len(self.o.mask_idx):
            pol.lw[self.o.mask_idx] = 0.0
        return pol

    def fitness(self, pol, targets, strip):
        return -sum(self.o.value(pol, w, strip, endpoint=(j == 0)) for j, w in enumerate(targets)) / (self.o.n ** 2)

    # ---------------------------------------------------------------- one step
    def step(self):
        """One generation, or one boosting round when a table is ready."""
        o, p = self.o, self.o.p
        if (self.gbdt and self.n_rows >= p["min_rows"]
                and self.cpu_boost <= p["boost_share"] * (self.cpu_boost + self.cpu_es)):
            t0 = time.process_time()
            self.boost()
            self.cpu_boost += time.process_time() - t0
            return
        t0 = time.process_time()
        targets, strip = o.targets()
        if not targets:
            return
        pop = self.es.ask()
        vals = np.zeros((len(pop), len(targets)))
        take = min(p["rows_per_rollout"], o.n)
        picked = []
        for i, th in enumerate(pop):
            pol = self.pol(th)
            for j, w in enumerate(targets):
                vals[i, j] = o.value(pol, w, strip, record=self.gbdt, endpoint=(j == 0))
                if self.gbdt:
                    rows = o.g.choice(o.n, size=take, replace=False)
                    picked.append((i, j, o.xbuf[rows].copy()))
        fits = -vals.sum(1) / (o.n * o.n)
        self.es.tell(fits)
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
        self.cpu_es += time.process_time() - t0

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
        Local: around the incumbent, default population, sigma0 * 10^(-2U). Global: from the
        min-degree network without trees, sigma0, population doubled each time."""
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
            mean = self.best_theta.copy()
        else:
            self.regime = "global"
            self.n_global += 1
            self.lam_mult = 2 ** min(self.n_global, p["max_doublings"])
            self.struct = ge.min_degree_policy(o.ns, p["depth"])
            sigma = p["sigma0"]
            mean = self.struct.get_vector() + o.g.normal(0.0, p["sigma0"], self.struct.dim)
        self.lam0 = 4 + int(3 * math.log(self.struct.dim))
        self.lam = self.lam0 * self.lam_mult
        self.es = SepCMAES(self.struct.dim, sigma, o.g, mean=mean, lam=self.lam)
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
            leaves = np.asarray(self.es.mean[o.nl:]).reshape(-1, nleaf)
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

        self.lam0 = 4 + int(3 * math.log(self.struct.dim))
        self.lam = self.lam0 * self.lam_mult
        es = SepCMAES(self.struct.dim, old.sigma, self.o.g, mean=ext(old.mean, leaf), lam=self.lam)
        es.C = ext(old.C, np.full(k, max(1e-12, (init_std / max(old.sigma, 1e-12)) ** 2)))
        es.ps = ext(old.ps, np.zeros(k))
        es.pc = ext(old.pc, np.zeros(k))
        self.es = es
        if self.run_best_theta is not None:
            self.run_best_theta = ext(self.run_best_theta, np.zeros(k))

    def prune(self, k):
        nleaf = 1 << self.o.p["depth"]
        keep = np.ones(self.struct.dim, dtype=bool)
        keep[self.o.nl + k * nleaf: self.o.nl + (k + 1) * nleaf] = False
        old = self.es
        self.struct.drop_tree(k)
        self.lam0 = 4 + int(3 * math.log(self.struct.dim))
        self.lam = self.lam0 * self.lam_mult
        es = SepCMAES(self.struct.dim, old.sigma, self.o.g, mean=old.mean[keep], lam=self.lam)
        es.C, es.ps, es.pc = old.C[keep], old.ps[keep], old.pc[keep]
        self.es = es
        if self.run_best_theta is not None:
            self.run_best_theta = self.run_best_theta[keep]
        self.pruned += 1

    # ------------------------------------------------------------- checkpoints
    def get_state(self):
        return {"es": self.es.get_state(), "struct": self.struct.state(), "best_struct": self.best_struct,
                "best_theta": self.best_theta, "run_best_theta": self.run_best_theta, "best_fit": self.best_fit,
                "gen": self.gen, "restarts": self.restarts, "stall": self.stall, "lam": self.lam,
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
        self.es = SepCMAES(self.struct.dim, o.p["sigma0"], o.g, mean=d["es"]["mean"], lam=self.lam)
        self.es.set_state(d["es"])
        self.best_theta = np.asarray(d["best_theta"], dtype=np.float64)
        rb = d["run_best_theta"]
        self.run_best_theta = None if rb is None else np.asarray(rb, dtype=np.float64)
        self.best_fit = d["best_fit"]
        for k in ("gen", "restarts", "stall", "regime", "n_global", "boosts", "trees_added", "trees_stepped",
                  "pruned", "cpu_boost", "cpu_es"):
            setattr(self, k, d[k])
        self.spent = dict(d["spent"])
        self.rows_X = [] if d["rows_X"] is None else [np.asarray(d["rows_X"], dtype=np.float32)]
        self.rows_y = [] if d["rows_y"] is None else [np.asarray(d["rows_y"], dtype=np.float32)]
        self.n_rows = sum(len(x) for x in self.rows_X)


class GBS(Method):
    name = "gbs"
    defaults = {"sigma0": 0.3, "targets": 4, "n_spectral": 8, "depth": 3, "max_trees": 24,
                "stall_generations": 150, "max_doublings": 4,
                "gbdt": True, "learner": "lightgbm", "boost_share": 0.15, "line_search": [0.5, 2.0, 8.0],
                "rows_per_rollout": 160, "min_rows": 40000, "feature_fraction": 0.8,
                "polish": True, "ls_iters": 400, "ls_window": 24, "p_endpoint": 0.4,
                "plastic": True, "np_batch": 24, "np_sigma": 0.1, "np_trees": 6, "np_p_endpoint": 0.2,
                "endpoint_shaping": True, "min_share": 0.05, "credit_window": 60.0, "mask": []}

    # ------------------------------------------------------------------ setup
    def _setup(self):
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
        self.nl = self.ns + ge.NLIVE
        self.nf = self.dec.nf
        self.inc = te.Inc(self.eng, 32)
        self.xbuf = np.zeros((self.n, self.nf), dtype=np.float32)
        idx = []
        for name in self.p["mask"]:
            if name == "spectral":
                idx += list(range(4, self.ns))
            elif name in ge.LIVE_NAMES:
                idx.append(self.ns + ge.LIVE_NAMES.index(name))
            else:
                raise ValueError(f"unknown input {name!r}; known: spectral, {', '.join(ge.LIVE_NAMES)}")
        self.mask_idx = np.array(sorted(set(idx)), dtype=np.int64)
        self.arms = ["lin"] + (["tree"] if self.p["gbdt"] else []) + (["ls"] if self.p["polish"] else []) \
            + (["np"] if self.p["plastic"] else [])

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

    def value(self, pol, w, strip, record=False, endpoint=False, bias=None):
        """Hypervolume the rollout earns on target w's strip (larger is better). At the endpoint a
        rollout that keeps the width also earns up to one unit for having fewer steps at the top
        widths: the direction in which the next smaller width lies."""
        perm, deg, bad = self.dec.decode(pol, int(w), bias, self.xbuf if record else None)
        self.bank_deg(perm, deg)
        sw, st = self.eng.staircase(deg)
        tw = staircase_t_at(sw, st, w, self.n)
        s = strip.get(w, 1)
        v = s * (self.n - tw)
        self.note_specialist(pol, w, tw, deg)
        if endpoint and self.p["endpoint_shaping"]:
            v += s * (1.0 - min(self.critical(deg, w), 2 * self.n) / (2.0 * self.n + 1.0))
        return v

    # --------------------------------------------------------------- specialists
    def note_specialist(self, pol, w, tw, deg):
        """Remember, per target width, the network whose own rollout reached the smallest head
        (at the endpoint: no head and the least critical mass). The plasticity arm starts there."""
        if not self.p["plastic"]:
            return
        key = (tw, self.critical(deg, w) if tw == 0 else 0)
        cur = self.spec.get(w)
        if cur is None or key < cur["key"]:
            self.spec[w] = {"pol": pol.state(), "key": key, "bias": None, "sigma": self.p["np_sigma"],
                            "rounds": 0, "steps": 0}

    # ------------------------------------------------------------------- start
    def init(self):
        self.g = np.random.default_rng(self.ctx.seed)
        self.crng = te.Rng(self.ctx.seed * 11 + 5)
        self._setup()
        if self.p["gbdt"]:
            self.ctx.log(f"tree learner: {learner_version(self.p['learner'])}")
        self.spec = {}
        for perm, deg in seeding.portfolio(self.eng, self.crng, self.g):
            self.bank_deg(perm, deg)
        self.S = {"lin": Search(self, "lin", False)}
        if self.p["gbdt"]:
            self.S["tree"] = Search(self, "tree", True)
        self.cpu = {a: 0.0 for a in self.arms}
        self.rate = {a: [0.0, 0.0] for a in self.arms}       # decayed [hypervolume gained, CPU seconds]
        self.pulls = {a: 0 for a in self.arms}
        self.gains = {a: 0 for a in self.arms}
        self.polishes = self.polish_gains = 0
        self.np_rounds = self.np_steps = self.np_tree_steps = 0

    # --------------------------------------------------------------- one step
    def step(self):
        arm = None
        for a in self.arms:                      # every arm once before any comparison
            if self.rate[a][1] <= 0.0:
                arm = a
                break
        if arm is None:
            r = np.array([max(0.0, self.rate[a][0]) / self.rate[a][1] for a in self.arms])
            tot = r.sum()
            pr = np.full(len(self.arms), 1.0 / len(self.arms)) if tot <= 0 else r / tot
            pr = np.maximum(pr, self.p["min_share"])
            pr = pr / pr.sum()
            arm = self.arms[int(self.g.choice(len(self.arms), p=pr))]
        hv0 = self.ctx.arch.hv()
        t0 = time.process_time()
        if arm == "ls":
            self._polish()
        elif arm == "np":
            self._plastic()
        else:
            self.S[arm].step()
        dt = max(time.process_time() - t0, 1e-6)
        gain = self.ctx.arch.hv() - hv0
        self.cpu[arm] += dt
        self.pulls[arm] += 1
        self.gains[arm] += int(gain)
        # credit over the arm's own last minute or so of CPU time: an evolution strategy earns in
        # bursts (when a run converges), and a short memory would starve it between them
        v = self.rate[arm]
        keep = math.exp(-dt / self.p["credit_window"])
        v[0] = keep * v[0] + gain
        v[1] = keep * v[1] + dt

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
        self.polishes += 1
        if better > 0:
            self.polish_gains += 1

    # ------------------------------------------------------ intrinsic plasticity
    def _np_roll(self, pol, w, bias, endpoint, record=False):
        perm, deg, bad = self.dec.decode(pol, int(w), bias, self.xbuf if record else None)
        self.bank_deg(perm, deg)
        sw, st = self.eng.staircase(deg)
        tw = staircase_t_at(sw, st, w, self.n)
        return (tw, self.critical(deg, w) if (endpoint and tw == 0) else 0)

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
        ref = self._np_roll(pol, w, sp["bias"], endpoint)
        if ref < sp["key"]:
            sp["key"] = ref
        half = self.g.normal(0.0, sigma, size=(B // 2, n)).astype(np.float32)
        xi = np.concatenate([half, -half])                       # mirrored sampling
        keys, xs = [], []
        use_tree = p["gbdt"] and pol.ntrees < p["np_trees"] + sp.get("base_trees", pol.ntrees)
        sp.setdefault("base_trees", pol.ntrees)
        for b in range(len(xi)):
            keys.append(self._np_roll(pol, w, bias0 + xi[b], endpoint, record=use_tree))
            if use_tree:
                xs.append(self.xbuf.copy())
        # utilities: centred ranks of (head, critical mass), smaller is better
        order = np.array([-(k[0] * (4 * n + 1) + k[1]) for k in keys], dtype=np.float64)
        util = centred_ranks(order)
        sp["rounds"] += 1
        self.np_rounds += 1
        best_key, best = ref, None                                # best = ("bias", array) or ("tree", policy)
        b_star = min(range(len(keys)), key=lambda b: keys[b])
        if keys[b_star] < best_key:
            best_key, best = keys[b_star], ("bias", (bias0 + xi[b_star]).astype(np.float32))
        if not np.any(util != 0.0):
            self._np_done(sp, best, best_key, ref)
            return
        # (b) thresholds: the reward-weighted noise
        gvec = (util[:, None] * xi).sum(0) / (len(xi) * sigma)
        m = float(np.abs(gvec).max())
        if m > 0:
            gvec = gvec / m
            for eta in (0.5, 1.0, 2.0, 4.0):
                cand_bias = (bias0 + eta * sigma * gvec).astype(np.float32)
                k = self._np_roll(pol, w, cand_bias, endpoint)
                if k < best_key:
                    best_key, best = k, ("bias", cand_bias)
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
                    k = self._np_roll(cand_pol, w, sp["bias"], endpoint)
                    if k < best_key:
                        best_key, best = k, ("tree", cand_pol)
        self._np_done(sp, best, best_key, ref)

    def _np_done(self, sp, best, best_key, ref):
        if best is None:
            sp["sigma"] = max(0.02, sp["sigma"] * 0.95)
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

    # ------------------------------------------------------------- checkpoints
    def get_state(self):
        return {"g": np_rng_state(self.g), "crng": self.crng.state,
                "S": {k: s.get_state() for k, s in self.S.items()}, "spec": self.spec,
                "cpu": dict(self.cpu), "rate": {a: list(v) for a, v in self.rate.items()},
                "pulls": dict(self.pulls), "gains": dict(self.gains), "polishes": self.polishes,
                "polish_gains": self.polish_gains, "np_rounds": self.np_rounds, "np_steps": self.np_steps,
                "np_tree_steps": self.np_tree_steps}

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
        self.rate = {a: list(v) for a, v in d["rate"].items()}
        self.pulls = dict(d["pulls"])
        self.gains = dict(d["gains"])
        for k in ("polishes", "polish_gains", "np_rounds", "np_steps", "np_tree_steps"):
            setattr(self, k, d[k])

    def extra_status(self):
        tot = max(1e-9, sum(self.cpu.values()))
        out = {"cpu_share": {a: round(v / tot, 3) for a, v in self.cpu.items()},
               "gain": dict(self.gains), "pulls": dict(self.pulls),
               "polish_gains": self.polish_gains, "np_rounds": self.np_rounds, "np_steps": self.np_steps,
               "np_tree_steps": self.np_tree_steps, "specialists": len(self.spec)}
        for k, s in self.S.items():
            out[k] = {"generations": s.gen, "restarts": s.restarts, "sigma": s.es.sigma, "trees": s.struct.ntrees,
                      "trees_added": s.trees_added, "trees_stepped": s.trees_stepped}
        return out
