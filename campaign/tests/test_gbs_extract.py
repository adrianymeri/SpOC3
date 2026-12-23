#!/usr/bin/env python3
"""
test_gbs_extract.py -- torso extraction (engine/gbs_engine.c: te_gbs_etree, te_gbs_torsos) and the
determinism of a GBS run.

For orderings of several kinds (rollouts of random networks, min-degree, random permutations) on
instances of the three families:

  1. the elimination tree equals an independent one: the parent of v is the first-eliminated of the
     vertices reachable from v through vertices eliminated before v (checked on a sample of vertices),
     and the number of those vertices is v's step degree;
  2. the head size per width (tstar) equals a plain dynamic program over that tree, written here;
  3. every ordering the extraction writes out is a permutation and, evaluated by the campaign engine,
     reaches the width it claims with the head it claims (or a smaller one);
  4. the same holds under esa_eval.py, the port of ESA's evaluator (a sample);
  5. on a connected graph the extraction never does worse than reading the ordering at its end;
  3b. the ordering behind one claim (te_gbs_torso_at) has the claimed head and reaches the claimed width;
  6. a rollout with a forced head (the growth arm's move) begins with exactly that head, in order, and
     its step degrees are the engine's;
  7. exhaustively, on small random graphs (6 to 8 vertices, connected or not): the exact front is the
     best head per width over ALL orderings read at their end, which is how the score reads them. For
     every ordering and every width the extraction never claims a head smaller than that optimum
     (it cannot invent a torso), on a connected graph never a larger one than the ordering's own end,
     and every ordering it writes out reaches the width and the head it claims.

Then, for one small instance: two runs of the method with the same seed for the same number of steps
end in the same archive and the same state; a run that is checkpointed and restored in the middle ends
in the same archive as one that is not.

    python3 campaign/tests/test_gbs_extract.py [instances ...]
"""
import os, pickle, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import numpy as np
import torso_engine as te, structure, gbs_engine as ge
from common import Context, staircase_t_at

DATA = os.path.join(ROOT, "data")
MAXW = te.MAX_TW


def reach_up(nbrs, pos, v):
    """Vertices eliminated after v that are reachable from v through vertices eliminated before v:
    v's neighbours at its elimination."""
    pv = pos[v]
    seen = {v}
    stack = [v]
    out = []
    while stack:
        x = stack.pop()
        for u in nbrs[x]:
            u = int(u)
            if u in seen:
                continue
            seen.add(u)
            if pos[u] > pv:
                out.append(u)
            else:
                stack.append(u)
    return out


def ref_front(n, perm, deg, parent, widths):
    """Largest |T'| + deg(top) over connected subtrees of nodes with step degree <= w, per width."""
    dv = np.empty(n, dtype=np.int64)
    dv[perm] = deg
    out = {}
    best_so_far = {}
    for w in widths:
        good = dv <= w
        f = np.zeros(n, dtype=np.int64)
        for v in perm:
            v = int(v)
            if good[v]:
                f[v] += 1
                p = parent[v]
                if p >= 0 and good[p]:
                    f[p] += f[v]
        val = np.where(good, f + dv, 0)
        out[w] = int(val.max())
    # a torso that holds for a width holds for every larger one
    run = 0
    for w in sorted(widths):
        run = max(run, out[w])
        best_so_far[w] = run
    return out, best_so_far


def connected(n, nbrs):
    seen = np.zeros(n, dtype=bool)
    seen[0] = True
    stack = [0]
    while stack:
        x = stack.pop()
        for u in nbrs[x]:
            if not seen[u]:
                seen[u] = True
                stack.append(int(u))
    return bool(seen.all())


def check_instance(inst, g):
    import esa_eval
    eng = te.Engine(os.path.join(DATA, inst + ".gr"))
    n = eng.n
    S = structure.load(eng)
    stat = np.ascontiguousarray(S["stat"][:, :12])
    dec = ge.Decoder(eng, stat, S["twin"], S["clique"])
    nbrs = [eng.neighbours(v) for v in range(n)]
    conn = connected(n, nbrs)
    adj_bits = esa_eval.build_adj_bitsets(n, [set(a.tolist()) for a in nbrs]) if n < 1500 else None
    bad = 0
    orderings = []
    for trial in range(6):
        pol = ge.Policy(12)
        pol.lw[: pol.nl] = g.normal(0, 0.3, pol.nl)
        pol.lw[12] -= 1.0
        bias = g.normal(0, 0.05, n).astype(np.float32) if trial % 2 else None
        perm, deg, first = dec.decode(pol, int(g.integers(0, 300)), bias)
        orderings.append(("network", perm, deg))
    perm, deg, first = dec.decode(ge.min_degree_policy(12), 0)
    orderings.append(("min-degree", perm, deg))
    for _ in range(2):
        perm = g.permutation(n).astype(np.int32)
        deg = eng.eval(perm, abort_cap=False)[0]
        orderings.append(("random", perm, deg))
    n_out = n_esa = 0
    for kind, perm, deg in orderings:
        perm = np.asarray(perm, dtype=np.int32)
        deg = np.asarray(deg, dtype=np.int32)
        pos = np.empty(n, dtype=np.int64)
        pos[perm] = np.arange(n)
        parent = dec.etree(perm)
        # 1. the tree, on a sample
        for v in g.choice(n, size=min(n, 40), replace=False):
            up = reach_up(nbrs, pos, int(v))
            want = min(up, key=lambda u: pos[u]) if up else -1
            if parent[v] != want or len(up) != deg[pos[v]]:
                bad += 1
                print(f"  {inst} [{kind}]: elimination tree differs at vertex {v}")
                break
        capped = bool((deg > MAXW).any())
        # 2. head sizes per width
        best_t = np.full(MAXW + 1, n, dtype=np.int32)
        cands, tstar = dec.torsos(perm, deg, best_t, 12)
        widths = sorted(set(int(x) for x in g.integers(0, min(MAXW, int(deg.max())) + 1, 10)) | {0, min(MAXW, int(deg.max()))})
        own, run = ref_front(n, perm, deg, parent, widths)
        for w in widths:
            want = n - run[w] if run[w] > 0 else n
            # the reference only sees the sampled widths: its running maximum is a lower bound
            if tstar[w] > want or (n - tstar[w]) < own[w]:
                bad += 1
                print(f"  {inst} [{kind}]: head at width {w}: extraction {tstar[w]}, reference {n - own[w]}")
        full_own, _ = ref_front(n, perm, deg, parent, [widths[-1]])
        # 5. never worse than the end of the ordering (connected graphs, orderings within the cap)
        if conn and not capped:
            sw, st = eng.staircase(deg)
            for w in widths:
                if tstar[w] > staircase_t_at(sw, st, w, n):
                    bad += 1
                    print(f"  {inst} [{kind}]: extraction worse than the ordering's end at width {w}")
        # 3b. the ordering behind one claim (te_gbs_torso_at, what the method verifies its keys with): the same
        # head as the claim, and its suffix reaches the width whenever its head respects the cap
        for w in widths:
            t_at, q = dec.torso_at(perm, deg, w)
            if t_at != tstar[w]:
                bad += 1
                print(f"  {inst} [{kind}]: torso_at({w}) gives head {t_at}, the readout claims {tstar[w]}")
            elif q is not None:
                d3, f3 = eng.eval(q, abort_cap=False)
                if not eng.is_perm(q) or (t_at < n and int(d3[t_at:].max(initial=0)) > w):
                    bad += 1
                    print(f"  {inst} [{kind}]: the ordering behind the claim at width {w} does not reach it")
        # 3. and 4. the orderings it writes out
        for q, w, t in cands:
            n_out += 1
            if not eng.is_perm(q):
                bad += 1
                print(f"  {inst} [{kind}]: an extracted ordering is not a permutation")
                continue
            d2, first2 = eng.eval(q, abort_cap=False)
            if first2 >= 0:
                continue                                 # the head broke the cap: the method discards it
            if t < n and int(d2[t:].max(initial=0)) > w:
                bad += 1
                print(f"  {inst} [{kind}]: extracted ordering claims width {w} with head {t}, has {int(d2[t:].max())}")
            if adj_bits is not None and n_esa < 6 and t < n:
                n_esa += 1
                we, te_ = esa_eval.evaluate([int(x) for x in q], int(t), adj_bits, n)
                if we > w or te_ != t:
                    bad += 1
                    print(f"  {inst} [{kind}]: esa_eval gives ({we}, {te_}) for a claimed ({w}, {t})")
    # 6. forced heads
    n_head = 0
    for trial in range(4):
        pol = ge.Policy(12)
        pol.lw[: pol.nl] = g.normal(0, 0.3, pol.nl)
        pol.lw[12] -= 1.0
        base, _, _ = dec.decode(pol, 0)
        k = int(g.integers(1, n // 2))
        head = np.asarray(base[:k], dtype=np.int32)[g.permutation(k)]       # the same set, another order
        perm, deg, first = dec.decode(pol, int(g.integers(0, 300)), head=head)
        d2, f2 = eng.eval(perm, abort_cap=False)
        n_head += 1
        if not (eng.is_perm(perm) and np.array_equal(perm[:k], head) and np.array_equal(deg, d2) and first == f2):
            bad += 1
            print(f"  {inst}: a rollout with a forced head of {k} is wrong")
    print(f"  {inst}: n={n} connected={conn} {len(orderings)} orderings, {n_out} extracted orderings checked "
          f"({n_esa} also with esa_eval), {n_head} forced heads", flush=True)
    return bad


def check_exhaustive(g, n_graphs=((6, 150), (7, 50), (8, 6))):
    """Point 7: the extraction against the exact front of small graphs."""
    import itertools
    bad = 0
    total_perms = total_graphs = 0
    tmp = tempfile.mkdtemp()
    for n, count in n_graphs:
        perms = np.array(list(itertools.permutations(range(n))), dtype=np.int32)
        for gi in range(count):
            p_edge = float(g.uniform(0.2, 0.85))
            edges = [(u, v) for u in range(n) for v in range(u + 1, n) if g.random() < p_edge]
            if not any(v == n - 1 for _, v in edges):            # the file's n is its largest label + 1
                edges.append((int(g.integers(0, n - 1)), n - 1))
            path = os.path.join(tmp, f"g{n}_{gi}.gr")
            with open(path, "w") as f:
                for u, v in edges:
                    f.write(f"{u} {v}\n")
            eng = te.Engine(path)
            if eng.n != n:
                continue
            dec = ge.Decoder(eng, np.zeros((n, 1), dtype=np.float32))
            nbrs = [eng.neighbours(v) for v in range(n)]
            conn = connected(n, nbrs)
            none = np.full(MAXW + 1, n, dtype=np.int32)
            ends = np.zeros((len(perms), n), dtype=np.int64)      # head at width w, read at the ordering's end
            stars = np.zeros((len(perms), n), dtype=np.int64)     # ... read by the extraction
            for k, perm in enumerate(perms):
                deg = eng.eval(perm, abort_cap=False)[0]
                sw, st = eng.staircase(deg)
                cands, tstar = dec.torsos(perm, deg, none, 8)
                for w in range(n):
                    ends[k, w] = staircase_t_at(sw, st, w, n)
                stars[k] = tstar[:n]
                for q, w, t in cands:
                    d2 = eng.eval(q, abort_cap=False)[0]
                    if not eng.is_perm(q) or (t < n and int(d2[t:].max(initial=0)) > w):
                        bad += 1
                        print(f"  exhaustive n={n} graph {gi}: an extracted ordering does not reach its claim ({w}, {t})")
            exact = ends.min(0)
            if (stars < exact[None, :]).any():
                bad += 1
                k, w = np.argwhere(stars < exact[None, :])[0]
                print(f"  exhaustive n={n} graph {gi}: extraction claims head {stars[k, w]} at width {w}, the optimum is {exact[w]}")
            if conn and (stars > ends).any():
                bad += 1
                print(f"  exhaustive n={n} graph {gi}: extraction worse than an ordering's own end")
            if conn and not np.array_equal(stars.min(0), exact):
                bad += 1
                print(f"  exhaustive n={n} graph {gi}: best extraction over all orderings is not the exact front")
            total_perms += len(perms)
            total_graphs += 1
    print(f"  exhaustive: {total_graphs} random graphs with 6 to 8 vertices, {total_perms:,} orderings, every width: "
          f"the extraction never beats the exact front and never loses to the ordering's end", flush=True)
    return bad


def run_steps(inst, seed, steps, params, ckpt_at=None):
    """`steps` steps of the method; with ckpt_at, save and restore its whole state at that step."""
    from methods.gbsnn import GBS
    d = tempfile.mkdtemp()
    ctx = Context(d, os.path.join(DATA, inst + ".gr"), GBS.name, seed)
    m = GBS(ctx, params)
    m.init()
    for i in range(steps):
        if ckpt_at is not None and i == ckpt_at:
            blob = pickle.dumps({"arch": ctx.arch.export(), "state": m.get_state(), "evals": ctx.evals})
            ctx2 = Context(d, os.path.join(DATA, inst + ".gr"), GBS.name, seed)
            m = GBS(ctx2, params)
            st = pickle.loads(blob)
            ctx2.arch = te.Archive.restore(st["arch"])
            ctx2.evals = st["evals"]
            m.set_state(st["state"])
            ctx = ctx2
        m.step()
    ws, ts = ctx.arch.selected()
    return ctx.arch.score(), [int(x) for x in ws], [int(x) for x in ts], round(m.work, 6), dict(m.pulls)


def check_determinism(inst="synth-1", steps=220):
    bad = 0
    local = ["static", "twin share alive", "clique quota deficit"]
    for tag, params in (("default", {}), ("with trees", {"gbdt": True}), ("with restarts", {"restart": True}),
                        ("local inputs", {"mask": local}), ("with stars and restarts", {"star": True, "restart": True}),
                        ("strictly local, stars, restarts, its own start",
                         {"star": True, "restart": True, "mask": local, "start": "network"})):
        a = run_steps(inst, 3, steps, params)
        b = run_steps(inst, 3, steps, params)
        c = run_steps(inst, 3, steps, params, ckpt_at=steps // 2)
        if a != b:
            bad += 1
            print(f"  determinism [{tag}]: two runs with the same seed differ: {a[0]} / {b[0]}")
        if a != c:
            bad += 1
            print(f"  determinism [{tag}]: a checkpointed and restored run differs: {a[0]} / {c[0]}")
        print(f"  determinism [{tag}]: {steps} steps on {inst}, score {a[0]:,}, work {a[3]:.0f}, pulls {a[4]}: "
              f"{'same' if a == b == c else 'DIFFERENT'} twice and across a restore", flush=True)
    return bad


def main():
    insts = sys.argv[1:] or ["small-graph", "synth-1", "medium-graph", "synth-4", "large-graph", "synth-6"]
    g = np.random.default_rng(5)
    bad = 0
    t0 = time.time()
    for inst in insts:
        bad += check_instance(inst, g)
    bad += check_exhaustive(g)
    bad += check_determinism()
    print(f"\n{bad} failures ({time.time() - t0:.0f}s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
