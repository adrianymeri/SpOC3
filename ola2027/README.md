# Neuroevolution of Adaptive Elimination Policies for Bi-objective Torso Decompositions

Adrian Ymeri and Kadri Sylejmani, Faculty of Electrical and Computer Engineering,
University of Prishtina "Hasan Prishtina", Kosovo.
Paper submitted to OLA 2027 (International Conference on Optimization and Learning, Krakow, 5–7 May 2027).

This folder goes with the paper. It explains the problem and every algorithm in more detail than
twelve pages allow, lists the instances, and points to the code, the run logs, the final submissions
and the scripts that recompute every number in the paper.

1. [The problem](#1-the-problem)
2. [The nine methods at a glance](#2-the-nine-methods-at-a-glance)
3. [What all methods share](#3-what-all-methods-share)
4. [The evolutionary algorithms](#4-the-evolutionary-algorithms-ea-1-ea-2-ea-3)
5. [The adaptive neural decoder (NE-1, NE-2)](#5-the-adaptive-neural-decoder-ne-1-and-ne-2)
6. [The reference methods](#6-the-reference-methods)
7. [Instances](#7-instances)
8. [Protocol](#8-protocol)
9. [Results](#9-results)
10. [Reproducing the numbers](#10-reproducing-the-numbers)
11. [Where things are](#11-where-things-are)

---

## 1. The problem

The problem is the *Torso Decompositions* problem of the third Space Optimization Competition (SpOC-3)
of ESA's Advanced Concepts Team, held at GECCO 2024.

**Elimination.** Take a graph *G* with *n* vertices and remove its vertices one by one in some order π.
When a vertex is removed, its remaining neighbors are joined to each other, so they form a clique.
The edges added this way are the *fill-in*. The number of neighbors a vertex has at the moment it is
removed is the **degree of that step**, *d<sub>i</sub>*.

**Head and torso.** A solution is a pair (π, *t*). The first *t* vertices of π are the **head**; the other
*n − t* are the **torso**. The torso's **width** is the largest step degree among the torso steps:

    w = max over i > t of d_i

Both numbers should be small: a small head keeps most of the graph, and a small width means the torso
is close to a tree. They pull against each other, because removing more vertices first usually makes the
rest easier. ESA adds a hard limit: if any step, head included, has degree above 500, the solution counts
as width 501.

**Score.** A submission holds up to 20 solutions. Each gives a point (*w*, *t*) and covers the rectangle
between that point and the corner (*n*, *n*). The score is minus the area covered by the union of these
rectangles, the **hypervolume**. Lower is better. In the paper and here, "HV" means hypervolume units.

**A toy example (Fig. 1 of the paper).** The graph has 15 vertices and 20 edges. Labels give the
elimination order; dashed lines are fill edges; the four shaded vertices form the head.

![Toy instance](figures/toy.png)

The step degrees of this ordering are `2 1 3 3 | 2 2 2 2 2 1 1 1 1 1 0`. With *t* = 4 the torso's largest
step degree is 2, so the point is (2, 4). The same ordering gives a point for every width:

| width *w* | smallest head *t*\*(*w*) | why |
|---|---|---|
| 3 | 0 | no step has degree above 3 |
| 2 | 4 | the last step of degree 3 is step 4 |
| 1 | 9 | the last step of degree 2 is step 9 |
| 0 | 14 | only the last vertex has degree 0 |

The hypervolume is the sum of vertical strips, each strip running from one width to the next:
1·(15−14) + 1·(15−9) + 1·(15−4) + 12·(15−0) = 1 + 6 + 11 + 180 = **198**.
A minimum-degree ordering of the same graph reaches 186.

**Three facts the methods use.**

1. One elimination pass gives all step degrees, and from them the smallest head *t*\*(*w*) for **every**
   width *w* at once. One ordering is therefore a whole staircase of points, not a single point.
2. The torso depends only on *which* vertices are in the head, not on their order inside the head.
3. Choosing the 20 points with the largest joint hypervolume from a larger set can be done exactly by
   dynamic programming (two-dimensional hypervolume subset selection).

**How good can a score be?** If the torso is eliminated first (in the same order) and the head last, every
torso step gains at most *t* neighbors, so the treewidth of *G* is at most *w* + *t*. Any lower bound *L* on
the treewidth therefore gives *w* ≥ *L* − *t* for every point. We take the largest of three standard bounds
(degeneracy, the size of a clique minus one, and the contraction bound MMD+), each checked against a
subgraph or minor, and compute by dynamic programming the best score 20 points on or above the line
*w* + *t* = *L* can have. On ESA's instances *L* = 5, 63 and 499. Code: `bound.py`, `campaign/structure.py`.

---

## 2. The nine methods at a glance

| Method | Whose | One-line idea | Code |
|---|---|---|---|
| EA-1 Memetic | ours | island genetic algorithm over orderings, with local search near the step that fixes the head | `campaign/methods/memetic.py` |
| EA-2 Torso-QD | ours | quality-diversity search over **head sets** instead of orders | `campaign/methods/torso_qd.py` |
| EA-3 NSGA-II | textbook | NSGA-II on ESA's own encoding (π, *t*) | `campaign/methods/nsga2.py` |
| NE-1 ANE | ours | one adaptive neural policy, evolved by separable CMA-ES with restarts | `campaign/methods/neuro.py` (`ANE`) |
| NE-2 AQD-NE | ours | an archive of adaptive policies, one per width, evolved by quality diversity | `campaign/methods/neuro.py` (`AQDNE`) |
| Hill Climbing | our earlier work (AlbShkenca 2026) | eight climbs, one per target width | `campaign/methods/baselines.py` (`HC`) |
| Team HRI (re-run) | re-implementation | multi-objective large-neighborhood search with median reinsertion | `campaign/methods/baselines.py` (`HRI`) |
| CMA-ES (fcmaes stand-in) | stand-in | separable CMA-ES over 104 weights of static vertex features | `campaign/methods/baselines.py` (`FCMAES`) |
| cuda-torso | J. Forsey's public code | GPU search over linear scoring rules of 740 static features | `campaign/gpu/` (patch and driver) |

All nine use the same evaluation engine, the same archive and the same final selection, so they differ
only in how they propose orderings.

---

## 3. What all methods share

**Engine.** `campaign/engine/torso_engine.c` (C, adjacency bitsets) evaluates an ordering in 0.23, 0.7 and
3.5 ms on the small, medium and large instance. `campaign/tests/test_engine.py` checks it against ESA's
evaluator (`esa_eval.py`). Because of fact 2 above, a move inside a window of an ordering changes only the
step degrees inside that window, so an incremental evaluator keeps 32 snapshots of the elimination and
recomputes only the window.

**Archive and final selection (Algorithm 1 of the paper).**

```
Input: graph G, CPU budget, method M
A[w] <- n for w = 0..500              # archive: smallest head per width, with its ordering
Bank(pi) for every starting ordering pi of M
while CPU budget left:
    pi <- M.Propose(A)                 # the only method-specific part
    Bank(pi)
return the best 20 points of A         # exact dynamic programming

procedure Bank(pi):
    eliminate G in the order pi, recording the step degrees d_1..d_n
    for w = 0..500:
        if t*(w) < A[w]: A[w] <- (t*(w), pi)
```

**Starting orderings** (our four methods): 16 randomized minimum-degree orderings and up to 24
*clique-quota* constructions. A clique *C* that keeps *k* vertices in the torso forces width at least
*k* − 1, so a construction for width *w* puts |*C*| − 1 − *w* vertices of every clique with 30 or more
vertices into the head.

---

## 4. The evolutionary algorithms (EA-1, EA-2, EA-3)

### EA-1 Memetic

A steady-state genetic algorithm over orderings with four islands of 12 orderings each.

* One island improves the **endpoint** (the point with *t* = 0, whose width is the elimination width).
* Each other island takes a third of the widths *w<sub>j</sub>* of the archive's current 20-point front and
  maximizes Σ<sub>j</sub> *s<sub>j</sub>*·(*n* − *t*\*(*w<sub>j</sub>*)), the hypervolume the ordering alone would
  earn at those widths, where *s<sub>j</sub>* is the distance from *w<sub>j</sub>* to the next width of the front.

```
loop:
    pick an island; pick two parents by tournament
    child <- crossover(parents)            # order crossover or rank averaging
    child <- one mutation(child)           # e.g. Team HRI's destroy-and-repair
    repeat 400 times:                      # targeted local search
        find the last step whose degree exceeds a target width (it fixes the head)
        try a move, swap or reversal near that step; keep it if the objective improves
    Bank(child); child replaces the worst member of the island if it is better
```

### EA-2 Torso-QD

Uses fact 2: it searches **head sets**, not orders. The archive is its quality-diversity map
(one elite per width).

```
loop:
    pick a target width w*
    take the best elite for w*; split it into head H and torso T
    change H by one move:
        evict head vertices with few torso neighbors | move a whole twin class |
        recombine the heads of two elites | ...
    complete the ordering of the torso greedily, steered by the parent's order
    improve the torso by 200 local-search moves
    Bank(result)
```

### EA-3 NSGA-II

The textbook algorithm on ESA's encoding (π, *t*), objectives (*w*, *t*), with the degree limit as a
constraint. Population 100, started from minimum-degree orderings; order crossover and inversion on π,
NSGA-II's simulated binary crossover and polynomial mutation on *t*. It uses no knowledge of the problem,
so it shows how much the problem-specific parts of the other methods add.

---

## 5. The adaptive neural decoder (NE-1 and NE-2)

### The decoder

Instead of evolving orderings, NE-1 and NE-2 evolve a **policy** that builds an ordering one elimination
at a time.

![Adaptive decoder](figures/decoder.png)

Before each step, every remaining vertex *v* is described by 12 numbers:

| group | features |
|---|---|
| static (computed once) | degree, core number, twin-class size, size of its largest clique, two spectral coordinates |
| live (change during elimination) | current degree, its excess over the target width *w*\*, share of its original neighbors already eliminated, fill gained around it so far |
| global | progress (share of vertices eliminated), the target width *w*\* |

A small neural network (a multilayer perceptron with 12 inputs, one hidden layer of 12 ReLU units and one
output, 169 weights in total) turns the 12 numbers into a score. The best-scoring vertex whose current
degree is at most 500 is eliminated, so a decoded ordering never breaks the limit by choice. The initial
weights reproduce minimum degree exactly.

```
Input: graph G, network weights theta, target width w*         (Algorithm 2 of the paper)
compute the static features of all vertices; R <- V; pi <- ()
for k = 1..n:
    s(v) <- MLP_theta(features of v)  for each v in R whose features changed
    v* <- the vertex of R with the highest s(v) among those with current degree <= 500
    append v* to pi; join the neighbors of v* in R into a clique; R <- R \ {v*}
    update the live features of the neighbors of v*
return pi                                                        # its staircase goes to Bank
```

**Why "adaptive".** A static policy (cuda-torso, the CMA-ES stand-in) scores every vertex once and sorts,
so the whole order is fixed before the first elimination and cannot react to the fill-in it causes. The
decoder sees the fill as it arises. Because *w*\* is an input, one policy can also behave differently
for different widths. Only the neighbors of the removed vertex change, so only they are re-scored
(all vertices are re-scored every 64 steps). The decoder is implemented in C (`te_policy_decode` in
`campaign/engine/torso_engine.c`).

### NE-1 ANE (adaptive neuroevolution)

One policy, evolved by separable CMA-ES (initial step size σ<sub>0</sub> = 0.3, population 19).

```
loop (one CMA-ES generation):
    sample 19 weight vectors
    for each: decode at 4 target widths (the endpoint + one width from each third of the front),
              Bank every decoded ordering,
              fitness = sum over those widths of strip_j * (n - t_j)     (as in EA-1)
    update the CMA-ES mean, step size and diagonal covariance
    if stalled: restart BIPOP-style, either locally around the best policy (smaller step size)
                or globally from a perturbed min-degree policy with a doubled population
```

### NE-2 AQD-NE (adaptive quality-diversity neuroevolution)

An archive of policies in the style of MAP-Elites: for each width it keeps the policy whose decoding
reached the smallest head.

```
loop:
    with probability 0.7:
        pick an elite; add Gaussian noise (sigma = 0.3) to half of its weights;
        copy each weight with probability 0.2 from another elite        (as cuda-torso does)
    otherwise:
        advance one of two CMA-ME improvement emitters (CMA-ES instances that sample around
        elites and rank their samples by the hypervolume they add to the archive)
    decode, Bank, and update the policy archive
```

---

## 6. The reference methods

* **Hill Climbing** — our AlbShkenca 2026 method. Eight climbs, one per target width of a minimum-degree
  solution. Each climb swaps, moves or reverses vertices at random, keeps a move only if its target's
  threshold drops, and restarts after 200,000 failed tries.
* **Team HRI (re-run)** — the overall winners' multi-objective large-neighborhood search, re-implemented
  from the team's description (S. Limmer, personal communication, 2026). The main operator removes a vertex
  and its neighbors from the ordering and reinserts each at the median position of its already placed
  neighbors (Biedl et al. 2005); when this stalls, a small random destroy-and-repair step takes over.
  A new run starts after 24,000 idle iterations. Reference implementation: `leaderboard-references/hri_lns.py`.
* **CMA-ES (fcmaes stand-in)** — the fcmaes team's code is not public. Wolz's fcmaes library documents a
  recipe that optimizes one front point at a time with evolution strategies. Our stand-in, separable CMA-ES
  with restarts over 104 weights of static vertex features, beat that recipe in our pilots.
* **cuda-torso** — Jake Forsey's public GPU code (https://github.com/JakeForsey/cuda-torso, commit 817a759):
  a linear scoring rule over 740 static vertex features (degree statistics, Laplacian eigenvectors and their
  products); the ordering is the sort of the scores. It keeps one elite rule per threshold and mutates it
  by Gaussian noise and by copying weights between rules. We ran it on one V100 GPU with only an integer
  overflow fixed (`campaign/gpu/libeval_fixed.cu`).

Spacekangaroos, who lead the leaderboard on small-graph and large-graph, published neither code nor a
description, so they could not be re-run. (In the campaign's dashboard and result CSVs the cuda-torso column is labelled
"Spacekangaroos" by mistake; the label was kept so that files from different snapshots stay comparable.)

---

## 7. Instances

All instances are in `data/` as plain edge lists (one edge "u v" per line, 0-based vertex ids;
*n* = largest id + 1). Each synthetic graph has a `.meta.json` with its generator settings.

| Graph | *n* | *m* | mean degree | max degree | degeneracy | twin classes (vertices) | *L* |
|---|---|---|---|---|---|---|---|
| small-graph | 1,357 | 2,280 | 3.4 | 7 | 2 | 35 (206) | 5 |
| 10 synthetic small | 1,357 | 2,282 | 3.4 | 6–8 | 2 | 13–22 (28–44) | 5 |
| medium-graph | 1,399 | 13,799 | 19.7 | 92 | 38 | 507 (1,024) | 63 |
| 10 synthetic medium | 1,399 | 13,799 | 19.7 | 92 | 31–32 | 507 (1,024) | 71–73 |
| large-graph | 2,426 | 253,895 | 209.3 | 538 | 499 | 117 (834) | 499 |
| 10 synthetic large | 2,426 | 253,895 | 209.3 | 538 | 499 | 117 (834) | 499 |

* small family: small-graph, synth-1..3, synth-8..14 — new graphs in the style of small-graph
  (a 10 × 115 grid with 100 edges dropped and 207 pendant vertices);
* medium family: medium-graph, synth-4, 5, synth-15..22 — rewirings of medium-graph that keep every vertex
  degree and its 507 twin classes;
* large family: large-graph, synth-6, 7, synth-23..30 — light rewirings of large-graph that keep its cliques
  of 500, 400 and 300 vertices.

Twin classes are groups of vertices with identical neighborhoods. *L* is the certified treewidth lower bound
of Section 1.

---

## 8. Protocol

* One physical core per run on a server with two Xeon Gold 6130 CPUs and one V100 GPU; the budget is
  process CPU time; one seed per run in the main campaign.
* ESA's instances: the 24 CPU runs (8 CPU methods × 3 instances) took 718.44–718.54 CPU-hours each
  (17 October to 15 November 2026); cuda-torso had 60 GPU-hours per instance.
* Synthetic instances: every method completed 16 CPU-hours (cuda-torso: GPU-hours), in rounds, so that an
  equal-budget table exists at 1, 2, 4, 8, 12 and 16 hours.
* All 297 final submissions were re-scored with ESA's evaluation code: the 295 non-empty ones match our
  scores exactly; two are empty (cuda-torso found no valid ordering on two large-family instances) and
  score 0.
* Seed study after the campaign: every method again on ESA's instances with five further seeds, for 1, 4
  and 16 CPU-hours (cuda-torso: 1 and 4 GPU-hours); all 165 final submissions match ESA's code. Code:
  `campaign/study/`.
* Parameters were fixed in short pilots on ESA's instances; there was no per-instance tuning.

How to run a method yourself:

```bash
cd campaign/engine && make && cd ../..
python3 campaign/run_method.py --method ne2 --instance data/medium-graph.gr \
        --run-dir runs/medium-graph/ne2 --until-budget 3600      # one CPU-hour
```

Method names: `ea1 ea2 nsga2 ne1 ne2 hri hc fcmaes` (CPU) and `cuda_torso` (GPU, see `campaign/gpu/`).
`campaign/README.md` describes the full campaign scripts (start, status, snapshot, stop).

---

## 9. Results

### ESA's instances, after about 718.5 CPU-hours per run (Table 2 of the paper)

Scores are minus the hypervolume (lower is better); # is the place the score would take on ESA's
leaderboard; *W* is the width at *t* = 0.

| Method | small-graph | # | *W* | medium-graph | # | *W* | large-graph | # |
|---|---|---|---|---|---|---|---|---|
| Bound (best possible) | −1,841,434 | | | −1,955,110 | | | −5,754,421 | |
| ESA best known | −1,829,919 | 1 | | −1,745,122 | 1 | | −5,493,062 | 1 |
| Hill Climbing | −1,822,422 | 7 | 19 | −1,645,346 | 8 | 263 | −5,024,689 | 6 |
| Team HRI (re-run) | −1,826,718 | 7 | 16 | −1,718,351 | 6 | 261 | −5,449,158 | 4 |
| CMA-ES (fcmaes) | −1,828,994 | 6 | 16 | −1,722,852 | 6 | 250 | −5,455,124 | 4 |
| cuda-torso (GPU) | **−1,829,669** | 6 | 15 | −1,726,026 | 5 | 257 | −5,452,835 | 4 |
| EA-3 NSGA-II | −1,823,877 | 7 | 20 | −1,716,853 | 6 | 265 | −5,429,075 | 5 |
| EA-1 Memetic | −1,827,076 | 7 | 15 | −1,718,836 | 6 | 249 | −5,414,791 | 5 |
| EA-2 Torso-QD | −1,825,232 | 7 | 19 | −1,657,507 | 7 | 247 | −5,479,352 | 3 |
| NE-1 ANE | −1,829,009 | 6 | 15 | −1,742,147 | 2 | 231 | **−5,495,953**† | 1 |
| NE-2 AQD-NE | −1,828,769 | 6 | 15 | **−1,746,819**† | 1 | 228 | −5,495,408† | 1 |

† better than ESA's best known score.

### Details that did not fit in the paper

* NE-2 passed ESA's best known score on large-graph after 178 CPU-hours and on medium-graph after 622.
* On small-graph NE-1 would be sixth on the leaderboard; CMA-ES ends 15 HV behind it.
* On the 30 synthetic instances NE-2 beats the best re-run on 26 after one CPU-hour (sign test
  p = 3.0·10⁻⁵), on 29 after two (p = 2.9·10⁻⁸) and on all 30 from four hours on (p = 9.3·10⁻¹⁰).
  From 1 to 16 hours the mean ranks stay at 1.40–1.67 for NE-2 and 1.60–1.77 for NE-1, against
  3.83–4.67 for EA-1, the next best. At 20 hours, where cuda-torso finished 12 instances, NE-2 leads on
  all 12 (p = 2.4·10⁻⁴). At 16 hours its median lead is 0.25%, 1.34% and 0.38% on the small, medium and
  large family.
* The methods form clear rungs: the best NE method beats the best evolutionary algorithm, which beats Hill
  Climbing, on 31 of the 33 instances.
* Seed study, medium-graph, after 16 hours: NE-2's median leads CMA-ES, the next best, by 20,665 HV (1.20%),
  while the seeds of a method spread by 1,035 to 9,239 HV (EA-2 and Hill Climbing excepted). The NE runs end
  at widths 231 to 237, all runs of the seven other methods at 242 or more.
* NE-2's endpoint alone is worth 10,670 HV of its 23,967 HV lead over CMA-ES on medium-graph, and 14,065 HV of
  its 20,793 HV lead over cuda-torso.
* Ablation: with its live inputs frozen, NE-1 loses about 46,000 and 31,000 HV on medium- and large-graph
  (medians 45,646 and 30,736 HV). Keeping only the current degree live recovers 91% and 93% of that loss,
  but on small-graph it ends 907 HV below the frozen decoder.
* Dedicated treewidth solvers, one hour on one core each: on medium-graph the PACE 2017 winner of Tamaki et
  al. reaches width 253 and FlowCutter 259 (NE runs after one CPU-hour: 233 to 250). On small-graph Tamaki
  et al.'s solver reaches 15, the best endpoint of any method, within 23 seconds, but no better within the
  hour.

---

## 10. Reproducing the numbers

The analysis package (`ola2027/reproduce/`) recomputes every table and number of the paper from the run
data:

```bash
cd ola2027/reproduce
python3 analyze.py                      # statistics from data/ -> data/numbers.json
python3 maketables.py                   # tex/tab_official.tex, tex/tab_study.tex
python3 study/study_analysis.py study/data
pdftotext OLA2027_Ymeri_Sylejmani.pdf tex/main.txt   # the paper's text
python3 checknums.py                    # looks up every number in the paper's text
```

`checknums.py` recomputes each quoted number from the data and checks that it appears in the paper's
text; it needs the paper as `tex/main.txt`.

The final submissions of all runs, the anytime logs (`anytime.csv`, hypervolume over CPU time) and the run
logs are in `ola2027/campaign-final.tar.xz` (one folder per instance and method: `best.json` is the final
submission in ESA's format, `anytime.csv` the trajectory, `log.txt` the run log, `status.json` the final
state with the front). To re-score a submission with the repository's port of ESA's evaluator
(`esa_eval.py`, cross-checked against ESA's own code by `harness/esa_crosscheck.py`), run from the
repository root after unpacking the archive:

```python
import json
from esa_eval import build_adj_bitsets, evaluate, hypervolume_2d

edges = [tuple(map(int, line.split())) for line in open("data/medium-graph.gr") if line.strip()]
n = max(max(e) for e in edges) + 1
adj = [[] for _ in range(n)]
for u, v in edges:
    adj[u].append(v); adj[v].append(u)
bits = build_adj_bitsets(n, adj)

sub = json.load(open("campaign-final/runs/medium-graph/ne2/best.json"))["decisionVector"]
points = [evaluate(x[:-1], x[-1], bits, n) for x in sub]   # each solution is (ordering..., t)
print(-hypervolume_2d(points, n))                          # -1746819.0
```

---

## 11. Where things are

```
campaign/                 the campaign: engine (C), the nine methods, GPU driver, seed study, scripts
  engine/torso_engine.c   evaluation engine and the adaptive decoder (te_policy_decode)
  methods/                memetic.py (EA-1), torso_qd.py (EA-2), nsga2.py (EA-3),
                          neuro.py (NE-1, NE-2), baselines.py (HC, HRI, CMA-ES stand-in)
  gpu/                    cuda-torso driver and the overflow fix
  study/                  seed and ablation study
data/                     the 33 instances (.gr) and generator settings (.meta.json)
leaderboard-references/   reference implementations of the leaderboard methods
ola2027/                  this README, figures, the reproduction package and the final run data
esa_eval.py               ESA's scoring, used to re-score every submission
bound.py                  the certified bound of Section 1
```

If you use this code or data, please cite the paper (reference to be added after the conference).
