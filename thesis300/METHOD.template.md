# SpikeTorso: a spiking elimination network read by torso extraction

*Draft of the method chapter, 17 November 2026. Everything measured here was measured on development instances
(the three ESA instances and synth-1 to synth-30); nothing in it comes from the 300 test instances or the PACE 2017
family, which no method has seen (see `PROTOCOL.md`). The method's key in the code is `gbs`, from its first version,
which had gradient-boosted trees in every neuron's potential; they are now an option that is off by default
(section 5.6). The tables of section 6 are filled from the development runs by `thesis300/dev/fill_final.py`; that folder holds the scripts, job lists and checks behind every number in this chapter.*

## 1. The idea in one paragraph

A torso decomposition is scored through an elimination ordering of the graph's vertices. The method has two parts.
A network of spiking neurons produces orderings: one neuron per vertex, the neuron with the highest membrane
potential fires, its vertex is eliminated, its neighbours receive the spike and become connected to each other, and
only their potentials change. And a readout turns each ordering into a whole front: an ordering is a tree
decomposition, and every connected part of that decomposition whose bags are small is a torso, wherever in the
ordering it lies. The score reads an ordering only at its end. Reading the whole decomposition is exact, takes one
pass for all widths, and costs a few per cent of a rollout.

## 2. The problem as the method sees it

A decision vector is an ordering of the n vertices and a threshold t. Eliminating a vertex connects its remaining
neighbours pairwise; its step degree is their number. The vector's point is (w, t), w the largest step degree from
position t on; a step degree above 500 anywhere voids it. The score is minus the hypervolume of at most 20 points
against (n, n). Three facts organise everything below.

- The part before t (the head) is eliminated first, at any degree up to the cap. What is left is the torso of the
  remaining vertex set X: two of its vertices are adjacent if a path through the head joins them. It depends on X as
  a set only. So the front is one problem per width: the largest X whose torso can be eliminated at width w
  (section 13 of the author's earlier report states this decomposition).
- The endpoint, t = 0, is the elimination width of the whole graph: a treewidth upper bound. It carries 85 to 99.8 per
  cent of the score.
- For one ordering the score reads one torso per width: the vertices after the last step above w.

## 3. The readout: torso extraction

Notation. For an ordering pi of G, the filled graph G+ adds, at every step, edges between the remaining neighbours of
the eliminated vertex. The higher neighbours hn(v) of v are its neighbours in G+ that come after it; d(v) = |hn(v)| is
its step degree. The elimination tree E has the parent p(v) = the first vertex of hn(v); the bag of v is
B(v) = {v} + hn(v).

**Proposition 1.** Let T' be a connected subtree of E whose nodes all have d <= w, r its top node, A = hn(r), and
X = T' + A. Then the torso of X can be eliminated with every step at most w; in particular the ordering
[V - X][T'][A], each part in the order of pi, has head size n - |X| and no step above w after the head.

*Proof.* Classical facts (Rose, Tarjan and Lueker 1976; Liu 1990): G+ is chordal with perfect elimination ordering pi;
(E, B) is a tree decomposition of G+ and so of G; every edge of G joins a vertex and one of its ancestors in E. First,
X is the union of the bags of T': for v in T', hn(v) - {p(v)} is a subset of hn(p(v)) because hn(v) is a clique of G+
whose first vertex is p(v); following parents up to r gives hn(v) in T' + hn(r). Second, by the standard property of
tree decompositions, every connected component C of G - X lies in the bags of one component of E - T', which hangs on
T' by a single tree edge (s, t) with t in T', and the neighbours of C in X lie in B(s) and B(t), hence in B(t). The
torso adds a clique on the neighbourhood of each such C; B(t) is a clique of G+. So the torso of X is a subgraph of
G+[X]. Third, eliminating a subgraph H of G+[X] in the order of pi creates only edges of G+[X] (fill is monotone in
the graph, and pi restricted to X is a perfect elimination ordering of the chordal graph G+[X]). The step degree of
v in T' is then at most |hn(v) and X| <= d(v) <= w, and A, a clique of size d(r) <= w, is eliminated last. The head
V - X can be eliminated in any order: the torso does not depend on it. []

What the proposition does not give is the cap on the head's steps: the head is eliminated in the order of pi without
X, and a step can rise above 500 although no step of pi did. This happens on the large family only (section 3.3).

**Proposition 2.** For every w, the largest |X| over the subtrees of Proposition 1 is max over the connected
components K of the forest E_w (the nodes with d <= w and the tree edges between them) of |K| + d(top(K)).

*Proof.* For a fixed top r the best T' is the whole component of E_w below r, so the optimum is attained at the top
of a component or inside one. Along a tree edge d(p(v)) >= d(v) - 1 (hn(v) minus p(v) lies in hn(p(v))), so going up
from an inner node to its parent adds one node and loses at most one in d: the top of the component is never worse
than a node inside it. []

**Algorithm** (`te_gbs_torsos` in `engine/gbs_engine.c`). The elimination tree comes from Liu's algorithm on the
original graph. Nodes and tree edges are bucketed by step degree (an edge by the larger of its ends) and added in
that order to a union-find structure that keeps, per component, its size and its top node; the best value
|K| + d(top) after bucket w is the largest torso the decomposition holds for every width from w up. One pass gives
the heads for all 501 widths, in O(m alpha(n)) time. Measured: 0.03 ms per ordering on the small family, 0.3 ms on
the medium and 1 to 1.6 ms on the large, 3 to 6 per cent of a rollout.

**3.1 Tests.** `tests/test_gbs_extract.py` checks the elimination tree against its definition (the parent is the
first vertex reachable through earlier ones, and their number is the step degree), the heads against a plain dynamic
program over the tree, every ordering the readout writes out against the campaign engine and, for a sample, against
`esa_eval.py`, and the ordering behind every claim (`te_gbs_torso_at`). And it checks the propositions against ground
truth: on 206 random graphs with 6 to 8 vertices it enumerates all 601,920 orderings, takes the exact front (the best
head per width over all orderings read at their end, as the score reads them), and confirms that for no ordering and
no width the readout claims a smaller head than that optimum, and that on a connected graph it is never worse than
the ordering's own end.

**3.2 What the readout is worth on its own.** Applied to the final submissions (at most 20 orderings each) that the
nine methods of the OLA 2027 campaign had stored on 11 November, the readout gains:

@@READOUT_TABLE@@

The gain is large for submissions far from converged and small at the top (NE-2 on medium-graph after 621 CPU-hours:
+82). It is not what makes a method better in the limit; it is what lets a method use every decomposition it
computes, at every width. Inside a search it does more than on 20 stored orderings, which the controls `ne1x` and
`ne2x` measure (section 6.4).

**3.3 Claims and verified keys.** Every ordering the readout writes out is evaluated exactly before it is banked, so
the archive, and every score in this work, never depends on the propositions. Where the method uses a claim without
writing it out (the fitness of a candidate network, the ranking of the rollouts of a plasticity round), it can be a
head whose ordering breaks the cap. Measured on the orderings of finished runs (`thesis300/dev/probe/cap_claims.py`): of the
claims that beat the ordering's own end, none on medium-graph and synth-4, 1.2 per cent on large-graph and 7.6 per
cent on synth-6, overstating those orderings' fronts by 0.015 and 0.17 per cent (the 33 orderings of each final run
of section 6: the incumbent, the specialists, the archive's elites). @@KEYS_TEXT@@

## 4. The network

**Neurons and synapses.** Neuron v stands for vertex v; its synapses are the edges of the current graph. When v
fires, its degree is recorded, v leaves the network, and every pair of its remaining neighbours that was not
connected receives a synapse: two neurons that hear the same spike become connected. This is the elimination game,
so the degrees recorded are exactly the ones the ESA evaluator computes. A neuron whose degree exceeds 500 cannot
fire (the evaluator's cap).

**Dendritic inputs.** Twelve are static: the original degree, the core number, the size of the twin class, the size
of the planted clique the vertex belongs to, and eight coordinates of the graph's random-walk spectral embedding.
Ten are live and change only when a spike arrives: the current degree; the degree minus the target width; the share
of original neighbours already eliminated; the fill gained; the times of the first and of the last spike received;
the share of its twin class still alive; the clique quota deficit; a bound on the fill its own firing would create
(exact until its first spike, then computed from the number of its neighbours outside the clique the last spike left
behind); and that outside share. Two are global (progress, target width) and only trees can use them.

**Potential.** u_v = b_v + sum_k w_k x_vk, a threshold offset per neuron and 22 synaptic weights shared by all
neurons, optionally plus regression trees of depth 3 over all 24 inputs (section 5.6). Min-degree and min-fill, the
two classical greedy rules, are two points of this weight space (a weight of -1 on the current degree; a weight of
-1 on the fill bound, with a small weight on the degree to break ties).

The linear potential sees the target width through one input only: "degree minus target" shifts every potential
equally, and the clique-quota input depends on the target per neuron but is zero unless the instance has large
cliques. On the small and medium families the same ordering comes out at every target; on the large family the
learned networks use the clique-quota input (weights up to 0.8 of the largest), which section 5.2 takes into account.

**Decoder.** The network is simulated event by event (`engine/gbs_engine.c`): a priority queue holds the
potentials, and after a spike only the neurons that received it are updated. It is exact
(`tests/test_gbs_decoder.py`: its degrees are the engine's, switching every cache off changes no ordering, an
independent slow decoder in numpy picks the same neuron at every step; `tests/test_gbs_extract.py`: a forced head
is replayed exactly).

**What "neuromorphic" means here, and what it does not.** The formulation is a winner-take-all spiking network: a
common rising drive makes the neuron with the highest potential cross threshold first (the potential is read out as
a spike latency), its spike resets the drive and silences the neuron for good. The fill-in is a structural
plasticity rule driven by coincidence (two neurons that receive the same spike become connected). Every live input
is a count or a time available at the neuron, except the outside share, which needs one relay hop (a neighbour
reports that it heard the same spike). Learning needs one scalar outcome per rollout. The network runs in simulation
on a CPU. No neuromorphic hardware was used, and no claim about energy or speed on hardware is made: a clocked chip
updates every neuron at every time step, so event counts are not energy. What a mapping would have to provide, per
rollout of the learned network:

@@NEURO_TABLE@@

A neuron fires with at most 500 live synapses (the score's cap), but it can hold more before it fires: up to 571 on
large-graph, whose original degrees reach 538. At the end of a rollout the directed synapses (two per edge of the
filled graph) occupy at most a quarter of a dense n x n crossbar (24.8 per cent on synth-4, 17.8 on medium-graph, 9.7
on large-graph, 1.1 on small-graph): a chip without synapse creation could provision the crossbar and gate it, at
the cost of at least four times the synapses actually used, and with a fan-in of about 600.

The 22 learned weights are shared by all neurons (they weigh each neuron's own inputs), so precision is a question
about 22 numbers. Rounded to 12 bits they change nothing on the three ESA instances; at 10 bits a rollout's front
loses at most 0.0013 per cent of its hypervolume. At 8 bits small-graph and large-graph still lose nothing, but
medium-graph loses 29 per cent: its learned network sits on near-ties between potentials that 8 bits break (the
network of an earlier development run lost only 0.08 per cent at 8 bits, so the precision a learned network needs
depends on the run). Threshold noise is harder still: medium-graph loses 12 per cent at noise of 0.001 of the weight
scale and 29 per cent at 0.003; small-graph loses nothing at 0.003 and 2.4 per cent at 0.01; large-graph 0.5 per cent
at 0.1 (`dev/probe/quant_probe.py`, `noise_probe.py`; one rollout of each final development run's network, ten noisy
ones per level). The method therefore needs deterministic digital arithmetic, as on Loihi 2 or SpiNNaker 2, not
analog neurons, and either potentials of at least 12 bits or learning under the chip's own precision. The variant
`gbs-w8` does the latter: every rollout runs with the weights rounded to 8 bits (one scale per network) and the thresholds to
16 bits, and the search judges every candidate that way. Section 6.3 gives its development numbers; the campaign
measures it on 90 test instances (phase C).

## 5. Learning

All parts work on the same archive, and every ordering any of them evaluates passes through the readout.

**5.1 Weight perturbation (arm `lin`).** A separable CMA-ES (Ros and Hansen 2008) over the 22 weights. A candidate
is decoded once, at the endpoint; its decomposition is read at every width the archive currently selects, and its
fitness is the hypervolume its own front earns on those strips, plus at the endpoint up to one unit for having fewer
steps at the top two widths (the direction in which the next smaller width lies). The first run starts at the better
of min-degree and min-fill; BIPOP-style restarts (Hansen 2009) alternate between the incumbent's neighbourhood and the
two classical rules with a doubled population. A network is defined up to a positive factor, so the search is kept
at the scale where its largest weight is 1.

**5.2 Intrinsic plasticity by node perturbation (arm `np`).** For each selected width the method keeps a specialist:
a network, its thresholds and the target it is decoded at, whose decomposition holds the smallest head at that width.
A round perturbs all thresholds of one specialist with independent Gaussian noise (24 rollouts in mirrored pairs),
ranks the rollouts by the head they reach at that width, and tries the rank-weighted noise (the node-perturbation
estimate of the gradient; Williams 1992, Fiete and Seung 2006) as a step at four sizes. An improved specialist is
read at every other width and replaces the specialists it beats there: heads of neighbouring widths are nearly
nested, so what is learned for one width is a start for the next. On instances with large cliques the network is not
blind to the target (section 4), and a specialist then has two readings: decoded at the target of the rollout that
made it the specialist, or at its own width; a round first measures both and works on the better one. @@NP_KEYS_TEXT@@

**5.3 Growth (arm `grow`).** Set-space moves on one width's head: one vertex is taken out of the head, the network
orders the larger rest, and the move is kept when no step of the rest exceeds the width. Candidates with the fewest
neighbours in the torso are tried first.

**5.4 Polishing (arm `ls`).** The archive's elite orderings are improved by the engine's local searches (the ones
EA-1 and EA-2 use); a polished ordering is read again.

**5.5 Who works when.** A bandit gives each arm a share of the work proportional to the hypervolume it gained per
unit of work over about its last 4,000 units, with a floor of 30 per cent for weight perturbation (the only arm that
lowers the endpoint reliably) and 5 per cent for the others. Work is counted in rollouts and exact evaluations, not
in seconds, so the same seed gives the same run however loaded the machine is (`tests/test_gbs_extract.py` checks
this, also across a checkpoint and restore); the time budget only decides where the run stops.

**5.6 Optional: gradient-boosted trees (`gbdt`).** A second evolution strategy on a network that grows regression
trees (LightGBM) fitted to reward-weighted firing states, and a tree step in the plasticity arm that fits the
node-perturbation estimate as a function of the dendritic inputs (a functional gradient; Friedman 2001, Kersting and
Driessens 2008). Trees can split on the target width, so a network with trees is decoded at four targets. Off by
default; section 6.3 gives the numbers so far, and phase A of the campaign decides by the rule fixed in
`PROTOCOL.md` section 8 whether they join the default.

## 6. What the development runs show

All runs: one core of a two-core cloud sandbox (per core about 1.3 to 2.5 times faster than the campaign server),
seed 1 unless stated, the final code. The comparison columns are the campaign server's OLA 2027 results for the nine
earlier methods (snapshot of 11 November; at 16 hours the eight CPU methods' scores are that campaign's own level
scores, results/fair_synthetic.csv). Every score is the score of a stored submission; @@CHECKS_TEXT@@

### 6.1 The ESA instances

@@ESA_TABLE@@

### 6.2 All 33 development instances, three CPU-minutes per run

@@DEV_TABLE@@

### 6.3 What each part contributes

@@ABLATION_TABLE@@

### 6.4 The readout without the network

@@CONTROL_TABLE@@

### 6.5 Seeds

@@SEED_TABLE@@

### 6.6 Before any learning

@@START_TABLE@@

### 6.7 Speed: how long it takes to reach the leaderboard

CPU time on one core of this sandbox (about 1.3 to 2.5 times faster than a core of the campaign server; add 0.4, 0.5
and 2.3 CPU-seconds of structure precomputation, which five of the ten methods share and which no budget counts)
until the anytime curve first reaches the target, against the time the nine methods of the OLA 2027 campaign needed
(their anytime curves, snapshot of 11 November; one core each, cuda-torso on the V100). A curve is written at most
every 5 seconds or 1 per cent of the elapsed time, so every time is an upper bound by at most that.

@@SPEED_TABLE@@

Three short runs of the final code confirm the first row of each instance with stored submissions, each scored with
ESA's own evaluation code: after 6 CPU-seconds small-graph scores -1,829,920, after 190 CPU-seconds medium-graph
-1,745,791, and after 7 CPU-seconds large-graph -5,496,094, each better than the board's first place and, on
large-graph, than NE-1 after 602.5 CPU-hours. The leaderboard's own entries came from unknown hardware and run times
and are compared by score only. The same seed gives the same run measured in work (rollouts and evaluations), not in
seconds: two runs of seed 1 on medium-graph agree at every point of their curves as a function of the evaluations
done, but one did 10 per cent more evaluations per CPU-second on a less loaded machine (-1,744,778 against
-1,745,791 at about 180 seconds). The campaign runs every method under the same load, one run per physical core.

## 7. Relation to earlier work, and what is new

Torso decompositions come from structure-guided MaxSAT solving (Bannach and Hecher 2024), where the torso is solved by
dynamic programming over its tree decomposition and the rest by a subsolver; ESA's SpOC-3 posed them as a
bi-objective optimisation problem, and Bannach, Grover and Hecher (2024) relate the structure of such reductions to
neuromorphic and quantum accelerators. Elimination orderings by greedy potentials are classical (min-degree,
min-fill; Bodlaender and Koster 2010), as are the elimination tree and its computation (Liu 1990) and the filled graph
(Rose, Tarjan and Lueker 1976). That the union of the bags of a connected subtree of a tree decomposition has a torso
covered by the restricted decomposition is folklore of graph minor theory; what is new here is to use it as a
readout: every ordering's decomposition searched, for all widths in one pass, as part of an optimisation method.
Learned elimination policies exist: a graph-convolutional policy trained by reinforcement learning for treewidth
(Khakhulin, Schutski and Oseledets 2019), reinforcement learning for fill-in (ReFill, 2025), graph policy optimisation
for fill-reducing orderings of sparse matrices (arXiv 2605.17362, May 2026), and NE-1 of the OLA 2027 study; all
read an ordering at its end, none reads its decomposition. Weight and node perturbation are standard learning rules for networks without backpropagation (Williams 1992;
Werfel, Xie and Seung 2005; Fiete and Seung 2006); rank utilities and mirrored sampling come from evolution
strategies (Wierstra et al. 2014; Salimans et al. 2017); adaptive thresholds are intrinsic plasticity (Triesch 2005).
Spiking networks have been used for graph algorithms and constraint problems (Hamilton, Mintz and Schuman 2019;
Aimone et al. 2021; Davies et al. 2021; minimum spanning trees by a pipelined Kruskal's algorithm, arXiv 2505.10771,
2025); as far as searches on 15, 17 and 18 November 2026 found, none treats vertex elimination, treewidth or torso
decompositions. Gradient-boosted trees as policy approximators also exist (Gradient
Boosting Reinforcement Learning, Fuhrer, Tessler and Dalal 2024).

To my knowledge new: torso extraction as a readout (Propositions 1 and 2 as used here, the one-pass algorithm for
all widths, the verification of claims); the formulation of elimination with fill-in as a spiking network with
coincidence-based structural plasticity and its exact event-driven decoder; the fill-bound and outside-share inputs;
per-width threshold plasticity with sharing between widths. The references are to be checked against the sources
before the thesis text is final.

## 8. Limitations

The potential is learned per instance; nothing is transferred between instances. The test families come from the
generators of the development instances, two of them rewirings of one template each; the PACE family adds graphs of
other origins, but sparse ones of small treewidth. Two of the three competitors' methods are re-runs built from
descriptions, not their code; the only comparison with their own results is the ESA leaderboard, on three instances.
The neuromorphic claim is about the formulation and its simulation, not about hardware, and the precision a learned
network needs varies from run to run (section 4). The method's settings were chosen on the development instances,
whose generators also made the test families. On the large synthetic family the nine earlier methods are weak: the
start alone beats their first hour (section 6.6), so a win there says more about the readout and the classical
starts than about learning, which the start anchor separates. The development numbers are short runs on a machine
that is not the campaign server; phase A repeats them there at the campaign's budgets.
