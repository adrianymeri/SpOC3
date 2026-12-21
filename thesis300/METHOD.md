# SpikeTorso: a spiking elimination network read by torso extraction

*Draft of the method chapter, 17 November 2026, revised 21 December 2026 (sections 4.1, 6.1, 6.8, 6.9, 7 and 8). Everything measured here was measured on development instances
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

| Method | small-graph | synth-1 | medium-graph | synth-4 | large-graph | synth-6 |
|---|---:|---:|---:|---:|---:|---:|
| CMA-ES stand-in | +102 | +984 | +1,679 | +14,095 | +17,746 | +13,700 |
| Team HRI (re-impl.) | +338 | +244 | +288 | +3,447 | +6,194 | +50,589 |
| cuda-torso (GPU) | +32 | +437 | +972 | +4,796 | +24,387 | +29,920 |
| Hill Climbing | +2,116 | +1,099 | +65,254 | +65,898 | +412,651 | +599,983 |
| EA-1 | +1,248 | +172 | +1,186 | +5,630 | +50,831 | +57,357 |
| EA-2 | +130 | +1,220 | +52,197 | +54,376 | +830 | +31,369 |
| EA-3 | +488 | +1,269 | +1,607 | +10,101 | +28,119 | +40,633 |
| NE-1 | +74 | +60 | +1,319 | +12,137 | +0 | +15,854 |
| NE-2 | +413 | +36 | +82 | +5,815 | +458 | +13,380 |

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
of section 6: the incumbent, the specialists, the archive's elites). The method therefore acts only on verified keys. Whenever a claim that beats its ordering's own end would become a key -- the reading a plasticity round starts from, the rollout a round keeps, a head the sharing step hands to another width -- the extracted ordering is written out and evaluated first (`te_gbs_torso_at`; one unit of work), and the key is what that evaluation gives. Only the fitness of a candidate network and the ranking of the rollouts inside a round still use claims: verifying those too was worse on five of six development runs, and a phantom there can mislead a ranking but never a key or the archive. In the 59 final development runs of section 6 with the readout and plasticity on, this took 0 to 1,713 verifications per run (median 213; at most 2.1 per cent of the run's work), and 32 of the 24,149 verified claims were phantoms, all on instances of the large synthetic family (synth-6, synth-7, synth-24, synth-25, synth-26, synth-27, synth-28, synth-30).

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

| Instance | n | edges | spikes delivered | per neuron | neuron updates | synapses created (fill) | largest fan-in at firing | largest fan-in at any time | directed synapses at the end / n^2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small-graph | 1,357 | 2,280 | 9,819 | 7 | 11,687 | 7,539 | 15 | 16 | 0.011 |
| medium-graph | 1,399 | 13,799 | 174,294 | 125 | 175,693 | 160,495 | 229 | 290 | 0.178 |
| large-graph | 2,426 | 253,895 | 285,733 | 118 | 288,159 | 31,838 | 499 | 571 | 0.097 |
| synth-4 | 1,399 | 13,799 | 243,130 | 174 | 244,529 | 229,331 | 289 | 303 | 0.248 |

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

### 4.1 Three exact protocols, and why the synapses have to grow

The fill rule asks the chip to create synapses while it runs. Two other protocols keep every synapse fixed (the
graph's own edges) and are just as exact. All three are implemented, and they pick the same neuron at every step
(`campaign/relay_snn.py`; `campaign/tests/test_relay_snn.py` runs 200 rollouts on 40 random graphs with every wave
simulated spike by spike, and rollouts of learned networks on five development instances, with no difference in
any ordering or degree).

- **P1, growing synapses** (the method). The firing neuron's spike reaches its neighbours in the filled graph;
  receivers that were not connected get a synapse. A rollout costs one event per synapse of each firing neuron, so
  its events are the edges of the filled graph.
- **P2, fixed synapses and relay neurons.** A neuron that fires does not leave: it becomes a relay that passes on
  every spike it receives. The neighbours of v in the filled graph are exactly the live neurons that v reaches
  through relays (Rose, Tarjan and Lueker 1976), so a spike that floods v's relay component arrives where P1's
  would. Degrees need more than reach. After v fires, a live neighbour a has degree deg(a) + d(v) - 2 - m(a), where
  m(a) = |N(a) ∩ N(v)| counts its neighbours that v's spike also reached; every receiver sends a marker in a time slot
  of its own, through relays, and a neuron's marker count is its m(a). The outside share follows as
  deg'(a) - (d(v) - 1).
- **P3, element lists.** Each relay component keeps the list of the live neurons on its boundary: the element of
  the quotient graph that minimum-degree codes for sparse matrices use (George and Liu 1981; Amestoy, Davis and
  Duff 1996). Reach is read from the lists of the components next to a neuron instead of flooding them, and merging
  components merges their lists.

Measured per rollout on three learned networks of each ESA instance (the specialists of the smallest, a middle and
the largest target width; `dev/probe/relay_counts.py`, `dev/probe/relay_counts.json`):

| Instance | P1 events | P1 synapses at the end | P2 events | P2 / P1 | P3 events | P3 / P1 | P3 list writes | longest list |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small-graph | 7,403 to 34,553 | 14,806 to 69,106 | 3.0 to 18.8 million | 405 to 544 | 0.17 to 2.6 million | 23 to 75 | 73,050 to 337,913 | 178 to 1,492 |
| medium-graph | 77,916 to 172,175 | 155,832 to 344,350 | 1.08 to 1.29 billion | 7,489 to 14,946 | 18.9 to 35.8 million | 208 to 254 | 457,640 to 939,024 | 421 to 1,973 |
| large-graph | 285,590 to 290,984 | 571,180 to 581,968 | 29.1 to 53.2 billion | 101,825 to 186,148 | 216 to 239 million | 756 to 821 | 807,327 to 1,570,885 | 1,975 to 2,070 |

In every rollout the relay components merge into one that spans the whole graph, so P2's floods grow with the graph
rather than with the fill, and on large-graph a rollout needs 10^5 times P1's events. Element lists remove the
floods but not the reading of the lists, which still costs 10^2 to 10^3 times P1, and a neuron must hold a list of
up to 2,070 entries, almost four times P1's largest fan-in (571). Of the three exact protocols, only the one with
structural plasticity keeps the cost at the size of the filled graph. A chip without synapse creation should run P3
and pay two to three orders of magnitude in events. These are counts from simulation, not hardware measurements.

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
made it the specialist, or at its own width; a round first measures both and works on the better one. Both readings are verified keys (section 3.3): a round never starts from, and never keeps, a head that only a claim holds.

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
scores, results/fair_synthetic.csv). Every score is the score of a stored submission; each was re-scored twice more after the runs. `validate.py` (the esa_eval port, together with an independent
set-based walk that shares no code with it) agrees with all 65 submissions of the final runs and the 3 short runs of
section 6.7, and finds every vector legal; ESA's own published evaluation code (`graph_torso_udp` of `py_small.py`,
`py_medium.py` and `py_large.py`, unmodified, their SHA-256 checked) gives the same score to the unit for these 68
and for the 9 submissions of the readout controls, and none of the 77 has a vector over the cap
(`dev/validate_final.log`, `dev/esa_official_final.log`).

### 6.1 The ESA instances

| Instance | SpikeTorso, 3 CPU-min | SpikeTorso, 10 CPU-min | Best of the OLA 2027 study, final (about 718.5 CPU-h per run) | Best competitor re-run, final | ESA leaderboard, first place (13 Oct 2026) | Certified ceiling (section 6.9) |
|---|---:|---:|---:|---:|---:|---:|
| small-graph | -1,829,920 | not run | -1,829,009 (NE-1) | -1,829,669 (cuda-torso, GPU) | -1,829,919 (Spacekangaroos) | -1,837,167 |
| medium-graph | -1,744,778 | -1,749,709 | -1,746,819 (NE-2) | -1,726,026 (cuda-torso, GPU) | -1,745,122 (Team HRI) | -1,950,910 |
| large-graph | -5,498,703 | -5,501,599 | -5,495,953 (NE-1) | -5,455,124 (CMA-ES stand-in) | -5,493,062 (Spacekangaroos) | -5,619,030 |

After three CPU-minutes SpikeTorso is ahead of the leaderboard's first place on small-graph (by 1) and on
large-graph (by 5,641), and ahead of every run of the OLA 2027 study, which searched about 718.5 CPU-hours per run
(cuda-torso on a GPU). On medium-graph three minutes are not enough: SpikeTorso is behind NE-2's final run by 2,041
and behind the first place by 344; after ten minutes it is ahead of both, by 2,890 and 4,587. These are single runs
on a machine other than the campaign server; the campaign repeats them there (section 6 of `PROTOCOL.md`, ESA
instances).

### 6.2 All 33 development instances, three CPU-minutes per run

| Instance | Family | SpikeTorso, 3 CPU-min | Best of nine, 1 h | 8 h | 16 h | Lead over the 16 h best |
|---|---|---:|---:|---:|---:|---:|
| small-graph | small | -1,829,920 | -1,829,303 | -1,829,597 | -1,829,626 (cuda-torso (GPU)) | +294 |
| medium-graph | medium | -1,744,778 | -1,731,454 | -1,735,323 | -1,736,564 (NE-2) | +8,214 |
| large-graph | large | -5,498,703 | -5,456,505 | -5,476,331 | -5,486,803 (NE-1) | +11,900 |
| synth-1 | small | -1,828,689 | -1,827,590 | -1,828,116 | -1,828,117 (NE-1) | +572 |
| synth-2 | small | -1,828,578 | -1,827,467 | -1,827,565 | -1,827,672 (NE-2) | +906 |
| synth-3 | small | -1,828,521 | -1,827,675 | -1,827,758 | -1,827,870 (NE-1) | +651 |
| synth-4 | medium | -1,677,653 | -1,656,270 | -1,662,931 | -1,666,519 (NE-2) | +11,134 |
| synth-5 | medium | -1,681,765 | -1,653,161 | -1,660,510 | -1,662,525 (NE-1) | +19,240 |
| synth-6 | large | -5,445,506 | -5,408,548 | -5,414,638 | -5,417,011 (NE-2) | +28,495 |
| synth-7 | large | -5,458,735 | -5,417,112 | -5,425,501 | -5,427,218 (NE-2) | +31,517 |
| synth-8 | small | -1,828,601 | -1,828,234 | -1,828,270 | -1,828,273 (NE-1) | +328 |
| synth-9 | small | -1,828,726 | -1,827,989 | -1,828,169 | -1,828,184 (NE-1) | +542 |
| synth-10 | small | -1,828,525 | -1,827,805 | -1,827,971 | -1,827,977 (NE-2) | +548 |
| synth-11 | small | -1,828,895 | -1,828,120 | -1,828,137 | -1,828,143 (NE-1) | +752 |
| synth-12 | small | -1,828,663 | -1,827,675 | -1,828,294 | -1,828,295 (NE-1) | +368 |
| synth-13 | small | -1,828,502 | -1,827,577 | -1,828,164 | -1,828,178 (NE-1) | +324 |
| synth-14 | small | -1,828,597 | -1,827,794 | -1,827,856 | -1,828,118 (NE-1) | +479 |
| synth-15 | medium | -1,681,909 | -1,649,341 | -1,660,002 | -1,661,148 (NE-2) | +20,761 |
| synth-16 | medium | -1,674,187 | -1,652,229 | -1,659,727 | -1,661,016 (NE-2) | +13,171 |
| synth-17 | medium | -1,675,916 | -1,653,764 | -1,661,072 | -1,663,146 (NE-1) | +12,770 |
| synth-18 | medium | -1,676,974 | -1,652,082 | -1,660,928 | -1,663,136 (NE-2) | +13,838 |
| synth-19 | medium | -1,677,890 | -1,655,653 | -1,659,721 | -1,661,851 (NE-2) | +16,039 |
| synth-20 | medium | -1,674,959 | -1,648,700 | -1,658,135 | -1,659,729 (NE-1) | +15,230 |
| synth-21 | medium | -1,681,975 | -1,661,868 | -1,668,259 | -1,669,240 (NE-2) | +12,735 |
| synth-22 | medium | -1,673,363 | -1,654,571 | -1,662,099 | -1,663,952 (NE-2) | +9,411 |
| synth-23 | large | -5,455,663 | -5,406,397 | -5,424,969 | -5,427,851 (NE-2) | +27,812 |
| synth-24 | large | -5,455,938 | -5,399,438 | -5,419,329 | -5,421,457 (NE-2) | +34,481 |
| synth-25 | large | -5,448,865 | -5,415,326 | -5,422,969 | -5,429,660 (NE-2) | +19,205 |
| synth-26 | large | -5,457,639 | -5,404,949 | -5,415,779 | -5,418,938 (NE-1) | +38,701 |
| synth-27 | large | -5,459,720 | -5,397,221 | -5,405,305 | -5,413,958 (NE-2) | +45,762 |
| synth-28 | large | -5,452,605 | -5,395,897 | -5,419,526 | -5,420,682 (NE-2) | +31,923 |
| synth-29 | large | -5,448,055 | -5,391,089 | -5,414,869 | -5,416,815 (NE-2) | +31,240 |
| synth-30 | large | -5,446,604 | -5,411,790 | -5,419,674 | -5,426,962 (NE-2) | +19,642 |

- small: 11 instances; SpikeTorso after 3 minutes is better than the best of the nine after 1 h on 11, after 8 h on 11, after 16 h on 11; its lead over the 16 h best is +294 to +906 (median +542).
- medium: 11 instances; SpikeTorso after 3 minutes is better than the best of the nine after 1 h on 11, after 8 h on 11, after 16 h on 11; its lead over the 16 h best is +8,214 to +20,761 (median +13,171).
- large: 11 instances; SpikeTorso after 3 minutes is better than the best of the nine after 1 h on 11, after 8 h on 11, after 16 h on 11; its lead over the 16 h best is +11,900 to +45,762 (median +31,240).

In all: 33 instances, better than the 16-hour best of nine on 33.

### 6.3 What each part contributes

| Variant | synth-1 (small) | synth-4 (medium) | synth-6 (large) | endpoint widths |
|---|---:|---:|---:|---|
| SpikeTorso | -1,828,689 | -1,677,653 | -5,445,506 | 10 / 285 / 499 |
| with boosted trees | -1,828,691 | -1,678,122 | -5,446,647 | 10 / 291 / 499 |
| no torso extraction | -1,828,584 | -1,670,549 | -5,424,001 | 10 / 291 / 499 |
| no plasticity | -1,828,649 | -1,676,569 | -5,448,909 | 10 / 291 / 499 |
| no growth | -1,828,621 | -1,677,399 | -5,445,808 | 10 / 288 / 499 |
| no polishing | -1,828,687 | -1,677,371 | -5,449,611 | 10 / 287 / 499 |
| weight perturbation only | -1,828,683 | -1,681,755 | -5,446,091 | 10 / 285 / 499 |
| no spike timing | -1,828,655 | -1,677,970 | -5,448,936 | 10 / 288 / 499 |
| no fill inputs | -1,828,403 | -1,663,482 | -5,443,259 | 10 / 310 / 499 |
| 8-bit weights | -1,828,693 | -1,675,384 | -5,448,794 | 10 / 293 / 499 |

At three minutes and one seed the differences to the full method (positive: the variant is better) are: with boosted trees +2 / +469 / +1,141; no torso extraction -105 / -7,104 / -21,505; no fill inputs -286 / -14,171 / -2,247; no plasticity -40 / -1,084 / +3,403; no growth -68 / -254 / +302; no polishing -2 / -282 / +4,105; weight perturbation only -6 / +4,102 / +585; no spike timing -34 / +317 / +3,430; 8-bit weights +4 / -2,269 / +3,288. Against the spread between two seeds (12 / 828 / 3,234, section 6.5) two parts clearly matter: the readout, and the fill inputs, the two inputs that come from the structural plasticity (a neuron's bound on its own fill and the outside share; without them synth-4 loses 14,171). Spike timing, plasticity, growth, polishing and boosted trees lie within the spread, and on synth-4 weight perturbation alone is ahead by 4,102: at three minutes the other arms do not yet pay on the medium family. Weights rounded to 8 bits, with the search judging every candidate that way, cost 2,269 on synth-4 and nothing measurable on the other two. Phase A (33 development instances at 1 and 2 hours, on the campaign's machine) applies the rule of `PROTOCOL.md` section 8 to all of these, and phase C measures every part on 90 test instances.

### 6.4 The readout without the network

| Method, 3 CPU-min here | synth-1 (small) | synth-4 (medium) | synth-6 (large) |
|---|---:|---:|---:|
| NE-1 | -1,826,954 | -1,641,623 | -5,376,359 |
| NE-1 + readout | -1,827,273 | -1,661,760 | -5,436,897 |
| NE-2 + readout | -1,826,821 | -1,653,421 | -5,437,800 |
| SpikeTorso, no torso extraction | -1,828,584 | -1,670,549 | -5,424,001 |
| SpikeTorso | -1,828,689 | -1,677,653 | -5,445,506 |

The readout lifts NE-1 by 319 / 20,137 / 60,538 at three minutes. SpikeTorso stays ahead of the better of the two earlier methods with the readout by 1,416 / 15,893 / 7,706. Without its readout it is still ahead of them on synth-1 and synth-4, but not on synth-6 (-5,424,001 against -5,436,897 and -5,437,800): on the large family the readout is most of the difference at this budget, and phase R measures how much remains at 1, 2 and 4 hours.

### 6.5 Seeds

| Seed | synth-1 (small) | synth-4 (medium) | synth-6 (large) |
|---|---:|---:|---:|
| 1 | -1,828,689 | -1,677,653 | -5,445,506 |
| 2 | -1,828,677 | -1,678,481 | -5,448,740 |

Two seeds differ by 12 / 828 / 3,234, a small part of SpikeTorso's lead over the 16-hour best of the nine on these instances (+572 / +11,134 / +28,495). Phase G repeats this with five seeds on all 300 test instances.

### 6.6 Before any learning

Before it has learned anything SpikeTorso holds its starting orderings (min-degree with random ties, the clique-quota constructions, the two classical rules as networks), each banked with the readout: the "init" row of its anytime curve, at most a few CPU-seconds in. The table lists the instances where that start alone already beats the best of the nine after 16 hours, and for comparison the ESA instances and synth-1, synth-4 and synth-6; the start without the readout is the same row of the `noextract` ablation, which ran on those three only.

| Instance | Family | Start, no readout | Start, with the readout | SpikeTorso, 3 CPU-min | Best of nine, 1 h | 16 h |
|---|---|---:|---:|---:|---:|---:|
| small-graph | small |  | -1,824,591 | -1,829,920 | -1,829,303 | -1,829,626 |
| medium-graph | medium |  | -1,707,186 | -1,744,778 | -1,731,454 | -1,736,564 |
| large-graph | large |  | -5,433,239 | -5,498,703 | -5,456,505 | -5,486,803 |
| synth-1 | small | -1,819,889 | -1,821,857 | -1,828,689 | -1,827,590 | -1,828,117 |
| synth-4 | medium | -1,553,354 | -1,636,569 | -1,677,653 | -1,656,270 | -1,666,519 |
| synth-6 | large | -5,335,752 | -5,419,866 | -5,445,506 | -5,408,548 | -5,417,011 |
| synth-7 | large |  | -5,432,737 | -5,458,735 | -5,417,112 | -5,427,218 |
| synth-26 | large |  | -5,428,862 | -5,457,639 | -5,404,949 | -5,418,938 |
| synth-27 | large |  | -5,425,246 | -5,459,720 | -5,397,221 | -5,413,958 |
| synth-29 | large |  | -5,419,352 | -5,448,055 | -5,391,089 | -5,416,815 |

The start alone beats the best of the nine after 16 hours on: small: 0 of 11 (after 1 h: 0); medium: 0 of 11 (after 1 h: 0); large: 5 of 11 (after 1 h: 10).

So on the large synthetic family the classical starts read by the readout already beat the nine methods' first hour, and on half of the instances their sixteenth; the learning then adds 23,000 to 36,000 to the start within three minutes there (65,000 on large-graph), which is what puts SpikeTorso 11,900 to 45,762 ahead of the 16-hour best. On the small and medium families the start is behind the nine's first hour everywhere, and the whole lead is learned. The campaign reports the start for every instance (`results/table_start.csv`), and the thesis does not credit the network with a win the start alone already has.

### 6.7 Speed: how long it takes to reach the leaderboard

CPU time on one core of this sandbox (about 1.3 to 2.5 times faster than a core of the campaign server; add 0.4, 0.5
and 2.3 CPU-seconds of structure precomputation, which five of the ten methods share and which no budget counts)
until the anytime curve first reaches the target, against the time the nine methods of the OLA 2027 campaign needed
(their anytime curves, snapshot of 11 November; one core each, cuda-torso on the V100). A curve is written at most
every 5 seconds or 1 per cent of the elapsed time, so every time is an upper bound by at most that.

| Instance | Target | SpikeTorso, one core here | The nine methods of the OLA 2027 campaign, one core (GPU for cuda-torso) |
|---|---|---:|---|
| small-graph | -1,829,919 (Spacekangaroos, ESA board) | 5 CPU-s | none of the nine |
| small-graph | -1,829,917 (jakeforsey, ESA board) | 5 CPU-s | none of the nine |
| small-graph | -1,829,665 (cuda-torso, best of the OLA 2027 campaign) | 5 CPU-s | cuda-torso after 41.5 GPU-h |
| medium-graph | -1,745,122 (Team HRI, ESA board) | 3.1 CPU-min | NE-2 after 621.6 CPU-h |
| medium-graph | -1,736,698 (jakeforsey, ESA board) | 10 CPU-s | NE-1 after 35.8 CPU-h; NE-2 after 16.7 CPU-h |
| medium-graph | -1,746,780 (NE-2, best of the OLA 2027 campaign) | 8.0 CPU-min | NE-2 after 621.6 CPU-h |
| large-graph | -5,493,062 (Spacekangaroos, ESA board) | 6 CPU-s | NE-1 after 498.1 CPU-h; NE-2 after 177.9 CPU-h |
| large-graph | -5,491,042 (Team HRI, ESA board) | 6 CPU-s | NE-1 after 70.4 CPU-h; NE-2 after 143.6 CPU-h |
| large-graph | -5,495,794 (NE-1, best of the OLA 2027 campaign) | 12 CPU-s | NE-1 after 602.5 CPU-h |

Three short runs of the final code confirm the first row of each instance with stored submissions, each scored with
ESA's own evaluation code: after 6 CPU-seconds small-graph scores -1,829,920, after 190 CPU-seconds medium-graph
-1,745,791, and after 7 CPU-seconds large-graph -5,496,094, each better than the board's first place and, on
large-graph, than NE-1 after 602.5 CPU-hours. The leaderboard's own entries came from unknown hardware and run times
and are compared by score only. The same seed gives the same run measured in work (rollouts and evaluations), not in
seconds: two runs of seed 1 on medium-graph agree at every point of their curves as a function of the evaluations
done, but one did 10 per cent more evaluations per CPU-second on a less loaded machine (-1,744,778 against
-1,745,791 at about 180 seconds). The campaign runs every method under the same load, one run per physical core.

### 6.8 Networks frozen on one instance, decoded on others with no learning

Everything above learns on the instance it is scored on. Here the networks learned in one three-minute run on a
family's ESA instance (the whole final population of per-width specialists: 22 on small-graph, 162 on medium-graph,
105 on large-graph; `thesis300/frozen/`, hashes in `SHA256SUMS`) are decoded on the ten synthetic instances of the
family with nothing learned there: every network at the family's target widths, each rollout read by torso
extraction and banked exactly, and the stored submission re-scored by the engine (`zeroshot300.py`; results in
`dev/zeroshot/`). The fair baseline with no learning is SpikeTorso's own start anchor (section 6.6), which on the
large family already beats the 16-hour best on five of the ten instances.

| Family | Networks | Rollouts | CPU-s per instance (median) | Ahead of the start anchor | Ahead of the best of nine at 1 h | at 8 h | at 16 h | Median lead over the 16 h best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | 22 | 44 | 0.1 | 2 of 10 | 0 of 10 | 0 | 0 | -0.37% |
| medium | 162 | 324 | 4.0 | 10 of 10 | 9 of 10 | 4 | 0 | -0.23% |
| large | 105 | 840 | 24.1 | 10 of 10 | 10 of 10 | 10 | 10 | +0.22% |

On the large family, networks frozen on large-graph read a new graph in about 25 seconds of one core, add a median
0.21 per cent to the start anchor and beat the best of the nine methods after 16 CPU-hours on every instance. On the
medium family, where the anchor beats nothing, they add a median 1.1 per cent to it and beat the first hour on nine
of ten. On the small family they do not beat the anchor: its synthetic graphs, from the generator of the test
family, form one block of about 1,150 vertices, while small-graph is eight grids (8 x 8 to 15 x 15) joined by a
tree, so the networks learned there meet a different structure. Learning on the instance still wins everywhere:
SpikeTorso's three minutes beat the frozen networks on all 30 instances. What the frozen networks show is that a
learned network carries a rule for a family of graphs, not a memorised ordering. The campaign tests this on the
300 test instances as phase Z (`PROTOCOL.md`), with these files, frozen before the unlock.

### 6.9 How far from the best possible score: certified per-width ceilings

The OLA 2027 study bounded the score by the endpoint wall: every point has t >= L - w for a treewidth lower bound
L (`bound.py`). That wall is weak away from t = 0. `bound_width.py` bounds the head separately at every width w and
takes the largest hypervolume 20 points can have above the resulting staircase (exact, by dynamic programming over
widths). It uses five bounds, each valid for every decision vector, and keeps the strongest at each width:

1. clique packings: for vertex-disjoint cliques K_i, t >= sum_i max(0, |K_i| - 1 - w), plus the degeneracy of the
   rest of the graph (deleting a vertex lowers treewidth by at most one);
2. edge counting: the torso contains G[X], which has at most w|X| - w(w+1)/2 edges at treewidth w, while t deleted
   vertices remove at most the t largest degrees' worth of edges;
3. connectivity: the torso of a connected graph is connected, so at width 0 it keeps one vertex per component;
4. linked sets. **Lemma.** If every two non-adjacent vertices of a set Y are joined in G by w + 1 internally
   disjoint paths, a torso of width at most w contains at most w + 1 vertices of Y. *Proof.* Take a tree
   decomposition of the torso of width at most w with no bag inside a neighbouring bag; then each adhesion has at
   most w vertices. A set of torso vertices separates two torso vertices in the torso exactly when it separates
   them in G (a path of G passes through torso vertices that form a walk in the torso, and a torso edge lifts to a
   path through the head). If two vertices of X ∩ Y shared no bag, an adhesion of at most w vertices would
   separate them in G, against the w + 1 paths. So their subtrees meet pairwise, and by the Helly property of
   subtrees one bag holds all of X ∩ Y. ∎ Disjoint sets add up: t >= sum_i max(0, |Y_i| - w - 1). A 2-connected
   block is such a set for w = 1. For w = 2 and 3 the script keeps the vertices of a block whose degree is at least
   w + 1 and prunes them with max-flow tests against the first w + 1 of them, which suffices (a separator of at
   most w vertices misses one of those);
5. grid blocks: a block that is exactly the k x k grid (checked edge by edge from rebuilt coordinates) has
   treewidth k.

Checked against exhaustive search (every vertex set, exact treewidth of its torso) on 300 random graphs of up to 8
vertices and on grids, the Petersen graph, the cube, wheels and K3,3: no bound exceeds the true optimum at any width,
and on the named graphs the bounds equal the optimum at widths 0 and 1 on all of them and at width 2 on five of the seven.

| | small family | medium family | large family |
|---|---:|---:|---:|
| SpikeTorso (3 CPU-min), median gap to the ceiling | 0.56% | 14.02% | 2.91% |
| largest gap | 0.57% | 14.24% | 3.09% |
| best of nine at 16 h, median gap | 0.59% | 14.77% | 3.52% |

On the ESA instances the gaps are 0.39 per cent (small-graph), 10.31 per cent (medium-graph, ten-minute run) and 2.09
per cent (large-graph, ten-minute run); the leaderboard's first places are at 0.39, 10.55 and 2.24 per cent. The
ceiling moves the OLA 2027 study's bound by 4,267 on small-graph, 4,200 on medium-graph and 135,391 on large-graph.
Some points are proved optimal for their width: on small-graph, (0, 1356) is n - 1, (1, 1084) meets the block bound
and the endpoint width 15 is the treewidth of its 15 x 15 grid; on large-graph the six points at widths 299 to 499
meet the clique bound exactly (t = 300, 234, 168, 100, 50, 0). On the medium family the bound is the weak side: no
method certifies the treewidth of its random part (the lower bound is 63 to 73, the best orderings found have widths
229 to 294), so its gap of 10 to 14 per cent says more about the bound than about the methods. Certificates (every
clique and linked set) are in `dev/bounds/`.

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

Certified bounds for this problem were the endpoint wall of the OLA 2027 study; per-width lower bounds on the head
connect to the vertex deletion problems towards bounded treewidth (feedback vertex set at width 1), but here the
deleted vertices are eliminated, not removed, and the bound must hold for the torso, which keeps every path through
them. Quotient graphs with element lists are how minimum-degree codes keep elimination within the original memory
(George and Liu 1981; Amestoy, Davis and Duff 1996).

To my knowledge new: torso extraction as a readout (Propositions 1 and 2 as used here, the one-pass algorithm for
all widths, the verification of claims); the formulation of elimination with fill-in as a spiking network with
coincidence-based structural plasticity and its exact event-driven decoder; the two fixed-synapse protocols (relay
neurons with time-slotted markers, and element lists) and the measured separation of 10^2 to 10^5 in events that
makes structural plasticity the protocol of choice (section 4.1); the fill-bound and outside-share inputs; per-width
threshold plasticity with sharing between widths; transfer of frozen networks to new instances of a family
(section 6.8); the linked-set lemma and the per-width certified ceilings of torso fronts (section 6.9). The
references are to be checked against the sources before the thesis text is final.

## 8. Limitations

The method learns per instance. Networks frozen on one instance transfer to new instances of the large and medium families (section 6.8) but not of the small one, whose generator does not reproduce the grid structure of small-graph; transfer between families was not tried. The test families come from the
generators of the development instances, two of them rewirings of one template each; the PACE family adds graphs of
other origins, but sparse ones of small treewidth. Two of the three competitors' methods are re-runs built from
descriptions, not their code; the only comparison with their own results is the ESA leaderboard, on three instances.
The neuromorphic claim is about the formulation and its simulation, not about hardware, and the precision a learned
network needs varies from run to run (section 4). The method's settings were chosen on the development instances,
whose generators also made the test families. On the large synthetic family the nine earlier methods are weak: the
start alone beats their first hour (section 6.6), so a win there says more about the readout and the classical
starts than about learning, which the start anchor separates. The development numbers are short runs on a machine
that is not the campaign server; phase A repeats them there at the campaign's budgets. The certified ceiling is loose on the medium family, where no
known method certifies the treewidth of the random part (section 6.9), and the event counts of section 4.1 come from
simulation: no chip was used.
