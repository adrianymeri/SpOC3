# GBS: a spiking elimination network read by torso extraction

*Draft of the method chapter, 15 November 2026. Everything measured here was measured on development instances
(the three ESA instances and synth-1 to synth-30); nothing in it comes from the 300 test instances, which no method
has seen (see `PROTOCOL.md`). `gbs` is the method's key in the code; its first version had gradient-boosted trees in
every neuron's potential, which are now an option that is off by default (section 5.6, section 6.3).*

## 1. The idea in one paragraph

A torso decomposition is scored through an elimination ordering of the graph's vertices. The method has two parts.
A network of spiking neurons produces orderings: one neuron per vertex, the neuron with the highest membrane
potential fires, its vertex is eliminated, its neighbours receive the spike and become connected to each other, and
only their potentials change. And a readout turns each ordering into a whole front: an ordering is a tree
decomposition, and every connected part of that decomposition whose bags are small is a torso, wherever in the
ordering it lies. The score reads an ordering only at its end. Reading the whole decomposition is exact and costs a few
per cent of a rollout.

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

**Proposition.** Let an ordering have elimination tree E (the parent of v is the first of v's neighbours at its
elimination to be eliminated after it) and step degrees d. Let T' be a connected subtree of E whose nodes all have
d <= w, r its top node (the one eliminated last), and A the neighbours of r at its elimination. Then X = T' + A has
a torso of width at most w, and the ordering [V - X][T'][A], each part in the original order, has head n - |X| and
no step above w from there on.

*Why.* E with the bags B_v = {v} + (neighbours of v at its elimination) is a tree decomposition of the filled graph.
X is the union of the bags of T' (the later neighbours of any node of T' that lie outside T' are neighbours of r).
Every connected component of G - X lies below or above T' in E and meets X only inside one bag of T', which is a
clique of the filled graph. So the torso of X is a subgraph of the filled graph on X, on which the original order of
T' followed by A is a perfect elimination ordering with degrees at most d. The only thing the proposition does not
give is the cap on the head's steps, so every ordering the readout writes out is evaluated exactly before it is used.

**Algorithm** (`te_gbs_torsos` in `engine/gbs_engine.c`). The elimination tree comes from Liu's algorithm on the
original graph. Nodes and tree edges are bucketed by step degree (an edge by the larger of its ends) and added in
that order to a union-find structure that keeps, per component, its size and its top node; after width w has been
added, the best value |T'| + d(top) seen so far is the largest torso the decomposition holds for w. One pass gives
the heads for all 501 widths. The cost is 0.03 ms on the small family, 0.3 ms on the medium and 1 to 1.6 ms on the
large (measured on a loaded machine), 3 to 6 per cent of a rollout measured at the same time. `tests/test_gbs_extract.py` checks the tree against an independent
definition, the heads against a plain dynamic program, and every ordering written out against the campaign engine
and (a sample) against `esa_eval.py`.

**What it is worth on its own.** Applied to the final submissions (at most 20 orderings each) that the nine methods
of the OLA 2027 campaign had stored on 11 November:

| Method | small-graph | synth-1 | medium-graph | synth-4 | large-graph | synth-6 |
|---|---:|---:|---:|---:|---:|---:|
| fcmaes | +102 | +984 | +1,679 | +14,095 | +17,746 | +13,700 |
| Team HRI | +338 | +244 | +288 | +3,447 | +6,194 | +50,589 |
| Spacekangaroos | +32 | +437 | +972 | +4,796 | +24,387 | +29,920 |
| Hill Climbing | +2,116 | +1,099 | +65,254 | +65,898 | +412,651 | +599,983 |
| EA-1 | +1,248 | +172 | +1,186 | +5,630 | +50,831 | +57,357 |
| EA-2 | +130 | +1,220 | +52,197 | +54,376 | +830 | +31,369 |
| EA-3 | +488 | +1,269 | +1,607 | +10,101 | +28,119 | +40,633 |
| NE-1 | +74 | +60 | +1,319 | +12,137 | +0 | +15,854 |
| NE-2 | +413 | +36 | +82 | +5,815 | +458 | +13,380 |

The gain is large for submissions that are far from converged and small at the top (NE-2's medium-graph after 621
CPU-hours: +82). The readout is therefore not what makes a method better in the limit; it is what lets a method use
every decomposition it computes, at every width. Inside a search it does more than on 20 stored orderings, which
is what the controls `ne1x` and `ne2x` (NE-1 and NE-2 with the readout applied to everything they bank) measure
(section 6.4).

## 4. The network

**Neurons and synapses.** Neuron v stands for vertex v; its synapses are the edges of the current graph. When v
fires at step s, its degree is recorded, v leaves the network, and every pair of its remaining neighbours that was
not connected receives a synapse: two neurons that hear the same spike become connected. This is the elimination
game, so the degrees recorded are exactly the ones the ESA evaluator computes. A neuron whose degree exceeds 500
cannot fire (the evaluator's cap).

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
-1 on the fill bound).

The linear potential cannot see the target width: the input "degree minus target" shifts every potential equally,
and only the clique-quota input (large family) depends on the target per neuron. On the small and medium families the
same ordering comes out at every target. The first version of the method decoded each candidate at four targets; it
was decoding the same ordering four times.

**Decoder.** The network is simulated event by event (`engine/gbs_engine.c`): a priority queue holds the
potentials, and after a spike only the neurons that received it are updated. It is exact
(`tests/test_gbs_decoder.py`: its degrees are the engine's, switching every cache off changes no ordering, an
independent slow decoder in numpy picks the same neuron at every step, a forced head is replayed exactly).

**What "neuromorphic" means here, and what it does not.** The formulation is a winner-take-all spiking network: a
common rising drive makes the neuron with the highest potential cross threshold first (the potential is read out as
a spike latency), its spike resets the drive and silences the neuron for good. The fill-in is a local structural
plasticity rule (coincident input creates a synapse). Every live input is a count or a time available at the neuron.
Learning needs one scalar outcome per rollout and perturbs weights or thresholds. The network runs in simulation on
a CPU; no neuromorphic hardware was used and no claim about energy or speed on such hardware is made. What was
measured to make a hardware mapping costable: a rollout delivers 7 spikes per neuron on small-graph, 113 on
medium-graph and 126 on large-graph; and with the learned weights rounded to 8 bits a rollout's front loses 0.00,
0.08 and 0.0007 per cent of its hypervolume on the three instances (10 bits: at most 0.0002 per cent; 6 bits break
medium-graph).

## 5. Learning

All parts work on the same archive, and every ordering any of them evaluates passes through the readout.

**5.1 Weight perturbation (arm `lin`).** A separable CMA-ES over the 22 weights. A candidate is decoded once; its
decomposition is read at every width the archive currently selects, and its fitness is the hypervolume its own front
earns on those strips, plus at the endpoint up to one unit for having fewer steps at the top two widths (the
direction in which the next smaller width lies). The first run starts at the better of min-degree and min-fill;
BIPOP-style restarts alternate between the incumbent's neighbourhood and the two classical rules with a doubled
population. A network is defined up to a positive factor, so the search is kept at the scale where its largest
weight is 1.

**5.2 Intrinsic plasticity by node perturbation (arm `np`).** For each selected width the method keeps a specialist:
the network, with its own thresholds, whose decomposition holds the smallest head at that width. A round perturbs
all thresholds of one specialist with independent Gaussian noise (24 rollouts in mirrored pairs), ranks the rollouts
by the head they reach at that width, and tries the rank-weighted noise (the node-perturbation estimate of the
gradient) as a step at four sizes. An improved specialist is read at every other width and replaces the specialists
it beats there: heads of neighbouring widths are nearly nested, so what is learned for one width is a start for the
next.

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
node-perturbation estimate as a function of the dendritic inputs. Trees can split on the target width, so a network
with trees is decoded at four targets. Off by default; section 6.3 gives the numbers so far, and phase A of the
campaign decides by the rule fixed in `PROTOCOL.md` section 8 whether they join the default.

## 6. What the development runs show

All runs: one core of a two-core cloud sandbox (per core about 1.3 to 2.5 times faster than the campaign server),
seed 1 unless stated. The comparison columns are the campaign server's OLA 2027 results for the nine earlier methods
(snapshot of 11 November). Every score is the score of a stored submission evaluated by the campaign engine; the
three ESA submissions were also scored with `validate.py` (the `esa_eval.py` port and a set-based walk).

### 6.1 The ESA instances

| Instance | GBS, 3 CPU-min | GBS, 10 CPU-min | Best of nine in the OLA 2027 campaign (11 Nov) | ESA leaderboard, first place (13 Oct 2026) |
|---|---:|---:|---:|---:|
| small-graph | -1,829,920 | not run | -1,829,665 (Spacekangaroos' method, 48 GPU-h) | -1,829,919 (Spacekangaroos) |
| medium-graph | -1,743,186 | -1,746,652 | -1,746,780 (NE-2, 621.6 CPU-h) | -1,745,122 (Team HRI) |
| large-graph | -5,497,044 | -5,500,225 | -5,495,794 (NE-1, 621.5 CPU-h) | -5,493,062 (Spacekangaroos) |

Single runs. The three-minute and ten-minute columns are runs of the final code; an earlier version of the same day's
code had reached -1,747,388 on medium-graph and -5,498,845 on large-graph in ten minutes (both checked with
`validate.py`). small-graph's -1,829,920 is one better than the leaderboard's first place as it was recorded on 13
October 2026; whether it still is first is for the live leaderboard to say. The thesis branch's own probes of PACE
treewidth tools on medium-graph (Tamaki 260, FlowCutter 259 after five minutes) put the endpoint these runs reach
(226 to 229) in context.

### 6.2 All 33 development instances, three CPU-minutes per run

| Instance | Family | GBS, 3 CPU-min | Best of nine, 1 h | 8 h | 16 h | Lead over the 16 h best |
|---|---|---:|---:|---:|---:|---:|
| small-graph | small | -1,829,920 | -1,829,303 | -1,829,597 | -1,829,626 (Spacekangaroos) | +294 |
| medium-graph | medium | -1,743,186 | -1,731,454 | -1,735,323 | -1,736,564 (NE-2) | +6,622 |
| large-graph | large | -5,497,044 | -5,456,505 | -5,476,331 | -5,486,803 (NE-1) | +10,241 |
| synth-1 | small | -1,828,692 | -1,827,590 | -1,828,116 | -1,828,117 (NE-1) | +575 |
| synth-2 | small | -1,828,583 | -1,827,467 | -1,827,565 | -1,827,672 (NE-2) | +911 |
| synth-3 | small | -1,828,521 | -1,827,675 | -1,827,758 | -1,827,818 (NE-1) | +703 |
| synth-4 | medium | -1,674,444 | -1,656,270 | -1,662,931 | -1,666,519 (NE-2) | +7,925 |
| synth-5 | medium | -1,682,297 | -1,653,161 | -1,660,510 | -1,662,525 (NE-1) | +19,772 |
| synth-6 | large | -5,448,103 | -5,408,548 | -5,414,638 | -5,417,011 (NE-2) | +31,092 |
| synth-7 | large | -5,460,600 | -5,417,112 | -5,425,501 | -5,427,218 (NE-2) | +33,382 |
| synth-8 | small | -1,828,599 | -1,828,234 | -1,828,270 | -1,828,273 (NE-1) | +326 |
| synth-9 | small | -1,828,727 | -1,827,989 | -1,828,169 | -1,828,184 (NE-1) | +543 |
| synth-10 | small | -1,828,532 | -1,827,805 | -1,827,971 | -1,827,977 (NE-2) | +555 |
| synth-11 | small | -1,828,788 | -1,828,120 | -1,828,137 | -1,828,143 (NE-1) | +645 |
| synth-12 | small | -1,828,663 | -1,827,675 | -1,828,294 | -1,828,295 (NE-1) | +368 |
| synth-13 | small | -1,828,516 | -1,827,577 | -1,828,164 | -1,828,178 (NE-1) | +338 |
| synth-14 | small | -1,828,607 | -1,827,794 | -1,827,856 | -1,828,118 (NE-1) | +489 |
| synth-15 | medium | -1,681,731 | -1,649,341 | -1,660,002 | -1,661,148 (NE-2) | +20,583 |
| synth-16 | medium | -1,673,814 | -1,652,229 | -1,659,727 | -1,661,016 (NE-2) | +12,798 |
| synth-17 | medium | -1,678,445 | -1,653,764 | -1,661,072 | -1,663,146 (NE-1) | +15,299 |
| synth-18 | medium | -1,677,886 | -1,652,082 | -1,660,928 | -1,663,136 (NE-2) | +14,750 |
| synth-19 | medium | -1,679,594 | -1,655,653 | -1,659,721 | -1,661,851 (NE-2) | +17,743 |
| synth-20 | medium | -1,672,934 | -1,648,700 | -1,658,135 | -1,659,729 (NE-1) | +13,205 |
| synth-21 | medium | -1,682,910 | -1,661,868 | -1,668,259 | -1,669,240 (NE-2) | +13,670 |
| synth-22 | medium | -1,679,225 | -1,654,571 | -1,662,099 | -1,663,952 (NE-2) | +15,273 |
| synth-23 | large | -5,451,668 | -5,406,397 | -5,424,969 | -5,427,851 (NE-2) | +23,817 |
| synth-24 | large | -5,454,881 | -5,399,438 | -5,419,329 | -5,421,457 (NE-2) | +33,424 |
| synth-25 | large | -5,453,456 | -5,415,326 | -5,422,969 | -5,429,660 (NE-2) | +23,796 |
| synth-26 | large | -5,457,111 | -5,404,949 | -5,415,779 | -5,418,938 (NE-1) | +38,173 |
| synth-27 | large | -5,460,666 | -5,397,221 | -5,405,305 | -5,413,958 (NE-2) | +46,708 |
| synth-28 | large | -5,447,292 | -5,395,897 | -5,419,526 | -5,420,682 (NE-2) | +26,610 |
| synth-29 | large | -5,449,717 | -5,391,089 | -5,414,869 | -5,416,815 (NE-2) | +32,902 |
| synth-30 | large | -5,448,259 | -5,411,790 | -5,419,674 | -5,426,962 (NE-2) | +21,297 |

- small: 11 instances; GBS after 3 minutes is better than the best of the nine after 1 h on 11, after 8 h on 11, after 16 h on 11; its lead over the 16 h best is +294 to +911 (median +543).
- medium: 11 instances; GBS after 3 minutes is better than the best of the nine after 1 h on 11, after 8 h on 11, after 16 h on 11; its lead over the 16 h best is +6,622 to +20,583 (median +14,750).
- large: 11 instances; GBS after 3 minutes is better than the best of the nine after 1 h on 11, after 8 h on 11, after 16 h on 11; its lead over the 16 h best is +10,241 to +46,708 (median +31,092).

In all: 33 instances, better than the 16-hour best of nine on 33.

### 6.3 What each part contributes

| Variant | synth-1 (small) | synth-4 (medium) | synth-6 (large) |
|---|---:|---:|---:|
| GBS | -1,828,692 | -1,674,444 | -5,448,103 |
| with boosted trees | -1,828,682 | -1,678,060 | -5,446,524 |
| no torso extraction | -1,828,584 | -1,670,350 | -5,433,453 |
| no plasticity | -1,828,649 | -1,676,557 | -5,446,585 |
| no growth | -1,828,691 | -1,677,078 | -5,444,555 |

Three CPU-minutes, seed 1; lower is better. Differences to GBS (positive: the variant is better), synth-1 / synth-4 /
synth-6: with boosted trees -10 / +3,616 / -1,579; no torso extraction -108 / -4,094 / -14,650; no plasticity
-43 / +2,113 / -1,518; no growth -1 / +2,634 / -3,548. A second seed of GBS differs from the first by
4 / 875 / 79 (section 6.5).

What can be said from these runs: the readout helps on all three; on the large instance plasticity and growth help;
on the medium instance every variant that leaves more of the work to weight perturbation, or adds a second
evolution strategy, ends with a lower endpoint (290 or 291 against 293), so at three minutes the endpoint search is
the bottleneck there; on the small instance nothing but the readout moves the score by more than 50. Boosted trees
are better on one instance and worse on two. None of the differences between the arms is established by one seed at
three minutes; phase A (33 instances, 1 and 2 hours) and phase C (90 test instances) measure them, and
`PROTOCOL.md` section 8 fixes the rule by which the default follows phase A.

### 6.4 The readout without the network

| Method, 3 CPU-min here | synth-1 (small) | synth-4 (medium) | synth-6 (large) |
|---|---:|---:|---:|
| NE-1 | -1,826,954 | -1,641,623 | -5,376,359 |
| NE-1 + readout | -1,827,273 | -1,661,760 | -5,436,897 |
| NE-2 + readout | -1,826,821 | -1,653,421 | -5,437,800 |
| GBS | -1,828,692 | -1,674,444 | -5,448,103 |

The readout lifts NE-1 by 319 / 20,137 / 60,538 in three minutes. GBS is ahead of the
better of the two controls by 1,419 / 12,684 / 10,303. GBS without the
readout (-1,828,584 / -1,670,350 / -5,433,453) is ahead of both controls on the small and the medium instance and
behind them on the large one: there the readout is the larger part of the difference, on the medium instance the
network is. The controls differ from GBS in more than the network (inputs, decoder, learning rules, restarts), so
"the network" here means everything in GBS that is not the readout.

### 6.5 Seeds

| Seed | synth-1 (small) | synth-4 (medium) | synth-6 (large) |
|---|---:|---:|---:|
| 1 | -1,828,692 | -1,674,444 | -5,448,103 |
| 2 | -1,828,688 | -1,675,319 | -5,448,182 |

Two seeds of three minutes differ by 4, 875 and 79. Before the search started from min-fill as well as from
min-degree, five-minute runs on synth-4 had differed by up to 13,000: some stayed in the basin of min-degree, with
an endpoint near 311 instead of 290. Phases D and G of the campaign measure the spread properly.

## 7. Relation to earlier work, and what is new

Elimination orderings by greedy potentials are classical (min-degree, min-fill; Bodlaender and Koster 2010), as is
the elimination tree and its computation (Liu 1990). Learned elimination policies exist: a graph-convolutional
policy trained by reinforcement learning for treewidth (Khakhulin, Schutski and Oseledets 2019), reinforcement
learning for fill-in (ReFill, 2025), and NE-1 of the OLA 2027 study, which learns a neural priority with an
evolution strategy. Torso decompositions come from structure-guided MaxSAT solving (Bannach and Hecher 2024) and
were posed as an optimisation problem by ESA's SpOC-3. Weight and node perturbation are standard learning rules for
networks without backpropagation (Williams 1992; Werfel, Xie and Seung 2005; Fiete and Seung 2006); rank utilities
and mirrored sampling come from evolution strategies (Wierstra et al. 2014; Salimans et al. 2017); adaptive
thresholds are intrinsic plasticity (Triesch 2005). Spiking networks have been used for graph algorithms and
constraint problems (Hamilton, Mintz and Schuman 2019; Aimone et al. 2021; Davies et al. 2021); none of that work,
as far as a search on 15 November 2026 found, treats vertex elimination, treewidth or torso decompositions.
Gradient-boosted trees as function approximators inside policy learning also exist (Gradient Boosting Reinforcement
Learning, Fuhrer, Tessler and Dalal 2024).

To my knowledge the following are new: torso extraction (the proposition, the one-pass algorithm for all widths,
and its use as the readout of a search); the formulation of elimination with fill-in as a spiking network with
coincidence-based structural plasticity and its exact event-driven decoder; the fill-bound and outside-share inputs;
per-width threshold plasticity with sharing between widths. The references are to be checked against the sources
before the thesis text is final.

## 8. Limitations

The potential is learned per instance; nothing is transferred between instances. The development and test instances
come from three generators, two of which rewire one template each. The neuromorphic claim is about the formulation
and its simulation, not about hardware. The proposition gives no guarantee on the cap of 500 for the head, which
matters on the large family and is handled by exact evaluation. Results so far are development runs of minutes on a
machine that is not the campaign server; phase A repeats them there at the campaign's budgets.
