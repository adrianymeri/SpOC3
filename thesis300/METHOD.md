# SpikeTorso: a spiking elimination network read by torso extraction

*Draft of the method chapter, 17 November 2026, revised 21, 22 and 23 December 2026. `REVIEW.md` lists what each
review found wrong and what was changed. Everything measured here was measured on development instances (the three ESA
instances and synth-1 to synth-30) or on PACE 2017 graphs outside the test families; nothing in it comes from the 300
test instances or the two PACE 2017 families, which no method has seen (see `PROTOCOL.md`). The method's key in the
code is `gbs`, from its first version, which had gradient-boosted trees in every neuron's potential; they are now an
option that is off by default (section 5.6). `thesis300/dev/` holds the scripts, job lists and checks behind the
numbers.*

*Three configurations of the method are candidates for the test set (section 5.8): the one of 21 November, on which
most of section 6 was measured; the same with two parts added on 22 and 23 December, stars in the readout (section 3.4)
and restarts (section 5.7); and that one made strictly local (section 4). Phase A of the campaign picks one of them by a
rule (`PROTOCOL.md`, section 8). "SpikeTorso" without a qualifier means the configuration of 21 November in sections
6.1 to 6.10.*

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
- The endpoint, t = 0, is the elimination width of the whole graph: a treewidth upper bound. Its box, (n - w)n, carries
  about 99.96 per cent of the score on the small family, 93 on the medium and 86 on the large. A lead in per cent of
  the score therefore looks small whatever it is worth; leads are split into the endpoint's part and the staircase's
  (section 6.9).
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

### 3.4 A stronger readout: stars of parts around a central set

Proposition 1 takes one connected part of small bags and the bag above it. Several parts can share one central set.

**Proposition 6.** Let U be a set of at most w + 1 vertices, and v_1, ..., v_m nodes of E with d(v_i) <= w, pairwise
unrelated in E (none is an ancestor of another), with hn(v_i) inside U and no vertex of U in the subtree of any v_i.
Let T_i be v_i together with every descendant reached from it through nodes of step degree at most w, and
X = U + T_1 + ... + T_m. Then the ordering [V - X][T_1 ... T_m][U], each part in the order of pi, has no step above w
after its head of n - |X| vertices.

*Proof.* As in Proposition 1, hn(v) lies in T_i + U for v in T_i, so every bag B(v) of T_i lies in X. Let C be a
component of G - X. The nodes whose bags meet C form a connected subtree S of E, and it avoids every T_i. If a
neighbour x of C lies in some T_i, then x is in the bag of a node of S, so x is an ancestor of that node, S lies below
a node s that is not in T_i and whose parent p(s) is; no vertex of X lies in the subtree of s (U avoids the subtree of
v_i, the other parts lie in subtrees unrelated to it), so every neighbour of C is an ancestor of s in a bag below it,
and by the running-intersection property lies in B(p(s)), a clique of G+ inside X. Otherwise every neighbour of C
lies in U. So the torso of X is a subgraph of G+[X] plus a clique on U. Eliminating the parts in the order of pi then
creates only edges of G+ (the lower neighbours of v in X are in T_i and come earlier), with step degree at most
d(v) <= w; U, at most w + 1 vertices, comes last. []

Proposition 1 is the case m = 1, U = hn(v_1). Two consequences are free: U can be filled with any vertices outside the
chosen subtrees up to w + 1, and parts that hang on the same few vertices can be packed. The best single part is found
in linear time (Proposition 2). The best star is not:

**Proposition 7.** Given G, an ordering, w and s, it is NP-complete to decide whether some star of Proposition 6 holds
at least s vertices, and W[1]-hard in the parameter w.

*Proof.* From k-Clique, k >= 3, on a graph F. Let G be a clique on V(F) with, for every edge f = ab of F, one more
vertex x_f adjacent to a and b; the ordering eliminates the x_f first; w = k - 1. For S, k vertices of F, U = S and the
parts x_f of the edges inside S are a star with k + e(S) vertices. No star holds more. Let X be the vertices of a star
and K = X ∩ V(F). If all of V(F) is in X, then |V(F)| <= k, because the torso has treewidth at most k - 1 and K is a
clique in it, and |X| <= k + e(F). Otherwise V(F) - X is connected and adjacent to all of K, so in the torso K and
every x_f of X with an end outside X form one clique: together at most k vertices. The other x_f of X are edges of F
inside K, and |K| <= k. So |X| <= k + max e(S), which is k + k(k - 1)/2 exactly when F has a k-clique. A star is
checked in polynomial time. [] (Checked by exhaustive search over all vertex sets on 120 pairs F, k. The proof uses
only that the torso of X has treewidth at most w, so finding the largest such X in G is as hard, star or not.)

So the readout builds stars greedily (`te_gbs_read`). From the best single part, and once more from nothing, it takes
every part that needs no new vertex of U and then the part with the most vertices per new vertex of U, until U has
w + 1 vertices, and fills U up. It costs 0.035 ms per width and ordering on the medium family and 0.043 on the large;
read at the archive's 20 widths and four random ones, 8 per cent of a rollout on the large family, 24 on the medium
and 58 on the small one, whose rollouts take 0.6 ms. `tests/test_gbs_star.py` checks it: the claims equal those of a
plain version with sets on 13,953 pairs of ordering and width of random graphs; on all 176,400 orderings of 145 random
graphs with 5 to 7 vertices no star claims a smaller head than the exact front has, while 445,456 times it holds more
than the best single part; the ordering behind every claim is evaluated exactly; and on 30 orderings of six development
instances the stars hold more than the best single part at 263 of 442 widths, by 38 to 252 vertices on average. What
stars are worth inside a search is measured in section 6.11: a lot for the learning control, and for SpikeTorso on the
large family.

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

**What "neuromorphic" means here, and what it does not.** The formulation is a winner-take-all spiking network: the
neuron with the highest potential fires, and its spike silences it for good. The fill-in is a structural plasticity
rule driven by coincidence (two neurons that receive the same spike become connected). Section 4.2 runs exactly this
network in a spiking simulator, with binary spikes, thresholds and synapses that are created by coincidence, and gets
the decoder's ordering back. Eight of the inputs are counts or times a neuron can measure from its own spikes: the
degree (and its difference to the target), the eliminated share, the fill gained, the two spike times, and the fill
bound with its outside share, which need one echo from each receiver of a spike. The other fourteen are not local:
the twelve static inputs, the twin share and the clique quota come from a preprocessing of the whole graph. The
strictly local configuration (section 5.8) cuts them, loads nothing computed from the whole graph, and does not lose by
it (section 6.11); networks learned on one graph carry over to others better without them (section 6.8). Its eight
inputs start at values a neuron knows (its number of synapses, no spike yet), except one, the fill its own firing
would create. The network can measure that one itself before the first cycle: each neuron fires once, its receivers
answer one after another along their synapses, and it counts the answers (`probe_fill` in
`thesis300/snn/spiking_elimination.py`; equal to the engine's value on every vertex of three instances, in 10,477 time
steps on small-graph and 56,595 on synth-4). Learning needs one scalar outcome per rollout and runs off the network, on the CPU, as
does the simulation. No neuromorphic hardware was used, and no claim about energy or speed on hardware is made: a
clocked chip updates every neuron at every time step, so event counts are not energy. What a mapping would have to
provide, per rollout of the learned network:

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

### 4.1 Three exact protocols, and what growing synapses buy

The fill rule asks the chip to create synapses while it runs. Two other protocols keep every synapse fixed (the
graph's own edges) and are just as exact. All three are implemented, and they pick the same neuron at every step
(`campaign/relay_snn.py`; `campaign/tests/test_relay_snn.py` runs 280 rollouts on 40 random graphs with every wave
simulated spike by spike, 80 of them of strictly local networks, and random networks on five development instances,
with no difference in any ordering or degree).

- **P1, growing synapses** (the method). The firing neuron's spike reaches its neighbours in the filled graph, and
  every two receivers that were not connected get a synapse. In matrix form one elimination is a row read, r = W_v,
  and a coincidence write, W <- W OR r r^T without the diagonal: the outer product that Hebbian learning writes, with
  "received the same spike" as the coincidence. A firing of step degree d costs d deliveries and d(d - 1)/2 local
  operations, one at the site of every pair of receivers.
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
the largest target width; `dev/probe/relay_counts.py`, `dev/probe/relay_counts.json`). P3's operations are its list
reads and writes; P1's are its deliveries and its pair operations:

| Instance | P1 deliveries | P1 pair operations | P2 operations | P3 operations | P2 / P1, all operations | P3 / P1, all operations | P2 / P1, deliveries only | P3 / P1, deliveries only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small-graph | 7,403 to 34,553 | 0.028 to 1.2 million | 3.0 to 18.8 million | 0.24 to 2.9 million | 15 to 85 | 2.3 to 6.8 | 405 to 544 | 23 to 75 |
| medium-graph | 77,916 to 172,175 | 5.5 to 15.6 million | 1.08 to 1.29 billion | 19.4 to 36.7 million | 82 to 208 | 2.3 to 3.6 | 7,489 to 14,946 | 208 to 254 |
| large-graph | 285,590 to 290,984 | 39.3 to 39.4 million | 29.1 to 53.2 billion | 218 to 240 million | 735 to 1,344 | 5.5 to 6.0 | 101,825 to 186,148 | 756 to 821 |

Networks of the strictly local configuration behave the same: twelve of them, from runs on synth-1, medium-graph,
synth-4 and synth-6, gave identical orderings in both decoders, and P2 sent 600 to 2,200 times P1's spikes on synth-1,
6,900 to 14,900 times on the two medium graphs and 108,000 to 186,000 times on synth-6. The campaign repeats this on 90
networks of 30 test instances (`thesis300/audit300.py`).

The two ways of counting say two different things. In total work the best protocol without new synapses, P3, is within
a factor of 2 to 7 of growing synapses; it needs memory outside the synapses, a list per component that every neighbour
of the component can read. What growing synapses change is where the work is done: P1 sends 20 to 800 times fewer
spikes and does the rest at the synapses, where both sides of a coincidence are already present. The relay protocol
P2, the one that sends everything along the graph's own synapses, loses on both counts.

**Proposition 3.** The spikes P1 delivers over a rollout number exactly the edges of the filled graph G+.

*Proof.* Every edge of G+ carries one spike: that of its end that fires first. [] So the network's communication is
the size of the chordal completion it builds, and an ordering with less fill costs fewer spikes.

**Proposition 4.** With potentials of B bits and the winner-take-all of section 4.2, an ordering of n vertices takes
n (2B + 2 ceil(log2 n) + 4) time steps on n neurons and n(n - 1) synaptic sites, whatever the graph and its fill.

*Proof.* One elimination is one cycle of the network of section 4.2, and its length does not depend on the graph. []

Can clever signalling on the graph's own synapses do without new ones? Not on every graph. Take the most generous
network: neurons with unlimited memory and computing power that know their own label and their neighbours' labels; in
each of T time steps a neuron may send one spike over each of its synapses, the edges of G; eliminated neurons go on
relaying; and at every elimination the label of the neuron that fired is announced to all of them, which is more than
the winner-take-all has to tell. After every elimination each live neuron has to hold its current step degree, the
input that min-degree and SpikeTorso read.

**Proposition 8.** For every k and L with k >= 3, k >= log2(eT) and L >= 2 there are a graph with n = L + 3k vertices
and fewer than n edges and an ordering on which growing synapses (P1) deliver 2L + 2k^2 + 2k - 3 spikes, while every
network whose spikes travel along the graph's own synapses, deterministic or randomised, delivers at least
(L - 1) k / log2(eT) for some labelling of the vertices. With k = floor(sqrt(L)): fewer than 4n against
Omega(n^(3/2) / log T).

*Proof.* The graph is a path p_1 ... p_L with k leaves at p_1 (the set A), k leaves at p_L (the set B) and k isolated
vertices (C). The labels of A and C are drawn at random from the same 2k labels, everything else is fixed. The order
is p_2, ..., p_(L-1), p_1, p_L, then A and C by label, then B. P1 delivers one spike per edge of the filled graph
(Proposition 3): 2(L - 2) for the inner path, k + 1 and 2k for its ends, and for A and B, by then a clique,
2k(2k - 1)/2. For the bound fix j < L and the edge p_j p_(j+1). What the neurons beyond it, p_(j+1) to p_L and B, know
at the start does not depend on which labels are in A; the announced labels come in the same order for every A; the
neurons of C have no synapses. So their whole history depends on A only through the pattern Z of time steps in which
a spike crosses the edge towards them. Once the path is gone, the step degree of a neuron of B falls by one exactly
when the eliminated vertex is in A, so its history determines A, and Z has entropy at least
log2 C(2k, k) >= 2k - log2(2k + 1) >= k (for a randomised network, given its random bits). If Z has mu spikes on average, its entropy is at most T h(mu / T) <=
mu log2(eT / mu), with h the binary entropy, which grows with mu and is log2(eT) <= k at mu = 1; so mu >= 1 and
mu >= k / log2(eT). Sum over the L - 1 edges; some labelling reaches the mean. []

The gap is what the relays of P2 pay: every elimination has to be told across everything that has been eliminated
before. On these graphs with n = 2,160 growing synapses deliver 8,187 spikes and P2 25.5 million, and over the sizes
tried P2's count grows like n^2 (`dev/probe/synapse_gadget.py`; at this size the bound itself, 4,791, is still below
P1's count; with the time steps of Proposition 4 it passes it near n = 8,000). What escapes the proposition is a chip with synapses the graph does not
have, a dense crossbar provisioned in advance (the table in section 4), or memory next to the synapses, as in P3. In
a network that computes only along its synapses, creating them is not a biological ornament; it is what keeps the
communication linear in the filled graph.

**Proposition 5.** Assume the strong exponential time hypothesis. Then no exact implementation of the network, with
fixed or growing synapses, in which a delivered spike and a local operation each cost polylogarithmic time, uses
O(m^(2-e) D^k) of them in total on every graph, for any e > 0 and k >= 0 (D the largest degree of G).

*Proof.* Min-degree is one network of the family (weight -1 on the degree, ties by index). A sequential machine that
keeps the potentials in a heap simulates such an implementation with polylogarithmic overhead per operation and so
computes a minimum-degree ordering, which Cummings, Fahrbach and Fatehpuria (2021, Theorem 1.3) rule out in that
time. []

Together: no protocol escapes the work, but growing synapses take it off the wires. In the worst case P1 delivers at
most n(n - 1)/2 spikes, which on a connected graph is O(m^2) and so, up to m^o(1), no more than the operations any
exact protocol must spend in total; and with an operation at every synaptic site in parallel the ordering takes a
number of time steps close to linear in n, where a sequential machine needs m^(2-o(1)). That advantage is one of
hardware with a processor at every synapse. It is not a statement about energy, and the counts above come from
simulation: no chip was used.

### 4.2 The network in a spiking simulator

The decoder of section 4 computes what the network does; it does not simulate neurons. `thesis300/snn/spiking_elimination.py`
does, in Brian2 (Stimberg, Brette and Goodman 2019), with nothing but the elements of a digital neuromorphic chip:
integer-state neurons with thresholds, binary spikes, synapses whose updates use the presynaptic spike and a flag of
the postsynaptic neuron, one inhibitory neuron, and a global time step. A cycle eliminates one vertex. (1) Every
live neuron loads its membrane with its potential. (2) Winner-take-all: the neurons share a threshold that halves
every two steps; a neuron at or above it spikes and subtracts it, and if any neuron spiked the inhibitory neuron
silences, in the next step, every competitor that did not. After the last bit one neuron is left, the one with the
highest potential, ties to the lower index. (3) It fires, its spike marks the receivers, and it stays silent for
good. (4) Every receiver echoes one spike to its synaptic sites; a site whose two sides both received the
elimination spike becomes a synapse, and the counts of echoes give each receiver its new degree and its outside
share. (5) The receivers update their spike times and fill inputs.

On 200 random networks (graphs of 6 to 39 vertices, random inputs, weights, thresholds, twin classes and cliques;
4,689 eliminations) the firing order equals that of a plain reference and that of the campaign's C decoder on all
200. Networks learned in the development runs were then run the same way on four instances, again with the decoder's
ordering at every step:

| Instance | n | eliminations | time steps | elimination spikes delivered | competition spikes | pair operations | synapses created |
|---|---:|---:|---:|---:|---:|---:|---:|
| small-graph | 1,357 | 1,357 | 119,416 | 7,403 | 8,940,014 | 27,806 | 5,123 |
| synth-1 | 1,357 | 1,357 | 119,416 | 32,391 | 839,271 | 524,593 | 30,109 |
| medium-graph | 1,399 | 1,399 | 123,112 | 79,773 | 5,830,717 | 5,654,502 | 65,974 |
| synth-4 | 1,399 | 1,399 | 123,112 | 244,841 | 1,144,120 | 30,992,710 | 231,042 |

Networks learned by the strictly local configuration, which need nothing from outside but the graph, were run the same
way on 23 December, now also on two graphs of the large family (2,426 neurons, 5.9 million synaptic sites, about 20
seconds of simulation each). The orderings are again the decoder's at every step:

| Instance | n | time steps | elimination spikes delivered | competition spikes | pair operations | synapses created |
|---|---:|---:|---:|---:|---:|---:|
| small-graph | 1,357 | 119,416 | 11,150 | 2,951,761 | 55,795 | 8,870 |
| synth-1 | 1,357 | 119,416 | 23,786 | 4,408,909 | 265,843 | 21,504 |
| medium-graph | 1,399 | 123,112 | 117,049 | 4,259,573 | 8,385,045 | 103,250 |
| synth-4 | 1,399 | 123,112 | 107,940 | 4,424,528 | 9,678,491 | 94,141 |
| large-graph | 2,426 | 218,340 | 316,961 | 15,618,704 | 40,549,235 | 63,066 |
| synth-6 | 2,426 | 218,340 | 302,085 | 8,251,785 | 41,046,062 | 48,190 |

Two costs become visible here that the event counts of section 4.1 leave out. The winner-take-all is communication
too: the competition spikes of a cycle grow with the number of live neurons, so in total they exceed the
elimination spikes' deliveries on sparse graphs (a comparator tree that only changed neurons re-enter would bring
them to about log2 n per changed potential, for any protocol). And the synaptic array is dense, n(n - 1) sites;
simulators and chips that create synapses at run time avoid that (structural plasticity runs on SpiNNaker, Bogdan et
al. 2018, and in sparse networks on GPUs, Knight, Senk and Nowotny, arXiv 2510.19764).

What this simulation loads from outside are the static inputs, the class memberships behind the twin share and the
clique quota, and the initial value of the fill input. The strictly local networks have none of the first two, and the
third is a number the network can measure itself (section 4). For them the whole computation of an ordering, from the
graph to the last spike, happens inside the network.

## 5. Learning

All parts work on the same archive, and every ordering any of them evaluates passes through the readout.

**5.1 Weight perturbation (arm `lin`).** A separable CMA-ES (Ros and Hansen 2008) over the 22 weights, or over eight
in the strictly local configuration: a hidden input is no dimension of the search. A candidate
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
default, because they brought nothing measurable (section 6.3); phase C of the campaign measures them once more.

**5.7 Restarts (arm `rest`, not in the configuration of 21 November).** Rollouts of min-fill, min-degree and the
incumbent network with fresh random thresholds, each rule and noise level an arm of a small bandit of its own, and a
rollout that reaches a smaller head than a width's specialist becomes that specialist, thresholds included. It puts the
learning control's search (section 6.4) inside the method, as noise on the neurons' thresholds.

**5.8 The three candidate configurations.** (1) `gbs`: sections 5.1 to 5.5 with all 22 inputs and the readout of single
parts, the configuration of 21 November. (2) `gbs-star-rest`: the readout also takes stars at the widths of the
archive's 20 best points and at four random ones per ordering (section 3.4), and the arm `rest` is added. (3)
`gbs-star-rest-local`: the second one, strictly local. Its neurons see eight inputs, each a count or a time taken from
the neuron's own spikes; no feature, twin class or clique is computed; and its first orderings are 16 rollouts of
min-degree and min-fill as networks with random ties, instead of the structure-aware portfolio that EA-1, EA-2, NE-1
and NE-2 start from. Apart from the polishing arm, every ordering it evaluates is one its network produced or a part
that the readout took out of one. Section 6.11 compares the three.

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

At three minutes and one seed the differences to the full method (positive: the variant is better) are: with boosted trees +2 / +469 / +1,141; no torso extraction -105 / -7,104 / -21,505; no fill inputs -286 / -14,171 / -2,247; no plasticity -40 / -1,084 / +3,403; no growth -68 / -254 / +302; no polishing -2 / -282 / +4,105; weight perturbation only -6 / +4,102 / +585; no spike timing -34 / +317 / +3,430; 8-bit weights +4 / -2,269 / +3,288. Against the spread between two seeds (12 / 828 / 3,234, section 6.5) two parts clearly matter: the readout, and the fill inputs, the two inputs that come from the structural plasticity (a neuron's bound on its own fill and the outside share; without them synth-4 loses 14,171). Spike timing, plasticity, growth, polishing and boosted trees lie within the spread, and on synth-4 weight perturbation alone is ahead by 4,102: at three minutes the other arms do not yet pay on the medium family. Weights rounded to 8 bits, with the search judging every candidate that way, cost 2,269 on synth-4 and nothing measurable on the other two. Phase A repeats these variants on the 33 development instances at 1 and 2 hours on the campaign's machine, and phase C measures every part of the configuration that is picked on 90 test instances.

Two variants were added on 22 December 2026. `gbs-local` cuts every input that is not a neuron's own measurement: the
twelve static inputs, the twin share and the clique quota (section 4); no input then shows the target width, so the
specialists differ by their thresholds only. At three minutes, seed 1, it scores -1,828,597 on synth-1 (-92 against the
default), -1,682,290 on synth-4 (+4,637) and -5,444,248 on synth-6 (-1,258): no loss beyond the spread between seeds
on the medium and large instances, and a gain on synth-4. `gbs-rest` added the restart arm (section 5.7): against the
default +3,190 on synth-6, +1,466 on synth-26, +498 on synth-4, -12 on synth-1, -2,163 on synth-18, +8 on synth-9 and
-6,853 on synth-23. Section 6.11 has what became of both.

### 6.4 The readout without the network, and without learning

Two controls separate the readout from the rest of the method. NE-1 and NE-2 with the readout (`ne1x`, `ne2x`) keep
their own search and gain the readout. The learning control `rgx` (`campaign/methods/readout.py`) has no search and
learns nothing: min-fill and min-degree with small random priorities, restarted for the whole budget, every ordering
read by the readout, six rules and noise levels sharing the rollouts by a bandit on the hypervolume each gains. It is
the iterative greedy scheme of Kask, Gelfand, Otten and Dechter (2011), who also found min-fill the best rule inside
it, with SpikeTorso's readout added. Its noise levels were set on synth-1, synth-4 and synth-6: random ties or a little
noise on min-fill are best, and more noise ruins both rules.

| Method, 3 CPU-min here | synth-1 (small) | synth-4 (medium) | synth-6 (large) |
|---|---:|---:|---:|
| NE-1 | -1,826,954 | -1,641,623 | -5,376,359 |
| NE-1 + readout | -1,827,273 | -1,661,760 | -5,436,897 |
| NE-2 + readout | -1,826,821 | -1,653,421 | -5,437,800 |
| Restarted greedy + readout (`rgx`, nothing learned) | -1,824,366 | -1,666,447 | -5,444,982 |
| SpikeTorso, no torso extraction | -1,828,584 | -1,670,549 | -5,424,001 |
| SpikeTorso | -1,828,689 | -1,677,653 | -5,445,506 |

The readout lifts NE-1 by 319 / 20,137 / 60,538 at three minutes. SpikeTorso stays ahead of the better of the two
earlier methods with the readout by 1,416 / 15,893 / 7,706. Without its readout it is still ahead of them on synth-1 and
synth-4, but not on synth-6.

The learning control on the 18 development instances where it has run (three CPU-minutes each; phase A runs it on all 33 at 1 and 2 hours):

| Instance | Family | SpikeTorso | `rgx` | Best of nine, 16 h | SpikeTorso - `rgx` | `rgx` - best of nine, 16 h |
|---|---|---:|---:|---:|---:|---:|
| small-graph | small | -1,829,920 | -1,826,862 | -1,829,626 | +3,058 | -2,764 |
| synth-1 | small | -1,828,689 | -1,824,366 | -1,828,117 | +4,323 | -3,751 |
| synth-2 | small | -1,828,578 | -1,824,365 | -1,827,672 | +4,213 | -3,307 |
| synth-3 | small | -1,828,521 | -1,824,535 | -1,827,870 | +3,986 | -3,335 |
| synth-8 | small | -1,828,601 | -1,824,460 | -1,828,273 | +4,141 | -3,813 |
| synth-9 | small | -1,828,726 | -1,824,609 | -1,828,184 | +4,117 | -3,575 |
| synth-10 | small | -1,828,525 | -1,824,772 | -1,827,977 | +3,753 | -3,205 |
| medium-graph | medium | -1,744,778 | -1,729,743 | -1,736,564 | +15,035 | -6,821 |
| synth-4 | medium | -1,677,653 | -1,666,447 | -1,666,519 | +11,206 | -72 |
| synth-18 | medium | -1,676,974 | -1,662,699 | -1,663,136 | +14,275 | -437 |
| large-graph | large | -5,498,703 | -5,495,068 | -5,486,803 | +3,635 | +8,265 |
| synth-6 | large | -5,445,506 | -5,444,982 | -5,417,011 | +524 | +27,971 |
| synth-7 | large | -5,458,735 | -5,452,269 | -5,427,218 | +6,466 | +25,051 |
| synth-23 | large | -5,455,663 | -5,445,786 | -5,427,851 | +9,877 | +17,935 |
| synth-24 | large | -5,455,938 | -5,450,893 | -5,421,457 | +5,045 | +29,436 |
| synth-25 | large | -5,448,865 | -5,447,799 | -5,429,660 | +1,066 | +18,139 |
| synth-26 | large | -5,457,639 | -5,457,864 | -5,418,938 | -225 | +38,926 |
| synth-27 | large | -5,459,720 | -5,451,915 | -5,413,958 | +7,805 | +37,957 |

- small: SpikeTorso ahead of the control on 7 of 7 (median +4,117); the control ahead of the 16-hour best of the nine on 0 (median -3,335).
- medium: SpikeTorso ahead on 3 of 3 (median +14,275); the control ahead of the 16-hour best on 0 (median -437).
- large: SpikeTorso ahead on 7 of 8 (median +4,340); the control ahead of the 16-hour best on 8 (median +26,511).

On the small family the readout alone is not enough: the control stays behind the nine methods' 16-hour best, and
SpikeTorso's whole lead is learned (its margin over the control, 4,117, is eight times its lead over the 16-hour best).
On the medium family the control is level with the 16-hour best and SpikeTorso is 14,275 ahead of it. On the large
family the control alone beats the 16-hour best on every instance, by a median 26,511, and SpikeTorso adds a median
4,340, ahead on 7 of 8: a margin of the size of the spread between two seeds there (3,234 on synth-6). So on the large
family most of SpikeTorso's lead over the nine methods is the readout's, not the learning's. On large-graph the control
reaches -5,495,068 in three minutes, ahead of the ESA leaderboard's first place (-5,493,062) and 885 behind the best
run of the OLA 2027 study after 718.5 CPU-hours. The campaign runs the control beside SpikeTorso in phases A, B, P and
H (`PROTOCOL.md` section 6).

### 6.5 Seeds

| Seed | synth-1 (small) | synth-4 (medium) | synth-6 (large) |
|---|---:|---:|---:|
| 1 | -1,828,689 | -1,677,653 | -5,445,506 |
| 2 | -1,828,677 | -1,678,481 | -5,448,740 |

Two seeds differ by 12 / 828 / 3,234, a small part of SpikeTorso's lead over the 16-hour best of the nine on these instances (+572 / +11,134 / +28,495). Phase G repeats this with three seeds on all 300 test instances.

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

Everything above learns on the instance it is scored on. Here the networks learned in one three-minute run of the
strictly local configuration (section 5.8) on a family's ESA instance are decoded on new graphs with nothing learned
there (`zeroshot300.py`). What is kept of a network is its weights, eight numbers, one per input that a neuron measures
from its own spikes; the thresholds belong to the vertices of the graph they were learned on and are left behind. The
final specialists give 10 different networks on small-graph, 47 on medium-graph and 37 on large-graph
(`thesis300/frozen/`, hashes in `SHA256SUMS`, written on 23 December 2026). Every network gives one rollout, read by
torso extraction with stars at every width; the *control* is as many rollouts of min-fill and min-degree with random
priorities, read the same way; every stored submission is re-scored by the engine.

On the ten new synthetic instances of each family:

| Family | Networks | CPU-s (median) | Ahead of the control | Median margin over the control | Ahead of the best of nine at 1 h / 8 h / 16 h | Median lead over the 16 h best | Control ahead of the 16 h best |
|---|---:|---:|---:|---:|---:|---:|---:|
| small | 10 | 0.09 | 10 of 10 | +2,681 | 0 / 0 / 0 | -0.16% | 0 of 10 |
| medium | 47 | 2.1 | 10 of 10 | +4,377 | 10 / 10 / 10 | +0.47% | 9 of 10 |
| large | 37 | 5.3 | 0 of 10 | -9,771 | 10 / 10 / 10 | +0.30% | 10 of 10 |

On the small and medium families eight weights learned on one graph are worth more on another one than random restarts
at the same number of rollouts, on every instance. On the medium family two CPU-seconds of decoding beat the best of the
nine methods after 16 hours on all ten; that is mostly the readout, since the control does it on nine. On the large
family the networks add nothing: restarted min-fill is better on all ten.

On graphs from outside the generators the networks do not hold up. On the 163 graphs of the PACE 2017 exact track with
fewer than 500 vertices (48 to 496 vertices, treewidth 6 to 486, known exactly; none is in the PACE test family), with
all 94 networks:

| Reading | Rollouts | Endpoint = treewidth | Within 1 | Mean gap to the treewidth | Largest gap |
|---|---:|---:|---:|---:|---:|
| frozen networks | 94 | 34 | 81 | 1.75 | 11 |
| control | 94 | 51 | 108 | 1.80 | 17 |
| min-degree and min-fill once each | 2 | 22 | 54 | 3.35 | 19 |

By score the networks beat the control on 55 graphs, tie on 6 and lose on 102: 13 against 60 on treewidth up to 10, 25
against 34 between 11 and 30, 17 against 8 above 30. Only on the densest graphs does what they learned carry over.
Learning on the instance still wins everywhere: three minutes of SpikeTorso beat the frozen networks on all 30
synthetic instances. The campaign tests transfer on the test families and both PACE families as phase Z
(`PROTOCOL.md`), with these files.

An earlier version of the experiment (21 and 22 December, 289 networks of the configuration of 21 November with all 22
inputs; `dev/review1222/`) is where the strictly local configuration came from. As learned, those networks were behind
the control on nine of ten small instances; with every weight on an input that is not the neuron's own measurement cut
to zero they were ahead on all ten. Their static inputs described the graph they were learned on and misled on another.

### 6.9 How far from the best possible score: per-width bounds on the head

A point (w, t) needs a head of at least t*(w) vertices, and the largest hypervolume of 20 points above a lower bound
on t* is a ceiling on every score. Two such bounds came before this chapter: the wall t >= L - w for a treewidth
lower bound L, used in the OLA 2027 study (`bound.py`), and the clique-packing bound of my July 2026 draft (branch
`test/gbdt-novelty`, section 15.2), which already proved six points of large-graph's front optimal. `bound_width.py`
puts them together with three more, keeps the strongest at every width, and computes the ceiling exactly by dynamic
programming over widths. All are valid for every decision vector:

1. clique packings: for vertex-disjoint cliques K_i, t >= sum_i max(0, |K_i| - 1 - w), plus the degeneracy of the
   rest of the graph (deleting a vertex lowers treewidth by at most one);
2. edge counting: the torso contains G[X], which has at most w|X| - w(w+1)/2 edges at treewidth w, while t deleted
   vertices remove at most the t largest degrees' worth of edges;
3. connectivity: the torso of a connected graph is connected, so at width 0 it keeps one vertex per component;
4. blocks: a set Y in which no two non-adjacent vertices can be separated by w or fewer others is inseparable at
   order w + 1; its maximal versions are the (w + 1)-blocks of Carmesin, Diestel, Hamann and Hundertmark (2014).
   A torso of width at most w holds at most w + 1 vertices of such a set. *Proof.* Take a tree decomposition of the
   torso of width at most w with no bag inside a neighbouring bag; each adhesion has at most w vertices. A set of
   torso vertices separates two torso vertices in the torso exactly when it separates them in G (a path of G passes
   through torso vertices that form a walk in the torso, and a torso edge lifts to a path through the head). So an
   adhesion never separates two vertices of X ∩ Y, any two of them share a bag, and by the Helly property of
   subtrees one bag holds them all. [] That an inseparable set lies in one part of a tree decomposition of small
   adhesion is the basic fact of that theory; what is used here is that it passes to torsos, where disjoint sets add
   up to a bound on the head: t >= sum_i max(0, |Y_i| - w - 1). A 2-connected block is such a set for w = 1. For w = 2
   and 3 the script keeps the vertices of a block whose degree is at least w + 1 and prunes them with max-flow tests
   against the first w + 1 of them, which suffices (a separator of at most w vertices misses one of those);
5. grid blocks: a block that is exactly the k x k grid (checked edge by edge from rebuilt coordinates) has
   treewidth k.

Checked against exhaustive search (every vertex set, exact treewidth of its torso) on 300 random graphs of up to 8
vertices and on grids, the Petersen graph, the cube, wheels and K3,3: no bound exceeds the true optimum at any width.

**What is proved.** On small-graph three of the 16 points are optimal for their width: (0, 1356), (1, 1084) and the
endpoint (15, 0), because its largest block is the 15 x 15 grid. On large-graph six of 20 are, at widths 299 to 499.
Every large instance's endpoint of 499 is optimal, because each contains a clique of 500.

**What is not.** The gap to the ceiling looks small as a share of the score, and that share misleads: most of the
score is the box (n - w)n of the endpoint, which every good method has.

| | small family | medium family | large family |
|---|---:|---:|---:|
| endpoint's box, median share of SpikeTorso's score | 99.96% | 92.8% | 85.7% |
| gap to the ceiling as a share of the score, SpikeTorso at 3 CPU-min (median) | 0.56% | 14.02% | 2.91% |
| the same for the best of nine at 16 h | 0.59% | 14.77% | 3.52% |
| share of the room between the start anchor and the ceiling that is closed: SpikeTorso | 38% | 12% | 15% |
| the same for the best of nine at 16 h | 35% | 7% | 1% |

The last two rows are the ones to quote. They say that between 62 and 88 per cent of the room above the classical
starts is unproven: some of it is out of reach of any method, because the bounds are loose, and nothing here says how
much. On the small family the loose widths are 2 to 9, on small-graph 2 to 14. On the medium family the treewidth
itself is open: the lower bound (a minor's minimum degree) is 63 to 73 and the best widths found are 224 to 294.
Certificates (every clique and inseparable set) are in `dev/bounds/`.

**Where the leads come from.** The box and the staircase can be told apart in every lead. Against the best of the
nine on the 30 synthetic instances (their endpoints at the end of those runs, 20 to 24 h): on the small family
SpikeTorso reaches width 10 where the best of the nine stays at 11 on five of ten instances, and on the other five,
at equal endpoints, the whole lead is staircase; on the medium family its endpoint is lower on eight of ten; on the
large family both endpoints are optimal and the whole lead (median 31,379) is staircase. The campaign reports both
parts for every instance (`results/table_parts.csv`).

### 6.10 The treewidth community's solvers

The endpoint is a treewidth upper bound, and the strongest heuristics for that are the solvers of the PACE 2017
heuristic track: the winner, by Tamaki, Ohtsuka, Sato and Makii, and FlowCutter (Strasser), second. Both were run at
fixed commits (`thesis300/install_ref.sh`) for 180 CPU-seconds on one core of this sandbox; the decomposition each
prints is turned into an elimination ordering and scored twice, at its end as the score reads it and with SpikeTorso's
readout (`thesis300/pace_ref.py`):

| Instance | FlowCutter: endpoint / score at the end / with the readout | Tamaki et al.: endpoint / at the end / with the readout | SpikeTorso, 3 CPU-min: endpoint / score |
|---|---|---|---|
| small-graph | 20 / -1,815,719 / -1,823,291 | 15 / -1,821,471 / -1,827,758 | 15 / -1,829,920 |
| synth-1 | 14 / -1,823,017 / -1,824,003 | 10 / -1,828,002 / -1,828,112 | 10 / -1,828,689 |
| medium-graph | 259 / -1,666,693 / -1,708,449 | 262 / -1,673,541 / -1,688,200 | 229 / -1,744,778 |
| synth-4 | 309 / -1,622,458 / -1,647,988 | 303 / -1,611,335 / -1,634,062 | 285 / -1,677,653 |
| large-graph | 499 / -5,184,872 / -5,352,082 | 499 / -5,017,062 / -5,362,755 | 499 / -5,498,703 |
| synth-6 | 499 / -5,208,950 / -5,391,438 | 499 / -4,999,968 / -5,353,622 | 499 / -5,445,506 |

On the small family the winner of PACE 2017 finds the same endpoint as SpikeTorso (on small-graph the treewidth, 15),
and with the readout it comes within 2,200 of SpikeTorso's score; the rest is the staircase, which the solvers do not
try to build. On the medium family both solvers stop 18 to 33 widths above SpikeTorso's endpoint at three minutes, and an hour
does not close it (medium-graph, 13 December: FlowCutter 259, Tamaki et al. 253, against 224 for SpikeTorso after ten
minutes). On the large family every method reaches
the optimal endpoint 499 and the difference is staircase. The campaign runs both solvers for one CPU-hour on every
test instance (phase K, `PROTOCOL.md`).

### 6.11 Three candidates and a stronger control (23 December)

The readout with stars and the restarts were added to the method on 22 and 23 December, and the strictly local
configuration was completed (section 5.8). All runs below: three CPU-minutes, seed 1, one core. The columns give the
difference to the configuration of 21 November in hypervolume; positive is better.

| Instance | Family | 21 November | with stars and restarts | strictly local, with stars and restarts | control `rgx` | control with stars, `rgxs` |
|---|---|---:|---:|---:|---:|---:|
| small-graph | small | -1,829,920 |  | -104 | -3,058 |  |
| synth-1 | small | -1,828,689 | -5 | -65 | -4,323 | -4,101 |
| synth-2 | small | -1,828,578 |  | +17 | -4,213 |  |
| synth-9 | small | -1,828,726 |  | +15 | -4,117 | -3,949 |
| medium-graph | medium | -1,744,778 |  | -1,106 | -15,035 | -8,985 |
| synth-4 | medium | -1,677,653 | -897 | +3,139 | -11,206 | -1,990 |
| synth-5 | medium | -1,681,765 |  | -2,273 |  | -4,160 |
| synth-18 | medium | -1,676,974 | -2,206 | +4,667 | -14,275 | -5,788 |
| synth-19 | medium | -1,677,890 |  | +11,083 |  |  |
| synth-20 | medium | -1,674,959 |  | -771 |  |  |
| large-graph | large | -5,498,703 |  | +3,436 | -3,635 |  |
| synth-6 | large | -5,445,506 | +4,185 | +4,873 | -524 | +5,218 |
| synth-7 | large | -5,458,735 |  | +489 | -6,466 | -256 |
| synth-23 | large | -5,455,663 | -2,824 | -4,541 | -9,877 | -5,183 |
| synth-24 | large | -5,455,938 | +3,707 | -1,098 | -5,045 | -2,313 |
| synth-25 | large | -5,448,865 | +5,517 | +7,621 | -1,066 | +6,180 |
| synth-26 | large | -5,457,639 | +2,646 | +5,364 | +225 | +2,564 |
| synth-27 | large | -5,459,720 |  | -394 | -7,805 | -1,672 |

Four readings.

*Stars make the unlearned control much stronger.* With them restarted min-fill and min-degree gain on every instance
where both versions ran (small 2 of 2, median +195; medium 3 of 3, median +8,487; large 7 of 7, median +5,742); the
likely reason is that greedy rules leave several good parts next to one central set, which only a star can take
together. The control with stars is ahead of the best of the nine methods after 16 hours on small 0 of 2, median -3,468;
medium 3 of 4, median +8,597; large 7 of 7, median +32,168. So the comparison that says what learning is worth has to be
made against `rgxs`, and the campaign makes it.

*The configuration of 21 November does not hold against that control everywhere*: it is ahead on small 2 of 2, median
+4,025; medium 4 of 4, median +4,974; large 4 of 7, median +256.

*The strictly local network holds up best.* It is ahead of the control with stars on small 2 of 2, median +4,000; medium
4 of 4, median +6,504; large 6 of 7, median +1,215. Against the configuration of 21 November, which sees 14 more inputs,
it is better on small 2 of 4, median -25; medium 3 of 6, median +1,184; large 5 of 8, median +1,963: nothing lost on the
medium and large families, a loss of up to 104 on the small one, where three minutes separate the methods by a few
hundred. It beats the best of the nine after 16 hours on every instance tried (small 4 of 4, median +532; medium 6 of 6,
median +15,713; large 8 of 8, median +32,687). Fewer weights to search (eight instead of 22) and no second reading per
specialist are the likely reasons; single runs of three minutes do not prove more than that global features are not
needed.

*On a real graph the picture is the same, and larger.* he133 of the PACE 2017 heuristic track (3,952 vertices, 48,224
edges; too large for the hard PACE family) after 22 CPU-seconds: strictly local -14,977,459, configuration of 21
November -14,938,968, with stars and restarts -14,932,648, NE-1 with the readout -14,860,057, control with stars
-14,802,119, best of the eight earlier CPU methods -14,770,631 (the CMA-ES stand-in).

Three minutes on one core decide nothing. Phase A runs the three candidates and both controls for two hours on all 33
development instances on the campaign's machine, and the rule of `PROTOCOL.md`, section 8, picks one of each.

## 7. Relation to earlier work, and what is new

**The problem.** Torso decompositions come from structure-guided MaxSAT solving (Bannach and Hecher 2024), where the
torso is solved by dynamic programming over its tree decomposition and the rest by a subsolver; ESA's SpOC-3 posed
them as a bi-objective optimisation problem, and Bannach, Grover and Hecher (2024) relate the structure of such
reductions to neuromorphic and quantum accelerators. In parameterized complexity the same object is studied from the
other side: a vertex set whose torso has small treewidth is a modulator whose cost is measured on the torso
(Eiben, Ganian, Hamm and Kwon 2019; Jansen, de Kroon and Wlodarczyk, arXiv 2103.09715; Agrawal et al., arXiv
2104.09950; torso parameters of annotated graphs, Dumas et al., arXiv 2610.25905, 2026), and modulators that a dynamic program completes speed up graph
heuristics (Li et al., IJCAI 2026). Those works bound or use one such set; this one computes the whole trade-off.

**The orderings.** Min-degree, min-fill and elimination orderings as tree decompositions are classical (Rose, Tarjan
and Lueker 1976; Bodlaender and Koster 2010), as are the elimination tree (Liu 1990) and the quotient graph with
element lists (George and Liu 1981; Amestoy, Davis and Duff 1996). Restarting a randomised greedy rule is the
standard anytime scheme for small widths (Kask, Gelfand, Otten and Dechter 2011); with the readout it is this
chapter's learning control, `rgx`. Tuning the weights of a randomised greedy rule on the instance itself is not new
either: hyper-optimised tensor network contraction does it by Bayesian optimisation for contraction trees (Gray and
Kourtis, arXiv 2002.01935). Weight perturbation (section 5.1) is that idea with ten live inputs and an evolution
strategy; it is not where the novelty lies. Learned elimination policies also exist: a graph-convolutional policy for
tree decompositions, trained by reinforcement learning on a single graph and shown to generalise to larger real ones
(Khakhulin, Schutski and Oseledets, arXiv 1910.08371), reinforcement learning for fill-in (ReFill, 2025), graph
policy optimisation for fill-reducing orderings (Li et al., arXiv 2605.17362, 2026), and NE-1 of the OLA 2027 study.
All read an ordering at its end; none reads its decomposition. The strongest solvers of the
treewidth community, FlowCutter and the winner of PACE 2017's heuristic track (Tamaki, Ohtsuka, Sato and Makii),
build decompositions from separators instead of orderings; section 6.10 compares with both.

**The networks.** Weight and node perturbation are standard learning rules for networks without backpropagation
(Williams 1992; Werfel, Xie and Seung 2005; Fiete and Seung 2006); rank utilities and mirrored sampling come from
evolution strategies (Wierstra et al. 2014; Salimans et al. 2017); adaptive thresholds are intrinsic plasticity (Triesch
2005). Synapses created at run time exist on hardware and in simulators (structural plasticity on SpiNNaker, Bogdan et
al. 2018; sparse networks on GPUs, Knight, Senk and Nowotny, arXiv 2510.19764). Spiking networks have solved graph and
constraint problems (Hamilton, Mintz and Schuman 2019; Aimone et al. 2021; Davies et al. 2021; minimum spanning trees by
a pipelined Kruskal's algorithm, Chong et al., arXiv 2505.10771, 2025) on a synapse graph that stays fixed while it
runs. As far as searches in November and December 2026 found, none treats vertex elimination, treewidth or torso
decompositions, none uses synapse creation as the computation itself, and none proves what fixed synapses cost. The
general account of when neuromorphic hardware has an advantage (Aimone, arXiv 2507.17886, 2025) takes the computational
graph of neurons and synapses as a program that stays fixed for the whole run, and lets energy scale with the change of
state; creating synapses during a computation is outside that model as far as I have read it (the first third in full,
the rest in extracts), and that is the question Proposition 8 answers for one problem. A journal paper by the same
author (Science Advances, 4 December 2026) could not be opened; both have to be read in full before the text is final.
Gradient-boosted trees as policy approximators exist too (Fuhrer, Tessler and Dalal 2024).

**The bounds.** The wall t >= L - w is the OLA 2027 study's, the clique-packing bound and the six optimal points of
large-graph are in the author's July 2026 draft, and inseparable sets are Carmesin, Diestel, Hamann and Hundertmark's
(2014). The reduction behind Proposition 5 is Cummings, Fahrbach and Fatehpuria's (2021).

**New here, to my knowledge:**

1. Vertex elimination as a spiking network whose fill-in is structural plasticity: a coincidence rule creates exactly
   the synapses that elimination needs (section 4), with a simulation down to single spikes that reproduces the
   ordering on all three ESA instances (section 4.2).
2. An account, measured and proved, of what creating synapses buys: the spikes are the edges of the filled graph
   (Proposition 3), and there are sparse graphs on which a network confined to the graph's own synapses, with
   unlimited neurons, needs a factor of about sqrt(n) / log n more of them (Proposition 8); total work is not saved
   (Proposition 5).
3. A strictly local network that orders as well as one with global features: eight inputs, each measured by the neuron
   from its own spikes, eight shared weights, nothing computed from the graph beforehand, and a start the network makes
   itself (sections 5.8 and 6.11).
4. Torso extraction as a readout: every ordering's decomposition read for all widths in one pass (Propositions 1 and 2),
   stars of parts around a central set (Proposition 6), whose best choice is NP-hard (Proposition 7), and claims verified
   before they are used (section 3). It is worth more than any other part: with it, a rule from 2011 overtakes nine
   optimisers' 16 hours on the large family within ten CPU-seconds (sections 6.4 and 6.8).
5. Threshold plasticity per target width, with specialists shared between widths (section 5.2), and what learning adds
   over the best unlearned use of the same readout, reported per family (sections 6.4 and 6.11).
6. What eight learned weights carry from one graph to another, and where they do not (section 6.8). That a policy learned
   on one graph can serve others is known (Khakhulin et al.).
7. The use of inseparable sets for torso fronts, and per-width certified ceilings (section 6.9).

The references are to be checked against the sources before the thesis text is final.

## 8. Limitations

What the method's results rest on, from the strongest to the weakest part. The readout is worth more than anything
learned on the large family: with it, restarted greedy rules from 2011 beat the nine methods' 16 hours there within
three minutes, and with stars in the readout they beat the configuration of 21 November on 3 of 7 instances (sections 6.4
and 6.11). A win there is mostly the readout's, and the learning control runs beside the method in every comparison of
the campaign. On the small and medium families the learned networks add a margin the restarts do not reach. Transfer is
partial: eight weights learned on one graph beat restarted rules on new graphs of the synthetic small and medium
families, not on the large family, and not on real graphs except the densest (section 6.8).

The test families come from the development instances' generators: the small family is one generator's 10 x 115 grid
strip with edges removed and pendant vertices added (small-graph itself is eight grids joined by a tree, a different
structure), and the medium and large families are rewirings of one template each (medium-graph and large-graph, with
degrees, twin classes and planted cliques kept). The designer's construction of the ESA instances (a disjoint union of
low-treewidth graphs glued by a dense graph; M. Bannach, personal communication, 10 July 2026) is not reproduced. Claims
about the test set are claims about these generators; the two PACE 2017 families add graphs of other origins, 33 with
known treewidth and 58 harder ones without. Two of the three competitors' methods are re-runs built from
descriptions, not their code; their own results enter only through the ESA leaderboard, on three instances.

The neuromorphic claim is about the formulation, two propositions and a simulation, not about hardware. The network
runs spike by spike in Brian2 on graphs of up to 2,426 vertices with the decoder's orderings; the weights are learned
off the network; the winner-take-all is global; and only the strictly local configuration is free of inputs computed
from the whole graph. Event counts are not energy. Proposition 8 is about spikes along the graph's own synapses; a chip
with a dense crossbar does not have to grow any. The precision a learned network needs varies from run to run (section
4). The certified ceilings leave 62 to 88 per cent of the room above the classical starts unproven (section 6.9). The
development numbers are short single-seed runs on a machine that is not the campaign server; phase A repeats them
there at the campaign's budgets.
