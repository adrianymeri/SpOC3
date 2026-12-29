# Addendum N: a spiking elimination network under the constraints of a digital chip, and its time

*First version 25 and 26 December 2026; this version 28 December 2026 (section 8 lists what changed and why). The thesis
campaign (`thesis300/PROTOCOL.md`) opened its test set on 24 December 2026 at commit eb03188 and runs untouched on the
server; nothing in this addendum changes a file, a run or an outcome of it. When this version was written no test-set
score of the campaign had been looked at; its first complete level was expected in the night of 28 to 29 December. The
addendum has its own code (`neuro/`), its own runs (`neuro/runs/`), its own analysis (`neuro/analyze_n.py`) and its own
registration (`neuro/register.sh`). Everything in sections 2 and 3 was designed and measured on development instances
only (the three ESA instances and synth-1 to synth-30).*

## 1. Why an addendum

The campaign answers whether SpikeTorso beats nine earlier methods and what its learning adds. Three things that a thesis
centred on neuromorphic computing has to show are not in it, or come too late for it.

1. **The configuration that the campaign's rule picked uses all 22 inputs.** Fourteen of them are not a neuron's own
   measurement. The strictly local network and the network with 8-bit weights run in the campaign as two separate
   ablations on 90 instances, never together, never on the PACE families, and with potentials in floating point.
2. **One neuron fires per cycle, chosen by a winner-take-all over the whole network.** That is a sequential algorithm with
   a global search in every cycle: n cycles of 2B + 4 time steps for potentials of B bits, whatever the graph.
3. **There is no account of time.** Proposition 3 counts spikes and Proposition 8 separates growing from fixed synapses by
   communication. The depth of the computation, the quantity by which the leading framework for neuromorphic complexity
   measures time, is missing; and that framework (Aimone, arXiv 2507.17886, version 2 of March 2026) names structural
   plasticity among the cases it does not handle, because it "violates the absence of dynamics in synapse data structure"
   (section 2.2). This thesis is about exactly that case.

The addendum supplies the third as theory (section 2), replaces the winner-take-all by one adaptive threshold (section 3),
and tests the first, with the new rule and in integer arithmetic only, as one configuration against the campaign's own
configuration and its learning control at equal computing time (sections 4 and 5).

## 2. Theory: the time of spiking elimination

Notation as in `METHOD.md`, section 3: for an ordering pi of G, G+ is the filled graph, hn(v) the higher neighbours of v,
d(v) = |hn(v)| its step degree, E the elimination tree with p(v) the first vertex of hn(v), and h(E) the number of nodes on
the longest path from a root to a leaf. The level of a leaf of E is 1; the level of any other vertex is one more than the
largest level of its children.

**Local competition.** In a round, every remaining neuron whose potential is higher than that of each of its live synaptic
neighbours fires (ties: a fixed priority), all at once.

**Proposition 9 (a round is a level of the tree).** Let the potential of every neuron be constant and decreasing in its
position in pi. Then local competition fires, in round r, exactly the vertices of level r of E. It takes h(E) rounds, the
neurons that fire together are pairwise unconnected, and the network builds the filled graph of pi, with the step degree
d(v) at every vertex and the elimination tree E.

*Proof.* Let F be the set of neurons that have fired before some round, and assume it is closed under descendants in E
(true for the empty set). The live synapses of the network are then the elimination graph of G after F, which depends on F
as a set only. (a) If every child of v has fired, every proper descendant has, and v's live neighbours are exactly hn(v): a
path from v through F to a remaining vertex u runs through descendants of v only (a vertex of F adjacent to a descendant of
v is, by the property that every edge of G joins an ancestor and a descendant, itself an ancestor or a descendant of it,
and no ancestor of v is in F), so u is an ancestor of v reached through earlier vertices, that is, u is in hn(v); the
converse is the definition of hn(v). All of hn(v) comes later than v, so v fires. (b) If a child c of v has not fired, take
the path from c to v through proper descendants of c that makes them adjacent in G+, and on it the last vertex y that has
not fired (c itself if none other). Then y reaches v through F, so y is a live neighbour of v with an earlier position, and
v does not fire. By (a) and (b) the neurons that fire are those whose children have all fired, F stays closed under
descendants, and by induction round r fires level r. Two neurons of one round are not adjacent (the earlier would hold the
later back), eliminations of non-adjacent vertices commute, and any order that puts descendants first builds the same
filled graph and tree (Liu 1990). []

**Corollary 10.** The fewest rounds in which local competition can eliminate G, over all orderings, is the treedepth of G.
*Proof.* An elimination tree is a forest in which every edge of G joins an ancestor and a descendant, so td(G) <= h(E);
conversely, listing the vertices of an optimal treedepth decomposition leaves first gives an ordering whose filled edges,
and so whose tree edges, join ancestors and descendants of that decomposition. []

**Proposition 11.** For every ordering, width + 1 <= h(E) <= n: a bag is a clique of G+, and a clique lies on one path from
a root to a leaf of E. So no execution takes fewer than tw(G) + 1 rounds, and on a graph with a clique of 500 at least 500.

**Proposition 12 (any network).** Let a network in which connected neurons never fire in the same round, with potentials
that change in any way, produce the ordering pi' in R rounds. Then R >= h(E(pi')) >= td(G). *Proof.* If u is a lower
neighbour of v in G+, v is a live neighbour of u when u fires, so they fire in different rounds and u first; the round
strictly increases along every edge of G+ from the lower to the higher end, in particular along each tree edge. []

**Proposition 13 (what fill-in buys in rounds).** On the path with n vertices, an execution that creates no synapse takes
at least ceil((n + 1) / 2) rounds. With one created synapse per firing, ceil(log2(n + 1)) rounds suffice, and no execution
takes fewer. *Proof.* Without a created synapse every neuron fires with at most one live synapse, so each elimination
removes an end of the remaining path; the tree is two chains under the last vertex, of a and b vertices with a + b = n - 1,
and its height is 1 + max(a, b). Nested dissection (the middle vertex last, recursively) eliminates every vertex with at
most two live synapses and has a tree of height ceil(log2(n + 1)), the treedepth of the path. []

Proposition 13 compares orderings. It does not say what a network without synapse creation needs, because eliminated
neurons could relay spikes over the original synapses and so execute an ordering with fill-in. That is what Propositions 17 and
8' are about.

**Proposition 14 (the shortest execution of one decomposition).** Let H be the filled graph of pi. Eliminating, in every
round, one simplicial vertex of each class of simplicial twins of H gives an ordering q whose rounds are the fewest over all
perfect elimination orderings of H (Jess and Kees 1982; Liu and Mirzaian 1989). Executed on G, q creates no edge outside H:
its width, its spikes and its tree height are at most those of pi.

**Theorem 15 (the three resources).** A spiking elimination network that executes an ordering pi with coincidence-driven
synapse creation and local competition uses exactly: |E(G+)| delivered elimination spikes (communication; `METHOD.md`,
Proposition 3), a largest fan-in at firing of width(pi) (space per neuron), and h(E) rounds (time). Their smallest possible
values over all orderings are m plus the minimum fill-in, the treewidth, and the treedepth of G. They cannot always be
reached together: on the path, fan-in 1 forces ceil((n + 1) / 2) rounds and ceil(log2(n + 1)) rounds force fan-in 2.

**One adaptive threshold.** Local competition alone lets a neuron fire however low its potential, and a learned network
loses quality that way (section 8). The network of section 3 keeps one threshold for all neurons, theta = level +
adaptation x step. In every time step the neurons that may fire (at most 500 live synapses, the cap of the score) and are at or
above it bid. If nobody bids, the adaptation is
halved until it is zero, and then the level falls by one step per time step. If somebody bids, the bidders that have no
connected bidder of higher priority fire, the level becomes theta, and the adaptation is set to the constant `jump`. A round
takes four time steps (bid, withdraw, fire, update) and one for every elimination spike that a neuron of the round has to
echo, since it can echo only one source per time step.

**Proposition 16 (the time of the adaptive threshold).** (a) A rollout of R rounds takes 4R + K + E time steps after the
first level has been found. K >= R is the sum over the rounds of the largest number of firing neurons that one neuron hears;
E, the steps in which nobody bids, is at most R (floor(log2 jump) + 1) plus the sum, over the rounds, of the steps by which
the level has to fall below that of the round before. (b) With min-degree weights, a step of one synapse, jump = 1 and no cap
on the degree, exactly the neurons of smallest degree bid in every round, and the rollout takes exactly 5R + K - delta(G) time
steps, where delta(G) is the smallest degree of G. So a spiking network runs multiple minimum degree elimination (Liu 1985) in
at most six time steps per round, plus the echoes beyond one.

*Proof.* (a) counts. (b) Let delta_r be the smallest degree at the start of round r. We show that round r is decided at
theta_r = -delta_r (the potential of a neuron is minus its degree), so that exactly the neurons of degree delta_r bid. For
r = 1 the level starts at the highest potential. Suppose it holds for r. A neuron that hears a firing neuron u is connected
afterwards to the other delta_r - 1 receivers of u's spike, which are all alive, because neurons that fire together are not
connected; so its degree is at least delta_r - 1. A neuron that hears nothing keeps its degree, at least delta_r. Hence
delta_{r+1} >= delta_r - 1. The tests after round r are at -delta_r + 1, -delta_r, -delta_r - 1, and so on, one step apart;
no neuron is above the first of them, so the first test that finds a bidder is the one at -delta_{r+1}, after
1 + delta_{r+1} - delta_r steps without a bid. Before round 1 there is one such step. Summed over the rounds,
E = R + delta_R - delta_1, and delta_R = 0 because the last neuron has no live synapse. []

**What growing synapses buy, relays and a bus included.** The task is to find, for a given ordering, every neuron's step
degree (the size of its bag minus one; their maximum is the width). Both networks start with the same knowledge: the whole
ordering is known to every neuron (on a chip: one direction bit per synaptic site, loaded in advance), and of the graph every
neuron knows its own synapses only.

- The *growing* network creates synapses by coincidence. Its spikes carry nothing but their source. A neuron holds two counters
  (its live synapses, and those of them whose other end fires before it) and remembers the sources it has heard in the current
  round, at most two on the graphs below.
- A *fixed* network has the edges of G as synapses, for ever. It gets everything else for free: unlimited memory and computing
  power in every neuron, eliminated neurons that go on relaying, shared random bits, and a bus: in every time step, w bits that
  may depend on the state of the whole network are heard by every neuron. For Proposition 17 a neuron may also send a message of
  any length along each of its synapses in every time step (the LOCAL model of distributed computing, Linial 1992, with a bus).

**The graphs.** Let L >= 2 and k >= 1. A part has a path p_1 ... p_L, k neurons b_1, ..., b_k attached to p_L, and k pairs u_j, v_j,
of which one is attached to p_1 (u_j if the bit X_j is 0, v_j if it is 1) and the other has no synapse: L + 3k neurons,
L + 2k - 1 edges, and 2^k graphs. The ordering is the same for all of them: p_2, ..., p_{L-1} by nested dissection, p_1, p_L, and
then u_1, b_1, v_1, u_2, b_2, v_2, ..., u_k, b_k, v_k. When p_L has been eliminated, the b's and the k attached neurons are pairwise
connected. After b_j come k - j more b's, one attached neuron of every later pair, and v_j if it is attached. So the step degree of
b_j is 2 (k - j) + X_j: the neurons at one end of the path have to find out what is attached to the other end.

**Proposition 17 (time).** For all L >= 2 and q >= 1 there are an ordering of n = q (L + 3) neurons and graphs with n - 2q
edges on which the growing network finds all step degrees in ceil(log2(L - 1)) + 4 rounds of at most five time steps, without a
bus, while every fixed network needs at least min(L, q / w) time steps on some of the graphs (without a bus: L). Without a bus
(q = 1) that is n - 3 time steps against O(log n); with one shared bit per time step (w = 1, q = L) more than sqrt(n) - 2, and
with a bus that carries one address per time step still of the order of sqrt(n / log n).

*Proof.* Take q parts with k = 1, side by side. *Growing.* By Proposition 9 the rounds are the height of the elimination tree:
ceil(log2(L - 1)) for the inner path, and a chain of four above it (p_1, p_L and, in their order, b and the attached neuron). No
neuron hears more than two firing neurons in a round: ready, fire, two echoes, update. *Fixed.* At the start only u, v and p_1 of
a part know its bit, and b is at distance L from p_1. In the first t < L time steps the state of every b is therefore a function
of the bus and of the random bits. If the network stops after T < L steps, the w T bits of the bus determine the q bits of the
parts for every setting of the random bits, so w T >= q. (If every neuron may err with probability e < 1/2, Fano's inequality
gives w T >= (1 - h(e)) q, h the binary entropy.) []

**Proposition 8' (communication; Proposition 8 of `METHOD.md` with a public ordering and a bus).** Let a neuron of the fixed
network send at most one spike per synapse and time step, let the bus carry at most one event per time step, any of n addresses,
and count it as the n deliveries it makes. For all L >= 2 and all k and T with 2 log2(e n T) <= k there are an ordering of
n = L + 3k neurons and graphs with fewer than n edges on which the growing network delivers 2L + 2 k^2 + 2k - 3 elimination
spikes, while every fixed network that finds all step degrees within T time steps makes at least (L - 1) k / (2 log2(e n T))
deliveries on some of the graphs. With k = floor(sqrt(L)): fewer than 4n against Omega(n^(3/2) / log(n T)). Without a bus the
bound is (L - 1) k / log2(e T), for k >= log2(e T).

*Proof.* Take one part. The growing network delivers one spike per edge of the filled graph (Proposition 3): 2(L - 2) for the
inner path, k + 1 and 2k for its ends, and k(2k - 1) for the b's and the attached neurons, by then a clique. For the fixed network
let X be uniform. For j < L let Z_j be the time steps in which a spike crosses from p_j to p_{j+1}, and S what the bus carries.
The neurons beyond that synapse know nothing about X at the start, and the b's among them have to find X; so (Z_j, S) determines X
for every setting of the random bits, and H(Z_j) + H(S) >= k. A pattern with m events on average among T time steps, each with one
of n addresses, has entropy at most m log2(e n T / m), which grows with m and is log2(e n T) <= k / 2 at m = 1. If the bus carries
k / (2 log2(e n T)) events or more on average, it alone makes n k / (2 log2(e n T)) deliveries. If it carries fewer,
H(S) <= k / 2, so H(Z_j) >= k / 2 and at least k / (2 log2(e n T)) spikes cross the synapse on average, for each of the L - 1
synapses of the path. Some graph reaches the average. Without a bus H(Z_j) >= k, and a pattern without addresses has entropy at
most m log2(e T / m). []

The bounds are asymptotic. Without a bus and with the time steps of the campaign's sequential network the second one passes the
growing network's count near n = 8,000. What a concrete fixed network pays is more. On a part with L = 2,025 and k = 45
(n = 2,160) the growing network delivers 8,187 spikes in 103 rounds, and the relay protocol of `METHOD.md`, section 4.1, makes
17.4 million deliveries (`neuro/dev/gadget_counts.py`).

Proposition 8 announces the label of every eliminated neuron to the whole network and is silent about when; it needs the
announcements to come at times fixed in advance, as in the network of `METHOD.md`, section 4.2, whose cycles all have the same
length, because the times could otherwise carry the information. Proposition 8' has no announcements, asks only for what the
decomposition consists of, and allows the bus. What escapes both propositions is wiring that the graph does not have: a
crossbar provisioned in advance, or neurons that store and forward addresses over other synapses. That is how a chip without
rewiring would have to emulate growth; routing tables that change during the run are synapse creation under another name.

The primitive behind the gap in time is known in distributed computing: in networks whose nodes may activate edges, between nodes
at distance two only, computation on a line takes logarithmic instead of linear time (Michail, Skretas and Spirakis, PODC 2020).
There an algorithm chooses which edges to create. Here one fixed coincidence rule creates them, and they are the result of the
computation.

**Tests.** `neuro/tests/test_theory.py`: Propositions 9 and 11 and Corollary 10 on every ordering of random graphs with 5 to
7 vertices; Proposition 12 on networks with changing potentials; Proposition 13 by exhaustive search on paths of 2 to 9
vertices and by construction up to 1,000; Jess and Kees against every perfect elimination ordering of small chordal graphs;
the graphs of Propositions 17 and 8': the rounds, the spikes and the step degrees of the growing network, and the distance
that a fixed one has to cross, for L up to 2,000. `neuro/tests/test_threshold.py`: Proposition 16 (b), with its exact
number of time steps, on every graph with up to 5 vertices, samples of larger ones and the ESA instances.
`neuro/tests/test_par_decoder.py`: Propositions 9 and 14 on the engine. A second, independent program checked Propositions 9
to 12 and 14 on all 33,867 labelled graphs with up to 6 vertices and all of their 23,717,429 orderings (`neuro/dev/props.cpp`).

## 3. The method under the addendum

**3.1 The network** (`neuro/thr_engine.c`). Every number in it is an integer. A neuron holds eight counts and times that it
measures from the spikes it receives (its live synapses; the share of its original synapses whose other end has fired; the
synapses it has gained; the round of the first and of the last spike; the square root of the bound on the fill its own
firing would create, and the share of its synapses outside the last clique; and the first count minus the target width, a
shift common to all). They are kept in quarters of a synapse, a share or a time of 1 counting as 100 synapses, as in the
campaign's decoder. The potential is a 16-bit threshold offset of the neuron plus the inputs times eight 8-bit weights that
all neurons share; it fits 24 bits. Shares, times and the square root are table look-ups of the neuron's own counts.

**3.2 What the network shares.** One bit per time step: did any neuron bid? Every neuron can keep its own copy of the
threshold from that bit alone. No potential is ever compared with another potential. Two connected bidders are told apart by
a fixed priority, one direction bit per synaptic site, the same for every graph and loaded once. The first level of a
rollout is found by one bit-serial search of 48 time steps, which is counted.

The firing neurons of a round fire together, which needs spikes that carry their source, as address events do. A receiver
remembers the sources it has heard in the round and echoes them, one per time step; a synaptic site is switched on when an echo
arrives whose source the neuron behind the site has heard too. On a chip whose spikes carry nothing, the neurons of a round fire
one after another, in the order of an arbiter, three time steps each. Both times are reported.

**3.3 Three implementations.** `thr_engine.c` computes a rollout event by event. `thr_spikes.py` derives the same rollout one
time step at a time from the local rules alone, and was written independently. They must agree in every neuron, round,
degree, synapse, bid and time step (`neuro/tests/test_threshold.py`: 400 random graphs and networks, five development
instances). `brian_thr.py` is the same network as spiking neurons in a standard simulator (Brian 2), without spikes that carry
their source: 100 random graphs and networks, and two networks on each of six development instances with up to 2,426 neurons,
agree with the other two implementations in every firing, step degree, round, bid and time step (`neuro/dev/brian_28dec.json`).

**3.4 SpikeTorso-N** (`neuro/methods_nm.py`, key `na`): the campaign's strictly local configuration with stars and restarts
(`gbs-star-rest-local`) with this network in place of its decoder, and without the local search on orderings (the polishing
arm is off), so that every ordering is one the network produced or a part the readout took out of one. The search keeps its
parameters in full precision, but every candidate is judged as the integer network it rounds to. Learning is the campaign's:
weight perturbation of the eight shared weights, threshold plasticity by node perturbation, restarts with fresh thresholds,
growth, a bandit over the arms, the readout with stars of parts. `na-seq` is the same integer network decoded one neuron
per cycle, the one with the highest potential in the whole network.

**3.5 The step.** The rule has two constants. A jump of 16 synapses that halves in every time step came out of exploratory
runs on six development instances (`neuro/dev/README.md`). The step was then chosen on nine development instances, three per
family, with two seeds and 120 CPU-seconds per run, by a rule fixed before the first of these runs: among steps of one, a half
and a quarter of a synapse at the largest weight, the lowest mean rank of the score over the 18 pairs of instance and seed; ties
go to the larger step, which takes fewer time steps.

Scores after 120 CPU-seconds and, in brackets, time steps per rollout (`neuro/dev/step_sweep.csv`):

| Instance | Seed | One synapse | A half | A quarter |
|---|---:|---:|---:|---:|
| synth-1 | 1 | -1,828,664 (9,238) | -1,828,624 (11,438) | -1,828,581 (12,222) |
| synth-1 | 2 | -1,828,698 (8,489) | -1,828,621 (8,754) | -1,828,619 (12,653) |
| synth-2 | 1 | -1,828,596 (10,030) | -1,828,585 (10,510) | -1,828,588 (13,335) |
| synth-2 | 2 | -1,828,589 (9,543) | -1,828,587 (11,877) | -1,828,580 (12,037) |
| synth-3 | 1 | -1,828,534 (9,502) | -1,828,530 (10,684) | -1,828,534 (13,101) |
| synth-3 | 2 | -1,828,527 (8,078) | -1,828,526 (11,144) | -1,828,528 (12,195) |
| synth-4 | 1 | -1,682,743 (9,983) | -1,683,137 (13,292) | -1,682,137 (19,701) |
| synth-4 | 2 | -1,681,537 (8,959) | -1,675,037 (11,114) | -1,681,757 (16,821) |
| synth-5 | 1 | -1,684,607 (10,484) | -1,683,627 (13,287) | -1,685,434 (22,312) |
| synth-5 | 2 | -1,685,377 (11,336) | -1,684,019 (13,894) | -1,686,071 (18,447) |
| synth-15 | 1 | -1,680,233 (8,567) | -1,676,618 (12,397) | -1,677,014 (15,238) |
| synth-15 | 2 | -1,677,462 (8,454) | -1,677,375 (9,427) | -1,680,375 (17,406) |
| synth-6 | 1 | -5,451,356 (13,366) | -5,449,763 (16,785) | -5,451,011 (24,414) |
| synth-6 | 2 | -5,450,834 (13,615) | -5,448,320 (17,452) | -5,450,558 (24,680) |
| synth-7 | 1 | -5,457,303 (12,237) | -5,457,394 (15,020) | -5,459,982 (25,090) |
| synth-7 | 2 | -5,457,170 (14,262) | -5,456,272 (17,941) | -5,457,671 (23,009) |
| synth-23 | 1 | -5,448,828 (14,642) | -5,451,377 (18,110) | -5,447,452 (23,879) |
| synth-23 | 2 | -5,451,451 (13,370) | -5,449,044 (18,386) | -5,451,338 (22,206) |
| mean rank | | **1.58** | 2.56 | 1.86 |

The step is one synapse (508 units of the potential), the largest of the three. The scores of the three steps differ by
amounts of the same order as the two seeds of one step; what the step decides is the time. Under a winner-take-all the same
network would take 100,418 time steps on the small, 103,526 on the medium and 184,376 on the large instances, 9 to 15 times as
many (median 12).

**3.6 Development runs.** The four variants of section 4 on twelve development instances: the three of ESA and nine that were not
used to choose the step. Seed 1, one core of a shared cloud machine, scores after 180 CPU-seconds, and after 600 where the runs
got that far (`neuro/dev/comparison_results`):

| Instance | `na` | `na-seq` | `spk` | `rgxs` | `na`, 600 s | `rgxs`, 600 s |
|---|---:|---:|---:|---:|---:|---:|
| small-graph | -1,829,628 | -1,829,837 | -1,829,919 | -1,827,098 |  |  |
| synth-8 | -1,828,582 | -1,828,621 | -1,828,610 | -1,824,386 |  |  |
| synth-9 | -1,828,748 | -1,828,751 | -1,828,746 | -1,824,777 |  |  |
| synth-10 | -1,828,524 | -1,828,523 | -1,828,538 | -1,824,886 |  |  |
| medium-graph | -1,747,603 | -1,746,492 | -1,735,915 | -1,735,636 | -1,749,666 | -1,737,157 |
| synth-16 | -1,680,479 | -1,680,690 | -1,675,702 | -1,673,386 |  |  |
| synth-17 | -1,683,652 | -1,682,688 | -1,676,763 | -1,676,566 |  |  |
| synth-18 | -1,682,314 | -1,680,562 | -1,676,838 | -1,673,166 |  |  |
| large-graph | -5,501,577 | -5,499,746 | -5,500,821 | -5,499,907 | -5,503,189 | -5,500,260 |
| synth-24 | -5,453,972 | -5,454,098 | -5,459,645 | -5,453,625 | -5,455,279 | -5,455,057 |
| synth-25 | -5,457,816 | -5,457,321 | -5,454,390 | -5,455,045 | -5,458,343 | -5,456,366 |
| synth-26 | -5,462,210 | -5,462,026 | -5,461,350 | -5,460,222 | -5,463,096 | -5,461,933 |

At 180 seconds `na` is ahead of the control on twelve of twelve, better than `spk` on eight and worse on four, and better than
`na-seq` on seven and worse on five. Per rollout it takes 0.48 to 0.69 n rounds and 8.7 to 14.5 times fewer time steps than the
same network under a winner-take-all (median 11.5). Six learned networks were run spike by spike, by `thr_spikes.py` and in
Brian 2, and agreed with the decoder.

## 4. Runs

One machine (the author's Mac), one run per performance core, budgets in the run's own CPU time, the campaign's run framework
unchanged (`campaign/common.py`: checkpoints, the archive, the exact best 20 points).

| Variant | What runs | Code |
|---|---|---|
| `na` | SpikeTorso-N (section 3.4) | `neuro/methods_nm.py`, `neuro/thr_engine.c` |
| `na-seq` | the same integer network, one neuron per cycle | the same |
| `spk` | the configuration the campaign's phase A picked (`gbs` with stars and restarts, all 22 inputs) | `campaign/methods/gbsnn.py`, unchanged |
| `rgxs` | the campaign's learning control (restarted greedy rules with the readout and stars, nothing learned) | `campaign/methods/readout.py`, unchanged |

Instances, in this order: the 33 development instances; the 300 test instances in the campaign's order (S001, M001, L001,
S002, ...); the 33 instances of the PACE family; the 58 of the hard PACE family. Seed 1 everywhere; seeds 2 and 3 of `na` on
the first ten test instances of each synthetic family. Levels: 60, 180 and 600 CPU-seconds, reached in rounds (every run
reaches a level before any run goes on). That is 1,756 runs and 293 CPU-hours.

The machine is not the campaign's server, so no score of the addendum is compared with a score of the campaign at "equal
time". Every comparison of the addendum is between its own runs.

## 5. Outcomes and tests, fixed before any run on a test instance

Conventions as in `thesis300/PROTOCOL.md`, section 6: lower scores are better; equal scores are ties; a sign test drops ties;
the lead of A over B is (score of B - score of A) / |score of B|. Everything below is computed by `neuro/analyze_n.py` and
`neuro/resources.py`, which are part of the registered commit.

**5.1 Primary outcome.** At 600 CPU-seconds, on the 300 test instances: the number on which SpikeTorso-N is strictly better
than the learning control `rgxs`, with the exact one-sided sign test and the median and range of its lead, and the same per
family. It answers whether a network that keeps every constraint of section 3 still learns something that restarted
classical rules with the same readout do not find. The expectation from the development runs: ahead of the control on all three
families, by a few thousand units on the small and medium ones; on the large family by a few hundred to a few thousand, which is
about the spread between two seeds, so that single instances can go either way.

**5.2 Secondary outcomes** (one Holm family per level over all tests below; significant at a corrected p below 0.05). `na`
against `spk`, two-sided: what the constraints cost against the campaign's configuration. `na` against `na-seq`, two-sided:
what the adaptive threshold costs or gains, everything else equal. `spk` against `rgxs`, one-sided: the campaign's "what the
learning adds" on this machine and at these budgets. Each per family (S, M, L, PACE, hard) and on the development set, at 60,
180 and 600 CPU-seconds; the primary comparison also on the PACE families. Seeds: the spread of `na`'s three seeds, and on
how many of the 30 instances every seed beats the control.

**5.3 Time.** For `na`, per family, averaged over the rollouts of each run's last level in which the network orders every
vertex: rounds divided by n; time steps divided by n, with the neurons of a round firing together and one after another; and
the factor to the time steps of the same integer network under a winner-take-all, n (2B + 4) with B = 24 + ceil(log2 n). For
the endpoint ordering of every final submission: width, spikes, tree height, and the fewest rounds of Proposition 14. A known
ordering needs no competition: one neuron at a time it takes n turns, because every neuron can count until its turn comes. So
what its parallel execution saves is n divided by the rounds, and nothing else is claimed for it. No tests; these describe
what the network and its decompositions cost.

**5.4 Audit.** On the three ESA instances, synth-1, synth-4, synth-6 and the first two instances of each test family and of
each PACE family: the learned endpoint network of `na`'s final checkpoint is run spike by spike (`thr_spikes.py`) and must
equal the decoder in every neuron, round, synapse, bid and time step; the shortest ordering of its endpoint is executed by
counters and must fire the decoder's neurons in the decoder's rounds. A difference is reported as a failure of the audit, and
the affected claim is withdrawn. Event counts and an energy estimate at Loihi's published per-event figures (Davies et al.
2018, Table 2) are reported with them. The estimate counts the events' dynamic energy only; no chip was used, and it is not a
measurement.

**5.5 Checks.** Every stored submission is re-scored by the campaign engine from its decision vectors; a fixed sample (the
ESA instances, nine development instances, the first ten instances of each test family and of each PACE family) by
`esa_eval.py` (`analyze_n.py --esa`). A mismatch withholds the affected numbers.

## 6. What is allowed when

Before registration: anything, on development instances. `neuro/register.sh` requires that the working tree is a commit, runs
the tests, and writes `neuro/state/ADDENDUM_REGISTERED` with the commit, the date and the hashes of this file, the analysis
and the code. The commit is pushed to the public repository before the first run on a test instance, so that its date does
not rest on the author's word. From then on `neuro/run_addendum.py` starts a run on a test instance only while the working
tree is exactly that commit. A change after registration is recorded in `thesis300/DEVIATIONS.md` with its reason, and every
test-instance run it can affect is repeated. No test-set score of the campaign may be looked at before the registration; the
registration file says so, and the thesis states the date of both.

## 7. Limits

The addendum runs on one machine at budgets of minutes, not hours; the campaign is the evidence at hours. Its test instances
are the campaign's, so its claims are about the same generators and the same two PACE families. The step was chosen on nine
development instances. The spike-by-spike model is a program, not a chip: it shows that the decisions follow from local
events and one shared bit, and counts them; what a chip needs per time step, and what it costs at rest, is not in it. A chip
has to create synapses, or provision a site for every pair of neurons and switch it on. The learning itself (the evolution
strategy, the archive, the readout) runs on a host.

## 8. Changes against the version of 26 December

Made on 28 December, before the registration and before any test-set score had been looked at.

1. **The firing rule.** The first version used windowed local competition: a bit-serial search for the highest potential in
   every round, and a bit-serial comparison of floating-point potentials along the synapses. On its own development runs a
   learning network gained almost nothing in time steps (factors of 0.9 to 1.3) and delivered up to 10^9 competition spikes
   per rollout. The adaptive threshold needs neither search nor comparison. The first design stays in the code (`nm`,
   `par_engine.c`, `chip.py`) and its development runs in `neuro/dev/first_design/`; it is not part of the experiment.
2. **Integers only.** Potentials were floating-point numbers; now every number in the network is an integer.
3. **The baseline for known orderings.** The first version compared the parallel execution of a known ordering with a network
   that finds its ordering by a winner-take-all, and reported 25 to 29 times fewer time steps. A known ordering needs no
   winner-take-all, also when it is executed one neuron at a time. The comparison is now with n turns (section 5.3).
4. **Propositions 17 and 8'** replace the reading of Proposition 13 as a statement about networks that may not create synapses,
   and close a gap in the statement of Proposition 8 (the times of its announcements). Proposition 16 is new.
5. **Related work** that the first version did not know: Michail, Skretas and Spirakis (2020) on networks that activate
   edges; Chang, Buluc and Demmel (2025) on parallel minimum degree with distance-2 independent sets and a tolerance on the
   degree.
