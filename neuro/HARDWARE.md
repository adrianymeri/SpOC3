# Putting the spiking elimination network on a chip

*Draft of 28 December 2026. Nothing in the thesis was run on neuromorphic hardware. This file says what to ask for, what the
first experiments are, and gives a project description to adapt.*

## 1. Where to apply

**EBRAINS neuromorphic computing (SpiNNaker, Manchester).** The EBRAINS service page states that remote access to SpiNNaker
and BrainScaleS is free of charge for evaluation and basic research. When this file was revised, the EBRAINS wiki, which holds
the "Getting access" page, was offline "until further notice due to security concerns", while the neuromorphic job manager was
listed as operational. Write to the neuromorphic support address on the service page and ask how test accounts are given out
now.

- https://www.ebrains.eu/nmc
- https://neuromorphic-job-manager.apps.ebrains.eu

SpiNNaker is the right first target: its neuron and synapse models are software on ARM cores, synaptic rewiring has been
implemented on it (Bogdan et al. 2018), and integer arithmetic is deterministic. BrainScaleS is analogue and is *not* suitable:
threshold noise changes the firing order (`thesis300/METHOD.md`, section 4).

**Intel Neuromorphic Research Community (Loihi 2).** Intel's pages say membership is free and open to qualified groups, that
Loihi hardware is available only to members, and that most members use it through a research cloud. A post on Intel's community
forum reports that the sign-up form linked from the "Join the INRC" page was not active when its author tried; write to the
INRC team through the contact on that page before preparing a full proposal.

- https://www.intel.com/content/www/us/en/research/neuromorphic-community.html
- https://intel-ncl.atlassian.net/wiki/spaces/INRC/pages/1784807425/Join+the+INRC

## 2. Two experiments, both with a reference for every spike

**Experiment 1: a known ordering, one counter per neuron.** ESA's small-graph, 1,357 neurons.

| | |
|---|---|
| State per neuron | one counter: the number of its live synaptic neighbours that come earlier in the ordering |
| State per synaptic site | an enable bit (the synapse exists) and a direction bit (which end comes earlier), both loaded |
| Synapses at the start | the 2,280 edges of the graph; at most 23 live synapses per neuron at any time |
| Rule | a neuron fires when its counter is zero; every receiver of its spike decrements its counter; two receivers of the same spike become connected, and the later one increments its counter |
| Reference | `chip.run_execution(eng, ordering)`; round r fires level r of the elimination tree (Proposition 9). The shortest execution of the decomposition found in the development run of 25 December takes 111 rounds and 474 time steps, against 5,428 when the same ordering is executed one neuron at a time |
| Pass | identical firing sets in every round, identical created synapses, identical step degrees |

**Experiment 2: a learned network that finds its own ordering.** The network of ADDENDUM-N.md, section 3: integers only, one
adaptive threshold.

| | |
|---|---|
| Shared | eight 8-bit weights; one bit per time step (did any neuron bid?) |
| State per neuron | a 16-bit threshold offset; six counts and times (live synapses, original synapses, original synapses gone, first and last spike round, synapses outside the last clique); its copy of the threshold |
| State per synaptic site | an enable bit; a fixed direction bit, the same for every graph |
| Rule in a time step | a neuron whose potential is at or above the threshold bids. Nobody bids: the adaptation halves, then the level falls by one step. Somebody bids: a bidder that hears a bid of higher priority withdraws, the others fire, their receivers become connected, and the threshold jumps |
| Reference | `thr_spikes.run(...)`: the firing order, the round of every neuron, every created synapse, every time step without a bid |
| Pass | the same, spike for spike |

The third experiment moves threshold plasticity (node perturbation with a broadcast reward) onto the device.

## 3. What the device has to provide

1. **Integer neurons that fire once**, each with a few counters and one potential of 24 bits.
2. **Synapse creation by coincidence.** Either real rewiring, or a provisioned site for every pair of neurons with an enable bit
   that is set when both ends received the same spike. small-graph needs 1,357 x 1,356 sites and at most 23 live synapses per
   neuron; large-graph needs 5.9 million sites and at most 886 live synapses per neuron, of which a neuron has at most 499 when
   it fires.
3. **Spikes that carry their source** (address events), and a neuron that remembers the few sources it has heard in the current
   round: a site is switched on when an echo arrives whose source its own neuron has heard too. Without that the neurons of a
   round fire one after another, three time steps each.
4. For experiment 2, **one bit shared by all neurons per time step** (a common inhibitory neuron), and the look-up of a share and
   of a square root of a neuron's own counts.

On SpiNNaker all of this is C code in a neuron or synapse model. On Loihi 2 the neuron side fits its programmable neuron models;
whether the enable-bit rule fits its synaptic learning engine is the question to put to the INRC team.

## 4. Project description (to adapt)

**Title.** Structural plasticity as computation: executing vertex elimination on neuromorphic hardware.

**Summary.** Vertex elimination underlies treewidth, sparse matrix factorisation and probabilistic inference. We have shown that
it is a spiking computation in which synapse creation is the algorithm itself: one neuron per vertex, a neuron fires once, and
two neurons that receive the same spike become connected. We have proved what such a network costs: the spikes it delivers are
the edges of the filled graph, its fan-in is the width of the decomposition, and its time is the height of the elimination tree,
whose optimum is the treedepth of the graph. We have also proved what a network pays that may only use the graph's own synapses:
a polynomial factor in spikes on some sparse graphs, and linear instead of logarithmic time on others. A learning version uses
integers only, compares no two potentials, and shares one bit per time step. All of this has been verified in software down to
single spikes and time steps. Nothing has yet run on a chip.

**What we ask for.** Remote access to a digital neuromorphic system with deterministic integer neurons and programmable synaptic
rules, for networks of 1,400 to 2,500 neurons.

**Plan.** (1) Execute a fixed elimination ordering of a 1,357-vertex benchmark graph and compare rounds, firing sets and created
synapses with our reference model, spike for spike. (2) Run a learned network with 8-bit weights and one adaptive threshold.
(3) Measure time per round and energy per rollout and compare them with our estimates from published per-event costs, which
predict that neuron updates per time step, not spikes, dominate. (4) Move threshold plasticity onto the device.

**Why it matters for the platform.** It is a workload in which rewiring is exact and necessary, with a ground truth for every
spike, and with proven lower bounds for networks that do not rewire. It tests structural plasticity as a computational
primitive, not as a learning heuristic.

**Materials.** Code, tests and the reference model: github.com/adrianymeri/SpOC3, branch `addendum-n`, folder `neuro/`.
