# GBS: a gradient-boosted spiking elimination network

*Draft of the method chapter, 13 November 2026. Everything measured here was measured on development instances;
nothing in it comes from the 300 test instances, which no method has seen (see `PROTOCOL.md`).*

## 1. The idea in one paragraph

A torso decomposition is scored through an elimination ordering of the graph's vertices. GBS produces an ordering by
letting a network of spiking neurons run: one neuron per vertex, the neuron with the highest membrane potential
fires, its vertex is eliminated, the neighbours receive the spike and become connected to each other, and the
potentials of exactly those neighbours change. What the network does is decided by how a neuron turns what it
observes on its dendrites into a potential. That function is learned for each instance, by four mechanisms that all
have a counterpart in the literature on learning in spiking networks and on gradient boosting: weight perturbation,
gradient boosting of the potential, node perturbation of the thresholds, and a functional-gradient form of node
perturbation in which the boosting learner fits the direction.

## 2. The network

**Neurons and synapses.** Neuron v stands for vertex v; its synapses are the edges of the current graph. When v
fires at step s, its degree d_s is recorded, v leaves the network, and every pair of its remaining neighbours that
was not connected receives a synapse. This is the elimination game, so the degrees recorded are exactly the ones the
ESA evaluator computes, and a rollout of the network is an elimination ordering with its degree sequence. A neuron
whose degree exceeds 500 cannot fire (the evaluator's cap).

**Dendritic inputs.** A neuron observes 24 quantities. Twelve are static: its original degree, its core number, the
size of its twin class, the size of the planted clique it belongs to, and eight coordinates of the graph's
random-walk spectral embedding (eigenvectors of the normalised Laplacian divided by the square root of the degree,
which makes a sweep along a coordinate a linear function of the inputs). Ten are live and change only when a spike
arrives: the current degree; the degree minus the target width; the share of original neighbours already eliminated;
the fill gained; the times of the first and of the last spike received (in units of progress); the share of its twin
class still alive; the clique quota deficit; a bound on the fill its own firing would create, exact until its first
spike and then computed from the number of its neighbours outside the clique the last spike left behind; and that
outside share itself. Two are global: progress (the fraction of neurons that have fired) and the target width of the
rollout.

The last two live inputs came from an analysis of the best orderings the earlier methods had found: on the medium
family 57 to 89 per cent of their steps create no fill at all, and consecutive steps often stay inside one twin
class. A neuron cannot see that from its degree. With these two inputs a linear potential suffices on the dense
families (section 5); without them the same network is far worse (the ablation `gbs-nofill`).

**Potential.** u_v = b_v + sum_k w_k x_vk + sum_m f_m(x_v): a threshold offset b_v, a linear term over the 22 static
and live inputs, and regression trees f_m of depth 3 over all 24 inputs. The trees are the neuron's dendritic
nonlinearities: a tree is piecewise constant, so its contribution changes only when one of its inputs crosses one of
its thresholds.

**Decoder.** The network is simulated event by event (`engine/gbs_engine.c`). A priority queue holds the potentials;
after a spike only the neurons that received it are updated; a tree is re-evaluated only on a threshold crossing
(for a tree with the same split on every node of a level, one bit of its leaf address flips); leaf values are summed
as integers in units of 2^-24, so an incrementally maintained potential is bit for bit the freshly computed one. The
decoder is exact: `tests/test_gbs_decoder.py` checks, on all three families and for random networks with and without
trees and thresholds, that its degrees are the engine's, that switching every cache off changes no ordering, and that
an independent slow decoder written in numpy picks the same neuron at every step. A rollout of the linear network
costs 0.8, 2.9 and 12 ms on small-graph, medium-graph and large-graph (one core), against 3.6, 5.8 and 20 ms for
NE-1's decoder.

**What "neuromorphic" means here, and what it does not.** The formulation is a winner-take-all spiking network with
structural plasticity (the fill-in), dendritic nonlinearities, spike-timing inputs and thresholds; the simulation is
event-driven and uses only quantities local to a neuron and its synapses plus two broadcast signals; the learning
rules perturb weights or thresholds and need one scalar outcome per rollout. The network runs on a CPU. No
neuromorphic hardware was used, and no claim about energy or speed on such hardware is made; the decoder reports the
numbers of neuron updates, synaptic events and threshold crossings of a rollout, which is what a hardware mapping
would have to be costed on.

## 3. Objective

A rollout is decoded at a target width w and yields the pair (w, t_w): t_w is the size of the head, the position after
the last step whose degree exceeds w. The archive keeps, for every width, the smallest head found, and the submission
is the archive's exact best 20 points. A rollout at target w earns strip_w (n - t_w), the hypervolume of the strip of
the front that this width holds (the fitness NE-1 uses). At the endpoint (head 0) every rollout that keeps the width
earns the same; there it earns up to one further unit for having fewer steps at the top two widths, which is the
direction in which the next smaller width lies.

## 4. Learning

All four mechanisms act on the same network and bank every rollout in the same archive. A bandit decides which runs
next: an arm's probability is proportional to the hypervolume it gained per CPU second over about its last minute of
work, with a floor of 5 per cent.

**Weight perturbation (arm `lin`).** A separable CMA-ES (Ros and Hansen 2008) over the 22 weights of the linear
network; each candidate is decoded at the endpoint and at three interior widths drawn from thirds of the selected
front; restarts follow the BIPOP scheme (Hansen 2009), from the min-degree network or around the incumbent.

**Gradient boosting of the potential (arm `tree`).** The same evolution strategy on a network that grows trees.
Every rollout reports the inputs each neuron had at the moment it fired. Rows sampled from them are labelled with the
rollout's centred rank in its generation. A regression tree fitted to this table (LightGBM; XGBoost and a
random-split learner are the ablations) estimates in which regions of the input space firing went with a better
outcome. It is added with the step a line search finds on the true objective, as in Friedman's gradient boosting, and
its leaves join the evolution strategy's search space. A full model (24 trees) takes a new tree only with an
improving step, in place of the tree whose leaves differ least.

**Intrinsic plasticity by node perturbation (arm `np`).** For each target width the method remembers its
*specialist*: the network whose own rollout reached the smallest head there. A plasticity round takes one target and
its specialist, adds independent Gaussian noise to every neuron's threshold (24 rollouts in mirrored pairs), and
ranks the rollouts by outcome. Two candidate updates come from the same rollouts. The rank-weighted mean of the noise
is the classical node-perturbation estimate of the gradient with respect to the thresholds; it is tried as a step on
the thresholds at four step sizes. And a regression tree is fitted to rank times noise as a function of the firing
state: the same estimate projected onto functions of the dendritic inputs, a functional gradient of the outcome with
respect to the potential, which one boosting step adds to the specialist's potential. The better candidate is kept
if it beats the specialist. The first is specific to the neuron and the target; the second generalises over neurons.

**Polishing (arm `ls`, support).** The archive's elite orderings are improved by the engine's targeted local
searches, the ones EA-1 and EA-2 use.

## 5. What the development runs show so far

Single runs with seed 1, 600 CPU-seconds, on the development machine (two cores of a cloud sandbox, roughly 1.3 to
2.5 times faster per core than the campaign server). The right-hand columns are the campaign server's results for the
nine OLA 2027 methods.

| Instance | GBS | GBS, no trees | GBS, linear only (v4) | NE-1, 600 s here | best of nine at 8 h (server) | ESA top |
|---|---:|---:|---:|---:|---:|---:|
| small-graph | -1,828,486 | -1,828,408 | -1,828,443 | -1,827,268 | -1,828,844 (fcmaes) | -1,829,919 |
| medium-graph | -1,743,595 | -1,741,140 | -1,743,153 | -1,732,093 | -1,735,323 (NE-2) | -1,745,122 |
| large-graph | -5,496,060 | -5,496,460 | -5,493,451 | -5,448,978 | -5,476,331 (NE-1) | -5,493,062 |

Three things can be said, and three cannot yet.

The network is a large step over the earlier methods on the dense families: in ten minutes it is past what the nine
methods reach in eight hours on medium-graph and large-graph, and on large-graph past the leaderboard's top entry and
past NE-1's result after 621 CPU-hours (-5,495,794). On the small family it is level with the best CPU method at
eight hours and behind Spacekangaroos' GPU method on small-graph itself (-1,829,303 after one GPU-hour).

The fill inputs are what made that step. Before they existed the same network needed boosted trees to be
competitive on medium-graph (trees: +32,000 hypervolume at three minutes), and was still behind NE-1.

With the fill inputs, trees in the potential are no longer what carries the dense families. An earlier version that
ran only the boosted evolution strategy was 5,100 behind the linear one on medium-graph and 1,100 behind on
large-graph at ten minutes (2.2 to 2.8 times fewer rollouts per second, and a larger search space); it was 280
ahead on small-graph, where the trees find much smaller heads at widths 1 to 9 than any linear network (a
linear specialist for a single width improved nothing there in 1,500 generations). In the plasticity arm, on
medium-graph and from a converged network, 120 seconds of node perturbation on the thresholds gained 573, the
functional-gradient trees 402, a restart of the evolution strategy 24.

What cannot be said yet: whether the differences between the three GBS columns are larger than run-to-run variation
(they are single runs); how the arms share the work at the campaign's budgets of hours; and whether gradient boosting
is a factor on the dense families at all. The campaign's phase A (all variants on the 33 development instances at 1 to
8 hours) and phase C (the same on 90 test instances) answer exactly these questions, with the tests fixed in
`PROTOCOL.md`. The thesis text has to follow those numbers.

## 6. Relation to earlier work, and what is new

Elimination orderings by greedy potentials are classical (min-degree, min-fill; Bodlaender and Koster 2010), as are
safe reductions such as eliminating simplicial vertices (Bodlaender, Koster and van den Eijkhof 2005). NE-1 of the
OLA 2027 study learns a neural priority with an evolution strategy. Gradient boosting is due to Friedman (2001);
LightGBM (Ke et al. 2017) and XGBoost (Chen and Guestrin 2016) are the learners used. Boosting a policy along a
functional gradient goes back to non-parametric policy gradients (Kersting and Driessens 2008). Weight and node
perturbation are standard learning rules for networks without backpropagation (Williams 1992; Werfel, Xie and Seung
2005; Fiete and Seung 2006); rank utilities and mirrored sampling come from evolution strategies (Wierstra et al.
2014; Salimans et al. 2017); learning rules that combine local activity with one global outcome signal are the
three-factor rules of computational neuroscience (Frémaux and Gerstner 2016); adaptive thresholds are intrinsic
plasticity (Triesch 2005); trees as dendritic computation follow the two-layer view of the neuron (Poirazi, Brannon
and Mel 2003). Spiking networks have been used for constraint satisfaction and graph problems (Jonke, Habenschuss
and Maass 2016; Aimone et al. 2021; Davies et al. 2021).

To my knowledge the following are new: the formulation of elimination with fill-in as a spiking network with
structural plasticity, and its use for torso decompositions; an exact event-driven decoder in which boosted trees
cost work only at threshold crossings; node perturbation whose gradient estimate is fitted by a boosting learner and
applied as a boosting step; and the fill-bound and outside-share inputs. The references are to be checked against
the sources before the thesis text is final.

## 7. Limitations

The potential is learned per instance; nothing is transferred between instances. The method has more parts than the
earlier ones, and the bandit's credit is myopic; the ablations measure what each part is worth, and a part that does
not earn its place on the development set is removed before the test set is unlocked. All results so far are
single-seed development runs on a machine that is not the campaign server. On small-graph the method is not at the
level of the leaderboard's top entry.
