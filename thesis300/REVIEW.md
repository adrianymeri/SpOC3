# Reviews before the freeze: five specialities, 22 and 23 December 2026

*The reviews below were written by one author (Claude, working for Adrian Ymeri) taking five roles in turn: a
specialist in neuromorphic computing, one in gradient-boosted trees, one in graph theory, one in multi-objective
optimisation, and the problem's creator. They are not five independent people, and they do not replace the readers
who should see the work before it is final: the mentor (Prof. Kadri Sylejmani), the problem's designer (Max Bannach)
and Sebastian Limmer of Team HRI, who know the problem best. Everything here rests on development instances (the three
ESA instances and synth-1 to synth-30) and on small PACE 2017 graphs that the test families exclude; the 300 test
instances and both PACE families are locked, and no method has run on them. This file replaces the review of 21
December, whose errors are listed first. Section 7 is the final check of 23 December.*

## 0. What the review of 21 December got wrong

The first job of this review was to check yesterday's claims. Eight were wrong or overstated, and the documents, the
sheet and this branch have been corrected:

1. **The cost of the three exact protocols was counted unfairly.** Growing synapses were credited with their spikes
   only, while their local work, one operation for every pair of receivers of a spike, was left out. Counted in full,
   the best fixed-synapse protocol (element lists) costs 2.3 to 6.8 times the work of growing synapses, not 23 to 821
   times; relays cost 15 to 1,344 times, not up to 186,148. What growing synapses save is spikes (20 to 800 times
   fewer), not work (`METHOD.md` section 4.1, now with Propositions 3 to 5).
2. **The "new lemma" on linked sets is not new.** It is the basic property of inseparable sets and k-blocks
   (Carmesin, Diestel, Hamann and Hundertmark 2014) applied to torsos; it is now credited, and what is new is only its
   use for torso fronts (section 6.9).
3. **Several results were already in the author's own July 2026 draft** (branch `test/gbdt-novelty`, docs/THESIS.md
   sections 13 and 15): the clique-packing bound, the six optimal points of large-graph, the front as one independent
   problem per width, the treewidth 15 of small-graph, the hypervolume identity. They are now credited to it.
4. **The medium family was described wrongly.** It has no "random part": the designer built the ESA instances as a
   disjoint union of low-treewidth graphs glued by a dense graph (M. Bannach, personal communication, 10 July 2026),
   and the medium and large test families are rewirings of one template each. The small test family is a 10 x 115
   grid strip, not eight grids joined by a tree like small-graph (`PROTOCOL.md` section 2).
5. **Gaps in per cent of the score misled.** The endpoint's box is 99.96, 92.8 and 85.7 per cent of the score on the
   three families, so every lead looks small. Measured against the room between the start anchor and the certified
   ceiling, SpikeTorso closes 38, 12 and 15 per cent of it and the best of the nine after 16 hours 35, 7 and 1 per cent
   (section 6.9).
6. **The GBDT result "8 to 0, p = 0.0078" was quoted as statistical evidence.** The July draft itself reports zero
   variance between seeds (+15 against +1 hypervolume on every seed): the p-value measures reproducibility, not
   significance over random variation. Its set-space growth (GAPS, +24,766 on large-graph) generalised to 1 of 17
   other instances, and its endpoint ranker lost 3 to 20 (p = 0.00049).
7. **"Frozen networks gain nothing on the small family" was an artefact.** The networks' static inputs (spectral
   coordinates and degree statistics of the graph they were learned on) did not carry over; with the inputs that are
   not a neuron's own measurement cut, the same networks transfer to all three families (section 6.8).
8. Technical: random test networks need real cliques for the clique input (fixed); the min-degree width of large PACE
   graphs timed out (early stop above 500); one file of the PACE folder was not a graph (skipped).

And one slip of today, caught before anything was committed: three cells of a table were typed from memory instead of
read from the log. Every cell of every new table was then checked against its source.

## 1. Neuromorphic computing

**What holds.** Vertex elimination with fill-in is a spiking network: one neuron per vertex, winner-take-all on the
potential, and a coincidence rule that creates a synapse between two neurons that receive the same spike. In matrix
form an elimination is a row read and the outer-product write W <- W OR r r^T that Hebbian learning performs, and the
synapses it creates are exactly the fill-in. This is now shown at the level of spikes, not only claimed: the network
runs in Brian2 with integer neurons, binary spikes, one inhibitory neuron and synapses that a coincidence creates, and
on 200 random networks and on learned networks of small-graph, synth-1, medium-graph and synth-4 its firing order is
the decoder's at every step (section 4.2). The three exact protocols are counted fairly now, and the separation that
survives is the right one for hardware: growing synapses send 20 to 800 times fewer spikes than the best protocol
with fixed synapses, at a cost in total work within a factor of 2 to 7. Propositions 3 to 5 make this precise: the
spikes of a rollout are the edges of the filled graph; a rollout takes n(2B + 2 ceil(log2 n) + 4) time steps on any
graph; and no exact implementation does fundamentally less work than m^2, because min-degree is one network of the
family (Cummings, Fahrbach and Fatehpuria 2021).

**What does not.** No chip was used, and event counts are not energy. Learning runs off the network. The
winner-take-all is communication too: its competition spikes outnumber the elimination spikes on sparse graphs. 14 of
the 22 inputs are not a neuron's own measurement (the static inputs from a preprocessing of the whole graph, the twin
share and the clique quota). The large instances were not simulated spike by spike.

**Done today.** The Brian2 network and its two tests; the fair cost table with Propositions 3 to 5; the variant
`gbs-local`, in which a neuron sees only the eight inputs it measures from its own spikes (at three minutes -92 on
synth-1, +4,637 on synth-4 and -1,258 on synth-6 against the default, so locality costs little; phase A decides); the
protocol's audit extended to Brian2 on four test instances after the campaign.

**What would raise it.** A run on a chip with synaptic rewiring (SpiNNaker 2, or Loihi 2 through Intel's research
community), or a theorem: a lower bound on the spikes that any exact protocol with fixed synapses and bounded memory
per neuron needs, which the measured factor of 20 to 800 suggests.

## 2. Gradient-boosted trees

**What holds.** The thesis rule (results decide the centre) is applied as written. Inside SpikeTorso, regression
trees in the neurons' potentials are a candidate that phase A switches on only if they win on at least 23 of 33
development instances with no negative family median; on the three development checks they were inside the spread
between seeds. Outside it, the July draft's GBDT work stands as what it is: GBDT-guided set-space growth reproducibly
beats the same search without trees on two ESA instances, and the endpoint ranker reproducibly loses.

**What does not.** The 8-to-0 results are reproducibility, not statistical evidence (section 0, item 6), and the growth
did not generalise. Every ESA instance's best score now belongs to SpikeTorso (-1,829,920 / -1,749,709 / -5,501,599)
and not to the GBDT branch (-1,829,917 / -1,746,936 / -5,485,240). With eight candidates in the phase-A rule, the
chance that one passes by luck is at most 14 per cent; the rule says so.

**Verdict.** By the rule the thesis follows, it is centred on the spiking method. The GBDT work is a chapter of its own:
what trees did for set-space growth, why trees inside the neurons did not help, and the endpoint ranker as a negative
result.

## 3. Graph theory

**What holds.** Propositions 1 and 2 (an ordering's tree decomposition holds a torso at width w wherever its
elimination tree has a connected part of small bags, all widths in one pass) are correct, tested exhaustively on
601,920 orderings, and used as a readout for the first time as far as the literature shows. Today a stronger version
was proved and tested: **Proposition 6** packs several such parts around one central set of at most w + 1 vertices
(56,370 stars on 2,000 random graphs, each confirmed by exact elimination; on stored submissions it adds up to 3,039 to
a front; section 3.4). It is not in the frozen method.

**What does not.** The bound on inseparable sets and the packing bound are not new (section 0). The literature on
modulators measured on their torsos (Eiben, Ganian, Hamm and Kwon; Jansen, de Kroon and Wlodarczyk; Agrawal et al.;
torso parameters, Dumas et al. 2026) and on tuning randomised greedy rules per instance (Gray and Kourtis) was missing
and is now in section 7. The strongest baselines of the treewidth community were missing too: the two best solvers of
PACE 2017 were run today. On small graphs the winner finds SpikeTorso's endpoint (the treewidth 15 of small-graph) and
comes within 2,200 of its score with the readout; on the medium family both stop 18 to 33 widths higher; on the large
family every method reaches the optimal endpoint (section 6.10). They run on every test instance in phase K.

## 4. Multi-objective optimisation

**What holds.** The front is one problem per width, and the readout uses that: every ordering gives a point at every
width it can support, in one pass. Subset selection is exact. Leads are now split into the endpoint's box and the
staircase: on the large family the whole lead is staircase, on the medium family mostly endpoint.

**What does not: the most important finding of this review.** A review has to ask what the learning adds over the
simplest use of the readout. The answer was built today as the learning control `rgx`: min-fill and min-degree with
random priorities, restarted, every ordering read by the same readout, nothing learned (the iterative greedy scheme of
Kask, Gelfand, Otten and Dechter, 2011). At three CPU-minutes on the development set (section 6.4): on
the 18 instances where it has run, SpikeTorso is ahead of the control on all 7 small instances (median 4,117) and all 3
medium ones (median 14,275), where the control alone stays behind the 16-hour best of the nine (by a median 3,335 and
437). On the large family the control alone beats the 16-hour best on all 8 instances, by a median 26,511, and
SpikeTorso adds a median 4,340, ahead on 7 of 8: a margin of the size of the spread between two seeds. On large-graph
the control reaches in three minutes a score ahead of the ESA leaderboard's first place. Most of SpikeTorso's advantage
over the nine methods on the large family is therefore the readout's; on the small and medium families it is the
learning's.
The control now runs beside SpikeTorso in phases A, B, P and H, and the thesis reports the learning's contribution per
family as a pre-registered outcome.

## 5. The problem's creator

**What holds.** The score rewards the endpoint and then a staircase of heads, and the method reads exactly that. The
lock on the test set is enforced in code, and the hashes of every instance file are checked before anything runs.

**What does not.** The test families are the generators' and claim no more (section 0, item 4). The PACE family is
sparse and easy for treewidth solvers, so a second family of 58 harder graphs from the heuristic track of PACE 2017
was frozen today (phase H). On easy graphs ties are likely and are counted as ties. The leaderboard values are those of
13 October 2026 and are checked again on the day the results are written. Transfer has a limit that the families do not
show: on 163 small real graphs with known treewidth, the frozen networks with local inputs lose to restarted greedy
rules at equal rollouts on graphs of treewidth up to 10 (10 against 62) and win on graphs of treewidth above 30 (24
against 4) (section 6.8).

## 6. Synthesis

**Centre.** Spiking, by the thesis's own rule: SpikeTorso has the best score on every development instance and every
ESA instance, ahead of the GBDT branch, the nine methods of the OLA 2027 study and both PACE 2017 solvers.

**What the thesis can claim now, and on what.**

| Claim | Evidence | Status |
|---|---|---|
| Vertex elimination is a spiking network whose fill-in is coincidence-driven structural plasticity, exact | decoder tests; Brian2 spike by spike, 200 random networks and 4 instances | shown |
| Growing synapses save spikes (20 to 800 times), not total work (within 2 to 7 times of the best fixed protocol) | fair counts; Propositions 3 to 5 | shown, in simulation |
| An ordering's decomposition holds a torso wherever its tree has small bags; stars around a central set too | Propositions 1, 2 and 6; exhaustive and random tests | shown |
| SpikeTorso beats the nine methods of the OLA 2027 study at equal time | 33 of 33 development instances | the test set decides (primary outcome) |
| Its learning adds to the readout | small and medium families, by far more than the spread between seeds; large family, by about that spread (18 instances so far) | the test set decides (learning control) |
| It beats the treewidth community's solvers on the bi-objective score | six development instances | the test set decides (phase K) |
| What it learns on one graph serves others | synthetic families and dense real graphs; not sparse ones | the test set decides (phase Z) |

**Novelty.** On the scale used yesterday (10 changes a field; a strong thesis at a leading department has one
contribution at 8 or more and several at 6 to 7):

| Contribution | Rating | What would raise it |
|---|---:|---|
| Spiking elimination with structural plasticity: formulation, exact decoder, spike-level simulation, three protocols, Propositions 3 to 5 | 7.5 | a chip, or a lower bound for fixed synapses: 8.5 |
| Torso extraction as a readout, Propositions 1, 2 and 6 | 7 | Proposition 6 inside the method, and the readout taken up by others |
| Learning: per-width threshold plasticity, and what it adds over restarts per family | 6 | a clear margin over the control on the test set |
| Local-input networks that order unseen graphs (transfer as such is known) | 6 | holding on the test families and the hard PACE family |
| Per-width certified ceilings for torso fronts | 6 | tighter bounds on the medium family |
| Results under a pre-registered protocol with controls | 8 on development | the primary outcome, the learning control and phase K on the test set |

Overall 7.5, with less margin than yesterday's 7.5. Two of yesterday's items lost ground (the bounds were not new; on
the large family the readout, not the learning, carries the result) and two gained (the network is now shown spike by
spike; the cost claims are now true and proved). The rating cannot be promised: it holds if the test set confirms the
development results, including against the learning control on the small and medium families. It rises to about 8
with Proposition 6 in a later version of the method and a lower bound or a chip behind the neuromorphic claim.

**Risks.** The test families resemble the development ones; the PACE families answer that in part. On the large family
a win is mostly the readout's, and the control shows it. The ESA-instance comparisons are single runs. The medium
ceiling is loose. Two of the three competitors' methods are re-implementations.

## 7. The final check, 23 December 2026

The same author went through everything once more in the same five roles, on the eve of a campaign that will run for
eight weeks without a second chance. Sections 0 to 6 stay as they were written on 22 December; what changed since is
here.

### 7.1 Could the campaign fail?

This was checked first, by reading the supervisor line by line and then by running it. Ten faults were found, most of
which could have cost days or a table; all are fixed:

1. **One bad run could have stopped everything.** A run that crashes or hangs every time was restarted for ever, its
   phase could never end, and no later phase would have started. Such a run is now set aside, retried for hours, and
   finally given up with its last submission standing, but only while other runs end well (`PROTOCOL.md` section 4).
2. **The order of the phases put 18 days of 8-hour runs before the PACE families, the ablations and the controls.** A
   campaign cut short at day 40 would have lacked them. Every phase now reaches 4 hours, the level of the primary
   outcome, before any run goes on to 8.
3. **After its own restart the supervisor would have seen one processor core.** It restarts itself once, to read the
   chosen configuration, and a restarted process keeps its pinning. Found by the miniature campaign that nobody touches.
4. **NE-1 and NE-2 with stars would have run without stars**, silently, because the parameter was not read. The launcher
   now refuses parameters a method does not have.
5. **Three jobs waited for a person** (the frozen networks, the ceilings, the treewidth solvers), and a reboot would
   have lost them. The supervisor runs them now, as well as the selection, the unlock and a daily copy of the results.
6. **The protocol's timetable for the GPU was three days off.** The GPU now finishes the 300 test instances first.
7. **A supervisor that hangs would have stayed hung.** Cron now replaces one that writes no status for 30 minutes.
8. **A power cut in the last five seconds of a level would have lost that level's stored submission.** Found by the
   simulated campaign.
9. **The neuromorphic audit that the protocol promises had no program**, and the relay decoder it needs could not take a
   strictly local network. It has one now (`audit300.py`), and everything that is computed once after the last run is one
   command (`finish300.sh`), tried on the miniature campaign.
10. **One missing or damaged level file would have blocked the selection**, and with it everything after phase A. The
   program now takes the run's own record instead and writes a note; level files reach the disk before they get their
   name.

The evidence that it now works: the real supervisor ran the whole plan, 7,600 runs and 22,900 slices, against simulated
runs on a simulated clock, once undisturbed (everything complete on day 56.5, cores idle 0.1 per cent of the time) and
three times with 10 runs that always crash or hang, 300 that crash now and then, two outages of the machine, a dead GPU
driver and four power cuts (complete on day 57.5 each time; exactly the 10 bad runs given up, no level skipped or
missing, no test instance touched before the unlock). A miniature campaign with real runs went from start to end
untouched, with a power cut and a run that always crashes, and through `finish300.sh`. The commands for the server were
run one after the other in a fresh clone that started at the commit the server runs now: the old campaign started and
stopped, the pull, the whole installer, the new start; only the GPU setup and cron could not be tried there. One pass of
the aggregator over a finished campaign of 6,844 runs takes 21 seconds. All 40 variants ran on a real graph with 3,952
vertices and 48,224 edges, and sixteen of them on three graphs on which even min-degree breaks the cap. Everything ran
under the server's Python 3.10 and numpy 2.2.6.

What is left to luck: the machine itself for eight weeks. That is why the order of the phases puts what the thesis
needs first (complete on day 36 for the CPU, day 50 for the GPU), and why the README gives one line that copies the
results to another machine.

### 7.2 Neuromorphic computing

Yesterday's two open wishes were a strictly local network and a theorem on fixed synapses. Both exist now.

**Strictly local.** In the third candidate configuration a neuron sees eight inputs, each a count or a time taken from
its own spikes; no feature, class or clique is computed from the graph; the first orderings are the network's own; and
the one input that starts at a nontrivial value can be measured by the network with a probe spike per neuron. It does
not cost performance: at three minutes on 18 development instances it is ahead of the 16-hour best of the nine methods
on all 18, and against the configuration with all 22 inputs it is better on 5 of 8 large instances and 3 of 6 medium
ones (medians +1,963 and +1,184) and within 104 on the four small ones (`METHOD.md` section 6.11). Learned networks of
this kind were run spike by spike in Brian2 on six instances, now also on two of the large family (2,426 neurons, 5.9
million synaptic sites), with the decoder's ordering at every step.

**Fixed synapses.** Proposition 8: there are graphs with fewer edges than vertices on which growing synapses deliver
fewer than 4n spikes, while any network whose spikes travel along the graph's own synapses, with unlimited memory in
every neuron and the winner announced to all, must deliver at least about n^(3/2) / log T. The proof is an entropy
argument over each edge of a long path; the graphs were built and run. It is why the relay protocol, the one that uses
only the graph's synapses, delivers about 400 to 186,000 times the spikes of growing synapses on learned networks, and
it says that structural plasticity is a computational resource here, not a metaphor. Its limits are stated with it: a
chip with a dense crossbar provisioned in advance escapes it, so does memory outside the synapses (the element lists),
and it counts spikes, not work or energy.

**What does not hold, still.** No chip was used. Weight learning runs off the network (threshold plasticity needs only
each neuron's own noise and one broadcast number per rollout, so it could run on it). The winner-take-all is global.

### 7.3 Graph theory

Proposition 6 is inside the method: the readout with stars is written in the engine, equal to a plain version on 13,953
random cases, never better than the exact front on 176,400 orderings of small graphs, and clean under the address and
undefined-behaviour sanitizers. Choosing the best star is NP-complete and W[1]-hard in the width (Proposition 7, by
reduction from k-Clique, checked by exhaustive search on 120 cases), so the greedy choice is not laziness.

### 7.4 Multi-objective optimisation

The stars change the yardstick more than the method. With them the learning control, which learns nothing, gains a
median 8,487 on the medium family and 5,742 on the large one at three minutes. The comparison that decides what the
learning is worth is therefore made against this stronger control: the strictly local network is ahead of it on 12 of 13
instances (small 2 of 2, medium 4 of 4, large 6 of 7, there by a median 1,215), the configuration of 21 November on 10
of 13 (large 4 of 7). The large family stays the one where the readout carries most of the result.

The configuration is no longer chosen by looking: phase A runs three complete candidates and both controls, and a
program picks by mean rank (`PROTOCOL.md` section 8). From the start of the campaign to its end no person decides
anything.

### 7.5 Gradient-boosted trees

Nothing new, and that is a finding: trees in the potential stay an option without measurable value on the development
set, and phase C measures them once more on 90 test instances, inside the chosen configuration. The GBDT work of July
remains a chapter of its own.

### 7.6 The problem's creator

The score, the cap, the lock and the instances were not touched. On a real graph with 3,952 vertices outside both PACE
families, after 22 CPU-seconds, the strictly local network leads (-14,977,459), ahead of the configuration of 21
November (-14,938,968), of the control with stars (-14,802,119) and of the best of the eight earlier CPU methods
(-14,770,631, the CMA-ES stand-in). One graph is an anecdote; phase H has 58.

### 7.7 Rating

| Contribution | 22 December | Now | Why |
|---|---:|---:|---|
| Spiking elimination with structural plasticity | 7.5 | 8 | the lower bound for fixed synapses; strictly local; spike by spike on every family |
| Torso extraction as a readout | 7 | 7.5 | stars inside the engine and the search; hardness of the best star |
| Learning, and what it adds | 6 | 6 | a stronger control; the test set decides |
| Networks that order unseen graphs | 6 | 5.5 | with the stars in both readings the networks still beat the control on two synthetic families, but lose on sparse real graphs |
| Per-width ceilings | 6 | 6 | |
| Results under a pre-registered protocol | 8 on development | 8 on development | now without any human decision after the start |

Overall between 7.5 and 8, on the scale of section 6, if the test set confirms the development results. That
condition cannot be waived: the rating is one author's judgement of work he took part in, and the campaign, Prof.
Sylejmani, Max Bannach and Sebastian Limmer have the last word on it.
