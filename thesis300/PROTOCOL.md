# Evaluation protocol of the thesis campaign (300 test instances and two PACE 2017 families)

*Written on 13 November 2026 and revised on 15, 17 and 21 November 2026, on 21 December 2026 and on 22 December 2026
(section 9 lists the last two revisions; earlier ones are described in `thesis300/DEVIATIONS.md`). Every date is
before any method was run on a test instance, and the revision of 22 December was written before any phase-A score
had been looked at. The file is part of the commit that `thesis300/unlock_test.sh` freezes; from then on it is not
edited. Anything that later departs from it is recorded, with its date and reason, in `thesis300/DEVIATIONS.md`.*

## 1. Question

Does the thesis method, SpikeTorso (a spiking elimination network read by torso extraction; its key in the code is
`gbs`, `campaign/methods/gbsnn.py`), find better torso decompositions than the nine methods of the OLA 2027 study at
equal computing time, on instances that played no part in its design, including graphs that none of the generators
made? Which of its parts are responsible for the difference? How much of the difference is the readout, which any
method could use, and how much is the learning, which the restarted greedy rules of the learning control do not do?
And where does it stand against the treewidth community's best solvers?

## 2. Instances

The development set is the three ESA instances and synth-1 to synth-30 (`data/`). Every design decision, every
parameter value and every pilot run of SpikeTorso used these 33 instances only; the pilots of 22 December 2026 also used
small graphs of the PACE 2017 exact track with fewer than 500 vertices, which the PACE family below excludes.

The test set is 300 new instances in three families of 100, built by `thesis300/generate300.py` with the generators and
parameters that built synth-1 to synth-30 and the seeds 11 to 110 (seeds 1 to 10 built the development instances):

- S001 to S100 (`generate.make_small`): a 10 x 115 grid with 100 random grid edges removed and 207 pendant vertices
  hung at random, 1,357 vertices like small-graph. It is not built like small-graph, which is eight square grids
  (8 x 8 to 15 x 15) joined by a tree; the family tests the method on one generator's graphs, not on graphs like the
  ESA instance.
- M001 to M100 (`generate.rewire_preserving`, 12 swaps per quotient edge): medium-graph with its edges rewired at
  random and its vertices relabelled, degrees, twin classes and planted cliques kept.
- L001 to L100 (the same, 0.05 swaps per quotient edge): large-graph rewired the same way.

`thesis300/instances300.json` holds, for every test instance, the generator call, n, the number of edges and the
SHA-256 of its file. It was written on 13 November 2026 and is checked byte for byte on the server before anything
runs. No test instance equals a development instance, and no two test instances are equal.

The PACE family is 33 graphs that no generator of this work made: every instance of the exact track of PACE 2017,
the treewidth challenge of the Parameterized Algorithms and Computational Experiments series, with at least 500
vertices and treewidth at most 500 (above that every ordering breaks the score's cap of 500 and no method can submit
anything). They are primal graphs of SAT formulas, graphs of probabilistic models, road and transit networks, with 509
to 3,706 vertices and treewidth 6 to 117; the challenge published an optimal tree decomposition of each, so the exact
treewidth, the best possible endpoint, is known. The files are byte for byte those of the PACE repository (commit
44e40b0, CC0), shipped in `thesis300/pace/`; `thesis300/instances_pace.json` holds their source, n, m, exact treewidth
and SHA-256, and `thesis300/pace300.py` checks them before anything runs. The selection rule was fixed on 17 November
2026, before any method was run on any PACE instance.

The hard PACE family is 58 graphs of the heuristic track of PACE 2017 (the same repository and commit, shipped in
`thesis300/pace_h/`, `thesis300/instances_pace_h.json`): every heuristic-track instance with 500 to 3,750 vertices whose
min-degree ordering has width at most 500, so that every method can submit something. They have 500 to 3,750
vertices; 43 are graphs of probabilistic inference (Promedas), 15 come from SAT, planning and other sources. No
treewidth is published for them. Twelve instances in the size range are left out because their min-degree width
exceeds 500 (listed in the manifest). The rule and the files were fixed on 22 December 2026, before any method was run
on these graphs.

Both PACE families count as part of the test set for the lock. Until `thesis300/unlock_test.sh` is run, the supervisor
starts nothing on a test instance; the campaign's own tests use development instances in the role of the test set and
of the PACE families. The unlock records the commit of the code. After it, the supervisor starts test-set runs only
while the working tree is exactly that commit.

Three limitations are stated here so that they are not discovered later. The medium and large families are rewirings
of one template each: 100 different graphs, whose scores differ, but not samples of a broad distribution. The small
family is one generator's grid strip. And the designer's construction of the ESA instances (a disjoint union of
low-treewidth graphs glued by a dense graph; M. Bannach, personal communication, 10 July 2026) is not reproduced.
Claims about the test set are claims about these generators; the two PACE families say whether they carry over to
graphs of other origins.

## 3. Methods

The columns are labelled by what runs. Of the three competitors whose methods the study re-runs, only one published
code.

| Column | What runs | Code |
|---|---|---|
| CMA-ES stand-in (fcmaes recipe) | sep-CMA-ES over a static spectral priority policy, the recipe of the fcmaes library for ESA's hypervolume problems; the fcmaes entrant's own torso method was not published | `campaign/methods/baselines.py`, unchanged since the OLA 2027 campaign |
| Team HRI (re-implemented) | Team HRI's multi-objective large-neighbourhood search over the ordering, operator sets A and B as described by Limmer (personal communication, July 2026); destroy sizes and acceptance were not published (capped-20 acceptance, restarts) | same |
| cuda-torso (jakeforsey), GPU | jakeforsey's published GPU neuro-evolution (github.com/JakeForsey/cuda-torso, 817a759) on the Tesla V100, as published except a 64-bit offset that lets it run on n = 2,426; Spacekangaroos, first on two ESA boards, published no code and are compared only through the ESA leaderboard | `campaign/gpu/cuda_torso.py`, unchanged |
| Hill Climbing | this group's hill climbing | `campaign/methods/baselines.py`, unchanged |
| EA-1, EA-2, EA-3 | MEMETIC-PERM, TORSO-QD, NSGA-II | `campaign/methods/`, unchanged |
| NE-1, NE-2 | ANE, AQD-NE | `campaign/methods/neuro.py`, unchanged |
| SpikeTorso | the thesis method | `campaign/methods/gbsnn.py`, `campaign/engine/gbs_engine.c` |
| Restarted greedy + torso readout (control) | the learning control `rgx`: min-fill and min-degree with random priorities, restarted, every ordering read by SpikeTorso's readout; nothing is learned (the iterative greedy scheme of Kask, Gelfand, Otten and Dechter, AAAI 2011) | `campaign/methods/readout.py`; a column of its own, never one of the "other methods" |
| NE-1 + readout, NE-2 + readout | controls: NE-1 and NE-2 with SpikeTorso's readout | `campaign/methods/readout.py`; not in the main table |

The nine earlier methods run with the code and the parameters of the OLA 2027 campaign (branch
`ola2027-evolutionary`, commit 2064eb7); none of them was retuned for this campaign. SpikeTorso runs with its default
parameters, the same on every instance; nothing in it reads an instance's name or family. All methods bank every
evaluated ordering in the same archive type and submit the archive's exact best 20 points.

One preprocessing step is outside every budget: the structure of an instance (core numbers, twin classes, large
cliques, eight spectral coordinates; `campaign/structure.py`) is computed once per instance at installation and
cached. It costs 0.4 CPU-seconds on a small or medium instance and 2 on a large one, and the same cache is read by
every method that uses it (EA-1, EA-2, NE-1, NE-2, SpikeTorso and the learning control; the CMA-ES stand-in computes
its own features inside its budget).

The score reads an ordering at its end: the torso is the part after position t. SpikeTorso reads the whole tree
decomposition an ordering defines and banks every torso it holds (torso extraction, `METHOD.md` section 3). The
earlier methods bank what the score reads. Three controls separate what that readout is worth from what the rest of
SpikeTorso adds:

- `rgx`, the learning control: the readout on top of restarted classical rules, with no learning at all. It runs
  wherever SpikeTorso is compared (phases A, B, P and H). On the development set at three minutes it beat the nine
  methods' 16-hour best on every large instance and came within a median 4,340 of SpikeTorso there (`METHOD.md`
  section 6.4), so it is the baseline that decides what the learning is worth.
- `ne1x` and `ne2x` (`campaign/methods/readout.py`): NE-1 and NE-2, the two strongest earlier methods on the
  development set, with the same readout applied to every ordering they bank; their search is untouched.
- `thesis300/extract_control.py`: every stored level submission of every method is read by the extraction and
  re-scored. This sees only the at most 20 orderings a method submitted, so it is a lower bound on what the readout
  would give that method.

The variants of SpikeTorso switch one part off or add one, everything else unchanged: no torso extraction
(`gbs-noextract`: orderings are read at their end only), no plasticity by node perturbation (`gbs-noplastic`), no
growth moves (`gbs-nogrow`), no local-search polishing (`gbs-nopolish`), weight perturbation and the readout alone
(`gbs-linear`), gradient-boosted trees in the potential (`gbs-trees`, LightGBM), no spike-timing inputs
(`gbs-nospike`), no fill inputs (`gbs-nofill`), strictly local inputs (`gbs-local`: only the eight inputs a neuron
measures from its own spikes; the twelve static inputs, the twin share and the clique quota are cut), and restarts
(`gbs-rest`: one more arm with rollouts of min-fill, min-degree and the incumbent network under fresh random
thresholds). One more variant is not a part but a constraint of neuromorphic hardware: `gbs-w8` runs every rollout
with the network's shared synaptic weights rounded to 8 bits (one scale per network) and its thresholds to 16 bits,
and the search judges every candidate that way. It measures what digital neuromorphic precision costs; it never
changes the default (section 8).

Two solvers of the treewidth community run outside the supervisor (phase K): FlowCutter (Strasser) and the winner of
the PACE 2017 heuristic track (Tamaki, Ohtsuka, Sato and Makii), at fixed commits (`thesis300/install_ref.sh`). They
minimise the width of the whole graph; each decomposition they print is turned into an ordering and scored at its end
and with SpikeTorso's readout (`thesis300/pace_ref.py`).

## 4. Budgets and the machine

One run occupies one physical core of the server (2 x Xeon Gold 6130, 32 cores; the second hardware thread of a core
stays idle; one core is kept for the system). A run's budget is its own process CPU time. Levels are 1, 2, 4 and 8
CPU-hours in the main table; a run is stopped at each level, the submission it has then is stored
(`runs/<instance>/<variant>/levels/L<h>h.json`), and it continues from its checkpoint. cuda-torso runs on the GPU,
one instance at a time, at 1, 2 and 4 hours of wall time; a GPU-hour is compared with a CPU-hour of the same number,
which favours the GPU method. It has no 8-hour level, and no runs on the hard PACE family: the GPU is the campaign's
longest chain. A GPU round visits the 300 test instances before the PACE family. cuda-torso keeps two dense
1,024 x n x n boolean tensors on the GPU, 28 GB for the largest PACE graph (n = 3,706); if the V100 cannot hold one,
the instance is listed in `thesis300/state/gpu_skip`, its GPU cell reads "not run" and the reason is recorded in
`DEVIATIONS.md`. The reference solvers of phase K run for one CPU-hour each (PACE 2017 gave them 30 minutes).

Rounds: within a phase nobody receives the next level until every run of the phase has reached the current one, and a
round visits the instances in the order S001, M001, L001, S002, and so on. A table at a level is reported only when the
level is complete for every instance and method it compares. Because of the rounds the campaign can be stopped after
any complete level without losing the comparison at the levels below it.

## 5. Phases

| Phase | Runs | Instances | Levels | Purpose |
|---|---|---|---|---|
| A | SpikeTorso, its eleven variants, `ne1x`, `ne2x`, `rgx` | development set (33) | 1, 2 h | last check on the campaign's machine; the rule of section 8 |
| B | eight CPU methods, `rgx` and SpikeTorso; cuda-torso on the GPU | test set (300) | 1, 2, 4, 8 h (GPU 1, 2, 4 h) | the main table |
| P | eight CPU methods, `rgx` and SpikeTorso; cuda-torso on the GPU | PACE family (33) | 1, 2, 4 h (GPU 1, 2, 4 h) | graphs no generator made, exact treewidth known |
| H | eight CPU methods, `rgx` and SpikeTorso | hard PACE family (58) | 1, 2, 4 h | harder graphs no generator made |
| C | the eleven variants | first 30 test instances of each family (90) | 1, 2, 4 h | what each part contributes; what 8-bit synapses cost |
| R | `ne1x`, `ne2x` | the same 90 | 1, 2, 4 h | the readout without the network |
| D | seed 2 of SpikeTorso, NE-1 and NE-2 | the same 90 | 1, 2, 4, 8 h | run-to-run variation of the three best methods |
| G | seeds 2 and 3 of SpikeTorso | test set (300) | 1, 2 h | does every seed win, on every instance |
| E | SpikeTorso | synth-1 to synth-30 | 4, 8, 12, 16, 20 h | comparison with the OLA 2027 levels |
| Z | the frozen networks of `thesis300/frozen/`, no learning (`zeroshot300.py`) | test set and both PACE families (391) | one decode per instance | does what was learned on one graph carry to new graphs |
| K | the two PACE 2017 solvers (`pace_ref.py`) | test set and both PACE families (391) | 1 h | the treewidth community's solvers |

SpikeTorso also runs on each of the three ESA instances on a core of its own from the end of phase A to the end of
the campaign. Phases B, P, H, C, R, D, G, Z and K are locked until the unlock; E runs while they wait. Phase Z runs
once, right after the unlock, on a core of its own (a few CPU-hours); phase K runs when the supervisor's CPU phases are
complete, on the cores they free (782 CPU-hours, about a day). If the campaign ends before a phase is complete, the
phase is reported as incomplete with the levels it has. Phases B to G need about 35,700 CPU-hours after the unlock, 53
days on 28 cores; the GPU needs 1,332 GPU-hours (55.5 days), and the main table's GPU column is complete after 1,200 of
them (50 days). Phase A's 495 runs need 990 CPU-hours, of which the 396 runs of the variants that existed on 21 December
had already run when this revision was written.

## 6. Outcomes and tests, fixed in advance

A score is the ESA score of a stored submission (the negative of the hypervolume of at most 20 points; lower is
better). On an instance and level, a method *wins* when its score is strictly lower than every other method's;
equal best scores are ties and count as a win for nobody in the tests below. A method without a valid ordering at a
level ranks last. The "other methods" are the nine of the OLA 2027 study; the controls are never among them.

**Primary outcome.** At 4 hours, where all ten methods have a level: the number of test instances, out of 300, on
which SpikeTorso wins. It is reported with the per-family counts, with the exact one-sided sign test of SpikeTorso
against the best of the other nine on each instance (ties dropped and reported), and with the median and the range of
SpikeTorso's relative lead over that best other method.

**Secondary outcomes.** The same at 1, 2 and 8 hours (at 8 hours against the eight CPU methods); the mean rank of
every method at every level; the Wilcoxon signed-rank test on the relative leads; the same per family. All secondary
tests are corrected together by Holm's method; a result is called significant at a corrected p below 0.05.

**What the learning adds (phases A, B, P and H).** At every level: SpikeTorso against the learning control `rgx`, per
family (S, M, L, PACE, hard): wins, ties and losses, the exact one-sided sign test (in the Holm family of the secondary
tests), and the median relative difference. And `rgx` against the best of the other nine (what the readout gives with
no learning at all). `results/table_learning.csv` and the status page. The development result is the expectation:
SpikeTorso far ahead of the control on the small and medium families, and ahead on the large family by a margin of the
size of the spread between seeds (`METHOD.md` section 6.4). A family where SpikeTorso does not beat the control is reported as one where the readout, not the
learning, carries the result.

**Where a lead comes from.** For every instance and level, SpikeTorso's lead over the best other method split into the
endpoint's box ((n - w)n changes with the endpoint width w) and the staircase (`results/table_parts.csv`), with the
per-family medians of both. A lead in per cent of the score is always reported next to the share of the room between
SpikeTorso's start anchor and the certified ceiling that it closes, because the endpoint's box is 86 to 99.96 per cent
of every good score.

**The PACE families (phases P and H).** At 1, 2 and 4 hours: the number of instances on which SpikeTorso wins, with the
same sign test and relative leads as the primary outcome (in the Holm family of the secondary tests), and the mean
rank of every method. For every method and level of phase P: on how many instances the endpoint of its submission (the
width of the point with t = 0) equals the exact treewidth, and the mean and largest gap to it. For phase H, which has
no published treewidth: every method's endpoint against the smallest endpoint any method or reference solver found.
Ties are expected (several methods can reach the same front on easy graphs); they are counted and reported.

**Ablations (phase C).** For each variant and family, at 4 hours: on how many of the 30 instances the full method is
better, equal, worse; the exact two-sided sign test and the Wilcoxon signed-rank test on the relative differences;
the median relative difference. The same at 1 hour describes the early behaviour. A part of the method is said to
*help* in a family when the full method is better with a Holm-corrected p below 0.05 (33 tests per level: eleven
variants, three families), to *hurt* when the variant is better by the same criterion, and otherwise *not to make a
measurable difference*. For `gbs-trees` and `gbs-rest` the direction is reversed: the added part helps when the variant
is better. For `gbs-local` a measurable loss is what strictly local computation costs. The thesis states whichever of
the three the data give, for every part. For `gbs-w8` the same tests say whether 8-bit synapses cost SpikeTorso
anything measurable, and the median relative difference says how much.

**The readout (phase R and the stored submissions).** At 4 hours on the 90 instances: SpikeTorso against `ne1x` and
`ne2x` (does the network still win when the earlier methods have the same readout: wins, sign test, median relative
lead), and `ne1x` against NE-1, `ne2x` against NE-2 (what the readout alone is worth). `extract_control.py` gives the
same comparison for every method from its stored submissions at every level of phases B and P. The main tables are
not changed by either control: they compare the methods as they are.

**The start anchor (every SpikeTorso run).** Before it has learned anything, SpikeTorso holds its starting
orderings (min-degree with random ties, the clique-quota constructions, the two classical rules as networks), each
banked with the readout; the "init" row of its anytime curve records that score, and the same row of `gbs-noextract`
records it without the readout. For every instance of phases B, P and H: whether the start alone beats the best other
method at each level (`results/table_start.csv`, counted per family on the status page). The thesis does not credit
the network with a win the start alone already has.

**Speed: time to target (every run's anytime curve).** For every test and PACE instance and every level L, the target
is the best score the other methods have at L; for each method and the control, the CPU time (GPU time for cuda-torso)
at which its anytime curve first reaches the target (`results/table_time.csv`; a curve is written at most every 5
seconds or 1 per cent of the elapsed budget, so each time is an upper bound by at most that); SpikeTorso's speed-up at
L is L divided by its time. Reported per family and level: the median time and speed-up, and on how many instances
SpikeTorso reaches the target within L. Every method's score after 1, 10 and 30 minutes of its budget comes from the
same curves (`results/table_anytime.csv`). For the three ESA instances: the CPU time the long runs need to reach each
entry of the ESA board and the best score of the OLA 2027 campaign, whose budgets are known
(`results/official_time.csv`). The board's own entries came from unknown hardware and run times, so the board is
compared by score only.

**Seeds (phases D and G).** For SpikeTorso, NE-1 and NE-2 on the 90 instances: the spread of the two seeds' scores,
and whether the worse seed of SpikeTorso still beats the better seed of NE-1 and of NE-2. For SpikeTorso on all 300
instances at 1 and 2 hours (three seeds): on how many instances every seed of SpikeTorso is better than the best of
the other nine methods at the same level, and at their 8-hour level.

**ESA instances.** SpikeTorso's score on each of the three, at 718.5 CPU-hours (the final budget of the OLA 2027
official runs, which ended on 15 November 2026) and at the end, against the ESA leaderboard's top entry as recorded
in `leaderboard-references/esa_leaderboard.csv`, checked again on the day the results are written, and against the
nine methods' final OLA 2027 results. These are three single runs and are reported as such.

**Frozen networks (phase Z).** The networks in `thesis300/frozen/` were exported on 20 December 2026 from three-minute
SpikeTorso runs (seed 1) on the three ESA instances; their SHA-256 are in `thesis300/frozen/SHA256SUMS`, and
`zeroshot300.py` refuses a file whose hash differs. Each test instance is decoded with the set of its family, each PACE
instance with all three sets, with no learning, in three readings, each read by torso extraction and re-scored by the
engine: *local*, the primary reading (every weight on an input that is not the neuron's own measurement cut to zero,
one rollout per network); *control*, as many rollouts of randomised min-fill and min-degree; and *full*, the networks
as learned, at the family's target widths (the reading registered on 21 December). Reported per family (S, M, L, PACE,
hard): local against control, wins and losses with the exact two-sided sign test (a Holm family of five tests of its
own); local against SpikeTorso's start anchor, against the best of the other nine at 1 and 8 hours and against
SpikeTorso at 1 hour; the CPU time. On the PACE family also the endpoints against the exact treewidth. The development
results (`METHOD.md` section 6.8) are the expectation: local well ahead of the control on the synthetic small and
medium families and on real graphs of treewidth above 30, behind it on sparse real graphs of small treewidth.

**Reference solvers (phase K).** For every test instance: each solver's endpoint, its score at the end and with the
readout, against SpikeTorso's 1-hour level: wins of SpikeTorso against each solver per family, with the exact one-sided
sign test (in the Holm family of the secondary tests), and the endpoints of all three side by side.

**Certified ceilings.** `bound_width.py` at the commit of the freeze computes a ceiling for every test and PACE
instance once, after the unlock and before the first fill of the tables; it reads only the graph. Reported per family
and level: the gap (score - ceiling) / |ceiling| of SpikeTorso and of the best of the nine other methods, the share of
the room between the start anchor and the ceiling that each closes, and on how many instances some point of a front
meets its per-width bound. The ceilings and their certificates are stored with the results. They describe how much of
each score is proved; they are not a test.

**Neuromorphic audit.** On the first ten test instances of each family, three networks of SpikeTorso's final
checkpoint (the specialists of the smallest, a middle and the largest width) are decoded by the relay decoder
(`campaign/relay_snn.py`) next to the engine's decoder; the orderings must be identical (a difference is an alert, as
in section 7), and the event counts of the three protocols of `METHOD.md` section 4.1 are reported per family. After
the campaign, the first frozen network of each family is run spike by spike in Brian2 on S001, S002, M001 and M002
(`thesis300/snn/spiking_elimination.py --instance`), and its firing order must equal the decoder's.

"Win on every instance" is the aim the tables are read against. The protocol does not assume it: all rows are
reported at every complete level, including every instance on which SpikeTorso does not win.

## 7. Checks

Every level score is the score of a stored submission. Each stored submission is re-scored by the campaign engine
when it is first aggregated and by `esa_eval.py`, the port of ESA's evaluator, in the background; the status page
counts both. After the campaign, a sample (every submission of the ESA instances, and per family and level at least
ten instances drawn with a fixed seed) is re-scored once more with ESA's own published evaluation code
(`graph_torso_udp`, unmodified). A mismatch anywhere is an alert, and the affected numbers are withheld until it is
explained.

## 8. What is allowed when

Before the unlock: anything, on development instances. Phase A decides the default configuration by a rule fixed
here, so that the choice of the method's parts follows the results and nothing else. At 2 hours on the 33 development
instances (`thesis300/phase_a_rule.py` applies it to `results/table_dev.csv` and writes `state/phase_a_rule.json`;
`unlock_test.sh` refuses to unlock without that file):

- boosted trees are switched on in the default if `gbs-trees` is better than SpikeTorso on at least 23 instances
  (exact one-sided sign test, p = 0.018) and its median relative difference is not negative in any of the three
  families; restarts (`gbs-rest`) by the same rule;
- strictly local inputs replace all inputs in the default if `gbs-local` meets the same rule;
- a part of the method (plasticity, growth, polishing, the spike-timing inputs) is switched off in the default if
  its ablation is better than SpikeTorso by the same rule; if `gbs-linear` (plasticity, growth and polishing all off)
  meets the rule, it becomes the default instead, and the three parts are then reported as added to it;
- otherwise the default stays as it is. `gbs-w8` is a hardware constraint, not a part: whatever phase A shows,
  it does not change the default. The variants without the readout and without the fill inputs are reported only.

With eight candidates, the chance that at least one meets the rule by luck when none is better is at most 14 per
cent. The choice and the phase-A numbers behind it are recorded in `DEVIATIONS.md`, and the configuration that is
frozen is the one called SpikeTorso in every test-set table; the learning control keeps its own default. After the
unlock: no change to the code or to `config300.py` in the campaign's clone. A crash that needs a code change is
handled by stopping the campaign, recording the change in `DEVIATIONS.md`, and re-running from the start every run the
change can affect.

## 9. Amendments before the unlock

21 December 2026. No method has run on a test instance, and `state/TEST_UNLOCKED` does not exist.

1. Phase Z and its outcome are added. On the development set, networks frozen on an ESA instance were decoded on the
   family's other instances (`METHOD.md`, section 6.8) and carried over on two of the three families; the test set
   says whether that holds on new graphs. The frozen files come from development runs only, and their hashes are
   recorded above.
2. The certified ceilings are added as a reported outcome, without a test. `bound_width.py` was written and checked
   against exhaustive search on 20 December 2026 (`METHOD.md`, section 6.9).
3. The neuromorphic audit is added: identical orderings from the engine's decoder and the relay decoder, and the
   event counts of `METHOD.md` section 4.1.
4. The ESA-instance comparison moves from 621.5 CPU-hours (the OLA 2027 snapshot of 11 November) to 718.5 CPU-hours,
   the final budget of those runs, and compares with their final results.

22 December 2026, after a review of the method in five specialities (`REVIEW.md`). No method has run on a test
instance, `state/TEST_UNLOCKED` does not exist, and no phase-A score had been looked at.

5. The learning control `rgx` is added to phases A, B, P and H, with its outcome. It was built because a review asked
   what SpikeTorso adds over the readout on top of classical rules restarted at random; on the development set the
   answer was "a lot on the small and medium families, about the spread between seeds on the large one" (`METHOD.md`
   section 6.4).
6. The hard PACE family (58 heuristic-track graphs) and phase H are added: the PACE family's graphs are sparse and
   easy for treewidth solvers, and a review asked for harder graphs of real origin.
7. Phase K (the two strongest PACE 2017 heuristic solvers, one CPU-hour each) is added, outside the supervisor.
8. Two variants are added to phases A and C: `gbs-local` (strictly local inputs) and `gbs-rest` (restarts); the
   variant `gbs-nospectral`, drafted the same day, was never run and is replaced by `gbs-local`. The rule of section 8
   covers both.
9. Phase Z gets its local reading as the primary one and the control at equal rollouts. On the development set the
   networks as learned did not transfer to the small family, and with the inputs that are not a neuron's own
   measurement cut they transferred to all three (`METHOD.md` section 6.8); the reading registered on 21 December is
   kept and reported.
10. The outcomes on where a lead comes from (endpoint and staircase) and the gap as a share of the room above the start
    anchor are added, because the endpoint's box makes every lead in per cent of the score look small.
11. Phase F (a third seed on the subset) is dropped and phase G runs seeds 2 and 3 instead of 2 to 5, to make room for
    phases H and K within the campaign. Section 2 now describes how the small family is built (a grid strip, not
    grids joined by a tree) and states that the designer's construction is not reproduced.

None of these changes the main table, the primary outcome, the nine methods or their budgets. The default
configuration of SpikeTorso is unchanged: with the new options off it gives the same run, step for step, as on 21
December (checked on synth-4 and synth-6 over 60 steps), so the phase-A runs already made stay valid.
