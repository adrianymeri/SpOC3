# Evaluation protocol of the thesis campaign (300 test instances and the PACE 2017 family)

*Written on 13 November 2026 and revised on 15 and 17 November 2026 (the readout, the variants, the phases, the PACE
2017 family, the competitors' labels and the method's name; each revision is described in `thesis300/DEVIATIONS.md`).
All three dates are before any method was run on a test instance. The file is part of the commit that
`thesis300/unlock_test.sh` freezes; from then on it is not edited. Anything that later departs from it is recorded,
with its date and reason, in `thesis300/DEVIATIONS.md`.*

## 1. Question

Does the thesis method, SpikeTorso (a spiking elimination network read by torso extraction; its key in the code is
`gbs`, `campaign/methods/gbsnn.py`), find better torso decompositions than the nine methods of the OLA 2027 study at
equal computing time, on instances that played no part in its design, including graphs that none of the generators
made? Which of its parts are responsible for the difference? And how much of the difference is the readout, which any
method could use, rather than the network?

## 2. Instances

The development set is the three ESA instances and synth-1 to synth-30 (`data/`). Every design decision, every
parameter value and every pilot run of SpikeTorso used these 33 instances only.

The test set is 300 new instances in three families of 100: S001 to S100 like small-graph, M001 to M100 like
medium-graph and L001 to L100 like large-graph. They are built by `thesis300/generate300.py` with the generators and
parameters that built synth-1 to synth-30 (`generate.make_small`, `generate.rewire_preserving` with 12 swaps per
quotient edge on medium-graph and 0.05 on large-graph) and the seeds 11 to 110; seeds 1 to 10 built the development
instances. `thesis300/instances300.json` holds, for every test instance, the generator call, n, the number of edges
and the SHA-256 of its file. It was written on 13 November 2026 and is checked byte for byte on the server before
anything runs. No test instance equals a development instance, and no two test instances are equal.

The PACE family is 33 graphs that no generator of this work made: every instance of the exact track of PACE 2017,
the treewidth challenge of the Parameterized Algorithms and Computational Experiments series, with at least 500
vertices (the development instances have 1,357 to 2,426) and treewidth at most 500 (above that every ordering breaks
the score's cap of 500 and no method can submit anything). They are primal graphs of SAT formulas, graphs of
probabilistic models, road and transit networks, with 509 to 3,706 vertices and treewidth 6 to 117; the challenge
published an optimal tree decomposition of each, so the exact treewidth, which is the best possible endpoint, is
known. The files are byte for byte those of the PACE repository (commit 44e40b0, CC0), shipped in `thesis300/pace/`;
`thesis300/instances_pace.json` holds their source, n, m, exact treewidth and SHA-256 (the original and the converted
file), and `thesis300/pace300.py` checks them before anything runs. The selection rule was fixed on 17 November 2026,
before any method was run on any of the 200 PACE instances. The PACE family counts as part of the test set for the
lock below.

Until `thesis300/unlock_test.sh` is run, the supervisor starts nothing on a test instance; the campaign's own tests
use development instances in the role of the test set and of the PACE family. The unlock records the commit of the
code. After it, the supervisor starts test-set runs only while the working tree is exactly that commit.

Two limitations are stated here so that they are not discovered later. The 100 instances of the medium family are
rewirings of one template (medium-graph) and those of the large family rewirings of another (large-graph), with
degrees, twin classes and planted cliques preserved: they are 100 different graphs, and the methods' scores on them
differ, but they are not samples of a broad distribution of graphs. And the PACE graphs are diverse but mostly
sparse, with small treewidth; exact treewidth solvers find their endpoint in seconds. They test whether the
conclusions carry over to graphs of other origins, not whether they hold on harder ones.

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
| NE-1 + readout, NE-2 + readout | controls: NE-1 and NE-2 with SpikeTorso's readout | `campaign/methods/readout.py`; not in the main table |

The nine earlier methods run with the code and the parameters of the OLA 2027 campaign (branch
`ola2027-evolutionary`, commit 2064eb7); none of them was retuned for this campaign. SpikeTorso runs with its default
parameters, the same on every instance; nothing in it reads an instance's name or family. All methods bank every
evaluated ordering in the same archive type and submit the archive's exact best 20 points.

One preprocessing step is outside every budget: the structure of an instance (core numbers, twin classes, large
cliques, eight spectral coordinates; `campaign/structure.py`) is computed once per instance at installation and
cached. It costs 0.4 CPU-seconds on a small or medium instance and 2 on a large one, and the same cache is read by
every method that uses it (EA-1, EA-2, NE-1, NE-2 and SpikeTorso; the CMA-ES stand-in computes its own features
inside its budget).

One difference between SpikeTorso and the earlier methods is stated here because the analysis has to separate it out.
The score reads an ordering at its end: the torso is the part after position t. SpikeTorso reads the whole tree
decomposition an ordering defines and banks every torso it holds (torso extraction, `METHOD.md` section 3). The
earlier methods bank what the score reads. Two controls measure what that readout is worth on its own:

- `ne1x` and `ne2x` (`campaign/methods/readout.py`): NE-1 and NE-2, the two strongest earlier methods on the
  development set, with the same readout applied to every ordering they bank; their search is untouched.
- `thesis300/extract_control.py`: every stored level submission of every method is read by the extraction and
  re-scored. This sees only the at most 20 orderings a method submitted, so it is a lower bound on what the readout
  would give that method.

The ablations of SpikeTorso switch one part off or add one, everything else unchanged: no torso extraction
(`gbs-noextract`: orderings are read at their end only), no plasticity by node perturbation (`gbs-noplastic`), no
growth moves (`gbs-nogrow`), no local-search polishing (`gbs-nopolish`), weight perturbation and the readout alone
(`gbs-linear`), gradient-boosted trees in the potential (`gbs-trees`, LightGBM), no spike-timing inputs
(`gbs-nospike`), no fill inputs (`gbs-nofill`). One more variant is not a part but a constraint of neuromorphic
hardware: `gbs-w8` runs every rollout with the network's shared synaptic weights rounded to 8 bits (one scale per
network) and its thresholds to 16 bits, and the search judges every candidate that way (quantisation-aware). It
measures what digital neuromorphic precision costs; it never changes the default (section 8).

## 4. Budgets and the machine

One run occupies one physical core of the server (2 x Xeon Gold 6130, 32 cores; the second hardware thread of a core
stays idle; one core is kept for the system). A run's budget is its own process CPU time. Levels are 1, 2, 4 and 8
CPU-hours in the main table; a run is stopped at each level, the submission it has then is stored
(`runs/<instance>/<variant>/levels/L<h>h.json`), and it continues from its checkpoint. cuda-torso runs on the GPU,
one instance at a time, at 1, 2 and 4 hours of wall time; a GPU-hour is compared with a CPU-hour of the same number,
which favours the GPU method. It has no 8-hour level: 300 instances at 8 hours would not fit into the campaign. A GPU
round visits the 300 test instances before the PACE family, so that the main table's GPU column is complete first.
cuda-torso keeps two dense 1,024 x n x n boolean tensors on the GPU, 28 GB for the largest PACE graph (n = 3,706); if
the V100 cannot hold one, the instance is listed in `thesis300/state/gpu_skip`, its GPU cell reads "not run" and
the reason is recorded in `DEVIATIONS.md`.

Rounds: within a phase nobody receives the next level until every run of the phase has reached the current one, and a
round visits the instances in the order S001, M001, L001, S002, and so on. A table at a level is reported only when the
level is complete for every instance and method it compares. Because of the rounds the campaign can be stopped after
any complete level without losing the comparison at the levels below it.

## 5. Phases

| Phase | Runs | Instances | Levels | Purpose |
|---|---|---|---|---|
| A | SpikeTorso, its eight ablations and `gbs-w8`, `ne1x`, `ne2x` | development set (33) | 1, 2 h | last check on the campaign's machine before the method is frozen |
| B | eight CPU methods and SpikeTorso; cuda-torso on the GPU | test set (300) | 1, 2, 4, 8 h (GPU 1, 2, 4 h) | the main table |
| P | eight CPU methods and SpikeTorso; cuda-torso on the GPU | PACE family (33) | 1, 2, 4 h (GPU 1, 2, 4 h) | graphs no generator made |
| C | the eight ablations and `gbs-w8` | first 30 test instances of each family (90) | 1, 2, 4 h | what each part contributes; what 8-bit synapses cost |
| R | `ne1x`, `ne2x` | the same 90 | 1, 2, 4 h | the readout without the network |
| D | seed 2 of SpikeTorso, NE-1 and NE-2 | the same 90 | 1, 2, 4, 8 h | run-to-run variation of the three best methods |
| G | seeds 2 to 5 of SpikeTorso | test set (300) | 1, 2 h | does every seed win, on every instance |
| E | SpikeTorso | synth-1 to synth-30 | 4, 8, 12, 16, 20 h | comparison with the OLA 2027 levels |
| F | seed 3 of SpikeTorso, NE-1 and NE-2 | the same 90 | 1, 2, 4, 8 h | a third seed, if time remains |
| Z | the frozen SpikeTorso networks of `thesis300/frozen/`, no learning (`zeroshot300.py`) | test set (300) and PACE family (33) | one decode per instance (seconds; about 3 CPU-hours in all) | does what the networks learned on the ESA instances carry to new graphs |

SpikeTorso also runs on each of the three ESA instances on a core of its own from the end of phase A to the end of
the campaign. Phases B, P, C, R, D, G, F and Z are locked until the unlock; E runs while they wait. Phase Z runs once, right after
the unlock, on a core of its own. If the campaign ends
before a phase is complete, the phase is reported as incomplete with the levels it has. Without F the phases need
about 32,500 CPU-hours, 48 days on 28 cores. The GPU needs 1,332 GPU-hours (333 instances, 4 hours each); because
every GPU round visits the 300 before the PACE family, the main table's GPU column is complete after 1,266 of them
(53 days) and the PACE family's after all 1,332 (55.5 days). The campaign has about 58 days.

## 6. Outcomes and tests, fixed in advance

A score is the ESA score of a stored submission (the negative of the hypervolume of at most 20 points; lower is
better). On an instance and level, a method *wins* when its score is strictly lower than every other method's;
equal best scores are ties and count as a win for nobody in the tests below. A method without a valid ordering at a
level ranks last.

**Primary outcome.** At 4 hours, where all ten methods have a level: the number of test instances, out of 300, on
which SpikeTorso wins. It is reported with the per-family counts, with the exact one-sided sign test of SpikeTorso
against the best of the other nine on each instance (ties dropped and reported), and with the median and the range of
SpikeTorso's relative lead over that best other method.

**Secondary outcomes.** The same at 1, 2 and 8 hours (at 8 hours against the eight CPU methods); the mean rank of
every method at every level; the Wilcoxon signed-rank test on the relative leads; the same per family. All secondary
tests are corrected together by Holm's method; a result is called significant at a corrected p below 0.05.

**The PACE family (phase P).** At 1, 2 and 4 hours: the number of the 33 instances on which SpikeTorso wins, with the
same sign test and relative leads as the primary outcome (in the Holm family of the secondary tests), and the mean
rank of every method. And for every method and level: on how many instances the endpoint of its submission (the
width of the point with t = 0) equals the exact treewidth, and the mean and largest gap to it. Ties are expected
here (on small graphs several methods can reach the same front); they are counted and reported.

**Ablations (phase C).** For each ablation and family, at 4 hours: on how many of the 30 instances the full method is
better, equal, worse; the exact two-sided sign test and the Wilcoxon signed-rank test on the relative differences;
the median relative difference. The same at 1 hour describes the early behaviour. A part of the method is said to
*help* in a family when the full method is better with a Holm-corrected p below 0.05 (27 tests per level), to *hurt*
when the ablation is better by the same criterion, and otherwise *not to make a measurable difference*. For
`gbs-trees` the direction is reversed: boosted trees help when the variant with trees is better. The thesis states
whichever of the three the data give, for every part. For `gbs-w8` the same tests say whether 8-bit synapses cost
SpikeTorso anything measurable, and the median relative difference says how much.

**The readout (phase R and the stored submissions).** At 4 hours on the 90 instances: SpikeTorso against `ne1x` and
`ne2x` (does the network still win when the earlier methods have the same readout: wins, sign test, median relative
lead), and `ne1x` against NE-1, `ne2x` against NE-2 (what the readout alone is worth). `extract_control.py` gives the
same comparison for every method from its stored submissions at every level of phases B and P. The main tables are
not changed by either control: they compare the methods as they are.

**The start anchor (every SpikeTorso run).** Before it has learned anything, SpikeTorso holds its starting
orderings (min-degree with random ties, the clique-quota constructions, the two classical rules as networks), each
banked with the readout; the "init" row of its anytime curve records that score, and the same row of `gbs-noextract`
records it without the readout. For every instance of phases B and P: whether the start alone beats the best other
method at each level (`results/table_start.csv`, counted per family on the status page). This separates three things
the main table mixes: what the classical starts and the readout give with no learning at all, what the learning adds
to them, and how strong the other methods are. On the development set (final code, 17 Nov) the start alone already
beat the best of the nine after 1 hour on 10 of the 10 large synthetic instances and after 16 hours on 5 of them, on no
small or medium instance, and not on large-graph; the thesis reports the count on the test set whatever it is, and it
does not credit the network with a win the start alone already has.

**Speed: time to target (every run's anytime curve).** For every test and PACE instance and every level L, the target
is the best score the other methods have at L; for each method, the CPU time (GPU time for cuda-torso) at which its
anytime curve first reaches the target (`results/table_time.csv`; a curve is written at most every 5 seconds or 1 per
cent of the elapsed budget, so each time is an upper bound by at most that); SpikeTorso's speed-up at L is L divided
by its time. Reported per family and level: the median time and speed-up, and on how many instances SpikeTorso
reaches the target within L. Every method's score after 1, 10 and 30 minutes of its budget comes from the same curves
(`results/table_anytime.csv`). For the three ESA instances: the CPU time the long runs need to reach each entry of the
ESA board and the best score of the OLA 2027 campaign, whose budgets are known (`results/official_time.csv`). The
board's own entries came from unknown hardware and run times, so the board is compared by score only.

**Seeds (phases D, G and F).** For SpikeTorso, NE-1 and NE-2 on the 90 instances: the spread of the seeds' scores (two
seeds after phase D, three if phase F completes), and whether the worst seed of SpikeTorso still beats the best seed
of NE-1 and of NE-2. For SpikeTorso on all 300 instances at 1 and 2 hours (five seeds): on how many instances every
seed of SpikeTorso is better than the best of the other nine methods at the same level, and at their 8-hour level.
This says how much of the main table's differences a different seed could change.

**ESA instances.** SpikeTorso's score on each of the three, at 718.5 CPU-hours (the final budget of the OLA 2027
official runs, which ended on 15 November 2026) and at the end, against the ESA leaderboard's top entry as recorded
in `leaderboard-references/esa_leaderboard.csv` and against the nine methods' final OLA 2027 results. These are three
single runs and are reported as such.

**Frozen networks (phase Z).** The networks in `thesis300/frozen/` were exported on 20 December 2026 from three-minute
SpikeTorso runs (seed 1) on the three ESA instances; their SHA-256 are in `thesis300/frozen/SHA256SUMS`, and
`zeroshot300.py` refuses a file whose hash differs. Each test instance is decoded with the set of its family and each
PACE instance with all three sets, with no learning; every network runs at the family's target widths, each rollout
is read by torso extraction, and the submission is re-scored by the engine. Reported per family: the CPU time; on how
many instances the frozen networks are ahead of SpikeTorso's start anchor, of the best of the nine other methods at
each level (1, 2, 4 and 8 hours) and of SpikeTorso at 1 hour, each with the exact one-sided sign test; and the median
lead over the best of the nine at 1 and 8 hours. The development result (METHOD.md, section 6.8: ahead of the
16-hour best on 10 of 10 large instances, of the 1-hour best on 9 of 10 medium ones, of nothing on the small ones) is
the expectation; the thesis reports the test result whatever it is.

**Certified ceilings.** `bound_width.py` at the commit of the freeze computes a ceiling for every test and PACE
instance once, after the unlock and before the first fill of the tables; it reads only the graph. Reported per family
and level: the median and the largest gap (score - ceiling) / |ceiling| of SpikeTorso and of the best of the nine
other methods, and on how many instances some point of a front meets its per-width bound. The ceilings and their
certificates are stored with the results. They describe how much of each score is proved; they are not a test.

**Neuromorphic audit.** On the first ten test instances of each family, three networks of SpikeTorso's final
checkpoint (the specialists of the smallest, a middle and the largest width) are decoded by the relay decoder
(`campaign/relay_snn.py`) next to the engine's decoder. The orderings must be identical (a difference is an alert,
as in section 7), and the event counts of the three protocols of METHOD.md section 4.1 are reported per family.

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
here, so that the choice between a network with and without gradient-boosted trees follows the results and nothing
else. At 2 hours on the 33 development instances:

- boosted trees are switched on in the default if `gbs-trees` is better than SpikeTorso on at least 23 instances
  (exact one-sided sign test, p = 0.018) and its median relative difference is not negative in any of the three
  families; the ablation is then the method without trees;
- a part of the method (plasticity, growth, polishing, the spike-timing inputs) is switched off in the default if
  its ablation is better than SpikeTorso by the same rule; if `gbs-linear` (plasticity, growth and polishing all off)
  meets the rule, it becomes the default instead, and the three parts are then reported as added to it;
- otherwise the default stays as it is. `gbs-w8` is a hardware constraint, not a part: whatever phase A shows,
  it does not change the default.

The choice and the phase-A numbers behind it are recorded in `DEVIATIONS.md`, and the configuration that is frozen
is the one called SpikeTorso in every test-set table. After the unlock: no change to the code or to `config300.py`
in the campaign's clone. A crash that needs a code change is handled by stopping the campaign, recording the change
in `DEVIATIONS.md`, and re-running from the start every run the change can affect.

## 9. Amendments before the unlock

21 December 2026. No method has run on a test instance, and `state/TEST_UNLOCKED` does not exist.

1. Phase Z and its outcome are added. On the development set, networks frozen on an ESA instance were decoded on the
   family's other instances (METHOD.md, section 6.8) and carried over on two of the three families; the test set
   says whether that holds on new graphs. The frozen files come from development runs only, and their hashes are
   recorded above.
2. The certified ceilings are added as a reported outcome, without a test. `bound_width.py` was written and checked
   against exhaustive search on 20 December 2026 (METHOD.md, section 6.9).
3. The neuromorphic audit is added: identical orderings from the engine's decoder and the relay decoder, and the
   event counts of METHOD.md section 4.1.
4. The ESA-instance comparison moves from 621.5 CPU-hours (the OLA 2027 snapshot of 11 November) to 718.5 CPU-hours,
   the final budget of those runs, and compares with their final results.

None of these changes the main table, the primary outcome, the phase-A rule, the methods or the budgets of phases A
to G.
