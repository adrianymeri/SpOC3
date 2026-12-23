# Evaluation protocol of the thesis campaign (300 test instances and two PACE 2017 families)

*Written on 13 November 2026 and revised on 15, 17 and 21 November and on 21, 22 and 23 December 2026 (section 9 lists
the December revisions; earlier ones are described in `thesis300/DEVIATIONS.md`). Every date is before any method was
run on a test instance, and the revisions of 22 and 23 December were written before any phase-A score had been looked
at. The file is part of the commit that is frozen when the test set is opened; from then on it is not edited. Anything
that later departs from it is recorded, with its date and reason, in `thesis300/DEVIATIONS.md`.*

## 1. Question

Does the thesis method, SpikeTorso (a spiking elimination network read by torso extraction,
`campaign/methods/gbsnn.py`; `spk` in the campaign's tables, `gbs` in the code and on the development set), find better
torso decompositions than the nine methods of the OLA 2027 study at equal computing time, on instances that played no
part in its design, including graphs that none of the generators made? Which of its parts are responsible for the
difference? How much of the difference is the readout, which any
method could use, and how much is the learning, which the restarted greedy rules of the learning control do not do?
And where does it stand against the treewidth community's best solvers?

## 2. Instances

The development set is the three ESA instances and synth-1 to synth-30 (`data/`). Every design decision, every
parameter value and every pilot run of SpikeTorso used these 33 instances only; the pilots of 22 and 23 December 2026
also used graphs of PACE 2017 that the two PACE families below leave out: exact-track graphs with fewer than 500
vertices, and heuristic-track graphs with more than 3,750 vertices or a min-degree width above 500.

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

Both PACE families count as part of the test set for the lock. Until the test set is opened (section 8) the supervisor
starts nothing on a test instance; the campaign's own tests use development instances in the role of the test set and
of the PACE families. The unlock records the commit of the code and the configuration picked in phase A. After it, the
supervisor starts test-set runs only while the working tree is exactly that commit.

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
| SpikeTorso | the thesis method, in the configuration that phase A picks (section 8); key `spk` | `campaign/methods/gbsnn.py`, `campaign/engine/gbs_engine.c` |
| Restarted greedy + torso readout (control) | the learning control: min-fill and min-degree with random priorities, restarted, every ordering read by SpikeTorso's readout; nothing is learned (the iterative greedy scheme of Kask, Gelfand, Otten and Dechter, AAAI 2011). Two versions, `rgx` (single parts) and `rgxs` (also stars of parts, `METHOD.md` section 3.4); phase A picks the stronger one | `campaign/methods/readout.py`; a column of its own, never one of the "other methods" |
| NE-1 + readout, NE-2 + readout | controls: NE-1 and NE-2 with the same readout as the learning control | `campaign/methods/readout.py`; not in the main table |

The nine earlier methods run with the code and the parameters of the OLA 2027 campaign (branch
`ola2027-evolutionary`, commit 2064eb7); none of them was retuned for this campaign. SpikeTorso runs with one
configuration, the same on every instance; nothing in it reads an instance's name or family. All methods bank every
evaluated ordering in the same archive type and submit the archive's exact best 20 points.

One preprocessing step is outside every budget: the structure of an instance (core numbers, twin classes, large
cliques, eight spectral coordinates; `campaign/structure.py`) is computed once per instance at installation and
cached. It costs 0.4 CPU-seconds on a small or medium instance and 2 on a large one, and the same cache is read by
every method that uses it (EA-1, EA-2, NE-1, NE-2, the learning control, and SpikeTorso unless the strictly local
configuration is picked, which reads nothing of it; the CMA-ES stand-in computes its own features inside its budget).

The score reads an ordering at its end: the torso is the part after position t. SpikeTorso reads the whole tree
decomposition an ordering defines and banks every torso it holds (torso extraction, `METHOD.md` section 3). The
earlier methods bank what the score reads. Three controls separate what that readout is worth from what the rest of
SpikeTorso adds:

- the learning control (`rgx` or `rgxs`): the readout on top of restarted classical rules, with no learning at all. It
  runs wherever SpikeTorso is compared (phases A, B, P and H). It starts from the structure-aware orderings that EA-1,
  EA-2, NE-1 and NE-2 start from. On the development set at three minutes it beat the nine methods' 16-hour best on
  every large instance (`METHOD.md` section 6.4), so it is the baseline that decides what the learning is worth.
- `ne1x` and `ne2x`, or `ne1xs` and `ne2xs` with stars (`campaign/methods/readout.py`): NE-1 and NE-2, the two
  strongest earlier methods on the development set, with the same readout applied to every ordering they bank; their
  search is untouched.
- `thesis300/extract_control.py`: every stored level submission of every method is read by the extraction and
  re-scored. This sees only the at most 20 orderings a method submitted, so it is a lower bound on what the readout
  would give that method.

Phase A runs three candidate configurations of SpikeTorso (`config300.CANDIDATES`), named in advance:

1. `gbs`: the configuration of 21 November 2026. All 22 inputs, the readout of single parts, no restarts.
2. `gbs-star-rest`: the same with two parts added. The readout also reads stars of parts (`METHOD.md`, Proposition 6),
   at the widths of the archive's best 20 points and four random ones per ordering; and one more arm restarts min-fill,
   min-degree and the incumbent network with fresh random thresholds.
3. `gbs-star-rest-local`: the second one, strictly local. A neuron sees only the eight inputs it can measure from its
   own spikes; the twelve static inputs, the twin share and the clique quota are cut, nothing is computed from the whole
   graph beforehand, and the first orderings come from the network itself (min-degree and min-fill as networks with
   random ties) instead of the structure-aware portfolio.

The ablations change one part of the picked configuration, everything else unchanged. Twelve variants: no torso
extraction (`spk-noextract`: orderings are read at their end only); stars switched (`spk-nostar`, or `spk-star` if the
picked configuration has none); restarts switched (`spk-norest`, or `spk-rest`); no plasticity by node perturbation
(`spk-noplastic`); no growth moves (`spk-nogrow`); no local-search polishing (`spk-nopolish`); weight perturbation and
the readout alone (`spk-linear`: no plasticity, growth, polishing or restarts); gradient-boosted trees in the potential
(`spk-trees`, LightGBM); no spike-timing inputs (`spk-nospike`); no fill inputs (`spk-nofill`); the other set of inputs
(`spk-allinputs`, all 22 with the structure-aware start, or `spk-local` if the picked configuration uses all of them);
and one constraint of neuromorphic hardware, `spk-w8`: every rollout runs with the network's shared synaptic weights
rounded to 8 bits (one scale per network) and its thresholds to 16 bits, and the search judges every candidate that
way. The same parts of the configuration of 21 November (`gbs-noextract` and so on) run on the development set in phase
A and are reported; they decide nothing.

Two solvers of the treewidth community run as references (phase K): FlowCutter (Strasser) and the winner of
the PACE 2017 heuristic track (Tamaki, Ohtsuka, Sato and Makii), at fixed commits (`thesis300/install_ref.sh`). They
minimise the width of the whole graph; each decomposition they print is turned into an ordering and scored at its end
and with the picked configuration's readout, stars at every width included if it reads them (`thesis300/pace_ref.py`).

## 4. Budgets and the machine

One run occupies one physical core of the server (2 x Xeon Gold 6130, 32 cores; the second hardware thread of a core
stays idle; one core is kept for the system). A run's budget is its own process CPU time. Levels are 1, 2, 4 and 8
CPU-hours in the main table; a run is stopped at each level, the submission it has then is stored
(`runs/<instance>/<variant>/levels/L<h>h.json`), and it continues from its checkpoint. cuda-torso runs on the GPU,
one instance at a time, at 1, 2 and 4 hours of wall time; a GPU-hour is compared with a CPU-hour of the same number,
which favours the GPU method. It has no 8-hour level, and no runs on the hard PACE family: the GPU is the campaign's
longest chain. The GPU finishes the three levels on the 300 test instances before it turns to the PACE family. cuda-torso keeps two dense
1,024 x n x n boolean tensors on the GPU, 28 GB for the largest PACE graph (n = 3,706); if the V100 cannot hold one,
the instance is listed in `thesis300/state/gpu_skip`, its GPU cell reads "not run" and the reason is recorded in
`DEVIATIONS.md`. The reference solvers of phase K run for one CPU-hour each (PACE 2017 gave them 30 minutes).

Rounds: within a phase nobody receives the next level until every run of the phase has reached the current one, and a
round visits the instances in the order S001, M001, L001, S002, and so on. A core that a round leaves idle at its end
takes a run of the phases behind it. A table at a level is reported only when the level is complete for every instance
and method it compares. Because of the rounds the campaign can be stopped after any complete level without losing the
comparison at the levels below it.

Failures. A run that crashes or goes silent continues from its last checkpoint (at most ten minutes old). After three
failures without progress it is set aside for 30 minutes, then for 1, 2 and 4 hours; if it still fails while other
runs end well, it is given up: its last submission stands for the levels it did not reach, for whatever method it is;
`results/levels.csv` marks those levels, and the thesis lists the runs. Nothing is given up while many
runs fail at once, which is the machine's fault, not a method's (`supervisor300.py`).

## 5. Phases

| Phase | Runs | Instances | Levels | Purpose |
|---|---|---|---|---|
| A | the three candidates of SpikeTorso, both learning controls; the ten parts of the configuration of 21 November, `ne1x`, `ne2x` | development set (33) | 1, 2 h | picks the configuration and the control (section 8) |
| B | eight CPU methods, the control and SpikeTorso; cuda-torso on the GPU | test set (300) | 1, 2, 4 h (GPU 1, 2, 4 h) | the main table |
| P | the same | PACE family (33) | 1, 2, 4 h (GPU 1, 2, 4 h) | graphs no generator made, exact treewidth known |
| H | the same, without the GPU | hard PACE family (58) | 1, 2, 4 h | harder graphs no generator made |
| C | the twelve ablations | first 30 test instances of each family (90) | 1, 2, 4 h | what each part contributes; what 8-bit synapses cost |
| R | NE-1 and NE-2 with the readout | the same 90 | 1, 2, 4 h | the readout without the network |
| D | seed 2 of SpikeTorso, NE-1 and NE-2 | the same 90 | 1, 2, 4 h | run-to-run variation of the three best methods |
| G | seeds 2 and 3 of SpikeTorso | test set (300) | 1, 2 h | does every seed win, on every instance |
| K | the two PACE 2017 solvers (`pace_ref.py`) | test set and both PACE families (391) | 1 h | the treewidth community's solvers |
| B8 | phase B's runs, continued | test set (300) | 8 h | does the lead last |
| D8 | phase D's runs, continued | the 90 | 8 h | the same for the seeds |
| E | SpikeTorso | synth-1 to synth-30 | up to 20 h | comparison with the OLA 2027 levels |
| Z | the frozen networks of `thesis300/frozen/`, no learning (`zeroshot300.py`) | test set and both PACE families (391) | one decode per network | does what was learned on one graph carry to new graphs |

SpikeTorso also runs on each of the three ESA instances on a core of its own from the selection to the end of the
campaign. All phases but A and E are locked until the test set is opened. Phase Z and the certified ceilings run once,
right after the unlock, on a core each (a few CPU-hours). The order is by importance: the primary outcome is read at 4
hours, so every phase reaches 4 hours before any run goes on to 8. If the campaign ends before a phase is complete,
the phase is reported as incomplete with the levels and instances it has.

Phases B to K need 23,560 CPU-hours after the unlock, 35 days on 28 cores; B8, D8 and E another 13,620, 20 days. The
GPU needs 1,332 GPU-hours (55.5 days), and the main table's GPU column is complete after 1,200 of them (50 days). The
timetable was checked by running the campaign's supervisor against simulated runs on a simulated clock, faults and
power cuts included (`tests/sim_supervisor300.py`). Phase A's 561 runs need 1,122 CPU-hours; 792 of them belong to the
396 runs of the variants that existed on 21 December, which were started on the server that day and are kept.

## 6. Outcomes and tests, fixed in advance

A score is the ESA score of a stored submission (the negative of the hypervolume of at most 20 points; lower is
better). On an instance and level, a method *wins* when its score is strictly lower than every other method's;
equal best scores are ties and count as a win for nobody in the tests below. A method without a valid ordering at a
level ranks last. The "other methods" are the nine of the OLA 2027 study; the controls are never among them. The
outcomes and tests of this section, down to the certified ceilings, are computed by `thesis300/analyze300.py`, which is
part of the frozen commit: the analysis was written before any result was seen.

**Primary outcome.** At 4 hours, where all ten methods have a level: the number of test instances, out of 300, on
which SpikeTorso wins. It is reported with the per-family counts, with the exact one-sided sign test of SpikeTorso
against the best of the other nine on each instance (ties dropped and reported), and with the median and the range of
SpikeTorso's relative lead over that best other method. If the campaign ends before cuda-torso has had its 4 GPU-hours
on every test instance, the highest level it has on an instance stands in for the missing one, an instance on which it
has none is compared without it, and the count over the instances where all ten methods have 4 hours is reported next to
it.

**Secondary outcomes.** The same at 1, 2 and 8 hours (at 8 hours against the eight CPU methods); the mean rank of every
method at every level (a rank is one plus the number of methods that are strictly better); the Wilcoxon signed-rank test
on the relative leads; the same per family. All secondary tests are corrected together by Holm's method; a result is
called significant at a corrected p below 0.05.

**What the learning adds (phases A, B, P and H).** At every level: SpikeTorso against the learning control, per family
(S, M, L, PACE, hard): wins, ties and losses, the exact one-sided sign test (in the Holm family of the secondary
tests), and the median relative difference. And the control against the best of the other nine (what the readout gives
with no learning at all). `results/table_learning.csv` and the status page. The control reads its orderings exactly as
SpikeTorso does. The development result is the expectation: SpikeTorso far ahead on the small and medium families; on
the large family ahead or behind by a margin of the size of the spread between seeds (`METHOD.md` section 6.4). A
family where SpikeTorso does not beat the control is reported as one where the readout, not the learning, carries the
result.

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
*help* in a family when the full method is better with a Holm-corrected p of the sign test below 0.05 (36 tests per
level: twelve variants, three families), to *hurt* when the variant is better by the same criterion, and otherwise *not to make a
measurable difference*. Where a variant adds a part (`spk-trees`, and `spk-star` or `spk-rest` if they exist) the
direction is reversed. The variant with the other set of inputs says what strictly local computation costs or gains.
The thesis states whichever of the three the data give, for every part. For `spk-w8` the same tests say whether 8-bit
synapses cost SpikeTorso anything measurable, and the median relative difference says how much.

**The readout (phase R and the stored submissions).** At 4 hours on the 90 instances: SpikeTorso against NE-1 and
NE-2 with the readout (does the network still win when the earlier methods have the same readout: wins, sign test,
median relative lead), and each of the two with the readout against itself without (what the readout alone is worth). `extract_control.py` gives the
same comparison for every method from its stored submissions at every level of phases B and P. The main tables are
not changed by either control: they compare the methods as they are.

**The start anchor (every SpikeTorso run).** Before it has learned anything, SpikeTorso holds its starting
orderings (the classical rules as networks and, unless the strictly local configuration is picked, the structure-aware
portfolio), each banked with the readout; the "init" row of its anytime curve records that score, and the same row of
`spk-noextract` records it without the readout. For every instance of phases B, P and H: whether the start alone beats the best other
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

**Seeds (phases D and G).** For SpikeTorso, NE-1 and NE-2 on the 90 instances, at 4 hours and at 8 if phase D8 is
complete: the spread of the two seeds' scores, and whether the worse seed of SpikeTorso still beats the better seed of
NE-1 and of NE-2. For SpikeTorso on all 300
instances at 1 and 2 hours (three seeds): on how many instances every seed of SpikeTorso is better than the best of
the other nine methods at the same level, at their 4-hour level, and at their 8-hour level if phase B8 is complete.

**ESA instances.** SpikeTorso's score on each of the three, at 718.5 CPU-hours (the final budget of the OLA 2027
official runs, which ended on 15 November 2026) and at the end, against the ESA leaderboard's top entry as recorded
in `leaderboard-references/esa_leaderboard.csv`, checked again on the day the results are written, and against the
nine methods' final OLA 2027 results. These are three single runs and are reported as such.

**Frozen networks (phase Z).** The networks in `thesis300/frozen/` were exported on 23 December 2026 from three-minute
runs (seed 1) of the strictly local configuration on the three ESA instances: the weights of the final per-width
specialists, eight numbers each, without their thresholds, equal ones kept once. Their SHA-256 are in
`thesis300/frozen/SHA256SUMS`, and `zeroshot300.py` refuses a file whose hash differs. Each test instance is decoded
with the set of its family, each PACE instance with all three sets, with no learning, in two readings, each read by
torso extraction with stars at every width and re-scored by the engine: *local*, one rollout per network; and
*control*, as many rollouts of randomised min-fill and min-degree. Reported per family (S, M, L, PACE, hard): local
against control, wins and losses with the exact two-sided sign test (a Holm family of five tests of its own); local
against SpikeTorso's start anchor, against the best of the other nine at 1 and 4 hours and against SpikeTorso at 1
hour; the CPU time. On the PACE family also the endpoints against the exact treewidth. The development results
(`METHOD.md` section 6.8) are the expectation.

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
in section 7), and the event counts of the three protocols of `METHOD.md` section 4.1 are reported per family
(`thesis300/audit300.py`). After the campaign, the first frozen network of the small and of the medium family is run
spike by spike in Brian2 on S001, S002, M001 and M002 (`thesis300/snn/spiking_elimination.py --instance`), and its
firing order must equal the decoder's. What is computed once at the end is one program, `thesis300/finish300.sh`.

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

Before the campaign starts: anything, on development instances. From its start to its end no person decides anything.

**The selection.** When phase A is complete, `thesis300/select300.py` compares the three candidates of section 3 at
their 2-hour level. On each of the 33 development instances it ranks them by the score of their stored submission,
recomputed by the engine (tied scores share their mean rank, a run without a valid ordering ranks last). The candidate
with the lowest mean rank over the 33 instances is SpikeTorso on the test set; an exact tie goes to the one listed
first. The learning control is chosen between `rgx` and `rgxs` in the same way. The choice, the ranks and the median
differences per family are written once to `state/selection.json` and never changed; every table and `STATUS.txt` name
the choice. A choice by rank says which configuration goes to the test set, not that it is significantly better than
the others; how good it is, and what its parts contribute, is what the test set is for.

**The unlock.** Right after the selection `thesis300/unlock_test.sh` checks the 391 test instances against their
manifests and that the working tree is exactly its commit, records the commit, the selection and the versions of the
libraries in `state/TEST_UNLOCKED`, and the test phases begin. If a check fails, nothing is unlocked and the status page
says why.

After the unlock: no change to the code or to `config300.py` in the campaign's clone. A failure that needs a code
change is handled by stopping the campaign, recording the change in `DEVIATIONS.md`, and re-running from the start every
run the change can affect.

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

23 December 2026, after the final check before the campaign (`REVIEW.md`, section 7). No method has run on a test
instance, `state/TEST_UNLOCKED` does not exist, and no phase-A score has been looked at.

12. The rule of section 8 is new. The rule of 22 December could only switch single parts of the default; since then
    the readout with stars of parts was built into the engine and tested in the search, and at three minutes on the
    development set two results changed the picture (`METHOD.md`, section 6.11): with stars the learning
    control gains thousands of points on the medium and large families, and the strictly local network with stars and
    restarts did at least as well there as the configuration of 21 November with its 22 inputs (better on 8 of 14
    instances) and beat the stronger control on 12 of 13. So
    phase A now compares three complete configurations, and both versions of the control, and a program picks. The
    variants `gbs-rest` and `gbs-star` alone are not candidates; phase C measures both parts on the picked
    configuration.
13. The selection and the unlock are automatic, so that no result can influence a decision after the campaign starts.
14. The phases are reordered by importance: every test phase reaches 4 hours, the level of the primary outcome, before
    any run goes on to 8 hours (phases B8 and D8 are the 8-hour levels of phases B and D). Phase K is run by the
    supervisor. The GPU finishes the 300 test instances before the PACE family. The levels, instances, seeds and
    budgets are the same; phase E ran before the unlock and now runs last.
15. What happens to a run that keeps failing is fixed (section 4), and what stands in for a missing GPU level (section
    6). Before, one run that always crashes would have kept its phase, and every phase after it, from ending.
16. Phase C has twelve variants instead of eleven: the stars are a part of their own.
17. The neuromorphic audit of 21 December gets its program (`audit300.py`), and everything that is computed once after
    the last run gets one (`finish300.sh`), so that nothing is left to be decided at the end either.

The nine methods, their parameters and their budgets, the test instances, the primary outcome and its test are
unchanged, and the analysis is now a program that is frozen with them (`analyze300.py`). The configuration of 21
November still gives the same run, step for step (checked on three instances, also with 8-bit weights, trees and
restarts), so the phase-A runs already made stay valid.
