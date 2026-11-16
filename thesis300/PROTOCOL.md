# Evaluation protocol of the thesis campaign (300 test instances)

*Written on 13 November 2026 and revised on 15 November 2026 (the readout, the variants and the phases; the revision
is described in `thesis300/DEVIATIONS.md`). Both dates are before any method was run on a test instance. The file is
part of the commit that `thesis300/unlock_test.sh` freezes; from then on it is not edited. Anything that later departs
from it is recorded, with its date and reason, in `thesis300/DEVIATIONS.md`.*

## 1. Question

Does the thesis method, GBS (a spiking elimination network read by torso extraction, `campaign/methods/gbsnn.py`),
find better torso decompositions than the nine methods of the OLA 2027 study at equal computing time, on instances
that played no part in its design? Which of its parts are responsible for the difference? And how much of the
difference is the readout, which any method could use, rather than the network?

## 2. Instances

The development set is the three ESA instances and synth-1 to synth-30 (`data/`). Every design decision, every
parameter value and every pilot run of GBS used these 33 instances only.

The test set is 300 new instances in three families of 100: S001 to S100 like small-graph, M001 to M100 like
medium-graph and L001 to L100 like large-graph. They are built by `thesis300/generate300.py` with the generators and
parameters that built synth-1 to synth-30 (`generate.make_small`, `generate.rewire_preserving` with 12 swaps per
quotient edge on medium-graph and 0.05 on large-graph) and the seeds 11 to 110; seeds 1 to 10 built the development
instances. `thesis300/instances300.json` holds, for every test instance, the generator call, n, the number of edges
and the SHA-256 of its file. It was written on 13 November 2026 and is checked byte for byte on the server before
anything runs. No test instance equals a development instance, and no two test instances are equal.

Until `thesis300/unlock_test.sh` is run, the supervisor starts nothing on a test instance; the campaign's own tests
use development instances in the role of the test set. The unlock records the commit of the code. After it, the
supervisor starts test-set runs only while the working tree is exactly that commit.

One limitation is stated here so that it is not discovered later: the 100 instances of the medium family are
rewirings of one template (medium-graph) and those of the large family rewirings of another (large-graph), with
degrees, twin classes and planted cliques preserved. They are 100 different graphs, and the methods' scores on them
differ, but they are not samples of a broad distribution of graphs. Conclusions are about these three families.

## 3. Methods

| Column | Method | Code |
|---|---|---|
| fcmaes | re-run of the fcmaes entry | `campaign/methods/baselines.py`, unchanged since the OLA 2027 campaign |
| Team HRI | re-run of Team HRI's method | same |
| Spacekangaroos | re-run of cuda-torso on the Tesla V100 | `campaign/gpu/cuda_torso.py`, unchanged |
| Hill Climbing | this group's hill climbing | `campaign/methods/baselines.py`, unchanged |
| EA-1, EA-2, EA-3 | MEMETIC-PERM, TORSO-QD, NSGA-II | `campaign/methods/`, unchanged |
| NE-1, NE-2 | ANE, AQD-NE | `campaign/methods/neuro.py`, unchanged |
| GBS | the thesis method | `campaign/methods/gbsnn.py`, `campaign/engine/gbs_engine.c` |
| NE-1 + readout, NE-2 + readout | controls: NE-1 and NE-2 with GBS's readout | `campaign/methods/readout.py`; not in the main table |

The nine earlier methods run with the code and the parameters of the OLA 2027 campaign (branch
`ola2027-evolutionary`, commit 2064eb7); none of them was retuned for this campaign. GBS runs with its default
parameters, the same on every instance; nothing in it reads an instance's name or family. All methods bank every
evaluated ordering in the same archive type and submit the archive's exact best 20 points.

One difference between GBS and the earlier methods is stated here because the analysis has to separate it out. The
score reads an ordering at its end: the torso is the part after position t. GBS reads the whole tree decomposition an
ordering defines and banks every torso it holds (torso extraction, `METHOD.md` section 3). The earlier methods bank
what the score reads. Two controls measure what that readout is worth on its own:

- `ne1x` and `ne2x` (`campaign/methods/readout.py`): NE-1 and NE-2, the two strongest earlier methods on the
  development set, with the same readout applied to every ordering they bank; their search is untouched.
- `thesis300/extract_control.py`: after the campaign, every stored level submission of every method is read by the
  extraction and re-scored. This sees only the at most 20 orderings a method submitted, so it is a lower bound on what
  the readout would give that method.

The ablations of GBS switch one part off or add one, everything else unchanged: no torso extraction
(`gbs-noextract`: orderings are read at their end only), no plasticity by node perturbation (`gbs-noplastic`), no
growth moves (`gbs-nogrow`), no local-search polishing (`gbs-nopolish`), weight perturbation and the readout alone
(`gbs-linear`), gradient-boosted trees in the potential (`gbs-trees`, LightGBM), no spike-timing inputs
(`gbs-nospike`), no fill inputs (`gbs-nofill`).

## 4. Budgets and the machine

One run occupies one physical core of the server (2 x Xeon Gold 6130, 32 cores; the second hardware thread of a core
stays idle; one core is kept for the system). A run's budget is its own process CPU time. Levels are 1, 2, 4 and 8
CPU-hours in the main table; a run is stopped at each level, the submission it has then is stored
(`runs/<instance>/<variant>/levels/L<h>h.json`), and it continues from its checkpoint. Spacekangaroos' method runs on
the GPU, one instance at a time, at 1, 2 and 4 hours of wall time; a GPU-hour is compared with a CPU-hour of the same
number, which favours the GPU method. It has no 8-hour level: 300 instances at 8 hours would not fit into the
campaign.

Rounds: within a phase nobody receives the next level until every run of the phase has reached the current one, and a
round visits the instances in the order S001, M001, L001, S002, and so on. A table at a level is reported only when the
level is complete for every instance and method it compares. Because of the rounds the campaign can be stopped after
any complete level without losing the comparison at the levels below it.

## 5. Phases

| Phase | Runs | Instances | Levels | Purpose |
|---|---|---|---|---|
| A | GBS, its eight ablations, `ne1x`, `ne2x` | development set (33) | 1, 2 h | last check on the campaign's machine before the method is frozen |
| B | eight CPU methods and GBS; Spacekangaroos on the GPU | test set (300) | 1, 2, 4, 8 h (GPU 1, 2, 4 h) | the main table |
| C | the eight ablations | first 30 test instances of each family (90) | 1, 2, 4 h | what each part contributes |
| R | `ne1x`, `ne2x` | the same 90 | 1, 2, 4 h | the readout without the network |
| D | seed 2 of GBS, NE-1 and NE-2 | the same 90 | 1, 2, 4, 8 h | run-to-run variation of the three best methods |
| G | seeds 2 to 5 of GBS | test set (300) | 1, 2 h | does every seed of GBS win, on every instance |
| E | GBS | synth-1 to synth-30 | 4, 8, 12, 16, 20 h | comparison with the OLA 2027 levels |
| F | seed 3 of GBS, NE-1 and NE-2 | the same 90 | 1, 2, 4, 8 h | a third seed, if time remains |

GBS also runs on each of the three ESA instances on a core of its own from the end of phase A to the end of the
campaign. Phases B, C, R, D, G and F are locked until the unlock; E runs while they wait. If the campaign ends before
a phase is complete, the phase is reported as incomplete with the levels it has. Without F the phases need about
30,850 CPU-hours, 46 days on 28 cores; the campaign has 60.

## 6. Outcomes and tests, fixed in advance

A score is the ESA score of a stored submission (the negative of the hypervolume of at most 20 points; lower is
better). On an instance and level, a method *wins* when its score is strictly lower than every other method's;
equal best scores are ties and count as a win for nobody in the tests below. A method without a valid ordering at a
level ranks last.

**Primary outcome.** At 4 hours, where all ten methods have a level: the number of test instances, out of 300, on
which GBS wins. It is reported with the per-family counts, with the exact one-sided sign test of GBS against the best
of the other nine on each instance (ties dropped and reported), and with the median and the range of GBS's relative
lead over that best other method.

**Secondary outcomes.** The same at 1, 2 and 8 hours (at 8 hours against the eight CPU methods); the mean rank of
every method at every level; the Wilcoxon signed-rank test on the relative leads; the same per family. All secondary
tests are corrected together by Holm's method; a result is called significant at a corrected p below 0.05.

**Ablations (phase C).** For each ablation and family, at 4 hours: on how many of the 30 instances the full method is
better, equal, worse; the exact two-sided sign test and the Wilcoxon signed-rank test on the relative differences;
the median relative difference. The same at 1 hour describes the early behaviour. A part of the method is said to
*help* in a family when the full method is better with a Holm-corrected p below 0.05 (24 tests per level), to *hurt*
when the ablation is better by the same criterion, and otherwise *not to make a measurable difference*. For
`gbs-trees` the direction is reversed: boosted trees help when the variant with trees is better. The thesis states
whichever of the three the data give, for every part.

**The readout (phase R and the stored submissions).** At 4 hours on the 90 instances: GBS against `ne1x` and `ne2x`
(does the network still win when the earlier methods have the same readout: wins, sign test, median relative lead),
and `ne1x` against NE-1, `ne2x` against NE-2 (what the readout alone is worth). After the campaign,
`extract_control.py` gives the same comparison for every method from its stored submissions at every level of the
main table. The main table itself is not changed by either control: it compares the methods as they are.

**Seeds (phases D, G and F).** For GBS, NE-1 and NE-2 on the 90 instances: the spread of the seeds' scores (two seeds
after phase D, three if phase F completes), and whether the worst seed of GBS still beats the best seed of NE-1 and
of NE-2. For GBS on all 300 instances at 1 and 2 hours (five seeds): on how many instances every seed of GBS is
better than the best of the other nine methods at the same level, and at their 8-hour level. This says how much of
the main table's differences a different seed could change.

**ESA instances.** GBS's score on each of the three, at 621.5 CPU-hours (the budget of the OLA 2027 runs) and at the
end, against the ESA leaderboard's top entry as recorded in `leaderboard-references/esa_leaderboard.csv` and against
the nine methods' OLA 2027 results. These are three single runs and are reported as such.

"Win on every instance" is the aim the tables are read against. The protocol does not assume it: all 300 rows are
reported at every complete level, including every instance on which GBS does not win.

## 7. Checks

Every level score is the score of a stored submission. Each stored submission is re-scored by the campaign engine
when it is first aggregated and by `esa_eval.py`, the port of ESA's evaluator, in the background; the status page
counts both. After the campaign, a sample (every submission of the ESA instances, and per family and level at least
ten test instances drawn with a fixed seed) is re-scored once more with ESA's own evaluator code. A mismatch anywhere
is an alert, and the affected numbers are withheld until it is explained.

## 8. What is allowed when

Before the unlock: anything, on development instances. Phase A decides the default configuration by a rule fixed
here, so that the choice between a network with and without gradient-boosted trees follows the results and nothing
else. At 2 hours on the 33 development instances:

- boosted trees are switched on in the default if `gbs-trees` is better than `gbs` on at least 23 instances (exact
  one-sided sign test, p = 0.018) and its median relative difference is not negative in any of the three families;
  the ablation is then the method without trees;
- a part of the method (plasticity, growth, polishing, the spike-timing inputs) is switched off in the default if
  its ablation is better than `gbs` by the same rule;
- otherwise the default stays as it is.

The choice and the phase-A numbers behind it are recorded in `DEVIATIONS.md`, and the configuration that is frozen
is the one called GBS in every test-set table. After the unlock: no change to the code or to `config300.py` in the
campaign's clone. A crash that needs a code change is handled by stopping the campaign,
recording the change in `DEVIATIONS.md`, and re-running from the start every run the change can affect.
