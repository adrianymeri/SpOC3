# thesis300: the thesis campaign on 300 test instances and two PACE 2017 families

SpikeTorso (the thesis method, `campaign/methods/gbsnn.py`) against the nine methods of the OLA 2027 study, on 300 new
instances and 91 PACE 2017 treewidth instances (33 of the exact track, 58 of the heuristic track), at equal computing
time, with a learning control (restarted greedy rules with the same readout) and the two strongest PACE 2017 solvers
beside them. What is measured and how it is judged is fixed in [`PROTOCOL.md`](PROTOCOL.md); the method is described in
[`METHOD.md`](METHOD.md). This file is the operating manual for the server.

The campaign reuses the OLA 2027 campaign's run launcher, checkpoints, engine and methods (`campaign/`) unchanged and
adds a supervisor that works in phases. It runs in a clone of its own, next to the OLA 2027 clone, never inside it.

## In short

```bash
cd ~/SpOC3-thesis300
thesis300/stop300.sh                    # only if an earlier version is running; nothing is lost
git pull --ff-only
thesis300/install300.sh && thesis300/start300.sh --resume
```

Everything after that is automatic: phase A, the choice of the configuration, the opening of the test set, every phase,
the treewidth solvers, the frozen networks, the ceilings, a daily copy of the results, and the restart after a power
cut. Nobody has to be there, and nobody may change anything in the clone until the end. Look in with
`thesis300/status300.sh`; the line to read is `ALERTS`.

## Compute

Both CPU and GPU, at the same time, on the OLA 2027 server:

- **CPU**: 31 cores of the 2 x Xeon Gold 6130 for every method except cuda-torso (one run per physical core; one
  core is kept for the supervisor, the aggregator and cuda-torso's host process). SpikeTorso itself needs no GPU.
  50 to 150 MB of memory per run, up to 800 MB for the CMA-ES stand-in on the largest PACE graphs and 2.5 GB for the
  Java solver of phase K; disk about 45 GB at the end (checkpoints and stored submissions).
- **GPU**: the Tesla V100 for the cuda-torso column only, one instance at a time. It needs up to 28 GB of GPU memory
  (the largest PACE graph) and as much as 14 GB of host memory for its own copy.

## What runs, in this order

| Phase | What | Runs | Levels | CPU-hours | Complete about |
|---|---|---:|---|---:|---:|
| A | three candidate configurations of SpikeTorso, two learning controls, and the parts of the old configuration, on the development set (3 ESA instances, synth-1..30) | 561 (396 started on 21 December) | 1, 2 h | 330 left | day 0.5 |
| | `select300.py` picks the configuration, `unlock_test.sh` opens the test set | | | | day 0.5 |
| B | the eight CPU methods, the learning control and SpikeTorso on the 300 test instances | 3,000 | 1, 2, 4 h | 12,000 | day 18.5 |
| P | the same on the 33 PACE 2017 exact-track instances | 330 | 1, 2, 4 h | 1,320 | day 20.5 |
| H | the same on the 58 PACE 2017 heuristic-track instances | 580 | 1, 2, 4 h | 2,320 | day 24 |
| C | the twelve ablations on 90 test instances | 1,080 | 1, 2, 4 h | 4,320 | day 30.5 |
| R | NE-1 and NE-2 with SpikeTorso's readout on the same 90 | 180 | 1, 2, 4 h | 720 | day 31.5 |
| D | seed 2 of SpikeTorso, NE-1 and NE-2 on the same 90 | 270 | 1, 2, 4 h | 1,080 | day 33 |
| G | seeds 2 and 3 of SpikeTorso on all 300 test instances | 600 | 1, 2 h | 1,020 | day 34.5 |
| K | FlowCutter and the PACE 2017 winner on all 391 | 782 | 1 h | 782 | day 36 |
| B8 | phase B's runs continued | 3,000 | 8 h | 12,000 | day 53.5 |
| D8 | phase D's runs continued | 270 | 8 h | 1,080 | day 55 |
| E | SpikeTorso on synth-1..30 up to 20 h | 30 | up to 20 h | 540 | day 56.5 |
| long | SpikeTorso on small-graph, medium-graph, large-graph, one core each, from the selection | 3 | until the end | | |
| GPU | cuda-torso on the 300 test instances (day 50.5), then on the 33 exact-track instances | 333 | 1, 2, 4 h | 1,332 GPU-h | day 56 |
| Z | frozen networks, no learning, right after the unlock | 391 decodes | | a few | day 1 |

The days come from `tests/sim_supervisor300.py`, which runs the real supervisor against simulated runs on a simulated
clock (`python3 thesis300/tests/sim_supervisor300.py --phase-a-done`; with crashes, hangs, outages and power cuts
injected everything ends about a day later). Everything the thesis needs from the CPU is complete on day 36, the main
table's GPU column on day 50. The end is set to 28 February 2027, 23:59 server time (`THESIS300_END` in
`thesis300/state/env.sh`), about ten days after the last run should finish: a reserve, not a target.

## Before the first start (once)

```bash
cd ~
git clone https://github.com/adrianymeri/SpOC3.git SpOC3-thesis300
cd SpOC3-thesis300
git checkout thesis/gbs-spiking
python3 -m pip install --user lightgbm              # numpy and scipy are there already
thesis300/install300.sh                             # 20 to 30 minutes; add --no-gpu to leave the GPU out for now
```

`install300.sh` checks the machine, builds the two engines and tests them (the engine against `esa_eval.py`, the spiking
decoder against a slow reference decoder, the torso extraction and the stars against plain versions, against
`esa_eval.py` and against exhaustive search, and that the same seed gives the same run), builds the 300 test instances
and the 91 PACE 2017 instances and compares every file with its manifest, computes the structure caches, checks the
frozen analysis on invented scores, runs every variant for a few seconds on a development instance, sets up cuda-torso
exactly as the OLA campaign did, builds the two treewidth solvers, installs the cron entries, and checks what the
automatic unlock will check. It starts nothing, and it can be run again at any time while the campaign is stopped.

If step 4 reports that test instances do not match the manifest, do not go on: the Python on the server orders sets
differently from the one that froze the manifest. Copy `data300.tar.xz` from the Mac instead
(`tar xJf data300.tar.xz` in the clone) and run `thesis300/install300.sh` again; it accepts the files only if every
SHA-256 matches.

## Looking in

```bash
thesis300/status300.sh              # where the campaign is (written every 15 minutes); --refresh re-aggregates first
```

The text (also in `thesis300/results/STATUS.txt`) says which phase and level is running, which configuration was
chosen, how many runs have reached each level, wins and mean ranks at the last complete level, the long runs against
the ESA board, how many level scores the engine and `esa_eval.py` have confirmed, and ALERTS. "ALERTS: none" is the
normal state; a run listed as parked is tried again by itself.

To keep a second copy of everything that matters on the Mac, run this there once a week (it copies only what is new:
the tables, the decisions, every run's curve and every stored submission, but no checkpoints):

```bash
rsync -az --include='*/' --include='*.json' --include='*.csv' --include='*.txt' --include='*.log' --include='TEST_UNLOCKED' \
      --exclude='*' <server>:SpOC3-thesis300/thesis300/{results,state,runs} ~/Desktop/SpOC3/thesis300-results/live/
```

`thesis300/snapshot300.sh` packs the current results into one archive instead (`--level 4` adds the stored submissions
of the 4-hour level, `--long` those of the long runs). The supervisor writes a small dated copy to
`thesis300/snapshots/` every day and keeps seven.

## At the end

The campaign stops by itself on its end date (or with `thesis300/stop300.sh` as soon as STATUS.txt shows every phase
and the GPU complete). Then, once:

```bash
thesis300/finish300.sh              # an hour or two: last checks, the readout control, the audit, the tests, one archive
```

and on the Mac, with the name it prints: `scp <server>:SpOC3-thesis300/thesis300/snapshots/thesis300-...-levels-long.tgz
~/Desktop/SpOC3/thesis300-results/`. Keep the clone on the server until the thesis is accepted: it holds every run's
checkpoint.

## The selection and the unlock

When phase A is complete the supervisor runs `select300.py` (the rule of `PROTOCOL.md`, section 8) and
`unlock_test.sh`, then starts itself again with the chosen configuration. `state/selection.json` holds the choice and
the ranks behind it, `state/TEST_UNLOCKED` the frozen commit, the hashes of the manifests and of the frozen networks,
and the library versions, `state/milestones.log` what the two scripts printed. From then on **do not pull, edit or
check out anything in this clone**: the supervisor compares the working tree with the frozen commit every five
minutes and stops starting test-set runs if they differ (STATUS.txt then says "TEST SET PAUSED" and why; restoring the
commit resumes them).

To stop before the unlock and look first, create `thesis300/state/HOLD` before phase A ends. Then run by hand, in this
order: `python3 thesis300/select300.py`, `thesis300/unlock_test.sh`, `rm thesis300/state/HOLD`.
`python3 thesis300/select300.py --show` prints the candidates' table for what is complete without deciding anything.

## When something goes wrong

- **Power cut, reboot**: nothing to do. Cron starts the supervisor again, every run continues from its last checkpoint
  (at most ten minutes old), and its budget counts only what is in the checkpoint. A supervisor that hangs is replaced
  after 30 minutes.
- **A run crashes or hangs**: it is restarted; after three failures without progress it waits 30 minutes, then 1, 2 and
  4 hours, while the others go on; if it still fails it is given up, its last submission stands, and STATUS.txt lists it
  under ALERTS. The campaign never waits for it.
- **Many runs fail at once**: new starts pause for ten minutes at a time and nothing is given up. Look at
  `state/supervisor.log`, the disk (`df -h`), and the last lines of a failed run's `stdout.txt`.
- **The disk fills**: no new run starts below 3 GB; below 10 GB STATUS.txt warns.
- **Stopping on purpose**: `thesis300/stop300.sh` (every run writes a checkpoint first);
  `thesis300/start300.sh --resume` continues.
- **The GPU cannot hold an instance** (its `stdout.txt` says "out of memory"): it is given up after its retries. To skip
  it at once, put its name on a line of `thesis300/state/gpu_skip`; the cell reads "not run" and the reason goes into
  `DEVIATIONS.md`. That does not touch the frozen commit.
- **A treewidth solver was not built** (STATUS.txt shows fewer than 782 runs in phase K): `thesis300/install_ref.sh`,
  then `thesis300/restart300.sh`.

## The results

`results/table_test.csv` is the sheet's data, one row per instance and level; `table_pace.csv` and `pace_endpoint.csv`
the exact-track family, `table_hard.csv` and `hard_endpoint.csv` the heuristic-track family; `table_learning.csv`
SpikeTorso against the learning control (what the learning adds); `table_ablation.csv`, `table_readout.csv`,
`table_seeds.csv`, `table_seeds_all.csv` phases C, R, D and G; `table_reference.csv` the treewidth solvers;
`table_start.csv` SpikeTorso's score before any learning; `table_parts.csv` every lead split into the endpoint's part
and the staircase's; `table_time.csv` the time every method needs to reach the best other method's score;
`table_anytime.csv` the scores after 1, 10 and 30 minutes; `table_dev.csv` phase A and E; `official.csv` and
`official_time.csv` the long runs against the ESA board; `ceilings.json` the certified ceilings; `zeroshot/` the frozen
networks. `finish300.sh` adds `control.csv` (the stored submissions of every method read by torso extraction),
`audit.csv` (the neuromorphic audit) and `outcomes.txt`.

`python3 thesis300/analyze300.py` computes every outcome and test of `PROTOCOL.md`, section 6, from what is complete at
that moment and writes `results/outcomes.txt` and `results/outcomes.json`. It is frozen with the rest: it was written
before any result was seen, and the thesis quotes its numbers.

## Files

`config300.py` what runs (instances, variants, levels, phases); `supervisor300.py` the scheduler; `select300.py` the
rule of `PROTOCOL.md` section 8; `aggregate300.py` results, stored-submission checks, STATUS.txt; `analyze300.py` the
outcomes and tests of `PROTOCOL.md` section 6; `extract_control.py` the readout on stored submissions; `audit300.py` the
neuromorphic audit; `finish300.sh` everything that is done once at the end;
`generate300.py`, `instances300.json` the 300 test instances; `pace300.py`, `instances_pace.json`, `pace/`,
`instances_pace_h.json`, `pace_h/` the two PACE 2017 families; `zeroshot300.py` and `frozen/` phase Z;
`ceilings300.py` the certified ceilings (with `bound_width.py` at the top of the repository); `pace_ref.py`,
`install_ref.sh` phase K; `install300.sh`, `start300.sh`, `stop300.sh`, `status300.sh`, `restart300.sh`,
`snapshot300.sh`, `backup300.sh`, `unlock_test.sh`. `snn/spiking_elimination.py` is the network spike by spike in Brian2
(optional: `python3 -m pip install --user brian2`). Tests: `tests/smoke300.sh` every variant for seconds;
`tests/test_campaign300.sh` a miniature campaign that nobody touches, with a power cut and a run that always crashes;
`tests/sim_supervisor300.py` the whole campaign on a simulated clock; `tests/test_analysis.py` the analysis on invented
scores with known answers; `tests/test_bound_width.py` the bounds against
exhaustive search; `tests/test_snn.py` the spiking simulation. `REVIEW.md` holds the reviews of December 2026,
`DEVIATIONS.md` whatever departs from the protocol after the unlock.
