# thesis300: the thesis campaign on 300 test instances and two PACE 2017 families

SpikeTorso (the thesis method; its key in the code is `gbs`, `campaign/methods/gbsnn.py`) against the nine methods of
the OLA 2027 study, on 300 new instances and 91 PACE 2017 treewidth instances (33 of the exact track, 58 of the
heuristic track), at equal computing time, with a learning control (restarted greedy rules with the same readout) and
the two strongest PACE 2017 solvers beside them. What is
measured and how it is judged is fixed in [`PROTOCOL.md`](PROTOCOL.md); the method is described in
[`METHOD.md`](METHOD.md). This file is the operating manual for the server.

The method's first version had gradient-boosted trees in every neuron's potential; in the version that runs here
they are an option (`gbdt`), off by default and tested as the ablation `gbs-trees`. The competitors' columns are
labelled by what runs: "CMA-ES stand-in (fcmaes recipe)", "Team HRI (re-implemented)", "cuda-torso (jakeforsey),
GPU" (`PROTOCOL.md`, section 3).

The campaign reuses the OLA 2027 campaign's run launcher, checkpoints, engine and methods (`campaign/`) unchanged and
adds a supervisor that works in phases. It runs in a clone of its own, next to the OLA 2027 clone, never inside it.

## Compute

Both CPU and GPU, at the same time, on the OLA 2027 server:

- **CPU**: 31 cores of the 2 x Xeon Gold 6130 for every method except cuda-torso (one run per physical core; one
  core is kept for the supervisor, the aggregator and cuda-torso's host process). SpikeTorso itself needs no GPU.
  About 100 MB of memory per run; disk about 60 GB at the end (checkpoints and stored submissions).
- **GPU**: the Tesla V100 for the cuda-torso column only, one instance at a time. It needs up to 28 GB of GPU memory
  (the largest PACE graph) and as much as 14 GB of host memory for its own copy.

## What runs

| Phase | What | Runs | Levels | CPU-hours |
|---|---|---:|---|---:|
| A | SpikeTorso, its eleven variants, the two readout controls and the learning control on the development set (3 ESA instances, synth-1..30) | 495 | 1, 2 h | 990 |
| B | the eight CPU methods, the learning control and SpikeTorso on the 300 test instances | 3,000 | 1, 2, 4, 8 h | 24,000 |
| P | the same on the 33 PACE 2017 exact-track instances | 330 | 1, 2, 4 h | 1,320 |
| H | the same on the 58 PACE 2017 heuristic-track instances (no GPU) | 580 | 1, 2, 4 h | 2,320 |
| C | the eleven variants on 90 test instances | 990 | 1, 2, 4 h | 3,960 |
| R | NE-1 and NE-2 with SpikeTorso's readout on the same 90 | 180 | 1, 2, 4 h | 720 |
| D | seed 2 of SpikeTorso, NE-1 and NE-2 on the same 90 | 270 | 1, 2, 4, 8 h | 2,160 |
| G | seeds 2 and 3 of SpikeTorso on all 300 test instances | 600 | 1, 2 h | 1,200 |
| E | SpikeTorso on synth-1..30 up to 20 h | 30 | 4 to 20 h | 600 |
| long | SpikeTorso on small-graph, medium-graph, large-graph, one core each, from the end of A | 3 | until the end | |
| GPU | cuda-torso on the 300 test instances, then the 33 exact-track instances | 333 | 1, 2, 4 h | 1,332 GPU-h |
| Z | frozen networks, no learning, after the unlock (`zeroshot300.py`) | 391 decodes | | a few |
| K | FlowCutter and the PACE 2017 winner, after the CPU phases (`pace_ref.py`) | 782 | 1 h | 782 |

With 28 run cores once the three long runs hold theirs, phases B to G need about 53 days after the unlock; the GPU
needs 55.5 days. Set the end to 28 February 2027, 23:59 server time (`THESIS300_END` in `thesis300/state/env.sh`). The
order is A, B, P, H, C, R, D, G, E; E also fills the time in which the test-set phases wait for the unlock. The main
table is complete at 1 hour about 4 days after the unlock, at 2 hours after 9, at 4 hours after 18 and at 8 hours after
36; the campaign can be stopped after any of these without losing the levels below. Unlock as soon as phase A has been
reviewed: the GPU column is the longest chain.

## Before starting (once)

The OLA 2027 campaign must have ended (15 November, 23:59): this campaign needs the same cores.

```bash
cd ~
git clone https://github.com/adrianymeri/SpOC3.git SpOC3-thesis300
cd SpOC3-thesis300
git checkout thesis/gbs-spiking
python3 -m pip install --user lightgbm              # numpy and scipy are there already
thesis300/install300.sh                             # about 20 minutes; add --no-gpu to leave the GPU out for now
```

`install300.sh` checks the machine, builds the two engines and tests them (the engine against `esa_eval.py`, the
spiking decoder against a slow reference decoder, the torso extraction against a reference written in the test and
against `esa_eval.py`, and that the same seed gives the same run), builds the 300 test instances and the 33 PACE 2017 instances (shipped in `thesis300/pace/`) and compares every file with
`instances300.json`, computes the structure caches, runs every variant for a few seconds on a development instance,
sets up cuda-torso exactly as the OLA campaign did, and installs the cron entries. It starts nothing.

If step 4 reports that test instances do not match the manifest, do not go on: the Python on the server orders sets
differently from the one that froze the manifest. Copy `data300.tar.xz` from the Mac instead
(`tar xJf data300.tar.xz` in the clone) and run `thesis300/install300.sh` again; it accepts the files only if every
SHA-256 matches.

## Running

```bash
thesis300/start300.sh --resume      # starts phase A (and keeps it running across reboots)
thesis300/status300.sh              # where the campaign is; --refresh re-aggregates first
thesis300/snapshot300.sh            # one archive for the Mac: thesis300/snapshots/thesis300-YYYYmmdd-HHMM.tgz
```

Copy a snapshot into `SpOC3/thesis300-results/` on the Mac and tell Claude its path, as with the OLA snapshots. A
plain snapshot holds the tables, the status and every run's log and anytime curve. `--level 4` adds the stored
submissions of the 4-hour level (about 200 MB; one level per archive) and `--long` the current submissions of the
three long runs; these are what the independent re-scoring needs.

## The unlock: one deliberate step

Phase A runs SpikeTorso, its variants and the controls on the development set at 1 and 2 hours, on the campaign's
machine. When it is complete (`status300.sh` says so), apply the rule of `PROTOCOL.md` section 8 and send a snapshot:

```bash
python3 thesis300/phase_a_rule.py     # prints the decision; writes thesis300/state/phase_a_rule.json
thesis300/snapshot300.sh
```

If the rule changes the default (boosted trees or restarts on, local inputs only, or a part off), Claude prepares the
commit and the steps; nothing has run on the test set yet, so the clone may still be updated then. `unlock_test.sh`
refuses to unlock before `phase_a_rule.json` exists. When the method is final:

```bash
git status            # clean, on the commit that will be frozen
thesis300/unlock_test.sh
```

This writes `thesis300/state/TEST_UNLOCKED` with the commit, the hashes of the three manifests (the 300 and the two
PACE families) and of the frozen networks, and the versions of Python, numpy, scipy and LightGBM. Within seconds the supervisor starts phase B and the GPU runs. From here on **do not
pull, edit or check out anything in this clone**: the supervisor compares the working tree with the frozen commit
every five minutes and stops starting test-set runs if they differ (STATUS.txt then says "TEST SET PAUSED" and why;
restoring the commit resumes them).

## Right after the unlock: phase Z and the ceilings

Two short jobs read the test set once, on a core of their own (PROTOCOL.md, sections 5 and 6):

```bash
nohup python3 thesis300/zeroshot300.py --all > thesis300/results/zeroshot.log 2>&1 &    # a few CPU-hours
nohup python3 thesis300/ceilings300.py --all > thesis300/results/ceilings.log 2>&1 &    # a few CPU-hours
```

## Phase K: the PACE 2017 solvers

Install them once, any time before (needs git, g++ and Java 8 or later; a portable JDK is fetched if there is none):

```bash
thesis300/install_ref.sh
```

After the unlock, start phase K; it waits until the supervisor's CPU phases are complete and then uses the cores they
free (one CPU-hour per run, 782 runs, about a day), resumable:

```bash
nohup python3 thesis300/pace_ref.py --all > thesis300/results/reference.log 2>&1 &
```

`zeroshot300.py` decodes the frozen networks of `frozen/` (it checks their SHA-256 against `frozen/SHA256SUMS`
first) with no learning and stores one submission per instance in `results/zeroshot/`; `ceilings300.py` writes
`results/ceilings.json` and the certificates. Both resume where they stopped, and both refuse test instances before
the unlock. Their outputs are in `results/`, which git ignores, so the frozen working tree stays clean. Every snapshot
after that carries them (`results/zeroshot/`, `results/ceilings.json`, `results/ceilings_cert/`).

## Stopping, resuming, a power cut

`thesis300/stop300.sh` stops everything cleanly (every run writes a checkpoint first);
`thesis300/start300.sh --resume` continues every run from where it stopped. After a reboot or a power cut the cron
entries restart the supervisor, which restarts every run from its last checkpoint; a run loses at most the time since
that checkpoint, and its budget counts only what is in the checkpoint. A run that crashes more than six times in an
hour is parked for an hour and listed under ALERTS.

## What to look at

`thesis300/results/STATUS.txt` (the same text `status300.sh` prints): the phase and level, how many runs have reached
each level, the test set's lock state, wins and mean ranks at the last complete level, the long runs against the ESA
board, the number of level scores confirmed by the engine and by `esa_eval.py`, and ALERTS. "ALERTS: none" is the
normal state. `thesis300/results/table_test.csv` is the sheet's data, one row per instance and level; `table_pace.csv` and `pace_endpoint.csv` the PACE family's; `table_start.csv` SpikeTorso's score before any learning (its classical starting orderings with the readout) against the best other method at every level; `table_learning.csv` SpikeTorso against the learning control (what the learning adds); `table_parts.csv` every lead split into the endpoint's part and the staircase's; `table_hard.csv` and `hard_endpoint.csv` the hard PACE family.

## If the GPU cannot hold an instance

cuda-torso keeps two dense 1,024 x n x n tensors on the GPU. If its run on one instance keeps failing (STATUS.txt
lists it under ALERTS as parked after repeated crashes; `campaign/runs`-style logs in
`thesis300/runs/<instance>/cuda_torso/stdout.txt` say "out of memory"), put the instance's name on a line of
`thesis300/state/gpu_skip`: the GPU goes on with the others, the cell reads "not run", and the reason goes into
`DEVIATIONS.md`. Nothing else changes, and it does not touch the frozen commit.

## Files

`config300.py` what runs (instances, variants, levels, phases); `supervisor300.py` the scheduler;
`aggregate300.py` results, stored-submission checks, STATUS.txt; `extract_control.py` the stored submissions of every
method read by torso extraction (run it after a level of phase B or P is complete: `python3 thesis300/extract_control.py`,
then `thesis300/snapshot300.sh`); `generate300.py`, `instances300.json` the 300 test instances; `pace300.py`,
`instances_pace.json`, `pace/` the PACE 2017 family; `install300.sh`, `start300.sh`, `stop300.sh`, `status300.sh`,
`restart300.sh`, `snapshot300.sh`, `unlock_test.sh`; `tests/smoke300.sh` every variant for seconds;
`tests/test_campaign300.sh` a miniature campaign end to end (levels of seconds, development instances in the role of
the test set and of the PACE family). `zeroshot300.py` and `frozen/` phase Z (frozen networks, no learning);
`ceilings300.py` the certified ceilings (with `bound_width.py` at the top of the repository); `tests/test_bound_width.py`
the bounds against exhaustive search; `phase_a_rule.py` the rule of `PROTOCOL.md` section 8; `pace_ref.py`,
`install_ref.sh` phase K; `instances_pace_h.json`, `pace_h/` the hard PACE family; `snn/spiking_elimination.py` the
network spike by spike in Brian2 (optional: `python3 -m pip install --user brian2`); `REVIEW.md` the review of 22
December 2026.
