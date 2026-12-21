# thesis300: the thesis campaign on 300 test instances and the PACE 2017 family

SpikeTorso (the thesis method; its key in the code is `gbs`, `campaign/methods/gbsnn.py`) against the nine methods of
the OLA 2027 study, on 300 new instances and 33 PACE 2017 treewidth instances, at equal computing time. What is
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
| A | SpikeTorso, its eight ablations, the 8-bit variant and the two readout controls on the development set (3 ESA instances, synth-1..30) | 396 | 1, 2 h | 792 |
| B | the eight CPU methods and SpikeTorso on the 300 test instances | 2,700 | 1, 2, 4, 8 h | 21,600 |
| P | the eight CPU methods and SpikeTorso on the 33 PACE 2017 instances | 297 | 1, 2, 4 h | 1,188 |
| C | the eight ablations and the 8-bit variant on 90 test instances | 810 | 1, 2, 4 h | 3,240 |
| R | NE-1 and NE-2 with SpikeTorso's readout on the same 90 | 180 | 1, 2, 4 h | 720 |
| D | seed 2 of SpikeTorso, NE-1 and NE-2 on the same 90 | 270 | 1, 2, 4, 8 h | 2,160 |
| G | seeds 2 to 5 of SpikeTorso on all 300 test instances | 1,200 | 1, 2 h | 2,220 |
| E | SpikeTorso on synth-1..30 up to 20 h | 30 | 4 to 20 h | 540 |
| F | seed 3 of SpikeTorso, NE-1 and NE-2 on the same 90, if time remains | 270 | 1, 2, 4, 8 h | 1,980 |
| long | SpikeTorso on small-graph, medium-graph, large-graph, one core each, from the end of A | 3 | until the end | |
| GPU | cuda-torso on the 300 test instances, then the 33 PACE instances | 333 | 1, 2, 4 h | 1,332 GPU-h |

With 31 run cores (28 for the phases once the three long runs hold theirs) phases A to E need about 48 days (51 with
F); the GPU needs 53 days for the main table's three levels and 55.5 with the PACE family's. The default end is 15
January 2027, 23:59 server time (`THESIS300_END` in `thesis300/state/env.sh` changes it). The order is A, B, P, C, R,
D, G, E, F; E also fills the time in which the test-set phases wait for the unlock. The main table is complete at 1
hour about 4 days after the unlock, at 2 hours after 8, at 4 hours after 16 and at 8 hours after 32, the PACE family
two days later; the campaign can be stopped after any of these without losing the levels below. Unlock as soon as
phase A has been reviewed: the GPU column is the longest chain.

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

Phase A runs SpikeTorso, its ablations and the readout controls on the development set at 1 and 2 hours, on the
campaign's machine. When it is complete (`status300.sh` says so; about a day), send a snapshot. Its numbers are
compared with the OLA 2027 results at the same budgets, and the rule of `PROTOCOL.md` section 8 decides whether the
default configuration changes (boosted trees on, or a part off). If it does, Claude prepares the commit and the
steps; nothing has run on the test set yet, so the clone may still be updated then.

When the method is final:

```bash
git status            # clean, on the commit that will be frozen
thesis300/unlock_test.sh
```

This writes `thesis300/state/TEST_UNLOCKED` with the commit, the hashes of the two manifests (the 300 and the PACE
family) and the versions of Python, numpy, scipy and LightGBM. Within seconds the supervisor starts phase B and the GPU runs. From here on **do not
pull, edit or check out anything in this clone**: the supervisor compares the working tree with the frozen commit
every five minutes and stops starting test-set runs if they differ (STATUS.txt then says "TEST SET PAUSED" and why;
restoring the commit resumes them).

## Right after the unlock: phase Z and the ceilings

Two short jobs read the test set once, on a core of their own (PROTOCOL.md, sections 5 and 6):

```bash
nohup python3 thesis300/zeroshot300.py --all > thesis300/results/zeroshot.log 2>&1 &    # about 3 CPU-hours
nohup python3 thesis300/ceilings300.py --all > thesis300/results/ceilings.log 2>&1 &    # about 2 CPU-hours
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
normal state. `thesis300/results/table_test.csv` is the sheet's data, one row per instance and level; `table_pace.csv` and `pace_endpoint.csv` the PACE family's; `table_start.csv` SpikeTorso's score before any learning (its classical starting orderings with the readout) against the best other method at every level.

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
the bounds against exhaustive search; `REVIEW.md` the review of the method by five specialists and the run plan.
