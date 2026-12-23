# Development checks of 22 December 2026 (the review before the freeze)

Behind the numbers of `METHOD.md` sections 3.4, 4.2, 5.7, 6.3, 6.4, 6.8 and 6.10 and of `REVIEW.md`. All on
development instances or on PACE 2017 exact-track graphs with fewer than 500 vertices (outside both PACE families).
One core of the two-core cloud sandbox per run; seed 1.

- `logs/runs180.csv`: three-CPU-minute runs of the learning control `rgx` and of the variants `gbs-rest`
  (`rest`), `gbs-rest` with a smaller noise floor (`restfine`, not adopted) and `gbs-local` (`local`). A run marked
  "stopped early" was interrupted by the sandbox and is not used in the chapter.
- `logs/zeroshot_dev_readings.json`: `zeroshot300.py` on synth-1 to synth-30 (local, control, full, start readings).
- `logs/z2_pace.json`: the same on the 163 small exact-track graphs, with their exact treewidth;
  `logs/pace_small_rand.json` the first, endpoint-only version of that comparison.
- `logs/fc180.log`, `logs/tamaki180.log`: the two PACE 2017 solvers, 180 CPU-seconds (`pace_ref.py`).
- `logs/snn_random.json`, `logs/snn_instances.json`: the network spike by spike in Brian2 against the decoder.
- `logs/frozen_mask.log`, `logs/single_nets.log`, `logs/frozen_local_*.json`: frozen networks with input groups cut.
- `logs/rgn_4.log`, `logs/rgn_6.log`: the control's noise levels on synth-4 and synth-6.
- `scripts/`: the scripts that produced them (scratch quality; paths point at the sandbox).
