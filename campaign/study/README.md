# Seed and ablation study for the OLA 2027 paper (8-9 Dec 2026)

Runs after the campaign, on the same server, with the campaign's code and parameters. It answers the two
questions reviewers ask of a one-run-per-instance study:

1. **Run-to-run variation.** The eight CPU methods on ESA's three instances under five more seeds (11-15;
   the campaign ran seed 1).
2. **Is adaptive decoding what helps?** NE-1 with the decoder's live inputs frozen (`ne1-static`: a policy
   becomes a fixed sort of its initial scores) and with only the current degree live (`ne1-degree`), same
   seeds. The switch is `decode_mode` in `methods/neuro.py` / `te_policy_set_mode` in the engine; mode 0,
   the default, is the campaign's decoder unchanged (`tests/test_decode_mode.py`).

150 runs, one per physical core with its hyper-thread sibling idle, as in the campaign. They advance in
rounds of equal CPU time: all 150 reach 1 CPU-hour, then 4, then 16 (the budget of the paper's synthetic
table). On 31 cores the levels are complete after about 5, 20 and 80 hours (about 3.5 days in all); the
study can be stopped after any complete level. Runs go to `campaign/study/runs/<instance>/<config>_s<seed>/`;
`campaign/runs` (the campaign's results) is not touched.

**GPU part (added 9 Dec).** `study_gpu.py` runs cuda-torso, the campaign's GPU re-run (unchanged), under the
same five seeds on the three instances: 15 runs, one at a time on the V100, to 1 and then 4 GPU-hours each (about
60 hours), in parallel with the CPU part. Its host process uses the hyper-thread sibling of the first core, as in
the campaign, so the 31 CPU runs are not disturbed. On large-graph it may find nothing valid within 4 GPU-hours
(the campaign's run needed about 48); that is recorded as an empty submission (score 0), as in the campaign.

## On the server

```
cd ~/SpOC3-ola2027
git pull --ff-only
campaign/study/run.sh          # starts in the background; closing the terminal does not stop it
campaign/study/run_gpu.sh      # the GPU part, also in the background (can start any time)
campaign/study/status.sh       # progress; when it says "all done":
ola_up                         # as for the campaign; then on the Mac: ola_get <link>
```

- A snapshot (`ola_up`) can be sent at any time; it carries every level completed so far.
- `run.sh` and `run_gpu.sh` install a watchdog in cron (every 5 minutes and at boot, `watchdog.sh`): if a part's
  driver is not running and its levels are not complete, it stops any runs left without their driver (they
  checkpoint on SIGTERM) and starts the driver again; every run resumes from its checkpoint. `stop.sh` stops
  both parts and the watchdog (`run.sh` starts again).
- If something else is using the server, start it with fewer parallel runs, e.g. `campaign/study/run.sh -j 8`
  (the levels then take about four times as long). The CPU time per run does not change.
- After `stop.sh`, `campaign/study/run.sh` resumes the unfinished runs from their checkpoints and skips the
  finished levels.
- `campaign/snapshot.sh` (used by `ola_up`) also packs the study's runs.
