# Seed and ablation study for the OLA 2027 paper (8 Dec 2026)

Runs after the campaign, on the same server, with the campaign's code and parameters. It answers the two
questions reviewers ask of a one-run-per-instance study:

1. **Run-to-run variation.** The eight CPU methods on ESA's three instances under five more seeds (11-15;
   the campaign ran seed 1), 1 CPU-hour each.
2. **Is adaptive decoding what helps?** NE-1 with the decoder's live inputs frozen (`ne1-static`: a policy
   becomes a fixed sort of its initial scores) and with only the current degree live (`ne1-degree`), same
   seeds and budget. The switch is `decode_mode` in `methods/neuro.py` / `te_policy_set_mode` in the engine;
   mode 0, the default, is the campaign's decoder unchanged (`tests/test_decode_mode.py`).

150 runs of 1 CPU-hour, one per physical core with its hyper-thread sibling idle, as in the campaign: about
5 hours on 31 cores. Runs go to `campaign/study/runs/<instance>/<config>_s<seed>/`; `campaign/runs` (the
campaign's results) is not touched.

## On the server

```
cd ~/SpOC3-ola2027
git pull --ff-only
campaign/study/run.sh          # starts in the background; closing the terminal does not stop it
campaign/study/status.sh       # progress; when it says "all done":
ola_up                         # as for the campaign; then on the Mac: ola_get <link>
```

- If something else is using the server, start it with fewer parallel runs, e.g. `campaign/study/run.sh -j 8`
  (16 waves, about 19 hours). The total CPU time per run does not change.
- After a reboot or a stop (`kill $(cat campaign/study/state/study.pid)`), `campaign/study/run.sh` again
  resumes the unfinished runs from their checkpoints and skips the finished ones.
- `campaign/snapshot.sh` (used by `ola_up`) now also packs the study's runs.
