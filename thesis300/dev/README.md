# Development runs behind METHOD.md

Everything here was run before the unlock, on development instances only (small-graph, medium-graph, large-graph,
synth-1 to synth-30), in a two-core cloud sandbox, with the code of this commit (a frozen copy of the working tree;
`campaign/` identical). The scripts are kept as they were run: paths are those of that sandbox
(`/home/claude/work/final` = this repository, `/home/claude/pilot` = this folder's working copy,
`/home/claude/snap/ola2027-20261111-2323` = the OLA 2027 server snapshot of 11 November).

| File | What |
|---|---|
| `sweepf.sh`, `jobsZ0.txt`, `jobsZ1.txt` | the final development sweep: one job per line (tag, instance, CPU-seconds, parameters), one core each |
| `sweep_py.py`, `sweep_py2.py`, `jobsY0.json`, `jobsY1.json`, `jobsW8.json` | the 18 Nov runs: the remaining ablations (no spike timing, no fill inputs, weight perturbation only, no polishing), the 8-bit variant, and three short runs on the ESA instances (6, 190 and 7 CPU-seconds) whose submissions confirm the speed table |
| `dev_results_final.csv` | every run of the sweep: score, budget, the start ("init" row of the anytime curve), verifications, phantoms |
| `fill_final.py` | fills `METHOD.template.md` into `METHOD.md` from the runs, the OLA reference numbers and the checks |
| `gen_notes.py`, `notes_final.json`, `notes_after.json`, `checks_final.txt` | the paragraphs of METHOD.md: counts from the runs (verified keys), the readings after the tables, the checks |
| `reftable.py`, `reftable.json`, `fair_synthetic.csv` | the nine methods' scores at fixed CPU budgets in the OLA 2027 campaign (snapshot of 11 Nov; 16 h: that campaign's own level scores) |
| `readout_table.json`, `probe/readout_table.py` | the readout applied to the nine methods' stored final submissions |
| `probe/cap_claims.py` | how often a head claimed by the readout breaks the cap of 500 |
| `probe/neuro_counts.py`, `probe/quant_probe.py`, `probe/noise_probe.py` | events per rollout; weights quantised to b bits; threshold noise |
| `validate_all.sh`, `validate_new.sh`, `validate_final.log` | every final submission re-scored by `validate.py` (the esa_eval port and an independent set-based walk) |
| `esa_official_final.log` | every final submission scored by ESA's own published evaluation code (`graph_torso_udp`, unmodified, SHA-256 checked) |
| `devtable_final.csv` | the 33-instance table of METHOD.md section 6.2 |
| `neuro_counts_final.md`, `probe_logs/` | the probes' output on the final runs |
| `probe/time_to_target.py` | time to reach the board's entries and the OLA 2027 bests on the ESA instances |
| `bounds/`, `zeroshot/` | certificates of the per-width bounds; the first frozen networks (21 Dec) |
| `review1222/`, `review1223/` | the development checks of the two December reviews, each with its own README |
| `checks/` | the test suites, the smoke tests (every variant on synth-4; stand-ins of the largest and the densest PACE graphs), the CMA-ES stand-in at n = 3,706, the miniature campaign |

None of these files is read by the campaign.
