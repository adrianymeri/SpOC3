# Addendum N: results of the registered runs

Registered on 29 December 2026, 01:09:23 +0100 (commit aad7aae, tag `addendum-n-registered`; protocol: `neuro/ADDENDUM-N.md`).
The 1,756 runs were made on one computer (Apple processor, eight runs side by side) from 29 December, 01:15, to 30 December 2026,
14:15. None failed. Everything in this folder was written by the registered programs `neuro/analyze_n.py --esa` and
`neuro/resources.py`; this commit adds files and changes none of the registered ones.

| File | What it is |
|---|---|
| `outcomes_n.txt`, `outcomes_n.json` | every outcome, the primary one first |
| `compare.csv` | the comparisons with counts, p values, Holm's correction and leads |
| `levels.csv` | the score of every run at 60, 180 and 600 CPU-seconds, with the result of both checks |
| `resources.csv` | width, spikes, tree height and shortest execution of the endpoint decompositions |
| `audit.json` | 16 learned networks and 16 known orderings replayed spike by spike |
| `chip_check.json` | output of the test `neuro/tests/test_chip.py` on this computer |
| `tables/` | the same numbers as LaTeX tables |
| `ADDENDUM_REGISTERED` | the registration record |
| `SHA256SUMS` | checksum of the archive with all 5,268 stored submissions, curves and logs (kept by the author, too large for Git) |

Primary outcome: at 600 CPU-seconds SpikeTorso-N is better than the learning control on 288 of the 300 test instances and worse on
12 (exact one-sided sign test, p = 4.5e-70; median lead 0.222 %).

Three programs in `neuro/dev/` were written after the registration, and no registered outcome uses them: `recount.py` counts the
outcomes a second time from `levels.csv` with code of its own; `structure_trace.py` and `check_prop18.py` belong to Proposition 18
of the thesis.
