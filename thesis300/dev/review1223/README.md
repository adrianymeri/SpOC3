# Development checks of 23 December 2026 (the final check before the campaign)

Behind the numbers of `METHOD.md` sections 3.4, 4.1, 4.2, 5.8, 6.8 and 6.11 and of `REVIEW.md` section 7. All on
development instances or on PACE 2017 graphs outside both PACE families (exact-track graphs with fewer than 500
vertices; the heuristic-track graphs he118, he133, he134 and he149, which are too large or too dense for the hard
family). One core of the two-core cloud sandbox per run; seed 1.

- `logs/runs180.csv`: three-CPU-minute runs, one row per run (`scripts/ab.sh` made them, `scripts/collect.py` the
  table). `slr3` is the candidate `gbs-star-rest-local`, `starrest` is `gbs-star-rest`, `rgxstar` is the control `rgxs`;
  `star`, `starlocalrest` and `slr2` are steps on the way that were not kept. `scripts/table_611.py` prints the table and
  the counts of section 6.11.
- `logs/transfer_synth.json`, `logs/transfer_pace_small.json`: the frozen strictly local networks of `../../frozen/` on
  synth-1 to synth-30 and on the 163 small exact-track graphs (`scripts/transfer.py`).
- `logs/snn_local.json`: strictly local networks spike by spike in Brian2 on six instances.
- `logs/audit_local.json`: twelve networks of four strictly local runs in both decoders (`../../audit300.py`).
- `logs/variants_he*.log`: every CPU variant of `config300.py`, started, stopped at two levels and resumed, on four real
  graphs of up to 3,952 vertices (`scripts/pilot_variants.py`).
- `scripts/star_hard.py`: the exhaustive check of the reduction behind Proposition 7; `scripts/same.py`: a fingerprint
  of a run after a number of steps, equal for the code of 21 December and today's with the default configuration;
  `scripts/ceil_time.py`: the time of the ceilings on the largest graphs; `../probe/synapse_gadget.py`: Proposition 8.
- `scripts/sheet_rows.py`: the rows added to the Google Sheet.

The scripts are of scratch quality; paths point at the sandbox. The simulated campaign (`../../tests/sim_supervisor300.py`)
and the miniature one (`../../tests/test_campaign300.sh`) print what `REVIEW.md` section 7.1 quotes.
