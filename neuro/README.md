# neuro/ : the neuromorphic addendum of the thesis

Everything here is new and additive. No file of the campaign (`campaign/`, `thesis300/`) is changed, and nothing here may be
unpacked into the campaign's clone on the server: the supervisor there checks that its working tree is exactly the frozen
commit. Use a separate clone on the Mac.

| | |
|---|---|
| Protocol | `ADDENDUM-N.md`: theory (Propositions 8' to 14, 16 and 17, Theorem 15), the method, the runs, the outcomes and tests |
| Reference code for the theory | `depth.py` (plain Python), `tests/test_theory.py`, `dev/props.cpp` (independent exhaustive check) |
| The network with one adaptive threshold | `thr_engine.c`, `thr_engine.py`; spike by spike: `thr_spikes.py`; in Brian 2: `brian_thr.py`; `tests/test_threshold.py` |
| Executions of known orderings | `par_engine.c`, `par_engine.py`, `chip.py`; `tests/test_par_decoder.py`, `tests/test_chip.py` |
| SpikeTorso-N and its winner-take-all twin | `methods_nm.py` (`na`, `na-seq`), `run_n.py` |
| The registered experiment | `register.sh`, `run_addendum.py`, `analyze_n.py`, `resources.py`, `energy.py` |
| Runs made while designing it | `dev/` |
| Hardware | `HARDWARE.md` |
| Notes | `ERRATA.md` (what the thesis words differently from the frozen `METHOD.md`), `MANIFEST.sha256` |

## Run it (Mac, about a day and a half on eight performance cores, two days on six)

Do steps 1 and 2 before you look at any test-set score of the campaign.

```bash
# 1. a new clone on the frozen commit, unpack, check, build, quick tests, two-minute trial; makes ~/spoc3-addendum
bash setup_on_mac.sh ~/Downloads/SpOC3-neuro-addendum-v2.zip

# 2. commit, register, and publish the date
cd ~/spoc3-addendum
git add neuro
git commit -m "Addendum N: a spiking elimination network with one adaptive threshold, and its time"
bash neuro/register.sh
git push -u origin addendum-n addendum-n-registered

# 3. run: 1,756 runs, 293 CPU-hours; Ctrl-C stops cleanly, the same command continues
caffeinate -i python3 neuro/run_addendum.py

# 4. analyse
python3 neuro/analyze_n.py --esa                     # outcomes; tables in neuro/results/tables/
python3 neuro/resources.py                           # resources, spike-by-spike audit, energy estimate
```

The Mac has to stay plugged in with its lid open; `caffeinate -i` keeps it from falling asleep when idle, not when the lid is
closed. A run's budget is its own CPU time, so other work on the machine slows the experiment down but does not change it.

Python has to be 3.10 or newer, because the repository's port of ESA's evaluator (`esa_eval.py`, a frozen file) uses a call
that 3.9 lacks. The `python3` of the macOS command line tools is 3.9. `setup_on_mac.sh` looks for a newer one (Homebrew,
python.org), installs numpy and scipy in a private environment beside the clone if it has none, and prints the exact commands
of the steps above with the interpreter it uses. Use those commands.

`register.sh` asks whether you have already looked at a test-set score of the campaign and records the answer; the thesis has
to say the same. If it refuses, it wants a clean, committed tree and passing tests, and says which is missing. If a test fails
on the Mac, do not register: the decoder must be exact before anything is measured.

## What was checked, and what was not

Checked on Linux (x86-64), 28 December 2026; the complete output is in `dev/tests_28dec.txt`:

- every test of `tests/run_all.sh`, and the campaign's own three tests of its decoder, readout and stars: 0 failures
- the whole path from the zip to the analysis in a fresh clone (`setup_on_mac.sh`, registration, trial, analysis, audit)
- the C sources also compile without a warning for macOS on Apple and Intel processors

Not checked: anything running on macOS. `setup_on_mac.sh` is that check; it stops with a message at the first thing that does
not work. No method of the addendum was run on any test instance, and no test-set score of the campaign was looked at.

## Rules the addendum keeps

- Test instances start only after `register.sh`, and only while the tree is the registered commit.
- The machine is not the campaign's server: no score of the addendum is compared with a campaign score at equal time.
- The step of the threshold was chosen on nine development instances (`dev/step_table.py`), by a rule fixed beforehand.
- A change after registration goes into `thesis300/DEVIATIONS.md`, and the affected runs are repeated.
