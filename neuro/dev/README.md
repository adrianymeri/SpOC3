# neuro/dev : what was run while the addendum was designed

Everything here used development instances only (the three ESA instances and synth-1 to synth-30), on two cores of a shared
cloud machine, between 25 and 28 December 2026. None of it is part of the registered experiment; it is the record of how the
method came about, of how its one constant was chosen, and of what to expect.

| | |
|---|---|
| `step_sweep/`, `step_sweep.csv`, `step_table.py` | the choice of the step (ADDENDUM-N.md, section 3.5): level files of `na` at 120 CPU-seconds with three steps, nine instances, two seeds |
| `comparison/` | the four variants of the addendum on twelve development instances (the three ESA instances, and nine that were not used to choose the step) at 60 and 180 CPU-seconds, seed 1, and `na` and `rgxs` at 600 on five of them: the stored submissions |
| `comparison_results/` | `analyze_n.py` and `resources.py` on those runs; the LaTeX tables are in `comparison_results/tables/` |
| `exploration.csv` | the exploratory runs that led to the adaptive threshold (28 December): six instances, one seed, 120 CPU-seconds, with a prototype whose inputs were measured in whole synapses |
| `gadget_counts.py`, `gadget_counts.csv` | the graphs of Propositions 8' and 17, measured: the growing network against the relay protocol of `METHOD.md`, section 4.1 |
| `props.cpp` | an independent program (C++) that checks Propositions 9 to 12 and 14 on every labelled graph with up to six vertices |
| `tests_28dec.txt` | the complete output of the tests |
| `brian_28dec.json` | the network in Brian 2 (`brian_thr.py`) against the other two implementations: 100 random networks, two networks on each of six development instances |
| `first_design/` | the first design (25 December), which the adaptive threshold replaced: the choice of its window, its scores on six development instances, and its spike-by-spike counts |

To repeat the analysis of the development runs:

    python3 neuro/analyze_n.py --runs neuro/dev/comparison --results neuro/dev/comparison_results --tables neuro/dev/comparison_results/tables
    python3 neuro/resources.py --no-audit --runs neuro/dev/comparison --results neuro/dev/comparison_results --tables neuro/dev/comparison_results/tables

## How the adaptive threshold came about

The first design (`nm`, 25 December) let a neuron fire when its potential was within a window of the highest in the network and
beat the potential of every live synaptic neighbour. Its executions of known orderings were fast, but a learning network spent
as many time steps as under a winner-take-all: finding the highest potential and comparing potentials along the synapses are
both bit-serial and have to be repeated in every round, and a window narrow enough to keep the quality lets only a few neurons
fire at once. On 28 December the search for the highest potential was replaced by a threshold that remembers its level between
rounds, falls until somebody bids, and jumps up after every firing; and the comparison of potentials by a fixed priority. The
prototype, with a step of one synapse and a jump of 16, reached the scores of the first design within the spread between runs
(`exploration.csv`) in 8 to 12 times fewer time steps than the first design's own protocol; a threshold that jumps by less, or
falls back linearly, was worse in score or slower. Then the inputs were refined to quarters of a synapse, and the step was chosen
by the rule of ADDENDUM-N.md, section 3.5.
