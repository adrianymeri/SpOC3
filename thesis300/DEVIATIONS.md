# Deviations from the protocol

*Every departure from `PROTOCOL.md` is recorded here with its date and reason, and so is the choice of the default
configuration after phase A. Empty means: none.*

| Date | What | Why | Runs affected |
|---|---|---|---|
| 15 Nov 2026 (before any run on a test instance, before the unlock) | The method read by the protocol of 13 Nov was revised: torso extraction (the readout), one rollout per candidate of the linear network, the bandit's clock in work units, the search started from min-degree and min-fill, a growth arm; gradient-boosted trees are off in the default configuration and are the ablation `gbs-trees`. The ablation list, the controls `ne1x` / `ne2x` and `extract_control.py`, and the phases (A at 1 and 2 h; C and R at 1, 2, 4 h; G: five seeds of GBS on all 300 at 1 and 2 h) were changed accordingly. | Development runs of 14 and 15 Nov: the score reads an ordering only at its end, and reading its whole decomposition lifted every method; the linear network produced the same ordering at every target; boosted trees showed no measurable benefit on the development set (numbers in `METHOD.md` section 6). | none (nothing had run on the server) |

