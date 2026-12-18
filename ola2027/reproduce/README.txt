OLA 2027 paper (Ymeri, Sylejmani): every number and table in the paper is computed from the data in this folder.

From this folder (Python 3.8 or later with SciPy):
  mkdir -p tex
  python3 analyze.py                           # campaign numbers -> data/numbers.json (sign tests overall and per
                                               #   family, Friedman test with Nemenyi's critical difference)
  python3 maketables.py                        # Table 1 -> tex/tab_official.tex (also tex/tab_synth.tex, not used)
  python3 study/study_analysis.py study/data   # seed study and ablation -> study/study_numbers.json, Table 2 ->
                                               #   tex/tab_study.tex
  python3 pace/make_pace.py                    # PACE 2017 heuristics: checks and merges -> pace/pace_numbers.json
  pdftotext <the paper's PDF> tex/main.txt
  python3 checknums.py                         # recomputes every number the paper quotes and looks it up in tex/main.txt

Campaign (snapshot ola2027-20261119-2328; runs from 17 Oct to 15 Nov 2026; ESA leaderboard read 13 Oct 2026,
unchanged 8 Dec 2026):
  data/summary.csv           per run: final score, CPU-hours, evaluations, endpoint width
  data/anytime_official.csv  best score over time, official instances (the time-course claims of Sect. 6.1)
  data/*-graph.txt           the (width, t) points of every final submission on ESA's instances (from-scratch scorer)
  data/bounds.txt            treewidth lower bound L and the 20-point bound per instance
  data/esa_leaderboard.csv   ESA SpOC-3 leaderboard (14/10/10 entries)
  data/fill_final2.json      final values of the OLA2027 and OLA2027 data tabs (as written on 22 Nov 2026)

Seed study (campaign/study on branch ola2027-evolutionary; run on the campaign server, 9-13 Dec 2026; snapshot
ola2027-20261213-0158): ESA's three instances, seeds 11-15 (the campaign ran seed 1). The eight CPU methods with their
campaign parameters and two ablations of NE-1 (ne1-degree: decode_mode 2, only the current degree and its excess over
the target live; ne1-static: decode_mode 1, all live inputs frozen, i.e. a fixed vertex order) ran in rounds of 1, 4
and 16 CPU-hours per run, one run per physical core; cuda-torso ran in rounds of 1 and 4 GPU-hours.
  study/data/study/runs/<instance>/<config>_s<seed>/done_<seconds>
                             each run's status at the end of each round: score, the (width, t) points of its
                             submission, CPU time (study_analysis.py recomputes every score from the points)
  study/esa_check.txt        the 165 final submissions scored with ESA's published evaluation code: all match

PACE 2017 treewidth heuristics (run 13 Dec 2026; Sect. 6.4): the first two of the PACE 2017 heuristic treewidth track,
the solver of Tamaki et al. (github.com/TCS-Meiji/PACE2017-TrackA, branch heuristic, commit ae259fc, seed 42) and
FlowCutter (github.com/kit-algo/flow-cutter-pace17, commit 7f94541, seed 1), one hour each (58.4-58.8 CPU-minutes) on
one core of a 2.3 GHz Xeon (pace/run1h.sh: SIGTERM at the limit, after which each solver prints its best decomposition).
  pace/runs/<solver>_<instance>.td     final tree decomposition (PACE format) with the solver's progress lines
  pace/runs/<solver>_<instance>.start  start time; .done: exit code, end time, CPU time (bash `times`)
  pace/graphs/                         ESA's small and medium instance files (byte-identical to ESA's easy.gr, medium.gr)
  python3 pace/make_pace.py            validates each decomposition, reads an elimination ordering off it, computes
                                       its staircase and merges it into the final submissions -> pace/pace_numbers.json
  pace/esa_check.txt                   ESA's code on the four orderings and on the merged small-graph submissions
                                       (esa_check_pace.py, merge_submissions.py; the merges need the campaign's decision
                                       vectors, released with the code)
