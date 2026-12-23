"""
config300.py -- what the thesis campaign runs, where, and for how long.

Edit here, nowhere else. The supervisor re-reads this file when it starts.
The protocol behind every number in this file is thesis300/PROTOCOL.md.

Instances
    development set   the 3 ESA instances and synth-1..30 (data/): every design
                      decision of the method was taken on these
    test set          S001..S100, M001..M100, L001..L100 (data300/, built and
                      checked by generate300.py against instances300.json)
    subset            the first 30 test instances of each family: ablations
                      and repeated seeds run on these 90
    PACE family       33 treewidth instances of PACE 2017 (n >= 500, treewidth
                      <= 500; thesis300/pace300.py, instances_pace.json): graphs
                      that none of the generators made, locked like the test set
    hard PACE family  58 graphs of the heuristic track of PACE 2017 (500 to 3750
                      vertices, min-degree width <= 500; instances_pace_h.json):
                      SAT, planning and probabilistic-inference graphs whose
                      treewidth nobody has published, locked like the test set

Variants (a run is one variant on one instance, in runs/<instance>/<variant>)
    the eight CPU methods of the OLA 2027 campaign, unchanged
    cuda_torso        Spacekangaroos' method on the GPU, unchanged
    gbs, gbs-...      the candidate configurations of the thesis method and the parts
                      switched off or added, on the development set (phase A); the picked
                      candidate's runs go on there as phase E and the long runs
    spk               SpikeTorso as it is frozen for the test set: the candidate that
                      select300.py picks from phase A by the rule of PROTOCOL.md,
                      section 8, and writes to state/selection.json
    spk-...           its ablations: one part switched off, on or replaced
    rgx, rgxs         the learning control (campaign/methods/readout.py): min-fill and
                      min-degree with random priorities, restarted, read by the thesis
                      method's readout without (rgx) or with (rgxs) stars of parts;
                      nothing is learned. The better one on the development set is the
                      control of the test phases
    ne1x, ne2x, ne1xs, ne2xs   NE-1 and NE-2 with that readout (same file)
    fc, tamaki        two PACE 2017 treewidth solvers (pace_ref.py)
    <variant>@<k>     the same variant with seed k (seed 1 has no suffix)

Phases, in this order of priority. A phase advances in rounds: nobody gets
the next level of CPU time until every run of the phase has reached the
current one, so a complete table exists at every level. Cores that a round
leaves idle at its end take runs of the phases behind it.
    A  development     the candidates, the controls and the parts on the development set (1 and 2 h)
    B  test            the eight CPU methods, the control and spk on the 300 test instances (1, 2, 4 h);
                       cuda_torso on the GPU (1, 2, 4 h)
    P  PACE            the same on the 33 PACE instances (1, 2, 4 h); cuda_torso on the GPU after the 300
    H  hard PACE       the eight CPU methods, the control and spk on the 58 hard PACE instances (1, 2, 4 h)
    C  ablations       the ablations on the subset (1, 2, 4 h)
    R  readout         NE-1 and NE-2 with the readout on the subset (1, 2, 4 h)
    D  seed 2          spk, NE-1 and NE-2 with a second seed on the subset (1, 2, 4 h)
    G  seeds 2 and 3   spk alone on all 300 test instances (1 and 2 h)
    K  references      two PACE 2017 treewidth solvers on every test instance (1 CPU-hour each)
    B8 test, 8 h       phase B's runs continued to 8 h
    D8 seed 2, 8 h     phase D's runs continued to 8 h
    E  dev, longer     the picked candidate on synth-1..30 at the OLA campaign's levels (up to 20 h)
Everything a table of the thesis needs is in A to K; B8, D8 and E come last because the primary
outcome is read at 4 h. A picks the configuration and opens the test set by itself (select300.py,
unlock_test.sh; PROTOCOL.md, section 8): from the start of phase A no human decision is left.

Long runs: the picked candidate on the three ESA instances, one core each, from the selection to the end.
"""

from __future__ import annotations

import json as _json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CAMPAIGN = os.path.join(REPO, "campaign")
DATA = os.path.join(REPO, "data")
DATA300 = os.path.join(REPO, "data300")
DATA_PACE = os.path.join(REPO, "data_pace")
RUNS = os.path.join(HERE, "runs")
RESULTS = os.path.join(HERE, "results")
STATE = os.path.join(HERE, "state")
REFERENCE = os.path.join(HERE, "ref")       # the treewidth solvers of phase K (install_ref.sh)
# the GPU setup (campaign/gpu/setup.sh) keeps its settings with the OLA campaign's files
GPU_STATE = os.path.join(CAMPAIGN, "state")

# ---------------------------------------------------------------- instances
OFFICIAL = ["small-graph", "medium-graph", "large-graph"]
_DEV_FAMILY = {}
for _i in (1, 2, 3, 8, 9, 10, 11, 12, 13, 14):
    _DEV_FAMILY[f"synth-{_i}"] = "small"
for _i in (4, 5, 15, 16, 17, 18, 19, 20, 21, 22):
    _DEV_FAMILY[f"synth-{_i}"] = "medium"
for _i in (6, 7, 23, 24, 25, 26, 27, 28, 29, 30):
    _DEV_FAMILY[f"synth-{_i}"] = "large"
DEV_SYNTH = [f"synth-{i}" for i in range(1, 31)]
DEV = OFFICIAL + DEV_SYNTH

FAMILIES = ["small", "medium", "large"]
LETTER = {"small": "S", "medium": "M", "large": "L"}
PER_FAMILY = 100
SUBSET_PER_FAMILY = 30
TEST = [f"{LETTER[f]}{k:03d}" for f in FAMILIES for k in range(1, PER_FAMILY + 1)]
SUBSET = [f"{LETTER[f]}{k:03d}" for f in FAMILIES for k in range(1, SUBSET_PER_FAMILY + 1)]
# the order in which a round visits the test instances: S001, M001, L001, S002, ... so that a
# round cut short by the end of the campaign has covered the three families equally
TEST_ORDER = [f"{LETTER[f]}{k:03d}" for k in range(1, PER_FAMILY + 1) for f in FAMILIES]
SUBSET_ORDER = [f"{LETTER[f]}{k:03d}" for k in range(1, SUBSET_PER_FAMILY + 1) for f in FAMILIES]

FAMILY = {"small-graph": "small", "medium-graph": "medium", "large-graph": "large", **_DEV_FAMILY}
for _f in FAMILIES:
    for _k in range(1, PER_FAMILY + 1):
        FAMILY[f"{LETTER[_f]}{_k:03d}"] = _f
N_VERTICES = {"small": 1357, "medium": 1399, "large": 2426}

# the out-of-family test family (thesis300/pace300.py): frozen in instances_pace.json, built into data_pace/
_PACE_DOC = _json.load(open(os.path.join(HERE, "instances_pace.json")))
PACE = [r["name"] for r in _PACE_DOC["instances"]]
PACE_TREEWIDTH = {r["name"]: r["treewidth"] for r in _PACE_DOC["instances"]}
for _i in PACE:
    FAMILY[_i] = "pace"
# the heuristic track of PACE 2017: harder graphs of real origin, no published treewidth (same script, same folder)
_HARD_DOC = _json.load(open(os.path.join(HERE, "instances_pace_h.json")))
HARD = [r["name"] for r in _HARD_DOC["instances"]]
for _i in HARD:
    FAMILY[_i] = "hard"
N_OF = {r["name"]: r["n"] for r in _PACE_DOC["instances"] + _HARD_DOC["instances"]}
INSTANCES = DEV + TEST + PACE + HARD


def is_test(name):
    return name in _TEST_SET


def n_vertices(name):
    return N_OF.get(name) or N_VERTICES.get(FAMILY.get(name))


_TEST_SET = set(TEST) | set(PACE) | set(HARD)
_PACE_SET = set(PACE) | set(HARD)


TEST_DIR = DATA300
PACE_DIR = DATA_PACE


def instance_path(name):
    if name in _PACE_SET:
        return os.path.join(PACE_DIR, name + ".gr")
    return os.path.join(TEST_DIR if name in _TEST_SET else DATA, name + ".gr")


# ------------------------------------------------------------------ variants
# sheet order of the competitors and of the earlier methods of this work
BASELINES_CPU = ["fcmaes", "hri", "hc", "ea1", "ea2", "nsga2", "ne1", "ne2"]
GPU_METHOD = "cuda_torso"
PROPOSED = "spk"                        # SpikeTorso as frozen for the test set (its parameters: state/selection.json)

# strictly local inputs: only what a neuron can measure from its own spikes. Hidden are the twelve static inputs
# (computed before the run: degree, core number, twin-class and clique size, eight spectral coordinates) and the
# two live inputs that need those classes (twin share, clique quota); no input shows the target width then
LOCAL = ["static", "twin share alive", "clique quota deficit"]
# the candidate configurations, simplest first: phase A runs them, select300.py picks one
CANDIDATES = {
    # the configuration of 21 November 2026
    "gbs": {},
    # with two parts more: the readout also reads stars of parts (METHOD.md, Proposition 6), at the archive's widths,
    # and one more arm restarts min-fill, min-degree and the incumbent network with fresh random thresholds (the
    # learning control's search inside the method; a rollout that beats a specialist becomes one)
    "gbs-star-rest": {"star": True, "restart": True},
    # the same, strictly local: a neuron sees only what it can measure from its own spikes (eight inputs), nothing
    # is computed from the whole graph beforehand, and the network makes its own first orderings
    "gbs-star-rest-local": {"star": True, "restart": True, "mask": LOCAL, "start": "network"},
}
# the learning control: the readout with no method behind it (campaign/methods/readout.py): randomised min-fill and
# min-degree, restarted. What the thesis method gains over it is what its learning is worth, so it runs wherever the
# thesis method is compared (A, B, P, H). With and without stars; the better one on the development set is used
CONTROLS = {"rgx": {}, "rgxs": {"star": True}}
# parts of the configuration of 21 November switched off or added, on the development set (run on 22 December 2026;
# gbs-local on 23 December): reported, not candidates
DEV_PARTS = {
    "gbs-noextract": {"extract": False},
    "gbs-noplastic": {"plastic": False},
    "gbs-nogrow": {"grow": False},
    "gbs-nopolish": {"polish": False},
    "gbs-linear": {"plastic": False, "grow": False, "polish": False},
    "gbs-trees": {"gbdt": True},
    "gbs-nospike": {"mask": ["first spike time", "last spike time"]},
    "gbs-nofill": {"mask": ["fill bound", "outside share"]},
    "gbs-local": {"mask": LOCAL},
    "gbs-w8": {"quant_bits": 8},
}
DEV_READOUT = ["ne1x", "ne2x"]
SEEDED = ["ne1", "ne2"]                 # with the thesis method: the methods that get a second seed on the subset
SEEDS_EXTRA = [2]
SEEDS_ALL = [2, 3]                      # further seeds of the thesis method alone, on the whole test set (phase G)
REFERENCES = ["fc", "tamaki"]           # phase K: two treewidth solvers of PACE 2017, no method of this study


def toggles(p):
    """The ablations of a configuration with parameters p: {name: parameters changed}. Each changes one part."""
    mask = list(p.get("mask", []))
    out = {
        # every ordering is read at its end only, as the score reads it
        "noextract": {"extract": False, "star": False},
        # stars of parts in the readout
        ("nostar" if p.get("star") else "star"): {"star": not p.get("star", False)},
        # the restarts' arm
        ("norest" if p.get("restart") else "rest"): {"restart": not p.get("restart", False)},
        # no plasticity arm (no node perturbation of the thresholds)
        "noplastic": {"plastic": False},
        # no growth arm (no set-space moves on the head)
        "nogrow": {"grow": False},
        # no local-search polishing of the archive's elites
        "nopolish": {"polish": False},
        # weight perturbation and the readout alone: no plasticity, growth, polishing or restarts
        "linear": {"plastic": False, "grow": False, "polish": False, "restart": False},
        # with gradient-boosted trees in the potential
        "trees": {"gbdt": True},
        # no spike-timing inputs (time of the first and of the last spike received)
        "nospike": {"mask": mask + ["first spike time", "last spike time"]},
        # no fill inputs (fill bound, outside share)
        "nofill": {"mask": mask + ["fill bound", "outside share"]},
        # the inputs: strictly local ones, or all 22 with the structure-aware start if the configuration is strictly local
        ("allinputs" if mask else "local"): {"mask": [], "start": "portfolio"} if mask else {"mask": LOCAL, "start": "network"},
        # hardware precision: the shared synaptic weights rounded to 8 bits in every rollout; a constraint, not a part
        "w8": {"quant_bits": 8},
    }
    return {f"{PROPOSED}-{k}": v for k, v in out.items()}


# Labels say what runs. Of the competitors' methods only cuda-torso (jakeforsey's) was published as code;
# the other two are re-runs built from what their authors described (PROTOCOL.md, section 3).
NAME = "SpikeTorso"                     # the thesis method; its class in the code is methods/gbsnn.py
PART_LABEL = {
    "noextract": "no torso extraction", "nostar": "single parts only", "star": "with stars", "norest": "no restarts",
    "rest": "with restarts", "noplastic": "no plasticity", "nogrow": "no growth", "nopolish": "no polishing",
    "linear": "weight perturbation only", "trees": "with boosted trees", "nospike": "no spike timing",
    "nofill": "no fill inputs", "local": "strictly local inputs", "allinputs": "all inputs", "w8": "8-bit weights",
    "star-rest": "with stars and restarts", "star-rest-local": "with stars and restarts, strictly local inputs",
}
LABEL = {
    "fcmaes": "CMA-ES stand-in (fcmaes recipe)", "hri": "Team HRI (re-implemented)",
    "cuda_torso": "cuda-torso (jakeforsey), GPU", "hc": "Hill Climbing",
    "ea1": "EA-1 MEMETIC-PERM", "ea2": "EA-2 TORSO-QD", "nsga2": "EA-3 NSGA-II",
    "ne1": "NE-1 ANE", "ne2": "NE-2 AQD-NE", "spk": NAME, "gbs": f"{NAME} (21 November)",
    "ne1x": "NE-1 + torso readout", "ne2x": "NE-2 + torso readout",
    "ne1xs": "NE-1 + torso readout with stars", "ne2xs": "NE-2 + torso readout with stars",
    "rgx": "Restarted greedy + torso readout (control)",
    "rgxs": "Restarted greedy + torso readout with stars (control)",
    "fc": "FlowCutter (PACE 2017)", "tamaki": "Tamaki et al. (PACE 2017)",
}
for _v in list(CANDIDATES) + list(DEV_PARTS):
    if _v != "gbs":
        LABEL[_v] = f"{LABEL['gbs']}, {PART_LABEL[_v[4:]]}"

# ------------------------------------------------------------------- budgets
# Campaign end (server local time). Every run is stopped cleanly at this time.
END = os.environ.get("THESIS300_END", "2027-02-28T23:59:00")

LEVELS_H = [1, 2, 4, 8]                 # CPU-hours per run: every level of the main table and of the seeds
MAIN_LEVELS_H = [1, 2, 4]               # the levels every test phase reaches before any run goes on to 8 h
LAST_LEVELS_H = [8]                     # phases B8 and D8
SHORT_LEVELS_H = [1, 2]                 # phase A (development) and phase G (seeds on all 300)
SUBSET_LEVELS_H = [1, 2, 4]             # phases P, H, C and R
GPU_LEVELS_H = [1, 2, 4]                # GPU-hours per test instance
DEV_LONG_LEVELS_H = [12, 16, 20]        # phase E, after LEVELS_H
REFERENCE_H = 1                         # phase K
SELECT_LEVEL_H = 2                      # the level at which select300.py compares the candidates

UNLOCK = "TEST_UNLOCKED"                # file in state/ that opens the test set
SELECTION = "selection.json"            # file in state/ with the configuration picked from phase A

# ------------------------------------------------------------------- layout
RESERVED_CORES = 1                # the supervisor, the aggregator, cuda-torso's host process
HEARTBEAT_STALE_S = 20 * 60       # a run (or a treewidth solver) that writes no heartbeat for this long is restarted
AGGREGATE_EVERY_S = 15 * 60
BACKUP_EVERY_S = 24 * 3600        # a copy of the small result files (backup300.sh)
MIN_FREE_GB = 3.0                 # below this no new slice starts
WARN_FREE_GB = 10.0               # below this STATUS.txt shows an alert

PYTHON = os.environ.get("CAMPAIGN_PYTHON", sys.executable or "python3")
_gpu_venv = os.path.join(CAMPAIGN, "venv-gpu", "bin", "python")
GPU_PYTHON = os.environ.get("CAMPAIGN_GPU_PYTHON", _gpu_venv if os.path.exists(_gpu_venv) else "python3")
CUDA_TORSO_BACKEND = os.environ.get("CUDA_TORSO_BACKEND", "")

# ------------------------------------------------------------- test mode
# THESIS300_TEST=<dir> runs a miniature campaign in <dir> (tests/test_campaign300.sh):
# a few instances, levels of seconds, the same code paths. Its "test set" is made of
# development instances (data/): no test runs on the real test set, however short.
TEST_MODE = bool(os.environ.get("THESIS300_TEST"))
GPU_ON = True
if TEST_MODE:
    def _env(name, default):
        return [x for x in os.environ.get("THESIS300_TEST_" + name, default).split(",") if x]
    _T = os.environ["THESIS300_TEST"]
    RUNS, RESULTS, STATE = (os.path.join(_T, x) for x in ("runs", "results", "state"))
    GPU_STATE = STATE
    REFERENCE = os.environ.get("THESIS300_TEST_REF", REFERENCE)
    TEST_DIR = PACE_DIR = DATA
    _lv = [float(x) / 3600 for x in _env("LEVELS_S", "8,16,24")]
    LEVELS_H = _lv
    MAIN_LEVELS_H, LAST_LEVELS_H = _lv[:-1], _lv[-1:]
    SHORT_LEVELS_H = SUBSET_LEVELS_H = GPU_LEVELS_H = _lv[:1]
    DEV_LONG_LEVELS_H = [_lv[-1] * 1.5]
    REFERENCE_H = SELECT_LEVEL_H = _lv[0]
    OFFICIAL = [i for i in OFFICIAL if i in _env("DEV", "small-graph,synth-1")]
    DEV_SYNTH = [i for i in DEV_SYNTH if i in _env("DEV", "small-graph,synth-1")]
    DEV = OFFICIAL + DEV_SYNTH
    TEST = TEST_ORDER = _env("TEST", "synth-2,synth-4")
    SUBSET = SUBSET_ORDER = TEST[:1]
    PACE, HARD = _env("PACE", "synth-3"), _env("HARD", "synth-8")
    N_OF = {_i: N_VERTICES[FAMILY[_i]] for _i in PACE + HARD}
    PACE_TREEWIDTH = {_i: None for _i in PACE}
    _PACE_SET.clear()
    _TEST_SET.clear()
    _TEST_SET.update(TEST + PACE + HARD)
    FAMILY.update({_i: "pace" for _i in PACE})
    FAMILY.update({_i: "hard" for _i in HARD})
    INSTANCES = DEV + TEST + PACE + HARD
    BASELINES_CPU = [m for m in BASELINES_CPU if m in _env("BASELINES", "hc,ne1")]
    SEEDED = [m for m in SEEDED if m in BASELINES_CPU]
    CANDIDATES = {k: v for k, v in CANDIDATES.items() if k in _env("CANDIDATES", "gbs,gbs-star-rest")}
    DEV_PARTS = {k: v for k, v in DEV_PARTS.items() if k in _env("PARTS", "gbs-noextract")}
    DEV_READOUT = [k for k in DEV_READOUT if k in _env("READOUT", "ne1x")]
    GPU_ON = bool(os.environ.get("THESIS300_TEST_GPU"))
    AGGREGATE_EVERY_S = 20
    BACKUP_EVERY_S = 60
    HEARTBEAT_STALE_S = int(os.environ.get("THESIS300_TEST_STALE_S", "120"))
    END = os.environ.get("THESIS300_END", "2099-01-01T00:00:00")

# ------------------------------------------------------------- the selection
# state/selection.json, written once by select300.py when phase A is complete: the frozen configuration
# (selection["params"]) and the learning control of the test phases (selection["control"]). Until it exists
# the configuration below is a placeholder and no phase that needs it runs.
try:
    with open(os.path.join(STATE, SELECTION)) as _f:
        SELECTED = _json.load(_f)
except (OSError, ValueError):
    SELECTED = None
SPK = dict(SELECTED["params"]) if SELECTED else dict(CANDIDATES.get("gbs-star-rest", {}))
# on the development set the frozen configuration keeps its candidate's name: phase A's runs of it go on in phase E
# and as the long runs (same parameters, same seed as spk)
DEV_PROPOSED = SELECTED["candidate"] if SELECTED else list(CANDIDATES)[-1]
LEARNING_CONTROL = SELECTED["control"] if SELECTED else "rgxs"
READOUT_CONTROLS = [m + ("xs" if CONTROLS[LEARNING_CONTROL].get("star") else "x") for m in ("ne1", "ne2")
                    if not TEST_MODE or m + "x" in DEV_READOUT]
_TOGGLES = toggles(SPK)
if TEST_MODE:
    _TOGGLES = {k: v for k, v in _TOGGLES.items() if k in _env("ABLATIONS", "spk-noextract,spk-nostar")}
ABLATIONS = list(_TOGGLES)
# spk-w8 is not a part of the method but a hardware constraint (8-bit synapses)
HARDWARE_VARIANTS = [f"{PROPOSED}-w8"]

VARIANT = {m: {"method": m, "params": {}, "seed": 1} for m in BASELINES_CPU + ["ne1x", "ne2x"]}
VARIANT.update({f"{m}xs": {"method": f"{m}x", "params": {"star": True}, "seed": 1} for m in ("ne1", "ne2")})
VARIANT.update({k: {"method": "gbs", "params": dict(p), "seed": 1} for k, p in {**CANDIDATES, **DEV_PARTS}.items()})
VARIANT.update({k: {"method": "rgx", "params": dict(p), "seed": 1} for k, p in CONTROLS.items()})
VARIANT[PROPOSED] = {"method": "gbs", "params": dict(SPK), "seed": 1}
VARIANT.update({k: {"method": "gbs", "params": {**SPK, **p}, "seed": 1} for k, p in _TOGGLES.items()})
for _s in sorted(set(SEEDS_EXTRA + SEEDS_ALL)):
    VARIANT[f"{PROPOSED}@{_s}"] = {"method": "gbs", "params": dict(SPK), "seed": _s}
for _m in SEEDED:
    for _s in SEEDS_EXTRA:
        VARIANT[f"{_m}@{_s}"] = {"method": _m, "params": {}, "seed": _s}
VARIANT[GPU_METHOD] = {"method": GPU_METHOD, "params": {}, "seed": 1, "gpu": True}
VARIANT.update({k: {"method": k, "params": {}, "seed": 1, "ref": True} for k in REFERENCES})
for _v in ABLATIONS:
    LABEL[_v] = f"{NAME}, {PART_LABEL[_v[len(PROPOSED) + 1:]]}"
for _v in VARIANT:
    if "@" in _v:
        LABEL[_v] = f"{LABEL[_v.split('@')[0]]}, seed {_v.split('@')[1]}"
SEED_VARIANTS = [f"{m}@{s}" for m in [PROPOSED] + SEEDED for s in SEEDS_EXTRA]
# columns of the main table, in the sheet's order
TABLE_METHODS = [m for m in ["fcmaes", "hri", "cuda_torso", "hc", "ea1", "ea2", "nsga2", "ne1", "ne2", "spk"]
                 if m in BASELINES_CPU or m == PROPOSED or (m == GPU_METHOD and GPU_ON)]

# ------------------------------------------------------------------- phases
# what a phase waits for: nothing, the selection (its configuration is then known) or the unlock (the test set)
FREE, NEEDS_SELECTION, NEEDS_UNLOCK = "free", "selection", "unlock"
_MAIN = BASELINES_CPU + [LEARNING_CONTROL, PROPOSED]
PHASE_A = list(CANDIDATES) + list(CONTROLS) + list(DEV_PARTS) + DEV_READOUT


def references_ready():
    """The solvers of phase K that install_ref.sh has built."""
    ok = []
    if os.path.exists(os.path.join(REFERENCE, "flow_cutter_pace17")):
        ok.append("fc")
    if os.path.exists(os.path.join(REFERENCE, "tamaki", "tw", "heuristic", "MainDecomposer.class")):
        ok.append("tamaki")
    return ok


PHASES = [
    {"name": "A", "title": "development set: candidates, controls and parts",
     "keys": [(i, v) for v in PHASE_A for i in DEV], "levels_h": SHORT_LEVELS_H, "needs": FREE},
    {"name": "B", "title": "test set: every CPU method, the control and SpikeTorso on the 300 instances",
     "keys": [(i, v) for i in TEST_ORDER for v in _MAIN], "levels_h": MAIN_LEVELS_H, "needs": NEEDS_UNLOCK},
    {"name": "P", "title": "PACE 2017 family: the same on the 33 instances",
     "keys": [(i, v) for i in PACE for v in _MAIN], "levels_h": SUBSET_LEVELS_H, "needs": NEEDS_UNLOCK},
    {"name": "H", "title": "hard PACE family: the same on the 58 instances",
     "keys": [(i, v) for i in HARD for v in _MAIN], "levels_h": SUBSET_LEVELS_H, "needs": NEEDS_UNLOCK},
    {"name": "C", "title": "test subset: ablations of SpikeTorso",
     "keys": [(i, v) for i in SUBSET_ORDER for v in ABLATIONS], "levels_h": SUBSET_LEVELS_H, "needs": NEEDS_UNLOCK},
    {"name": "R", "title": "test subset: NE-1 and NE-2 with the torso readout",
     "keys": [(i, v) for i in SUBSET_ORDER for v in READOUT_CONTROLS], "levels_h": SUBSET_LEVELS_H, "needs": NEEDS_UNLOCK},
    {"name": "D", "title": "test subset: seed 2 of SpikeTorso, NE-1 and NE-2",
     "keys": [(i, v) for i in SUBSET_ORDER for v in SEED_VARIANTS], "levels_h": MAIN_LEVELS_H, "needs": NEEDS_UNLOCK},
    {"name": "G", "title": "test set: seeds 2 and 3 of SpikeTorso on all 300 instances",
     "keys": [(i, f"{PROPOSED}@{k}") for i in TEST_ORDER for k in SEEDS_ALL], "levels_h": SHORT_LEVELS_H, "needs": NEEDS_UNLOCK},
    {"name": "K", "title": "all test instances: two treewidth solvers of PACE 2017",
     "keys": [(i, v) for i in TEST_ORDER + PACE + HARD for v in references_ready()], "levels_h": [REFERENCE_H],
     "needs": NEEDS_UNLOCK},
    {"name": "B8", "title": "test set: phase B's runs continued to 8 h",
     "keys": [(i, v) for i in TEST_ORDER for v in _MAIN], "levels_h": LAST_LEVELS_H, "needs": NEEDS_UNLOCK},
    {"name": "D8", "title": "test subset: phase D's runs continued to 8 h",
     "keys": [(i, v) for i in SUBSET_ORDER for v in SEED_VARIANTS], "levels_h": LAST_LEVELS_H, "needs": NEEDS_UNLOCK},
    {"name": "E", "title": "development set: SpikeTorso at the OLA campaign's levels",
     "keys": [(i, DEV_PROPOSED) for i in DEV_SYNTH], "levels_h": LEVELS_H + DEV_LONG_LEVELS_H, "needs": NEEDS_SELECTION},
]
# long runs: one core each from the selection to END
LONG_RUNS = [(i, DEV_PROPOSED) for i in OFFICIAL]
# locked like phase B. The GPU finishes the 300 at every level before it turns to the PACE family. The hard PACE
# family has no GPU column: the GPU is already the campaign's longest chain. An instance listed in
# state/gpu_skip (one name per line) is left out, for a run the GPU cannot hold.
GPU_PHASES = [{"keys": [(i, GPU_METHOD) for i in TEST_ORDER], "levels_h": GPU_LEVELS_H},
              {"keys": [(i, GPU_METHOD) for i in PACE], "levels_h": GPU_LEVELS_H}] if GPU_ON else []
GPU_KEYS = [k for ph in GPU_PHASES for k in ph["keys"]]
# single jobs, one core each, resumable, run once: name, command, what they wait for
JOBS = [
    {"name": "zeroshot", "title": "phase Z: the frozen networks on every test instance", "needs": NEEDS_UNLOCK,
     "cmd": [PYTHON, os.path.join(HERE, "zeroshot300.py"), "--all", "--out", os.path.join(RESULTS, "zeroshot")]},
    {"name": "ceilings", "title": "certified ceilings of every test instance", "needs": NEEDS_UNLOCK,
     "cmd": [PYTHON, os.path.join(HERE, "ceilings300.py"), "--all"]},
]


def run_dir(instance, variant):
    return os.path.join(RUNS, instance, variant)


def all_keys():
    """Every (instance, variant) the campaign can run, without repeats, in a stable order."""
    seen, out = set(), []
    for ph in PHASES:
        for k in ph["keys"]:
            if k not in seen:
                seen.add(k)
                out.append(k)
    for k in list(LONG_RUNS) + list(GPU_KEYS):
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


_levels_cache = {}


def levels_of(instance, variant):
    """Every level (hours) at which a run of this variant on this instance stops, over all phases."""
    if not _levels_cache:
        for ph in PHASES + GPU_PHASES:
            for k in ph["keys"]:
                _levels_cache.setdefault(k, set()).update(ph["levels_h"])
    return sorted(_levels_cache.get((instance, variant), ()))


def budget_plan():
    """(phase, runs, CPU-hours per run it adds, CPU-hours in all) for the README and the status page."""
    out, have = [], {}
    for ph in PHASES:
        tot = 0.0
        for k in ph["keys"]:
            top = max(ph["levels_h"])
            tot += max(0.0, top - have.get(k, 0.0))
            have[k] = max(top, have.get(k, 0.0))
        out.append((ph["name"], len(ph["keys"]), max(ph["levels_h"]), tot))
    return out
