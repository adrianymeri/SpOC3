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
    gbs               the thesis method (campaign/methods/gbsnn.py)
    gbs-*             its ablations: one component switched off or added
    ne1x, ne2x        NE-1 and NE-2 with the thesis method's readout (campaign/methods/readout.py):
                      a control that separates the readout from the network
    rgx               the learning control (same file): min-fill and min-degree with random priorities,
                      restarted, read by the thesis method's readout; nothing is learned
    <variant>@<k>     the same variant with seed k (seed 1 has no suffix)

Phases, in this order of priority. A phase advances in rounds: nobody gets
the next level of CPU time until every run of the phase has reached the
current one, so a complete table exists at every level.
    A  development     gbs, its ablations and the controls on the development set (1 and 2 h)
    B  test            the eight CPU methods, rgx and gbs on the 300 test instances (1, 2, 4, 8 h);
                       cuda_torso on the GPU (1, 2, 4 h)
    P  PACE            the eight CPU methods, rgx and gbs on the 33 PACE instances (1, 2, 4 h);
                       cuda_torso on the GPU (1, 2, 4 h)
    H  hard PACE       the eight CPU methods, rgx and gbs on the 58 hard PACE instances (1, 2, 4 h)
    C  ablations       the ablations on the subset (1, 2, 4 h)
    R  readout         NE-1 and NE-2 with the readout on the subset (1, 2, 4 h)
    D  seed 2          gbs, NE-1 and NE-2 with a second seed on the subset (1, 2, 4, 8 h)
    G  seeds 2 and 3   gbs alone on all 300 test instances (1 and 2 h)
    E  dev, longer     gbs on the development set up to the OLA campaign's levels
    K  references      not run by the supervisor: two PACE 2017 treewidth solvers on every test instance, 1 CPU-hour
                       each, on the cores that the phases above have freed (thesis300/pace_ref.py)
B, P, H, C, R, D and G touch the test set and wait for thesis300/state/TEST_UNLOCKED,
which thesis300/unlock_test.sh writes together with the commit that is then
frozen. While they wait, E runs.

Long runs: gbs on the three ESA instances, one core each, from the end of
phase A to the end of the campaign.
"""

from __future__ import annotations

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
import json as _json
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
PROPOSED = "gbs"
ABLATIONS = ["gbs-noextract", "gbs-noplastic", "gbs-nogrow", "gbs-nopolish", "gbs-linear", "gbs-trees",
             "gbs-nospike", "gbs-nofill", "gbs-local", "gbs-rest", "gbs-w8"]
# gbs-w8 is not a part of the method but a hardware constraint (8-bit synapses); it never changes the default
HARDWARE_VARIANTS = ["gbs-w8"]
# the readout given to the two strongest earlier methods (campaign/methods/readout.py): a control
READOUT_CONTROLS = ["ne1x", "ne2x"]
# the readout with no method behind it (same file): randomised min-fill and min-degree, restarted. What the thesis
# method gains over it is what its learning is worth, so it runs wherever the thesis method is compared (A, B, P, H)
LEARNING_CONTROL = "rgx"
SEEDS_EXTRA = [2, 3]
SEEDED = ["gbs", "ne1", "ne2"]
SEED_VARIANTS = [f"{m}@{s}" for m in SEEDED for s in SEEDS_EXTRA]
# further seeds of the thesis method alone, on the whole test set (phase G)
SEEDS_ALL = [2, 3]

VARIANT = {m: {"method": m, "params": {}, "seed": 1}
           for m in BASELINES_CPU + [PROPOSED] + READOUT_CONTROLS + [LEARNING_CONTROL]}
VARIANT.update({
    # no torso extraction: every ordering is read at its end only, as the score reads it
    "gbs-noextract": {"method": "gbs", "params": {"extract": False}, "seed": 1},
    # no plasticity arm (no node perturbation of the thresholds)
    "gbs-noplastic": {"method": "gbs", "params": {"plastic": False}, "seed": 1},
    # no growth arm (no set-space moves on the head)
    "gbs-nogrow": {"method": "gbs", "params": {"grow": False}, "seed": 1},
    # no local-search polishing of the archive's elites
    "gbs-nopolish": {"method": "gbs", "params": {"polish": False}, "seed": 1},
    # weight perturbation and the readout alone: no plasticity, no growth, no polishing
    "gbs-linear": {"method": "gbs", "params": {"plastic": False, "grow": False, "polish": False}, "seed": 1},
    # with gradient-boosted trees in the potential: the boosted arm and the tree step of the plasticity arm
    "gbs-trees": {"method": "gbs", "params": {"gbdt": True}, "seed": 1},
    # no spike-timing inputs (time of the first and of the last spike received)
    "gbs-nospike": {"method": "gbs", "params": {"mask": ["first spike time", "last spike time"]}, "seed": 1},
    # no fill inputs (fill bound, outside share)
    "gbs-nofill": {"method": "gbs", "params": {"mask": ["fill bound", "outside share"]}, "seed": 1},
    # strictly local inputs: only what a neuron can measure from its own spikes. Hidden are the twelve static inputs
    # (computed before the run: degree, core number, twin-class and clique size, eight spectral coordinates) and the
    # two live inputs that need those classes (twin share, clique quota); no input shows the target width then
    "gbs-local": {"method": "gbs", "params": {"mask": ["static", "twin share alive", "clique quota deficit"]}, "seed": 1},
    # with restarts: one more arm, rollouts of min-fill, min-degree and the incumbent network with fresh random
    # thresholds (the learning control's search inside the method; a rollout that beats a specialist becomes one)
    "gbs-rest": {"method": "gbs", "params": {"restart": True}, "seed": 1},
    # hardware precision: every rollout with the shared synaptic weights rounded to 8 bits (quantisation-aware search)
    "gbs-w8": {"method": "gbs", "params": {"quant_bits": 8}, "seed": 1},
})
for _m in SEEDED:
    for _s in SEEDS_EXTRA:
        VARIANT[f"{_m}@{_s}"] = {"method": _m, "params": {}, "seed": _s}
for _s in SEEDS_ALL:
    VARIANT[f"gbs@{_s}"] = {"method": "gbs", "params": {}, "seed": _s}
VARIANT[GPU_METHOD] = {"method": GPU_METHOD, "params": {}, "seed": 1, "gpu": True}

# Labels say what runs. Of the competitors' methods only cuda-torso (jakeforsey's) was published as code;
# the other two are re-runs built from what their authors described (PROTOCOL.md, section 3).
NAME = "SpikeTorso"                     # the thesis method; its key in the code is "gbs"
LABEL = {
    "fcmaes": "CMA-ES stand-in (fcmaes recipe)", "hri": "Team HRI (re-implemented)",
    "cuda_torso": "cuda-torso (jakeforsey), GPU", "hc": "Hill Climbing",
    "ea1": "EA-1 MEMETIC-PERM", "ea2": "EA-2 TORSO-QD", "nsga2": "EA-3 NSGA-II",
    "ne1": "NE-1 ANE", "ne2": "NE-2 AQD-NE", "gbs": NAME,
    "ne1x": "NE-1 + torso readout", "ne2x": "NE-2 + torso readout",
    "gbs-noextract": f"{NAME}, no torso extraction", "gbs-noplastic": f"{NAME}, no plasticity",
    "gbs-nogrow": f"{NAME}, no growth", "gbs-nopolish": f"{NAME}, no polishing",
    "gbs-linear": f"{NAME}, weight perturbation only", "gbs-trees": f"{NAME}, with boosted trees",
    "gbs-nospike": f"{NAME}, no spike timing", "gbs-nofill": f"{NAME}, no fill inputs",
    "gbs-local": f"{NAME}, strictly local inputs", "gbs-rest": f"{NAME}, with restarts",
    "gbs-w8": f"{NAME}, 8-bit weights",
    "rgx": "Restarted greedy + torso readout (control)",
}
for _m in SEEDED:
    for _s in SEEDS_EXTRA:
        LABEL[f"{_m}@{_s}"] = f"{LABEL[_m]}, seed {_s}"
for _s in SEEDS_ALL:
    LABEL[f"gbs@{_s}"] = f"{NAME}, seed {_s}"
# columns of the main table, in the sheet's order
TABLE_METHODS = ["fcmaes", "hri", "cuda_torso", "hc", "ea1", "ea2", "nsga2", "ne1", "ne2", "gbs"]

# ------------------------------------------------------------------- budgets
# Campaign end (server local time). Every run is stopped cleanly at this time.
END = os.environ.get("THESIS300_END", "2027-01-15T23:59:00")

LEVELS_H = [1, 2, 4, 8]                 # CPU-hours per run: the main table (phase B) and the seeds (phase D)
SHORT_LEVELS_H = [1, 2]                 # phase A (development check) and phase G (seeds on all 300)
SUBSET_LEVELS_H = [1, 2, 4]             # phases C and R (ablations and readout controls on the subset)
GPU_LEVELS_H = [1, 2, 4]                # GPU-hours per test instance
DEV_LONG_LEVELS_H = [12, 16, 20]        # phase E

UNLOCK = "TEST_UNLOCKED"                # file in state/ that opens the test set

PHASES = [
    {"name": "A", "title": "development set: the thesis method, its ablations and the controls",
     "keys": [(i, v) for i in DEV for v in [PROPOSED] + ABLATIONS + READOUT_CONTROLS + [LEARNING_CONTROL]],
     "levels_h": SHORT_LEVELS_H, "locked": False},
    {"name": "B", "title": "test set: every CPU method and the learning control on the 300 instances",
     "keys": [(i, v) for i in TEST_ORDER for v in BASELINES_CPU + [LEARNING_CONTROL, PROPOSED]], "levels_h": LEVELS_H, "locked": True},
    {"name": "P", "title": "PACE 2017 family: every CPU method and the learning control on the 33 instances",
     "keys": [(i, v) for i in PACE for v in BASELINES_CPU + [LEARNING_CONTROL, PROPOSED]], "levels_h": SUBSET_LEVELS_H, "locked": True},
    {"name": "H", "title": "hard PACE family: every CPU method and the learning control on the 58 instances",
     "keys": [(i, v) for i in HARD for v in BASELINES_CPU + [LEARNING_CONTROL, PROPOSED]], "levels_h": SUBSET_LEVELS_H, "locked": True},
    {"name": "C", "title": "test subset: ablations of the thesis method",
     "keys": [(i, v) for i in SUBSET_ORDER for v in ABLATIONS], "levels_h": SUBSET_LEVELS_H, "locked": True},
    {"name": "R", "title": "test subset: NE-1 and NE-2 with the torso readout",
     "keys": [(i, v) for i in SUBSET_ORDER for v in READOUT_CONTROLS], "levels_h": SUBSET_LEVELS_H, "locked": True},
    {"name": "D", "title": "test subset: seed 2 of the thesis method, NE-1 and NE-2",
     "keys": [(i, f"{m}@2") for i in SUBSET_ORDER for m in SEEDED], "levels_h": LEVELS_H, "locked": True},
    {"name": "G", "title": "test set: seeds 2 and 3 of the thesis method on all 300 instances",
     "keys": [(i, f"gbs@{k}") for i in TEST_ORDER for k in SEEDS_ALL], "levels_h": SHORT_LEVELS_H, "locked": True},
    {"name": "E", "title": "development set: the thesis method at the OLA campaign's longer levels",
     "keys": [(i, PROPOSED) for i in DEV_SYNTH], "levels_h": LEVELS_H + DEV_LONG_LEVELS_H, "locked": False},
]
# long runs: one core each from the end of phase A (their first 8 h are phase A's) to END
LONG_RUNS = [(i, PROPOSED) for i in OFFICIAL]
# locked like phase B; a GPU round visits the 300 first, then the PACE family. The hard PACE family has no GPU
# column: the GPU is already the campaign's longest chain. An instance listed in
# state/gpu_skip (one name per line) is left out, for a run the GPU cannot hold.
GPU_KEYS = [(i, GPU_METHOD) for i in TEST_ORDER + PACE]

# ------------------------------------------------------------------- layout
RESERVED_CORES = 1                # the supervisor, the aggregator, cuda-torso's host process
HEARTBEAT_STALE_S = 15 * 60
AGGREGATE_EVERY_S = 15 * 60
MAX_CRASHES_PER_HOUR = 6

PYTHON = os.environ.get("CAMPAIGN_PYTHON", sys.executable or "python3")
_gpu_venv = os.path.join(CAMPAIGN, "venv-gpu", "bin", "python")
GPU_PYTHON = os.environ.get("CAMPAIGN_GPU_PYTHON", _gpu_venv if os.path.exists(_gpu_venv) else "python3")
CUDA_TORSO_BACKEND = os.environ.get("CUDA_TORSO_BACKEND", "")

# ------------------------------------------------------------- test mode
# THESIS300_TEST=<dir> runs a miniature campaign in <dir> (tests/test_campaign300.sh):
# a few instances, levels of seconds, the same code paths. Its "test set" is made of
# development instances (data/): no test runs on the real test set, however short.
if os.environ.get("THESIS300_TEST"):
    _T = os.environ["THESIS300_TEST"]
    RUNS, RESULTS, STATE = (os.path.join(_T, x) for x in ("runs", "results", "state"))
    GPU_STATE = STATE
    _lv = [float(x) / 3600 for x in os.environ.get("THESIS300_TEST_LEVELS_S", "8,16").split(",")]
    _dev = os.environ.get("THESIS300_TEST_DEV", "small-graph,synth-1").split(",")
    _test = os.environ.get("THESIS300_TEST_TEST", "synth-2,synth-4").split(",")
    _pace = [x for x in os.environ.get("THESIS300_TEST_PACE", "synth-3").split(",") if x]
    _hard = [x for x in os.environ.get("THESIS300_TEST_HARD", "synth-8").split(",") if x]
    TEST_DIR = DATA
    PACE_DIR = DATA
    PACE = _pace
    HARD = _hard
    N_OF = {_i: N_VERTICES[FAMILY[_i]] for _i in _pace + _hard}
    _PACE_SET.clear()
    _TEST_SET.clear()
    _TEST_SET.update(_test + _pace + _hard)
    for _i in _pace:
        FAMILY[_i] = "pace"
    for _i in _hard:
        FAMILY[_i] = "hard"
    PACE_TREEWIDTH = {_i: None for _i in _pace}
    _base = os.environ.get("THESIS300_TEST_BASELINES", "hc,ne1").split(",")
    _abl = os.environ.get("THESIS300_TEST_ABLATIONS", "gbs-noextract").split(",")
    _ctl = [x for x in os.environ.get("THESIS300_TEST_CONTROLS", "ne1x").split(",") if x]
    LEVELS_H = _lv
    SHORT_LEVELS_H = _lv[:1]
    SUBSET_LEVELS_H = _lv[:1]
    GPU_LEVELS_H = _lv[:1]
    DEV_LONG_LEVELS_H = [_lv[-1] * 1.5]
    TABLE_METHODS = [m for m in TABLE_METHODS if m in _base + [PROPOSED] + ([GPU_METHOD] if os.environ.get("THESIS300_TEST_GPU") else [])]
    BASELINES_CPU = [m for m in BASELINES_CPU if m in _base]
    ABLATIONS = _abl
    READOUT_CONTROLS = _ctl
    SEED_VARIANTS = ["gbs@2"]
    SEEDS_ALL = [2, 3]
    OFFICIAL = [i for i in OFFICIAL if i in _dev]
    DEV_SYNTH = [i for i in DEV_SYNTH if i in _dev]
    DEV = OFFICIAL + DEV_SYNTH
    TEST = _test
    TEST_ORDER = _test
    SUBSET = _test[:1]
    SUBSET_ORDER = SUBSET
    INSTANCES = DEV + TEST + PACE + HARD
    _title = {ph["name"]: ph["title"] for ph in PHASES}
    PHASES = [
        {"name": "A", "title": _title["A"],
         "keys": [(i, v) for i in DEV for v in [PROPOSED] + ABLATIONS + READOUT_CONTROLS + [LEARNING_CONTROL]],
         "levels_h": SHORT_LEVELS_H, "locked": False},
        {"name": "B", "title": _title["B"], "keys": [(i, v) for i in TEST for v in BASELINES_CPU + [LEARNING_CONTROL, PROPOSED]],
         "levels_h": LEVELS_H, "locked": True},
        {"name": "P", "title": _title["P"], "keys": [(i, v) for i in PACE for v in BASELINES_CPU + [LEARNING_CONTROL, PROPOSED]],
         "levels_h": SUBSET_LEVELS_H, "locked": True},
        {"name": "H", "title": _title["H"], "keys": [(i, v) for i in HARD for v in BASELINES_CPU + [LEARNING_CONTROL, PROPOSED]],
         "levels_h": SUBSET_LEVELS_H, "locked": True},
        {"name": "C", "title": _title["C"], "keys": [(i, v) for i in SUBSET for v in ABLATIONS],
         "levels_h": SUBSET_LEVELS_H, "locked": True},
        {"name": "R", "title": _title["R"], "keys": [(i, v) for i in SUBSET for v in READOUT_CONTROLS],
         "levels_h": SUBSET_LEVELS_H, "locked": True},
        {"name": "D", "title": _title["D"], "keys": [(i, v) for i in SUBSET for v in SEED_VARIANTS],
         "levels_h": LEVELS_H, "locked": True},
        {"name": "G", "title": _title["G"], "keys": [(i, f"gbs@{k}") for i in TEST for k in SEEDS_ALL],
         "levels_h": SHORT_LEVELS_H, "locked": True},
        {"name": "E", "title": _title["E"], "keys": [(i, PROPOSED) for i in DEV_SYNTH],
         "levels_h": LEVELS_H + DEV_LONG_LEVELS_H, "locked": False},
    ]
    LONG_RUNS = [(i, PROPOSED) for i in OFFICIAL]
    GPU_KEYS = [(i, GPU_METHOD) for i in TEST + PACE] if os.environ.get("THESIS300_TEST_GPU") else []
    AGGREGATE_EVERY_S = 20
    HEARTBEAT_STALE_S = 120
    END = os.environ.get("THESIS300_END", "2099-01-01T00:00:00")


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


def budget_plan():
    """CPU-hours each phase needs in full (for the README and the status page)."""
    out = []
    for ph in PHASES:
        out.append((ph["name"], len(ph["keys"]), max(ph["levels_h"]), len(ph["keys"]) * max(ph["levels_h"])))
    return out
