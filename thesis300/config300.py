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

Variants (a run is one variant on one instance, in runs/<instance>/<variant>)
    the eight CPU methods of the OLA 2027 campaign, unchanged
    cuda_torso        Spacekangaroos' method on the GPU, unchanged
    gbs               the thesis method (campaign/methods/gbsnn.py)
    gbs-*             its ablations: one component switched off or replaced
    <variant>@<k>     the same variant with seed k (seed 1 has no suffix)

Phases, in this order of priority. A phase advances in rounds: nobody gets
the next level of CPU time until every run of the phase has reached the
current one, so a complete table exists at every level.
    A  development     gbs and its ablations on the development set
    B  test            the eight CPU methods and gbs on the 300 test instances;
                       cuda_torso on the GPU
    C  ablations       the ablations on the subset
    D  seed 2          gbs, NE-1 and NE-2 with a second seed on the subset
    E  dev, longer     gbs on the development set up to the OLA campaign's levels
    F  seed 3          a third seed on the subset, if time remains
B, C, D and F touch the test set and wait for thesis300/state/TEST_UNLOCKED,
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
INSTANCES = DEV + TEST


def is_test(name):
    return name in _TEST_SET


_TEST_SET = set(TEST)


TEST_DIR = DATA300


def instance_path(name):
    return os.path.join(TEST_DIR if name in _TEST_SET else DATA, name + ".gr")


# ------------------------------------------------------------------ variants
# sheet order of the competitors and of the earlier methods of this work
BASELINES_CPU = ["fcmaes", "hri", "hc", "ea1", "ea2", "nsga2", "ne1", "ne2"]
GPU_METHOD = "cuda_torso"
PROPOSED = "gbs"
ABLATIONS = ["gbs-notrees", "gbs-noplastic", "gbs-linear", "gbs-nopolish", "gbs-randtrees", "gbs-xgboost",
             "gbs-nospike", "gbs-nofill"]
SEEDS_EXTRA = [2, 3]
SEEDED = ["gbs", "ne1", "ne2"]
SEED_VARIANTS = [f"{m}@{s}" for m in SEEDED for s in SEEDS_EXTRA]

VARIANT = {m: {"method": m, "params": {}, "seed": 1} for m in BASELINES_CPU + [PROPOSED]}
VARIANT.update({
    # no trees anywhere: neither the boosted arm nor the tree step of the plasticity arm
    "gbs-notrees": {"method": "gbs", "params": {"gbdt": False}, "seed": 1},
    # no plasticity arm (no node perturbation: neither thresholds nor functional-gradient trees)
    "gbs-noplastic": {"method": "gbs", "params": {"plastic": False}, "seed": 1},
    # the linear network alone: evolution strategy and polishing, no trees, no plasticity
    "gbs-linear": {"method": "gbs", "params": {"gbdt": False, "plastic": False}, "seed": 1},
    # trees whose splits are drawn at random instead of chosen by the boosting learner
    "gbs-randtrees": {"method": "gbs", "params": {"learner": "random"}, "seed": 1},
    # XGBoost instead of LightGBM as the tree learner
    "gbs-xgboost": {"method": "gbs", "params": {"learner": "xgboost"}, "seed": 1},
    # no local-search polishing of the archive's elites
    "gbs-nopolish": {"method": "gbs", "params": {"polish": False}, "seed": 1},
    # no spike-timing inputs (time of the first and of the last spike received)
    "gbs-nospike": {"method": "gbs", "params": {"mask": ["first spike time", "last spike time"]}, "seed": 1},
    # no fill inputs (fill bound, outside share)
    "gbs-nofill": {"method": "gbs", "params": {"mask": ["fill bound", "outside share"]}, "seed": 1},
})
for _m in SEEDED:
    for _s in SEEDS_EXTRA:
        VARIANT[f"{_m}@{_s}"] = {"method": _m, "params": {}, "seed": _s}
VARIANT[GPU_METHOD] = {"method": GPU_METHOD, "params": {}, "seed": 1, "gpu": True}

LABEL = {
    "fcmaes": "fcmaes", "hri": "Team HRI", "cuda_torso": "Spacekangaroos", "hc": "Hill Climbing",
    "ea1": "EA-1 MEMETIC-PERM", "ea2": "EA-2 TORSO-QD", "nsga2": "EA-3 NSGA-II",
    "ne1": "NE-1 ANE", "ne2": "NE-2 AQD-NE", "gbs": "GBS",
    "gbs-notrees": "GBS, no trees", "gbs-noplastic": "GBS, no plasticity", "gbs-linear": "GBS, linear only",
    "gbs-randtrees": "GBS, random splits", "gbs-xgboost": "GBS, XGBoost",
    "gbs-nopolish": "GBS, no polishing", "gbs-nospike": "GBS, no spike timing", "gbs-nofill": "GBS, no fill inputs",
}
for _m in SEEDED:
    for _s in SEEDS_EXTRA:
        LABEL[f"{_m}@{_s}"] = f"{LABEL[_m]}, seed {_s}"
# columns of the main table, in the sheet's order
TABLE_METHODS = ["fcmaes", "hri", "cuda_torso", "hc", "ea1", "ea2", "nsga2", "ne1", "ne2", "gbs"]

# ------------------------------------------------------------------- budgets
# Campaign end (server local time). Every run is stopped cleanly at this time.
END = os.environ.get("THESIS300_END", "2027-01-15T23:59:00")

LEVELS_H = [1, 2, 4, 8]                 # CPU-hours per run, phases A to D
GPU_LEVELS_H = [1, 2, 4]                # GPU-hours per test instance
DEV_LONG_LEVELS_H = [12, 16, 20]        # phase E

UNLOCK = "TEST_UNLOCKED"                # file in state/ that opens the test set

PHASES = [
    {"name": "A", "title": "development set: GBS and its ablations",
     "keys": [(i, v) for i in DEV for v in [PROPOSED] + ABLATIONS], "levels_h": LEVELS_H, "locked": False},
    {"name": "B", "title": "test set: every CPU method on the 300 instances",
     "keys": [(i, v) for i in TEST_ORDER for v in BASELINES_CPU + [PROPOSED]], "levels_h": LEVELS_H, "locked": True},
    {"name": "C", "title": "test subset: ablations of GBS",
     "keys": [(i, v) for i in SUBSET_ORDER for v in ABLATIONS], "levels_h": LEVELS_H, "locked": True},
    {"name": "D", "title": "test subset: seed 2 of GBS, NE-1 and NE-2",
     "keys": [(i, f"{m}@2") for i in SUBSET_ORDER for m in SEEDED], "levels_h": LEVELS_H, "locked": True},
    {"name": "E", "title": "development set: GBS at the OLA campaign's longer levels",
     "keys": [(i, PROPOSED) for i in DEV_SYNTH], "levels_h": LEVELS_H + DEV_LONG_LEVELS_H, "locked": False},
    {"name": "F", "title": "test subset: seed 3 of GBS, NE-1 and NE-2 (if time remains)",
     "keys": [(i, f"{m}@3") for i in SUBSET_ORDER for m in SEEDED], "levels_h": LEVELS_H, "locked": True},
]
# long runs: one core each from the end of phase A (their first 8 h are phase A's) to END
LONG_RUNS = [(i, PROPOSED) for i in OFFICIAL]
GPU_KEYS = [(i, GPU_METHOD) for i in TEST_ORDER]     # locked like phase B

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
    TEST_DIR = DATA
    _TEST_SET.clear()
    _TEST_SET.update(_test)
    _base = os.environ.get("THESIS300_TEST_BASELINES", "hc,ne1").split(",")
    _abl = os.environ.get("THESIS300_TEST_ABLATIONS", "gbs-notrees").split(",")
    LEVELS_H = _lv
    GPU_LEVELS_H = _lv[:1]
    DEV_LONG_LEVELS_H = [_lv[-1] * 1.5]
    TABLE_METHODS = [m for m in TABLE_METHODS if m in _base + [PROPOSED] + ([GPU_METHOD] if os.environ.get("THESIS300_TEST_GPU") else [])]
    BASELINES_CPU = [m for m in BASELINES_CPU if m in _base]
    ABLATIONS = _abl
    SEED_VARIANTS = ["gbs@2"]
    OFFICIAL = [i for i in OFFICIAL if i in _dev]
    DEV_SYNTH = [i for i in DEV_SYNTH if i in _dev]
    DEV = OFFICIAL + DEV_SYNTH
    TEST = _test
    TEST_ORDER = _test
    SUBSET = _test[:1]
    SUBSET_ORDER = SUBSET
    INSTANCES = DEV + TEST
    PHASES = [
        {"name": "A", "title": PHASES[0]["title"], "keys": [(i, v) for i in DEV for v in [PROPOSED] + ABLATIONS],
         "levels_h": LEVELS_H, "locked": False},
        {"name": "B", "title": PHASES[1]["title"], "keys": [(i, v) for i in TEST for v in BASELINES_CPU + [PROPOSED]],
         "levels_h": LEVELS_H, "locked": True},
        {"name": "C", "title": PHASES[2]["title"], "keys": [(i, v) for i in SUBSET for v in ABLATIONS],
         "levels_h": LEVELS_H, "locked": True},
        {"name": "D", "title": PHASES[3]["title"], "keys": [(i, v) for i in SUBSET for v in SEED_VARIANTS],
         "levels_h": LEVELS_H, "locked": True},
        {"name": "E", "title": PHASES[4]["title"], "keys": [(i, PROPOSED) for i in DEV_SYNTH],
         "levels_h": LEVELS_H + DEV_LONG_LEVELS_H, "locked": False},
        {"name": "F", "title": PHASES[5]["title"], "keys": [], "levels_h": LEVELS_H, "locked": True},
    ]
    LONG_RUNS = [(i, PROPOSED) for i in OFFICIAL]
    GPU_KEYS = [(i, GPU_METHOD) for i in TEST] if os.environ.get("THESIS300_TEST_GPU") else []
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
