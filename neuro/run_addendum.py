#!/usr/bin/env python3
"""
run_addendum.py -- run the addendum's experiments on one machine (the Mac), from start to end, resumable.

    python3 neuro/run_addendum.py --check                 # what would run, and whether the machine is ready
    python3 neuro/run_addendum.py --set dev               # the 33 development instances (no registration needed)
    python3 neuro/run_addendum.py                         # everything of ADDENDUM-N.md, in its order
    python3 neuro/run_addendum.py --jobs 6                # number of runs side by side (default: performance cores)
    python3 neuro/run_addendum.py --trial --only synth-1  # two minutes: does everything work on this machine?

What runs is fixed in ADDENDUM-N.md and in PLAN below; the command line only chooses a part of it. A run is one
variant on one instance with one seed, in neuro/runs/<instance>/<variant>[@seed]/; its budget is its own process's
CPU time. The levels are reached in rounds: every run reaches a level before any run goes on to the next, so a
complete table exists at every level, and the script can be stopped (Ctrl-C) and started again at any time: finished
levels are kept, an interrupted run continues from its checkpoint.

Test instances (S, M, L, the two PACE families) are run only after neuro/register.sh has recorded the commit of the
code, and only while the working tree is that commit.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

if sys.version_info < (3, 10):
    raise SystemExit(f"Python 3.10 or newer is needed (the repository's esa_eval.py uses it); this is "
                     f"{sys.version.split()[0]}. Start the driver with a newer one, e.g. python3.12 neuro/run_addendum.py")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "thesis300"))
sys.path.insert(0, os.path.join(REPO, "campaign"))

RUNS = os.path.join(HERE, "runs")
STATE = os.path.join(HERE, "state")
REGISTERED = os.path.join(STATE, "ADDENDUM_REGISTERED")

# ---------------------------------------------------------------------------- the plan (ADDENDUM-N.md, section 4)
LEVELS = [60, 180, 600]                     # CPU-seconds at which a run's submission is stored
VARIANTS = ["na", "na-seq", "spk", "rgxs"]  # neuro/run_n.py
SEEDS_EXTRA = [2, 3]                        # further seeds of na, on the subset
SUBSET_PER_FAMILY = 10                      # the first ten test instances of each synthetic family


def plan(which):
    """[(part, instance, variant, seed)] in the order of the addendum: development set, test set family by family in
    turn (S001, M001, L001, S002, ...), the two PACE families, then the extra seeds on the subset."""
    import config300 as C
    out = []
    if which in ("dev", "all"):
        out += [("dev", i, v, 1) for i in C.DEV for v in VARIANTS]
    if which in ("test", "all"):
        out += [("test", i, v, 1) for i in C.TEST_ORDER for v in VARIANTS]
    if which in ("pace", "all"):
        out += [("pace", i, v, 1) for i in C.PACE for v in VARIANTS]
    if which in ("hard", "all"):
        out += [("hard", i, v, 1) for i in C.HARD for v in VARIANTS]
    if which in ("seeds", "all"):
        sub = [f"{C.LETTER[f]}{k:03d}" for k in range(1, SUBSET_PER_FAMILY + 1) for f in C.FAMILIES]
        out += [("seeds", i, "na", s) for i in sub for s in SEEDS_EXTRA]
    return out


def run_dir(inst, variant, seed):
    return os.path.join(RUNS, inst, variant if seed == 1 else f"{variant}@{seed}")


def level_file(inst, variant, seed, lv):
    return os.path.join(run_dir(inst, variant, seed), "levels", f"L{int(lv)}s.json")


def performance_cores():
    """Physical performance cores (macOS: the fast cores of an Apple chip; Linux: physical cores)."""
    if platform.system() == "Darwin":
        for key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
            try:
                return max(1, int(subprocess.check_output(["sysctl", "-n", key], stderr=subprocess.DEVNULL)))
            except (subprocess.CalledProcessError, ValueError, OSError):
                pass
    try:
        out = subprocess.check_output(["lscpu", "-p=CORE,SOCKET"], stderr=subprocess.DEVNULL).decode()
        return max(1, len({line for line in out.splitlines() if line and not line.startswith("#")}))
    except (subprocess.CalledProcessError, OSError):
        return max(1, (os.cpu_count() or 2) // 2)


def git(*args):
    try:
        return subprocess.check_output(["git", "-C", REPO, *args], stderr=subprocess.DEVNULL).decode().strip()
    except (subprocess.CalledProcessError, OSError):
        return ""


def registration():
    """The registered commit, or None. The working tree must be exactly that commit (tracked files)."""
    if not os.path.exists(REGISTERED):
        return None, "neuro/register.sh has not been run"
    doc = json.load(open(REGISTERED))
    head = git("rev-parse", "HEAD")
    if head != doc.get("commit"):
        return None, f"the checked-out commit {head[:12]} is not the registered one {doc.get('commit', '')[:12]}"
    # the code and the protocol; texts, tables and results (thesis/, paper/, neuro/results, neuro/dev) may change
    if git("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)thesis", ":(exclude)paper",
           ":(exclude)neuro/results", ":(exclude)neuro/dev"):
        return None, "tracked code differs from the registered commit (git status)"
    return doc, ""


def prepare(instances, log):
    """Libraries, instance files, structure caches. Returns the path of every instance."""
    import config300 as C
    subprocess.run(["bash", os.path.join(HERE, "build.sh")], check=True, stdout=log, stderr=log)
    need_test = any(C.is_test(i) and i not in C.PACE and i not in C.HARD for i in instances)
    need_pace = any(i in C.PACE or i in C.HARD for i in instances)
    if need_test:
        r = subprocess.run([sys.executable, os.path.join(REPO, "thesis300", "generate300.py"), "--check"],
                           stdout=log, stderr=log)
        if r.returncode != 0:
            print("building the 300 test instances (a few minutes; checked against thesis300/instances300.json) ...",
                  flush=True)
            r = subprocess.run([sys.executable, os.path.join(REPO, "thesis300", "generate300.py"), "--jobs", "4"],
                               stdout=log, stderr=log)
            if r.returncode != 0:
                raise SystemExit("the test instances do not match the manifest (neuro/state/driver.log). Unpack "
                                 "data300.tar.xz in the repository instead; see thesis300/README.md")
    if need_pace:
        r = subprocess.run([sys.executable, os.path.join(REPO, "thesis300", "pace300.py")], stdout=log, stderr=log)
        if r.returncode != 0:
            raise SystemExit("the PACE instances do not match their manifests (neuro/state/driver.log)")
    import torso_engine as te
    import structure
    paths = {}
    for k, inst in enumerate(sorted(set(instances))):
        p = C.instance_path(inst)
        if not os.path.exists(p):
            raise SystemExit(f"{p} is missing")
        paths[inst] = p
        structure.load(te.Engine(p))                 # cached once, before any run reads it
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="all", choices=["dev", "test", "pace", "hard", "seeds", "all"])
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="print the plan and the state; start nothing")
    ap.add_argument("--only", nargs="+", default=[], metavar="INSTANCE", help="a few instances (trials)")
    ap.add_argument("--trial", action="store_true",
                    help="a trial of the machinery, not part of the addendum: levels of 5 and 10 CPU-seconds on "
                         "development instances, written to neuro/trial_runs/")
    a = ap.parse_args()
    global RUNS, LEVELS
    if a.trial:
        RUNS, LEVELS = os.path.join(HERE, "trial_runs"), [5, 10]
        a.set = "dev"
    os.makedirs(STATE, exist_ok=True)
    os.makedirs(RUNS, exist_ok=True)
    import config300 as C
    todo = plan(a.set)
    if a.only:
        todo = [t for t in todo if t[1] in a.only]
    jobs = a.jobs or performance_cores()
    reg, why = registration()
    locked = [t for t in todo if C.is_test(t[1])]
    done = sum(os.path.exists(level_file(i, v, s, LEVELS[-1])) for _, i, v, s in todo)
    hours = sum(LEVELS[-1] for _, i, v, s in todo if not os.path.exists(level_file(i, v, s, LEVELS[-1]))) / 3600
    print(f"plan: {len(todo)} runs ({len(locked)} on test instances), {done} complete; about {hours:.0f} CPU-hours "
          f"left, {hours / jobs:.1f} hours on {jobs} cores", flush=True)
    print(f"registration: {'commit ' + reg['commit'][:12] + ' of ' + reg['date'] if reg else 'none (' + why + ')'}",
          flush=True)
    if locked and reg is None:
        print("test instances are skipped until the addendum is registered: commit the code, then neuro/register.sh",
              flush=True)
        todo = [t for t in todo if not C.is_test(t[1])]
    if a.check or not todo:
        return 0
    log = open(os.path.join(STATE, "driver.log"), "a")
    log.write(f"\n=== {time.strftime('%F %T')} start: {len(todo)} runs, {jobs} jobs, set {a.set}\n")
    log.flush()
    paths = prepare([t[1] for t in todo], log)
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        env[v] = "1"

    failed = set()
    stop = threading.Event()
    children = set()
    lock = threading.Lock()

    def on_signal(signum, frame):                                 # Ctrl-C or kill: every run writes a checkpoint
        stop.set()
        with lock:
            for ch in list(children):
                try:
                    ch.send_signal(signal.SIGTERM)
                except OSError:
                    pass

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    def one(job):
        lv, (part, inst, variant, seed) = job
        if stop.is_set() or (inst, variant, seed) in failed or os.path.exists(level_file(inst, variant, seed, lv)):
            return None
        if C.is_test(inst) and registration()[0] is None:        # the tree changed while we were running
            return (job, "not registered")
        cmd = [sys.executable, os.path.join(HERE, "run_n.py"), "--variant", variant, "--instance", paths[inst],
               "--run-dir", run_dir(inst, variant, seed), "--seed", str(seed), "--until-budget", str(lv),
               "--levels", ",".join(str(x) for x in LEVELS if x <= lv), "--quiet"]
        out = b""
        for attempt in range(2):                                  # an interrupted run continues from its checkpoint
            if stop.is_set():
                return None
            ch = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  start_new_session=True)
            with lock:
                children.add(ch)
            out = ch.communicate()[0]
            with lock:
                children.discard(ch)
            if ch.returncode == 0 and os.path.exists(level_file(inst, variant, seed, lv)):
                return None
        if stop.is_set():
            return None
        failed.add((inst, variant, seed))
        log.write(f"{time.strftime('%F %T')} FAILED {variant} on {inst} seed {seed} at {lv}s:\n"
                  f"{out.decode(errors='replace')[-2000:]}\n")
        log.flush()
        return (job, "failed")

    t0 = time.time()
    for lv in LEVELS:
        batch = [(lv, t) for t in todo if not os.path.exists(level_file(t[1], t[2], t[3], lv))]
        if not batch or stop.is_set():
            continue
        print(f"level {lv} CPU-s: {len(batch)} runs", flush=True)
        n_done = 0
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for res in pool.map(one, batch):
                n_done += 1
                if stop.is_set():
                    continue
                if res is not None:
                    print(f"  {res[1]}: {res[0][1][2]} on {res[0][1][1]} (see neuro/state/driver.log)", flush=True)
                if n_done % max(1, len(batch) // 20) == 0 or n_done == len(batch):
                    print(f"  {n_done}/{len(batch)} at {lv}s, {(time.time() - t0) / 3600:.2f} h since start",
                          flush=True)
    if stop.is_set():
        print("\nstopped; every run wrote a checkpoint. Start again with the same command to continue", flush=True)
        return 130
    log.write(f"=== {time.strftime('%F %T')} end; {len(failed)} runs failed\n")
    nxt = "The trial is complete; neuro/trial_runs/ can be removed" if a.trial else "Next: python3 neuro/analyze_n.py"
    print(f"done: {len(todo) - len(failed)} runs complete, {len(failed)} failed. {nxt}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
