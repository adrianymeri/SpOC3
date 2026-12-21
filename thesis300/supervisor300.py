#!/usr/bin/env python3
"""
supervisor300.py -- keeps the thesis campaign going until the end date or STOP.

Started at boot by cron (thesis300/start300.sh, installed by
thesis300/install300.sh) and re-started by a 5-minute keepalive entry if it
ever dies. Only one copy runs (state/supervisor.lock). It is the OLA 2027
campaign's supervisor (campaign/supervisor.py) with phases instead of one
fixed layout; the run launcher, the checkpoints and the methods are that
campaign's, unchanged.

Layout (one run per physical core, the hyper-thread sibling left idle):
    core 0          the supervisor, the aggregator; cuda-torso's host process
                    on the core's second thread
    3 cores         the long runs of the thesis method on the ESA instances, from the end of
                    phase A to the end of the campaign
    the rest        the phases of config300.PHASES, in rounds: a run is started
                    with --until-budget = the current level and nobody gets
                    the next level until every run of the phase has reached
                    this one, so a complete table exists at every level
    the GPU         cuda-torso on the test instances, one at a time, in rounds

The phase that runs is the first one, in the order of config300.PHASES, that
is open and not finished. Phases that touch the test set are closed until
state/TEST_UNLOCKED exists (thesis300/unlock_test.sh): nothing is run on a
test instance before the method is frozen.

Every 10 s it restarts dead runs from their checkpoints, kills runs whose
heartbeat is older than 15 minutes, fills free cores and the GPU, and every
15 minutes runs the aggregator (results/). A run that crashes more than 6
times in an hour is parked for an hour and flagged in STATUS.txt; the rounds
do not wait for parked runs.

Stop: create thesis300/state/STOP (thesis300/stop300.sh does), or reach
config300.END. All runs get SIGTERM, write a final checkpoint, and the
aggregator runs once more.
"""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import config300 as C  # noqa: E402
import aggregate300 as A  # noqa: E402

EPS = 5.0   # seconds of budget counted as "level reached"


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def physical_cores():
    """[sorted logical CPUs of each physical core] in a stable order."""
    fake = int(os.environ.get("CAMPAIGN_FAKE_CORES", "0"))
    if fake:                                   # tests: pretend, map onto the real CPUs
        real = sorted(os.sched_getaffinity(0))
        return [[real[i % len(real)]] for i in range(fake)]
    cores = {}
    base = "/sys/devices/system/cpu"
    allowed = os.sched_getaffinity(0)
    for name in os.listdir(base):
        if not name.startswith("cpu") or not name[3:].isdigit():
            continue
        cpu = int(name[3:])
        if cpu not in allowed:
            continue
        try:
            pkg = int(open(f"{base}/{name}/topology/physical_package_id").read())
            core = int(open(f"{base}/{name}/topology/core_id").read())
        except OSError:
            pkg, core = 0, cpu
        cores.setdefault((pkg, core), []).append(cpu)
    return [sorted(v) for k, v in sorted(cores.items())]


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def next_level(b, levels):
    for i, L in enumerate(levels):
        if b < L - EPS:
            return i, L
    return len(levels), None


class Child:
    def __init__(self, key, proc, cpu, until):
        self.key = key
        self.proc = proc
        self.cpu = cpu
        self.until = until
        self.started = time.time()


class Supervisor:
    def __init__(self, dry=False):
        os.makedirs(C.STATE, exist_ok=True)
        os.makedirs(C.RUNS, exist_ok=True)
        self.dry = dry
        self.lockf = open(os.path.join(C.STATE, "supervisor.lock"), "a+")
        try:
            fcntl.flock(self.lockf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print("supervisor already running")
            sys.exit(0)
        self.lockf.seek(0)
        self.lockf.truncate()
        self.lockf.write(str(os.getpid()))
        self.lockf.flush()
        self.logf = open(os.path.join(C.STATE, "supervisor.log"), "a")
        cores = physical_cores()
        if len(cores) < C.RESERVED_CORES + 2:
            raise SystemExit(f"only {len(cores)} physical cores visible")
        sys_core = cores[0]
        self.sys_cpu = sys_core[0]
        self.gpu_cpu = sys_core[1] if len(sys_core) > 1 else sys_core[0]
        self.run_cpus = [c[0] for c in cores[C.RESERVED_CORES:]]
        n_long = min(len(C.LONG_RUNS), max(0, len(self.run_cpus) - 1))
        if n_long < len(C.LONG_RUNS):
            self.log(f"WARNING: only {len(self.run_cpus)} run cores; {len(C.LONG_RUNS) - n_long} long runs dropped")
        # the long runs take the first run cores once phase A is complete
        self.long_cpu = {k: self.run_cpus[j] for j, k in enumerate(C.LONG_RUNS[:n_long])}
        self.children = {}            # key -> Child
        self.crashes = {}             # key -> [timestamps]
        self.parked = {}              # key -> until epoch
        self.gpu_child = None
        self.agg = None
        self.last_agg = 0.0
        self.stop_requested = False
        self.end_epoch = time.mktime(time.strptime(C.END, "%Y-%m-%dT%H:%M:%S"))
        self._budget_cache = {}       # key -> (status mtime, budget)
        self._frozen = (0.0, True, "")  # (checked at, code is the frozen commit, why not)
        self._done_phase = set()      # phases found complete (they stay complete)
        signal.signal(signal.SIGTERM, self._sig)
        signal.signal(signal.SIGINT, self._sig)
        try:
            os.sched_setaffinity(0, {self.sys_cpu})
        except OSError:
            pass
        self.log(f"supervisor up, pid {os.getpid()}, {len(cores)} physical cores, system cpu {self.sys_cpu}, "
                 f"gpu host cpu {self.gpu_cpu}, {len(self.run_cpus)} run cores ({len(self.long_cpu)} for the long runs "
                 f"after phase A), {sum(len(p['keys']) for p in C.PHASES)} phase runs, end {C.END}")

    def _sig(self, *a):
        self.stop_requested = True

    def log(self, msg):
        self.logf.write(f"{now()} {msg}\n")
        self.logf.flush()

    # ----------------------------------------------------------- helpers
    def budget(self, key):
        """CPU seconds a run has used, from its status.json (cached on the file's mtime)."""
        path = os.path.join(C.run_dir(*key), "status.json")
        try:
            mt = os.path.getmtime(path)
        except OSError:
            return 0.0
        c = self._budget_cache.get(key)
        if c is not None and c[0] == mt:
            return c[1]
        st = read_json(path, None)
        if st is None:                       # being replaced: use the previous reading
            return c[1] if c is not None else 0.0
        b = float(st.get("budget_s", 0.0))
        self._budget_cache[key] = (mt, b)
        return b

    def unlocked(self):
        return os.path.exists(os.path.join(C.STATE, C.UNLOCK))

    def frozen_ok(self):
        """True while the code is the commit recorded when the test set was unlocked (checked
        every 5 minutes). Test-set runs are not started otherwise; running slices finish."""
        t = time.time()
        if t - self._frozen[0] < 300:
            return self._frozen[1]
        u = read_json(os.path.join(C.STATE, C.UNLOCK), None)
        ok, why = True, ""
        if u and u.get("commit"):
            try:
                head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.REPO, capture_output=True,
                                      text=True, timeout=30).stdout.strip()
                dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=C.REPO,
                                       capture_output=True, text=True, timeout=120).stdout.strip()
                if head and head != u["commit"]:
                    ok, why = False, f"HEAD is {head[:12]}, the frozen commit is {u['commit'][:12]}"
                elif dirty and not u.get("dirty"):
                    ok, why = False, "tracked files differ from the frozen commit"
            except (OSError, subprocess.SubprocessError):
                pass                            # git not available: nothing to compare
        if ok != self._frozen[1]:
            self.log("code is the frozen commit again: test-set runs resume" if ok
                     else f"TEST SET PAUSED: {why}")
        self._frozen = (t, ok, why)
        return ok

    def orphans(self):
        """Stop runs left behind by a previous supervisor (they hold run locks)."""
        pids = []
        for inst, v in C.all_keys():
            lf = os.path.join(C.run_dir(inst, v), "lock")
            if not os.path.exists(lf):
                continue
            with open(lf, "a+") as f:
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                except OSError:
                    try:
                        f.seek(0)
                        pid = int(f.read().strip() or 0)
                        if pid:
                            os.kill(pid, signal.SIGTERM)
                            pids.append(pid)
                    except (ValueError, ProcessLookupError, PermissionError):
                        pass
        found = len(pids)
        deadline = time.time() + 180
        while pids and time.time() < deadline:
            pids = [p for p in pids if self._alive(p)]
            time.sleep(1)
        for p in pids:
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if found:
            self.log(f"stopped {found} orphan runs (they checkpointed and will be restarted)")

    @staticmethod
    def _alive(pid):
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def command(self, key, until):
        inst, variant = key
        v = C.VARIANT[variant]
        rd = C.run_dir(inst, variant)
        if v.get("gpu"):
            cmd = [C.GPU_PYTHON, os.path.join(C.CAMPAIGN, "gpu", "cuda_torso.py"), "--instance",
                   C.instance_path(inst), "--run-dir", rd, "--seed", str(v["seed"])]
            bf = os.path.join(C.GPU_STATE, "cuda_backend")
            backend = C.CUDA_TORSO_BACKEND or (open(bf).read().strip() if os.path.exists(bf) else "nvcc")
            cmd += ["--backend", backend]
        else:
            cmd = [C.PYTHON, os.path.join(C.CAMPAIGN, "run_method.py"), "--method", v["method"], "--instance",
                   C.instance_path(inst), "--run-dir", rd, "--seed", str(v["seed"]), "--quiet"]
            for k, val in sorted(v["params"].items()):
                cmd += ["--param", f"{k}={json.dumps(val)}"]
        if until is not None:
            cmd += ["--until-budget", f"{until:.0f}"]
        return cmd

    def archive(self, key):
        """Store the submission of a run that stopped at a level (aggregate300.archive_level)."""
        try:
            h = A.archive_level(key)
            if h is not None:
                self.log(f"level {h:g} h of {key[0]}/{key[1]} stored")
        except Exception as ex:             # never let bookkeeping stop the campaign
            self.log(f"could not store the level submission of {key[0]}/{key[1]}: {ex!r}")

    def archive_all(self):
        """Store every level submission not stored yet (after a restart, and when everything stops)."""
        for key in C.all_keys():
            if key not in self.children and (self.gpu_child is None or self.gpu_child.key != key):
                self.archive(key)

    def start(self, key, cpu, until=None):
        inst, variant = key
        rd = C.run_dir(inst, variant)
        os.makedirs(rd, exist_ok=True)
        self.archive(key)                   # a level reached under a supervisor that died before storing it
        cmd = self.command(key, until)
        if self.dry:
            cmd = [C.PYTHON, "-c", "import time; time.sleep(1)"]
        out = open(os.path.join(rd, "stdout.txt"), "a")
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

        def pin():
            try:
                os.sched_setaffinity(0, {cpu})
            except OSError:
                pass
            os.setsid()
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, preexec_fn=pin, env=env, cwd=C.REPO)
        out.close()
        ch = Child(key, proc, cpu, until)
        self.log(f"start {inst}/{variant} on cpu {cpu}" + (f" until {until / 3600:.2f} h" if until else ""))
        return ch

    def crashed(self, key, code):
        t = time.time()
        lst = [x for x in self.crashes.get(key, []) if t - x < 3600] + [t]
        self.crashes[key] = lst
        self.log(f"run {key[0]}/{key[1]} exited with code {code} ({len(lst)} in the last hour)")
        if len(lst) > C.MAX_CRASHES_PER_HOUR:
            self.parked[key] = t + 3600
            self.log(f"PARKED {key[0]}/{key[1]} for an hour after repeated crashes")

    def is_parked(self, key):
        u = self.parked.get(key)
        if u is None:
            return False
        if time.time() >= u:
            del self.parked[key]
            return False
        return True

    def reap(self, ch):
        """Returns True if the child has finished (and handles its exit)."""
        code = ch.proc.poll()
        if code is None:
            hb = os.path.join(C.run_dir(*ch.key), "heartbeat")
            age = time.time() - (os.path.getmtime(hb) if os.path.exists(hb) else ch.started)
            if time.time() - ch.started > C.HEARTBEAT_STALE_S and age > C.HEARTBEAT_STALE_S:
                self.log(f"run {ch.key[0]}/{ch.key[1]} silent for {age / 60:.0f} min: restarting")
                self.terminate([ch])
                self.crashed(ch.key, "stale")
                return True
            return False
        if code not in (0, 3):
            self.crashed(ch.key, code)
        return True

    def terminate(self, chs, timeout=180):
        for ch in chs:
            try:
                os.killpg(ch.proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        deadline = time.time() + timeout
        for ch in chs:
            while ch.proc.poll() is None and time.time() < deadline:
                time.sleep(0.5)
            if ch.proc.poll() is None:
                try:
                    os.killpg(ch.proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                ch.proc.wait()

    # ------------------------------------------------------------- phases
    def phase_state(self, ph):
        """(round index or None when complete, runs eligible to start now, runs at the last level)."""
        levels = [h * 3600 for h in ph["levels_h"]]
        info = []
        done = 0
        for k in ph["keys"]:
            b = self.budget(k)
            i, L = next_level(b, levels)
            if L is None:
                done += 1
            info.append((k, b, i, L))
        active = [x for x in info if not self.is_parked(x[0]) and x[3] is not None]
        if not active:
            # complete when nothing is left; a phase with only parked runs left waits for them
            return (None if done == len(info) else -1), [], done
        r = min(x[2] for x in active)
        eligible = [x for x in active if x[2] == r and x[0] not in self.children]
        return r, eligible, done

    def phase_done(self, name):
        return name in self._done_phase

    def current(self):
        """The phase to run now: (phase, round, eligible) or (None, None, [])."""
        open_now = self.unlocked() and self.frozen_ok()
        waiting = None
        for ph in C.PHASES:
            if ph["name"] in self._done_phase:
                continue
            if ph["locked"] and not open_now:
                waiting = waiting or ph["name"]
                continue
            r, eligible, done = self.phase_state(ph)
            if r is None:
                self._done_phase.add(ph["name"])
                self.log(f"phase {ph['name']} complete ({ph['title']})")
                continue
            return ph, r, eligible
        return None, None, []

    def gpu_next(self):
        if not C.GPU_KEYS or not self.unlocked() or not self.frozen_ok() or os.path.exists(os.path.join(C.GPU_STATE, "NO_GPU")) \
                or os.path.exists(os.path.join(C.STATE, "NO_GPU")):
            return None, None
        levels = [h * 3600 for h in C.GPU_LEVELS_H]
        info = []
        skip = set()
        try:                                # state/gpu_skip: instances the GPU run is to leave out
            with open(os.path.join(C.STATE, "gpu_skip")) as f:
                skip = {x.strip() for x in f if x.strip()}
        except OSError:
            pass
        for k in C.GPU_KEYS:
            if k[0] in skip:
                continue
            b = self.budget(k)
            i, L = next_level(b, levels)
            info.append((k, b, i, L))
        active = [x for x in info if not self.is_parked(x[0]) and x[3] is not None]
        if not active:
            return None, None
        r = min(x[2] for x in active)
        return r, [x for x in active if x[2] == r][0]

    # --------------------------------------------------------------- loop
    def aggregate(self, final=False):
        if self.agg is not None and self.agg.poll() is None:
            if not final:
                return
            self.agg.wait()
        cmd = [C.PYTHON, os.path.join(HERE, "aggregate300.py")]
        if final:
            subprocess.run(cmd + ["--final"], cwd=C.REPO)
            return

        def pin():
            try:
                os.sched_setaffinity(0, {self.sys_cpu})
                os.nice(10)
            except OSError:
                pass
        self.agg = subprocess.Popen(cmd, cwd=C.REPO, preexec_fn=pin,
                                    stdout=open(os.path.join(C.STATE, "aggregate.log"), "a"),
                                    stderr=subprocess.STDOUT)
        self.last_agg = time.time()

    def write_status(self, ph, r, gr, long_on):
        st = {
            "updated": now(), "pid": os.getpid(), "end": C.END,
            "running": {f"{k[0]}/{k[1]}": {"cpu": ch.cpu, "until_h": (ch.until / 3600 if ch.until else None),
                                            "since": time.strftime("%Y-%m-%d %H:%M", time.localtime(ch.started))}
                        for k, ch in self.children.items()},
            "gpu": (f"{self.gpu_child.key[0]}" if self.gpu_child else None),
            "phase": ph["name"] if ph else None,
            "phase_title": ph["title"] if ph else None,
            "phase_level_h": (ph["levels_h"][r] if ph and r is not None and 0 <= r < len(ph["levels_h"]) else None),
            "phases_done": sorted(self._done_phase),
            "test_unlocked": self.unlocked(),
            "test_paused": self._frozen[2] or None,
            "long_runs": long_on,
            "gpu_level_h": (C.GPU_LEVELS_H[gr] if gr is not None and gr < len(C.GPU_LEVELS_H) else None),
            "parked": [f"{k[0]}/{k[1]}" for k in self.parked],
            "crashes_last_hour": {f"{k[0]}/{k[1]}": len(v) for k, v in self.crashes.items() if v},
        }
        tmp = os.path.join(C.STATE, "supervisor_status.json.tmp")
        with open(tmp, "w") as f:
            json.dump(st, f, indent=1)
        os.replace(tmp, os.path.join(C.STATE, "supervisor_status.json"))

    def stop_all(self, why):
        self.log(f"stopping everything: {why}")
        chs = list(self.children.values()) + ([self.gpu_child] if self.gpu_child else [])
        self.terminate(chs)
        self.children.clear()
        self.gpu_child = None
        self.archive_all()
        self.aggregate(final=True)
        self.log("all runs stopped; final aggregation done")

    def loop(self, max_iterations=None):
        self.orphans()
        self.archive_all()
        it = 0
        while True:
            it += 1
            if max_iterations and it > max_iterations:
                break
            stop_file = os.path.exists(os.path.join(C.STATE, "STOP"))
            if self.stop_requested or stop_file or time.time() >= self.end_epoch:
                why = "signal" if self.stop_requested else ("STOP file" if stop_file else "end date")
                self.stop_all(why)
                if why == "end date":
                    open(os.path.join(C.STATE, "STOP"), "w").write(f"end date reached {now()}\n")
                return
            # reap
            for k, ch in list(self.children.items()):
                if self.reap(ch):
                    self.archive(k)
                    del self.children[k]
            if self.gpu_child is not None and self.reap(self.gpu_child):
                self.archive(self.gpu_child.key)
                self.gpu_child = None
            # which phase
            ph, r, eligible = self.current()
            # the long runs hold their cores from the end of phase A on
            first = C.PHASES[0]["name"]
            long_on = self.phase_done(first)
            if long_on:
                for k, cpu in self.long_cpu.items():
                    if k in self.children or self.is_parked(k):
                        continue
                    if any(ch.cpu == cpu for ch in self.children.values()):
                        continue                      # a phase-A slice still on this core
                    self.children[k] = self.start(k, cpu)
            long_cpus = set(self.long_cpu.values()) if long_on else set()
            busy = {ch.cpu for ch in self.children.values()}
            free = [c for c in self.run_cpus if c not in busy and c not in long_cpus]
            long_keys = set(self.long_cpu) if long_on else set()
            eligible = [x for x in eligible if x[0] not in long_keys]
            for cpu, (k, b, i, L) in zip(free, eligible):
                self.children[k] = self.start(k, cpu, until=L)
            # GPU
            gr = None
            if self.gpu_child is None:
                gr, g1 = self.gpu_next()
                if g1 is not None:
                    k, b, i, L = g1
                    self.gpu_child = self.start(k, self.gpu_cpu, until=L)
            if time.time() - self.last_agg >= C.AGGREGATE_EVERY_S:
                self.aggregate()
            self.write_status(ph, r, gr, long_on)
            time.sleep(10 if not self.dry else 0.2)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="start dummy processes (tests)")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--plan", action="store_true", help="print the plan and exit")
    a = ap.parse_args()
    if a.plan:
        tot = 0
        for ph in C.PHASES:
            h = len(ph["keys"]) * max(ph["levels_h"])
            print(f"phase {ph['name']}: {len(ph['keys']):>5} runs up to {max(ph['levels_h']):g} h  "
                  f"{'(test set, locked) ' if ph['locked'] else ''}{ph['title']}")
            tot += h
        print(f"long runs: {', '.join(k[0] for k in C.LONG_RUNS)} ({C.PROPOSED})")
        print(f"GPU: {len(C.GPU_KEYS)} instances up to {max(C.GPU_LEVELS_H):g} h")
        return
    Supervisor(dry=a.dry).loop(a.iterations)


if __name__ == "__main__":
    main()
