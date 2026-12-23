#!/usr/bin/env python3
"""
supervisor300.py -- keeps the thesis campaign going until the end date or STOP.

Started at boot by cron (thesis300/start300.sh, installed by
thesis300/install300.sh) and re-started by a 5-minute keepalive entry if it
ever dies or hangs. Only one copy runs (state/supervisor.lock). It is the
OLA 2027 campaign's supervisor (campaign/supervisor.py) with phases instead
of one fixed layout; the run launcher, the checkpoints and the methods are
that campaign's, unchanged.

Layout (one run per physical core, the hyper-thread sibling left idle):
    core 0          the supervisor, the aggregator; cuda-torso's host process
                    on the core's second thread
    3 cores         the long runs of the thesis method on the ESA instances, from the
                    selection to the end of the campaign (phase A uses these cores first)
    the rest        the phases of config300.PHASES, in rounds: a run is started
                    with --until-budget = its next level and nobody gets
                    the next level until every run of the phase has reached
                    this one, so a complete table exists at every level
    the GPU         cuda-torso on the test instances, one at a time, in rounds

The phase that runs is the first one, in the order of config300.PHASES, that
is open and not finished. When its round has no run left to start, the free
cores take runs of the open phases behind it, so that no core waits for the
end of a round.

No human decision between the start and the end. When phase A is complete,
select300.py picks the configuration of the thesis method by the rule of
PROTOCOL.md (section 8), unlock_test.sh checks the instances and the commit
and opens the test set, and the supervisor starts itself again with that
configuration. A file state/HOLD keeps it from doing so (then the two scripts
are run by hand). Until the test set is open no run touches a test instance;
after that a test-set run starts only while the code is the frozen commit.

What can go wrong, and what happens then
    a run crashes or goes silent    it is restarted from its checkpoint; after
        3 failures without progress it is parked for 30 minutes, then for 1, 2 and 4
        hours; the rounds do not wait for it. After 4 parkings, if other runs
        have been ending well in the meantime, it is given up
        (state/gave_up.json): its last submission stands for the levels it did
        not reach, STATUS.txt lists it, and the phase can end
    many runs fail at once          no run is given up and new starts pause for 10
        minutes at a time (disk, memory, a broken library: the machine, not a run)
    the disk fills                  no new slice starts below 3 GB
    the supervisor hits an error    it logs the traceback and goes on; start300.sh
        replaces it if it writes no status for 30 minutes
    power cut, reboot               cron starts it again; every run continues from its
        checkpoint and loses at most 10 minutes

Every 10 s it reaps finished runs, fills free cores and the GPU; every 15
minutes it runs the aggregator (results/), once a day backup300.sh.

Stop: create thesis300/state/STOP (thesis300/stop300.sh does), or reach
config300.END. All runs get SIGTERM, write a final checkpoint, and the
aggregator runs once more.
"""

from __future__ import annotations

import collections
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import config300 as C  # noqa: E402
import aggregate300 as A  # noqa: E402

EPS = A.EPS                             # seconds of budget counted as "level reached"
FAILS_TO_PARK = 3                       # failures without progress before a run is parked
PARK_S = [1800, 3600, 7200, 14400] if not C.TEST_MODE else [2, 2, 2, 2]      # ... for how long, by the number of parkings
PAUSE_S = 600 if not C.TEST_MODE else 5                                      # no new start after many failures at once
HEALTHY_CPU, HEALTHY_GPU = 5, 1         # slices of other runs that must have ended well before a run is given up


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


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def next_level(b, levels):
    for i, L in enumerate(levels):
        if b < L - EPS:
            return i, L
    return len(levels), None


def name_of(key):
    return f"{key[0]}/{key[1]}"


class Child:
    def __init__(self, key, proc, cpu, until, budget):
        self.key = key
        self.proc = proc
        self.cpu = cpu
        self.until = until
        self.budget = budget                    # the run's budget when the slice started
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
        # the long runs take the first run cores once the configuration is selected
        self.long_cpu = {k: self.run_cpus[j] for j, k in enumerate(C.LONG_RUNS[:n_long])}
        self.children = {}                      # key -> Child
        self.fails = {}                         # key -> {"n", "budget", "first", "parkings", "total"}
        self.parked = {}                        # key -> until epoch
        self.gave_up = read_json(os.path.join(C.STATE, "gave_up.json"), {}) or {}     # "inst/variant" -> why
        self.ends = collections.deque(maxlen=400)       # (time, key, gpu?, ended well?)
        self.pause_until = 0.0                  # no new start before this time (many runs failing at once)
        self.gpu_pause_until = 0.0
        self.gpu_child = None
        self.jobs = {}                          # name -> {"proc", "cpu", "tries", "wait"}
        self.agg = None
        self.last_agg = 0.0
        self.backup = None
        self.last_backup = self._last_backup()
        self.stop_requested = False
        self.end_epoch = time.mktime(time.strptime(C.END, "%Y-%m-%dT%H:%M:%S"))
        self._budget_cache = {}                 # key -> (status mtime, budget)
        self._frozen = (0.0, True, "")          # (checked at, code is the frozen commit, why not)
        self._disk = (0.0, 1e9)                 # (checked at, GB free)
        self._done_phase = set()                # phases found complete (they stay complete)
        self._milestone_wait = 0.0              # next try of the selection or the unlock after one failed
        self._milestone_why = ""
        self.errors = 0                         # errors of the loop in a row
        signal.signal(signal.SIGTERM, self._sig)
        signal.signal(signal.SIGINT, self._sig)
        self.all_cpus = os.sched_getaffinity(0)         # reload() gives them back: exec keeps the pinning
        try:
            os.sched_setaffinity(0, {self.sys_cpu})
        except OSError:
            pass
        sel = (f"configuration {C.SELECTED['candidate']}, control {C.LEARNING_CONTROL}" if C.SELECTED
               else "no configuration selected yet")
        self.log(f"supervisor up, pid {os.getpid()}, {len(cores)} physical cores, system cpu {self.sys_cpu}, "
                 f"gpu host cpu {self.gpu_cpu}, {len(self.run_cpus)} run cores ({len(self.long_cpu)} for the long runs "
                 f"after the selection), {sum(len(p['keys']) for p in C.PHASES)} phase runs, end {C.END}; {sel}")

    def _sig(self, *a):
        self.stop_requested = True

    def log(self, msg):
        try:
            self.logf.write(f"{now()} {msg}\n")
            self.logf.flush()
        except OSError:                         # a full disk must not stop the loop
            pass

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
        if st is None:                          # being replaced: use the previous reading
            return c[1] if c is not None else 0.0
        b = float(st.get("budget_s", 0.0))
        self._budget_cache[key] = (mt, b)
        return b

    def unlocked(self):
        return os.path.exists(os.path.join(C.STATE, C.UNLOCK))

    def is_open(self, needs):
        """May a phase (or a job) that waits for `needs` start runs now?"""
        if needs == C.NEEDS_UNLOCK:
            return C.SELECTED is not None and self.unlocked() and self.frozen_ok()
        if needs == C.NEEDS_SELECTION:
            return C.SELECTED is not None
        return True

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

    def free_gb(self):
        t = time.time()
        if t - self._disk[0] >= 120:
            try:
                g = shutil.disk_usage(C.RUNS).free / 1e9
            except OSError:
                g = 1e9
            if (g < C.MIN_FREE_GB) != (self._disk[1] < C.MIN_FREE_GB):
                self.log(f"DISK: {g:.1f} GB free: " + ("no new slice starts" if g < C.MIN_FREE_GB else "starting runs again"))
            self._disk = (t, g)
        return self._disk[1]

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
        if v.get("ref"):
            return [C.PYTHON, os.path.join(HERE, "pace_ref.py"), "--job", rd, "--solver", v["method"],
                    "--seconds", f"{until:.0f}", inst]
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
        if C.VARIANT[key[1]].get("ref"):
            return
        try:
            h = A.archive_level(key)
            if h is not None:
                self.log(f"level {h:g} h of {name_of(key)} stored")
        except Exception as ex:                 # never let bookkeeping stop the campaign
            self.log(f"could not store the level submission of {name_of(key)}: {ex!r}")

    def archive_all(self):
        """Store every level submission not stored yet (after a restart, and when everything stops)."""
        for key in C.all_keys():
            if key not in self.children and (self.gpu_child is None or self.gpu_child.key != key):
                self.archive(key)

    @staticmethod
    def tidy(key, finished):
        """Remove half-written files a killed run left and, after a clean slice, the older of its two checkpoints."""
        rd = C.run_dir(*key)
        try:
            for f in os.listdir(rd):
                if ".tmp." in f or (finished and f == "ckpt.prev.pkl" and os.path.getsize(os.path.join(rd, "ckpt.pkl")) > 0):
                    os.remove(os.path.join(rd, f))
        except OSError:
            pass

    @staticmethod
    def spawn(cmd, cpu, out, runs=True):
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

        def pin():
            try:
                os.sched_setaffinity(0, {cpu})
            except OSError:
                pass
            if runs:
                try:                            # if memory runs out the kernel takes a run, not the supervisor
                    with open("/proc/self/oom_score_adj", "w") as f:
                        f.write("500")
                except OSError:
                    pass
            else:
                os.nice(10)
            os.setsid()
        return subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, preexec_fn=pin, env=env, cwd=C.REPO)

    def start(self, key, cpu, until=None):
        rd = C.run_dir(*key)
        os.makedirs(rd, exist_ok=True)
        self.archive(key)                       # a level reached under a supervisor that died before storing it
        self.tidy(key, False)
        cmd = self.command(key, until)
        if self.dry:
            cmd = [C.PYTHON, "-c", "import time; time.sleep(1)"]
        with open(os.path.join(rd, "stdout.txt"), "a") as out:
            proc = self.spawn(cmd, cpu, out)
        ch = Child(key, proc, cpu, until, self.budget(key))
        self.log(f"start {name_of(key)} on cpu {cpu}" + (f" until {until / 3600:.2f} h" if until else ""))
        return ch

    # ------------------------------------------------------------ failures
    @staticmethod
    def is_gpu(key):
        return bool(C.VARIANT[key[1]].get("gpu"))

    def ended_well(self, key):
        self.ends.append((time.time(), key, self.is_gpu(key), True))
        self.fails.pop(key, None)

    def failed(self, key, why):
        """A run crashed, went silent, or ended without doing anything: park it after 3 failures without
        progress, give it up after 4 parkings if other runs are doing well."""
        t, gpu = time.time(), self.is_gpu(key)
        self.ends.append((t, key, gpu, False))
        b = self.budget(key)
        f = self.fails.setdefault(key, {"n": 0, "budget": b, "first": t, "parkings": 0, "total": 0})
        if b > f["budget"] + 30:                # it got further than last time: start counting again
            f.update(n=0, budget=b, first=t, parkings=0)
        f["n"] += 1
        f["total"] += 1
        self.log(f"run {name_of(key)} failed: {why} (at {b / 3600:.2f} h; {f['total']} failures so far)")
        self.watch_machine(gpu)
        if f["n"] < FAILS_TO_PARK:
            return
        f["n"] = 0
        f["parkings"] += 1
        well = sum(1 for e in self.ends if e[3] and e[2] == gpu and e[0] > f["first"] and e[1] != key)
        if f["parkings"] > len(PARK_S) and well >= (HEALTHY_GPU if gpu else HEALTHY_CPU):
            self.gave_up[name_of(key)] = {"when": now(), "budget_s": b, "why": str(why), "failures": f["total"]}
            write_json(os.path.join(C.STATE, "gave_up.json"), self.gave_up)
            self.fails.pop(key, None)
            self.log(f"GIVEN UP: {name_of(key)} at {b / 3600:.2f} h after {f['total']} failures; its last submission stands")
            return
        wait = PARK_S[min(f["parkings"], len(PARK_S)) - 1]
        self.parked[key] = t + wait
        self.log(f"PARKED {name_of(key)} for {wait / 60:.0f} minutes")

    def watch_machine(self, gpu):
        """If most of the last runs failed, and they are different runs, the machine is the problem: pause."""
        last = [e for e in self.ends if e[2] == gpu][-(4 if gpu else 12):]
        bad = [e for e in last if not e[3] and time.time() - e[0] < 3600]
        if len(bad) >= (3 if gpu else 8) and len({e[1] for e in bad}) >= (2 if gpu else 4):
            if gpu:
                self.gpu_pause_until = time.time() + PAUSE_S
            else:
                self.pause_until = time.time() + PAUSE_S
            self.log(f"MANY FAILURES: {len(bad)} of the last {len(last)} {'GPU' if gpu else 'CPU'} runs failed; "
                     f"no new start for {PAUSE_S / 60:.0f} minutes")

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
            try:
                last = max(os.path.getmtime(os.path.join(C.run_dir(*ch.key), "heartbeat")), ch.started)
            except OSError:
                last = ch.started
            if time.time() - last > C.HEARTBEAT_STALE_S:
                self.log(f"run {name_of(ch.key)} silent for {(time.time() - last) / 60:.0f} min: stopping it")
                self.terminate([ch], timeout=60)
                self.failed(ch.key, "silent")
                return True
            return False
        if code == 3:                           # another process holds the run (an orphan): look again later
            self.parked[ch.key] = time.time() + 300
            self.log(f"run {name_of(ch.key)} is held by another process; looking again in 5 minutes")
            return True
        if code != 0:
            self.failed(ch.key, f"exit code {code}")
        elif ch.until is not None and not self.dry and self.budget(ch.key) < min(ch.until - EPS, ch.budget + 1.0):
            self.failed(ch.key, "it ended without using its budget")
        else:
            self.ended_well(ch.key)
            if ch.until is not None:
                self.tidy(ch.key, True)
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
    def round_state(self, keys, levels_h):
        """(round index or None when complete, [(run, where its next slice stops)] of the round's runs that can
        start now). The rounds do not wait for parked runs; a run that was given up counts as done."""
        levels = [h * 3600 for h in levels_h]
        info, done = [], 0
        for k in keys:
            if self.gave_up and name_of(k) in self.gave_up:
                done += 1
                continue
            b = self.budget(k)
            i, L = next_level(b, levels)
            if L is None:
                done += 1
            elif not self.is_parked(k):
                info.append((k, i, b))
        if done == len(keys):
            return None, []
        if not info:                            # only parked runs are left: wait for them
            return -1, []
        r = min(x[1] for x in info)
        return r, [(k, self.until(k, b)) for k, i, b in info if i == r and k not in self.children]

    @staticmethod
    def until(key, b):
        """Where a run's next slice stops: its next level over all phases, so that no level is skipped."""
        return next_level(b, [h * 3600 for h in C.levels_of(*key)])[1]

    def phase_done(self, name):
        return name in self._done_phase

    def todo(self, want):
        """(the phase that runs now, its round, up to `want` runs to start): the runs of its round first, then
        those of the open phases behind it."""
        cur, cur_r, out, seen = None, None, [], set()
        for ph in C.PHASES:
            if ph["name"] in self._done_phase or not self.is_open(ph["needs"]):
                continue
            r, eligible = self.round_state(ph["keys"], ph["levels_h"])
            if r is None:
                self._done_phase.add(ph["name"])
                self.log(f"phase {ph['name']} complete ({ph['title']})")
                continue
            if cur is None:
                cur, cur_r = ph, r
            for x in eligible:
                if x[0] not in seen:
                    seen.add(x[0])
                    out.append(x)
            if len(out) >= want:
                break
        return cur, cur_r, out[:want]

    def gpu_next(self):
        """(run, where its next slice stops) for the GPU, or None."""
        if not C.GPU_KEYS or not self.is_open(C.NEEDS_UNLOCK) or time.time() < self.gpu_pause_until \
                or os.path.exists(os.path.join(C.GPU_STATE, "NO_GPU")) or os.path.exists(os.path.join(C.STATE, "NO_GPU")):
            return None
        skip = set()
        try:                                    # state/gpu_skip: instances the GPU run is to leave out
            with open(os.path.join(C.STATE, "gpu_skip")) as f:
                skip = {x.strip() for x in f if x.strip()}
        except OSError:
            pass
        for ph in C.GPU_PHASES:
            r, eligible = self.round_state([k for k in ph["keys"] if k[0] not in skip], ph["levels_h"])
            if eligible:
                return eligible[0]
        return None

    # ---------------------------------------------- selection and unlock
    def milestones(self):
        """Phase A complete: pick the configuration, then open the test set. True: the supervisor has to start
        again to read what was written."""
        have = os.path.exists(os.path.join(C.STATE, C.SELECTION))
        if C.SELECTED is None and have:         # selected by hand, or just now while the unlock failed
            return True
        if C.SELECTED is not None and self.unlocked():
            return False
        if not self.phase_done("A") or time.time() < self._milestone_wait or os.path.exists(os.path.join(C.STATE, "HOLD")):
            return False
        env = dict(os.environ, CAMPAIGN_PYTHON=C.PYTHON)
        try:
            with open(os.path.join(C.STATE, "milestones.log"), "a") as out:
                out.write(f"--- {now()}\n")
                out.flush()
                for what, done, cmd, limit in (
                        ("selecting the configuration (select300.py)", have, [C.PYTHON, os.path.join(HERE, "select300.py")], 1800),
                        ("opening the test set (unlock_test.sh)", self.unlocked(), ["bash", os.path.join(HERE, "unlock_test.sh")], 3600)):
                    if done:
                        continue
                    self.log(f"phase A is complete: {what}")
                    rc = subprocess.run(cmd, cwd=C.REPO, env=env, stdout=out, stderr=subprocess.STDOUT, timeout=limit).returncode
                    if rc != 0:
                        raise RuntimeError(f"{os.path.basename(cmd[-1])} ended with code {rc}")
        except (OSError, RuntimeError, subprocess.SubprocessError) as ex:
            self._milestone_why = f"{ex}; see thesis300/state/milestones.log; tried again every hour"
            self._milestone_wait = time.time() + (15 if C.TEST_MODE else 3600)
            self.log(f"SELECTION OR UNLOCK FAILED: {self._milestone_why}")
            return False
        return True

    def reload(self):
        """Start again in the same process, with the configuration as it is now."""
        self.log("starting again to read the selected configuration")
        self.terminate(list(self.children.values()) + ([self.gpu_child] if self.gpu_child else []))
        for k in self.children:
            self.archive(k)
        self.stop_jobs()
        if self.agg is not None and self.agg.poll() is None:
            self.agg.terminate()
            self.agg.wait()
        os.sched_setaffinity(0, self.all_cpus)
        os.execv(sys.executable, [sys.executable, os.path.abspath(__file__)] + sys.argv[1:])

    # ---------------------------------------------------------------- jobs
    def run_jobs(self, free):
        """Single resumable jobs (phase Z, the ceilings), one core each, before the phases get the free cores."""
        for j in C.JOBS:
            name = j["name"]
            marker = os.path.join(C.STATE, f"job_{name}.done")
            st = self.jobs.setdefault(name, {"proc": None, "cpu": None, "tries": 0, "wait": 0.0})
            if st["proc"] is not None:
                rc = st["proc"].poll()
                if rc is None:
                    continue
                st["proc"], st["cpu"] = None, None
                if rc == 0:
                    with open(marker, "w") as f:
                        f.write(now() + "\n")
                    self.log(f"job {name} done ({j['title']})")
                else:
                    st["tries"] += 1
                    st["wait"] = time.time() + PAUSE_S * 2 ** min(st["tries"], 5)
                    self.log(f"job {name} ended with code {rc} (try {st['tries']}; state/job_{name}.log)")
            if os.path.exists(marker) or not free or time.time() < st["wait"] or st["tries"] >= 8 or not self.is_open(j["needs"]):
                continue
            cpu = free.pop()                    # the last free core
            with open(os.path.join(C.STATE, f"job_{name}.log"), "a") as out:
                st["proc"], st["cpu"] = self.spawn(j["cmd"], cpu, out), cpu
            self.log(f"job {name} started on cpu {cpu} ({j['title']})")

    def stop_jobs(self):
        self.terminate([Child(("job", n), st["proc"], st["cpu"], None, 0.0) for n, st in self.jobs.items()
                        if st["proc"] is not None and st["proc"].poll() is None], timeout=60)

    # --------------------------------------------------------------- loop
    def aggregate(self, final=False):
        if self.agg is not None and self.agg.poll() is None:
            if not final and time.time() - self.last_agg < 4 * 3600:
                return
            if final:
                try:
                    self.agg.wait(1800)
                except subprocess.TimeoutExpired:
                    pass
            if self.agg.poll() is None:         # hung
                self.log("the aggregator did not end: stopping it")
                self.agg.kill()
                self.agg.wait()
        cmd = [C.PYTHON, os.path.join(HERE, "aggregate300.py")]
        if final:
            try:
                subprocess.run(cmd + ["--final"], cwd=C.REPO, timeout=5400)
            except subprocess.TimeoutExpired:
                self.log("the final aggregation took more than 90 minutes: stopped (status300.sh --refresh repeats it)")
            return
        with open(os.path.join(C.STATE, "aggregate.log"), "a") as out:
            self.agg = self.spawn(cmd, self.sys_cpu, out, runs=False)
        self.last_agg = time.time()

    def _last_backup(self):
        try:
            return os.path.getmtime(os.path.join(C.STATE, "backup.ok"))
        except OSError:
            return time.time()                  # the first one a day after the start

    def daily_backup(self):
        if self.backup is not None:
            rc = self.backup.poll()
            if rc is None:
                return
            self.backup = None
            self.log("daily copy of the results written (thesis300/snapshots/)" if rc == 0 else f"backup300.sh ended with code {rc}")
        if time.time() - self.last_backup >= C.BACKUP_EVERY_S and self.free_gb() > C.WARN_FREE_GB:
            self.last_backup = time.time()
            with open(os.path.join(C.STATE, "backup.log"), "a") as out:
                self.backup = self.spawn(["bash", os.path.join(HERE, "backup300.sh")], self.sys_cpu, out, runs=False)

    def write_status(self, ph, r):
        t = time.time()
        alerts = []
        if t < self.pause_until or t < self.gpu_pause_until:
            alerts.append("many runs failed at once: new starts are paused for a few minutes (state/supervisor.log)")
        if self._disk[1] < C.WARN_FREE_GB:
            alerts.append(f"only {self._disk[1]:.1f} GB of disk free" + (": no new slice starts" if self._disk[1] < C.MIN_FREE_GB else ""))
        if not (C.SELECTED is not None and self.unlocked()):
            if self._milestone_why:
                alerts.append(f"selection or unlock failed: {self._milestone_why}")
            if os.path.exists(os.path.join(C.STATE, "HOLD")):
                alerts.append("state/HOLD exists: the test set will not be opened automatically")
        for n, s in self.jobs.items():
            if s["tries"] >= 3:
                alerts.append(f"job {n} has failed {s['tries']} times (state/job_{n}.log)")
        write_json(os.path.join(C.STATE, "supervisor_status.json"), {
            "updated": now(), "pid": os.getpid(), "end": C.END,
            "running": {name_of(k): {"cpu": ch.cpu, "until_h": (ch.until / 3600 if ch.until else None),
                                     "since": time.strftime("%Y-%m-%d %H:%M", time.localtime(ch.started))}
                        for k, ch in self.children.items()},
            "gpu": self.gpu_child.key[0] if self.gpu_child else None,
            "gpu_level_h": self.gpu_child.until / 3600 if self.gpu_child and self.gpu_child.until else None,
            "phase": ph["name"] if ph else None,
            "phase_title": ph["title"] if ph else None,
            "phase_level_h": (ph["levels_h"][r] if ph and r is not None and 0 <= r < len(ph["levels_h"]) else None),
            "phases_done": [p["name"] for p in C.PHASES if p["name"] in self._done_phase],
            "test_unlocked": self.unlocked(),
            "test_paused": self._frozen[2] or None,
            "jobs": {n: ("running" if s["proc"] is not None else
                         "done" if os.path.exists(os.path.join(C.STATE, f"job_{n}.done")) else "waiting")
                     for n, s in self.jobs.items()},
            "parked": [name_of(k) for k in self.parked],
            "gave_up": self.gave_up,
            "free_gb": round(self._disk[1], 1),
            "alerts": alerts,
        })

    def stop_all(self, why):
        self.log(f"stopping everything: {why}")
        chs = list(self.children.values()) + ([self.gpu_child] if self.gpu_child else [])
        self.terminate(chs)
        self.stop_jobs()
        self.children.clear()
        self.gpu_child = None
        self.archive_all()
        self.aggregate(final=True)
        self.log("all runs stopped; final aggregation done")

    def tick(self):
        """One pass of the loop."""
        for k, ch in list(self.children.items()):
            if self.reap(ch):
                del self.children[k]
                self.archive(k)
        if self.gpu_child is not None and self.reap(self.gpu_child):
            k, self.gpu_child = self.gpu_child.key, None
            self.archive(k)
        room = self.free_gb() >= C.MIN_FREE_GB
        # the long runs hold their cores from the selection on
        long_cpus = set(self.long_cpu.values()) if C.SELECTED is not None else set()
        if long_cpus and room:
            for k, cpu in self.long_cpu.items():
                if k in self.children or self.is_parked(k) or name_of(k) in self.gave_up \
                        or any(ch.cpu == cpu for ch in self.children.values()):
                    continue
                self.children[k] = self.start(k, cpu)
        busy = {ch.cpu for ch in self.children.values()} | {s["cpu"] for s in self.jobs.values() if s["proc"] is not None}
        free = [c for c in self.run_cpus if c not in busy and c not in long_cpus]
        if not room or time.time() < self.pause_until:
            free = []
        self.run_jobs(free)
        ph, r, runs = self.todo(len(free))
        for cpu, (k, until) in zip(free, runs):
            self.children[k] = self.start(k, cpu, until=until)
        if self.gpu_child is None and room:
            g = self.gpu_next()
            if g is not None:
                self.gpu_child = self.start(g[0], self.gpu_cpu, until=g[1])
        if self.milestones():
            self.reload()
        if time.time() - self.last_agg >= C.AGGREGATE_EVERY_S:
            self.aggregate()
        self.daily_backup()
        self.write_status(ph, r)

    def loop(self, max_iterations=None):
        self.orphans()
        self.archive_all()
        it = 0
        while True:
            it += 1
            if max_iterations and it > max_iterations:
                break
            stop_file = os.path.join(C.STATE, "STOP")
            if self.stop_requested or os.path.exists(stop_file) or time.time() >= self.end_epoch:
                why = "signal" if self.stop_requested else ("STOP file" if os.path.exists(stop_file) else "end date")
                if why == "end date":           # written first: cron must not start another supervisor meanwhile
                    with open(stop_file, "w") as f:
                        f.write(f"end date reached {now()}\n")
                self.stop_all(why)
                return
            try:
                self.tick()
                self.errors = 0
            except Exception:                   # log it and go on: a bug here must not end the campaign
                self.errors += 1
                self.log(f"ERROR in the supervisor's loop ({self.errors} in a row)\n" + traceback.format_exc())
                if self.errors >= 50:           # hours of errors: leave, cron starts a fresh one
                    self.stop_all("50 errors in a row")
                    raise
                time.sleep(1 if C.TEST_MODE else min(300, 10 * self.errors))
            time.sleep(1 if C.TEST_MODE else 10 if not self.dry else 0.2)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="start dummy processes (tests)")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--plan", action="store_true", help="print the plan and exit")
    a = ap.parse_args()
    if a.plan:
        tot = 0.0
        for (name, n, top, h), ph in zip(C.budget_plan(), C.PHASES):
            print(f"phase {name:<2}: {n:>5} runs up to {top:g} h  {h:>7,.0f} CPU-h  "
                  f"{'(test set, locked) ' if ph['needs'] == C.NEEDS_UNLOCK else ''}{ph['title']}")
            tot += h
        cores = 28
        print(f"in all {tot:,.0f} CPU-h, {tot / cores / 24:.1f} days on {cores} cores; end {C.END.replace('T', ' ')}")
        print(f"long runs: {', '.join(k[0] for k in C.LONG_RUNS)} (the selected configuration), one core each")
        g = sum(len(p["keys"]) * max(p["levels_h"]) for p in C.GPU_PHASES)
        if g:
            print(f"GPU: {len(C.GPU_KEYS)} instances up to {max(C.GPU_LEVELS_H):g} h, {g:,.0f} GPU-h ({g / 24:.1f} days)")
        print("configuration: " + (f"{C.SELECTED['candidate']}, selected {C.SELECTED['when']}" if C.SELECTED
                                   else "selected by select300.py when phase A is complete"))
        return
    Supervisor(dry=a.dry).loop(a.iterations)


if __name__ == "__main__":
    main()
