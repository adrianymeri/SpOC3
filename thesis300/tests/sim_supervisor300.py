#!/usr/bin/env python3
"""
sim_supervisor300.py -- the whole campaign on a simulated clock.

The real supervisor (supervisor300.py: its loop, rounds, selection, unlock, failure handling) runs the real plan
(config300.py: every phase, every key) against fake processes. A fake run writes the files a real one writes
(status.json, best.json, heartbeat) when its slice is over; no method runs and nothing reads a test instance.
Faults are injected: runs that always crash, runs that hang, runs that crash now and then, power cuts, hours in
which every start fails, a GPU driver that dies. Checked at the end:

  - no run on a test instance before the unlock, and none while the code is not the frozen commit;
  - nobody starts a level of a phase before every live run of the phase has the one below;
  - every level of every run is stored, except of runs that were given up, and only runs that really are
    broken are given up;
  - the day on which each phase ends (this is where README.md's timetable comes from).

    python3 thesis300/tests/sim_supervisor300.py [--tick 300] [--no-faults] [--phase-a-done]
"""
import argparse
import json
import os
import random
import shutil
import sys
import tempfile
import time as real_time

ap = argparse.ArgumentParser()
ap.add_argument("--tick", type=float, default=300.0, help="simulated seconds per pass of the loop (10 on the server)")
ap.add_argument("--no-faults", action="store_true")
ap.add_argument("--phase-a-done", action="store_true", help="the variants of phase A that ran on 22 December are complete")
ap.add_argument("--days", type=float, default=66.0)
ap.add_argument("--cores", type=int, default=32)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import config300 as C  # noqa: E402

T = tempfile.mkdtemp(prefix="sim300_")
C.RUNS, C.RESULTS, C.STATE = (os.path.join(T, x) for x in ("runs", "results", "state"))
C.GPU_STATE = C.STATE
os.makedirs(C.STATE)
C.references_ready = lambda: ["fc", "tamaki"]
for ph in C.PHASES:
    if ph["name"] == "K":
        ph["keys"] = [(i, v) for i in C.TEST_ORDER + C.PACE + C.HARD for v in ("fc", "tamaki")]
import aggregate300 as A  # noqa: E402
import supervisor300 as S  # noqa: E402

rng = random.Random(a.seed)
T0 = real_time.time()
END = T0 + a.days * 86400


class Clock:
    """The supervisor's `time` module."""
    now = T0

    def time(self):
        return self.now

    def sleep(self, s):
        self.now += max(s, 0.0) if s < 5 else a.tick

    def __getattr__(self, k):
        return getattr(real_time, k)


clock = Clock()
S.time = clock
S.physical_cores = lambda: [[i, i + a.cores] for i in range(a.cores)]

# ------------------------------------------------------------------ faults
ALL = C.all_keys()
test_keys = [k for k in ALL if C.is_test(k[0])]
BROKEN, HANGING, FLAKY = set(), set(), set()
OUTAGES, GPU_DOWN, POWER = [], [], []
if not a.no_faults:
    cpu_keys = [k for k in test_keys if not C.VARIANT[k[1]].get("gpu")]
    BROKEN = set(rng.sample(cpu_keys, 6)) | {("S007", C.GPU_METHOD)}
    HANGING = set(rng.sample([k for k in cpu_keys if k not in BROKEN], 3))
    FLAKY = set(rng.sample([k for k in ALL if k not in BROKEN and k not in HANGING], 300))
    OUTAGES = [(6.3, 6.5), (20.0, 20.8)]                       # days in which every CPU start fails within a minute
    GPU_DOWN = [(11.0, 12.5)]                                  # days in which every GPU start fails
    POWER = [4.0, 15.2, 33.3, 33.31]                           # days of a power cut (the supervisor and all runs die)
BUDGET = {}                                                    # what each run has done, whatever its files say
violations = []
level_time = {}                                                # (phase, level) -> day the last run got it
starts = 0


def day():
    return (clock.now - T0) / 86400


def within(spans):
    return any(x <= day() < y for x, y in spans)


class FakeProc:
    pid = 0

    def __init__(self, key, until, start):
        self.key, self.until, self.t0 = key, until, start
        self.b0 = BUDGET.get(key, 0.0)
        self.rd = C.run_dir(*key)
        self.code = None
        gpu = bool(C.VARIANT[key[1]].get("gpu"))
        self.hang = key in HANGING
        self.die = None
        if key in BROKEN:
            self.die = clock.now + rng.uniform(5, 500)
        elif within(GPU_DOWN if gpu else OUTAGES):
            self.die = clock.now + rng.uniform(5, 60)
        elif key in FLAKY and rng.random() < 0.3:
            self.die = clock.now + rng.uniform(60, 7000)

    def write(self, b, state):
        """The files of a run at budget b."""
        BUDGET[self.key] = b
        sc = -int(1000 + b)
        os.makedirs(self.rd, exist_ok=True)
        for name, obj in (("best.json", {"score": sc, "decisionVector": []}),
                          ("status.json", {"state": state, "budget_s": round(b, 1), "score": sc})):
            p = os.path.join(self.rd, name)
            with open(p, "w") as f:
                json.dump(obj, f)
            self.touch(p)

    def touch(self, p):
        os.utime(p, (clock.now, clock.now))

    def poll(self):
        if self.code is not None:
            return self.code
        done = clock.now - self.t0
        if self.hang:
            return None
        hb = os.path.join(self.rd, "heartbeat")
        open(hb, "w").close()
        self.touch(hb)
        if self.die is not None and clock.now >= self.die:
            ck = 600.0 * int((self.die - self.t0) / 600.0)      # its last checkpoint
            if ck > 0 and self.key not in BROKEN:
                self.write(self.b0 + ck, "periodic")
            self.code = 1
            return 1
        if self.until is not None and self.b0 + done >= self.until:
            self.write(self.until + rng.uniform(0, 8), "slice-done")
            self.code = 0
            return 0
        return None

    def wait(self, *_):
        return self.code

    def end(self):
        """SIGTERM: a clean stop with a checkpoint (a hanging run is killed)."""
        if self.code is None:
            if not self.hang:
                self.write(self.b0 + clock.now - self.t0, "stopped")
            self.code = 0 if not self.hang else -9


class SimSupervisor(S.Supervisor):
    def command(self, key, until):
        return ("run", key, until)

    @staticmethod
    def spawn(cmd, cpu, out, runs=True):
        if isinstance(cmd, tuple):
            return FakeProc(cmd[1], cmd[2], clock.now)

        class Done:                                            # the aggregator, the backup, the jobs: they succeed at once
            pid = 0

            def poll(self):
                return 0

            def wait(self, *_):
                return 0
        return Done()

    def start(self, key, cpu, until=None):
        global starts
        starts += 1
        if C.is_test(key[0]):
            if not self.unlocked():
                violations.append(f"day {day():.2f}: {key} started while the test set was locked")
            if not self._frozen[1]:
                violations.append(f"day {day():.2f}: {key} started while the code was not the frozen commit")
        b = BUDGET.get(key, 0.0)
        if until is not None:
            below = [h * 3600 for h in C.levels_of(*key) if h * 3600 < until - 1]
            if below and b < below[-1] - S.EPS:
                violations.append(f"day {day():.2f}: {key} at {b:.0f} s starts towards {until:.0f} s and skips {below[-1]:.0f} s")
        if cpu in {c.cpu for c in self.children.values()}:
            violations.append(f"day {day():.2f}: {key} started on the busy core {cpu}")
        return super().start(key, cpu, until)

    def terminate(self, chs, timeout=180):
        for ch in chs:
            ch.proc.end() if isinstance(ch.proc, FakeProc) else None

    def orphans(self):
        pass

    def aggregate(self, final=False):
        self.last_agg = clock.time()

    def daily_backup(self):
        pass

    def free_gb(self):
        return 500.0

    def frozen_ok(self):
        return self._frozen[1]

    def milestones(self):
        have = os.path.exists(os.path.join(C.STATE, C.SELECTION))
        if have and self.unlocked():
            return False
        if not self.phase_done("A"):
            return False
        with open(os.path.join(C.STATE, C.SELECTION), "w") as f:
            json.dump({"candidate": list(C.CANDIDATES)[1], "params": C.CANDIDATES[list(C.CANDIDATES)[1]], "control": "rgxs", "when": "sim",
                       "decision": "sim"}, f)
        with open(os.path.join(C.STATE, C.UNLOCK), "w") as f:
            f.write("{}")
        return True


class Reload(Exception):
    pass


def reload(self):
    self.terminate(list(self.children.values()) + ([self.gpu_child] if self.gpu_child else []))
    raise Reload


SimSupervisor.reload = reload
S.traceback = type("T", (), {"format_exc": staticmethod(lambda: (_ for _ in ()).throw(sys.exc_info()[1]))})     # an error in the loop ends the simulation


def read_selection():
    """What config300.py does with state/selection.json when it is imported."""
    try:
        C.SELECTED = json.load(open(os.path.join(C.STATE, C.SELECTION)))
    except OSError:
        C.SELECTED = None


if a.phase_a_done:
    old = {"gbs", "ne1x", "ne2x"} | {v for v in C.DEV_PARTS if v != "gbs-local"}
    for i, v in C.PHASES[0]["keys"]:
        if v in old:
            FakeProc((i, v), 7200, clock.now).write(7203.0, "slice-done")
            os.makedirs(os.path.join(C.run_dir(i, v), "levels"), exist_ok=True)
            for h in (1, 2):
                json.dump({"score": -1}, open(os.path.join(C.run_dir(i, v), "levels", f"L{h}h.json"), "w"))

sup = SimSupervisor()
sup.end_epoch = END
power = list(POWER)
real0 = real_time.time()
idle = ticks = 0
timeline = []
finished = None
while clock.now < END:
    if power and day() >= power[0]:                            # the supervisor and every run die; cron starts a new supervisor
        power.pop(0)
        for ch in list(sup.children.values()) + ([sup.gpu_child] if sup.gpu_child else []):
            p = ch.proc
            if p.code is None and not p.hang:
                ck = 600.0 * int((clock.now - p.t0) / 600.0)
                if ck > 0:
                    p.write(p.b0 + ck, "periodic")
        sup.lockf.close()
        clock.now += 1200
        read_selection()
        sup = SimSupervisor()
        sup.end_epoch = END
        sup.archive_all()
        continue
    done0 = set(sup._done_phase)
    try:
        sup.tick()
    except Reload:
        sup.lockf.close()
        read_selection()
        sup = SimSupervisor()
        sup.end_epoch = END
        timeline.append((day(), "test set open"))
        continue
    for p in sorted(set(sup._done_phase) - done0):
        if (p, "end") not in level_time:
            level_time[(p, "end")] = day()
            timeline.append((day(), f"phase {p} complete"))
            print(f"  day {day():6.2f}  phase {p} complete   ({starts:,} slices so far, {real_time.time() - real0:.0f} s)", flush=True)
    if ("GPU300", "end") not in level_time and C.GPU_KEYS:
        if all(BUDGET.get(k, 0) >= 4 * 3600 - 5 or S.name_of(k) in sup.gave_up for k in C.GPU_PHASES[0]["keys"]):
            level_time[("GPU300", "end")] = day()
            print(f"  day {day():6.2f}  GPU: the 300 test instances complete", flush=True)
    if ("GPU", "end") not in level_time and all(BUDGET.get(k, 0) >= 4 * 3600 - 5 or S.name_of(k) in sup.gave_up for k in C.GPU_KEYS):
        level_time[("GPU", "end")] = day()
        print(f"  day {day():6.2f}  GPU: everything complete", flush=True)
    if len(sup._done_phase) < len(C.PHASES) - 1:
        ticks += 1
        idle += len(sup.run_cpus) - len(sup.children)
    if len(sup._done_phase) == len(C.PHASES) and ("GPU", "end") in level_time and finished is None:
        finished = day()
        break
    clock.sleep(10)
sup.stop_all("end of the simulation")

# ------------------------------------------------------------------ checks
missing = []
for k in ALL:
    if C.VARIANT[k[1]].get("ref"):
        if BUDGET.get(k, 0) < 3600 - 5 and S.name_of(k) not in sup.gave_up:
            missing.append((k, "reference job not done"))
        continue
    if k in C.LONG_RUNS and k not in [x for ph in C.PHASES for x in ph["keys"]]:
        continue
    if S.name_of(k) in sup.gave_up:
        continue
    for h in C.levels_of(*k):
        if not os.path.exists(os.path.join(C.run_dir(*k), "levels", A.level_name(h))):
            missing.append((k, h))
wrong = [n for n in sup.gave_up if tuple(n.split("/")) not in BROKEN | HANGING]
lost = [k for k in BROKEN | HANGING if S.name_of(k) not in sup.gave_up]
print(f"\n{starts:,} slices; idle cores {100 * idle / max(1, ticks * len(sup.run_cpus)):.1f}% of the time until the last phase; "
      f"finished on day {finished if finished is None else round(finished, 2)}; {real_time.time() - real0:.0f} s of real time")
print(f"broken or hanging on purpose: {len(BROKEN | HANGING)}; given up: {len(sup.gave_up)}; given up although healthy: {wrong}; "
      f"broken but not given up: {lost}")
print(f"levels missing: {len(missing)} {missing[:4]}")
print(f"violations: {len(violations)}")
for v in violations[:10]:
    print("  " + v)
shutil.rmtree(T, ignore_errors=True)
ok = not violations and not wrong and not lost and not missing and finished is not None
print("simulation passed" if ok else "SIMULATION FAILED")
sys.exit(0 if ok else 1)
