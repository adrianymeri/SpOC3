#!/usr/bin/env python3
"""
study.py -- the seed and ablation study for the OLA 2027 paper (added 8 Dec 2026, after the campaign).

What it runs, on ESA's three instances:
  * the eight CPU methods of the campaign, with their campaign parameters, under seeds 11..15
    (the campaign itself ran seed 1);
  * two ablations of NE-1, same seeds: 'ne1-static' (decode_mode=1: the decoder's live inputs frozen,
    so a policy is a fixed sort of its initial scores) and 'ne1-degree' (decode_mode=2: only the current
    degree and its excess over the target stay live).
150 runs. They advance in rounds of equal CPU time, as the campaign's synthetic runs did: every run
reaches the first level (default 1 CPU-hour) before any run goes on to the next (4, then 16 CPU-hours),
so the study can be stopped after any complete level. At each level a run stops after a checkpoint, its
status is kept as done_<seconds> in its folder, and the next round resumes it from the checkpoint.
Runs are written to campaign/study/runs/<instance>/<config>_s<seed>/ (campaign/runs is never touched),
one run per physical core with the hyper-thread sibling idle, as in the campaign. Starting study.py
again resumes unfinished runs from their checkpoints and skips finished levels.

    python3 campaign/study/study.py [-j N] [--levels 1,4,16] [--seeds 11-15] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN = os.path.dirname(HERE)
sys.path.insert(0, CAMPAIGN)
import config as C                      # noqa: E402
from supervisor import physical_cores    # noqa: E402

RUNS = os.path.join(HERE, "runs")
STATE = os.path.join(HERE, "state")
# config name -> (method, extra params)
CONFIGS = {m: (m, {}) for m in C.CPU_METHODS}
CONFIGS["ne1-static"] = ("ne1", {"decode_mode": 1})
CONFIGS["ne1-degree"] = ("ne1", {"decode_mode": 2})
ORDER = ["ne1", "ne2", "ea1", "ea2", "nsga2", "hri", "hc", "fcmaes", "ne1-static", "ne1-degree"]
INSTANCES = ["medium-graph", "large-graph", "small-graph"]
RETRIES = 2                               # a run that stops early is started again this many times per level


def parse_seeds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def jobs(seeds):
    return [(inst, cfg, seed) for seed in seeds for inst in INSTANCES for cfg in ORDER]


def run_dir(inst, cfg, seed):
    return os.path.join(RUNS, inst, f"{cfg}_s{seed}")


def marker(inst, cfg, seed, budget):
    return os.path.join(run_dir(inst, cfg, seed), f"done_{budget}")


def finished(inst, cfg, seed, budget):
    return os.path.exists(marker(inst, cfg, seed, budget))


def log(msg, to_file=True):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    if to_file:
        os.makedirs(STATE, exist_ok=True)
        with open(os.path.join(STATE, "study.log"), "a") as f:
            f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, default=0, help="parallel runs (default: all physical cores but one)")
    ap.add_argument("--levels", default="1,4,16", help="CPU-hours per run at the end of each round")
    ap.add_argument("--seeds", default="11-15")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check-done", action="store_true", help="exit 0 if every level is complete, else 1")
    ap.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)   # tests only
    a = ap.parse_args()
    budgets = [int(round(float(x) * 3600)) for x in a.levels.split(",")]
    cores = physical_cores()
    cpus = [c[0] for c in cores[1:]] or [c[0] for c in cores]
    if a.j > 0:
        cpus = cpus[: a.j]
    alljobs = jobs(parse_seeds(a.seeds))
    if a.limit:
        alljobs = alljobs[: a.limit]
    if a.check_done:
        sys.exit(0 if all(finished(*j, b) for j in alljobs for b in budgets) else 1)
    # what is left, and how long it takes: every level runs in waves of len(cpus) runs
    eta_h, prev, left = 0.0, 0, []
    for b in budgets:
        n = sum(1 for j in alljobs if not finished(*j, b))
        left.append(n)
        eta_h += -(-n // len(cpus)) * (b - prev) / 3600
        prev = b
    log(f"study: {len(alljobs)} runs, levels {a.levels} CPU-hours, on {len(cpus)} cores (CPUs {cpus[0]}..{cpus[-1]}); "
        f"runs still to reach each level: {left}; about {eta_h:.0f} hours of wall time left", to_file=not a.dry_run)
    if a.dry_run:
        return
    os.makedirs(STATE, exist_ok=True)
    with open(os.path.join(STATE, "study.pid"), "w") as f:
        f.write(str(os.getpid()))
    running = {}                               # cpu -> (Popen, job, budget)
    stop = {"flag": False}

    def on_signal(sig, frm):
        stop["flag"] = True
        for p, _, _ in running.values():
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)  # the runner checkpoints and exits
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    py = C.PYTHON
    for b in budgets:
        queue = [j for j in alljobs if not finished(*j, b)]
        if not queue:
            continue
        tries = {}
        log(f"level {b / 3600:g} h: {len(queue)} runs to go")
        while (queue or running) and not (stop["flag"] and not running):
            for cpu in cpus:
                if cpu in running or not queue or stop["flag"]:
                    continue
                inst, cfg, seed = queue.pop(0)
                method, extra = CONFIGS[cfg]
                rd = run_dir(inst, cfg, seed)
                os.makedirs(rd, exist_ok=True)
                cmd = ["taskset", "-c", str(cpu), py, os.path.join(CAMPAIGN, "run_method.py"), "--method", method,
                       "--instance", C.instance_path(inst), "--run-dir", rd, "--seed", str(seed),
                       "--until-budget", str(b), "--quiet"]
                for k, v in extra.items():
                    cmd += ["--param", f"{k}={json.dumps(v)}"]
                out = open(os.path.join(rd, "stdout.txt"), "a")
                running[cpu] = (subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT,
                                                 cwd=os.path.dirname(CAMPAIGN)), (inst, cfg, seed), b)
                log(f"start {inst} {cfg} seed {seed} to {b / 3600:g} h on CPU {cpu}")
            time.sleep(5)
            for cpu in list(running):
                p, (inst, cfg, seed), bb = running[cpu]
                if p.poll() is None:
                    continue
                del running[cpu]
                rd = run_dir(inst, cfg, seed)
                try:
                    st = json.load(open(os.path.join(rd, "status.json")))
                except (OSError, ValueError):
                    st = {}
                if p.returncode == 0 and st.get("budget_s", 0) >= bb - 1:
                    with open(marker(inst, cfg, seed, bb), "w") as f:
                        f.write(json.dumps(st))
                    log(f"done  {inst} {cfg} seed {seed} at {bb / 3600:g} h: score {st.get('score')}")
                elif not stop["flag"] and tries.get((inst, cfg, seed), 0) < RETRIES:
                    tries[(inst, cfg, seed)] = tries.get((inst, cfg, seed), 0) + 1
                    queue.append((inst, cfg, seed))
                    log(f"retry {inst} {cfg} seed {seed} (exit {p.returncode}, budget {st.get('budget_s')})")
                else:
                    log(f"stopped {inst} {cfg} seed {seed} (exit {p.returncode}, budget {st.get('budget_s')}); "
                        f"start the study again to resume it")
        if stop["flag"]:
            break
        n_done = sum(1 for j in alljobs if finished(*j, b))
        log(f"level {b / 3600:g} h: {n_done} of {len(alljobs)} runs done")
    complete = [b for b in budgets if all(finished(*j, b) for j in alljobs)]
    log("study: levels complete: " + (", ".join(f"{b / 3600:g} h" for b in complete) or "none")
        + (" -- all done; run ola_up" if len(complete) == len(budgets) else ""))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback
        log("study.py stopped by an error:\n" + traceback.format_exc())
        raise
