#!/usr/bin/env python3
"""
study.py -- the seed and ablation study for the OLA 2027 paper (added 8 Dec 2026, after the campaign).

What it runs, on ESA's three instances, each run for --budget CPU-seconds (default 3600 = 1 CPU-hour):
  * the eight CPU methods of the campaign, with their campaign parameters, under seeds 11..15
    (the campaign itself ran seed 1);
  * two ablations of NE-1, same seeds and budget: 'ne1-static' (decode_mode=1: the decoder's live
    inputs frozen, so a policy is a fixed sort of its initial scores) and 'ne1-degree' (decode_mode=2:
    only the current degree and its excess over the target stay live).
Runs are written to campaign/study/runs/<instance>/<config>_s<seed>/ (campaign/runs is never touched),
one run per physical core (the hyper-thread sibling idle), as in the campaign. Interrupted runs resume
from their checkpoints when study.py is started again; finished runs are skipped.

    python3 campaign/study/study.py [-j N] [--budget S] [--seeds 11-15] [--dry-run]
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


def finished(inst, cfg, seed, budget):
    return os.path.exists(os.path.join(run_dir(inst, cfg, seed), f"done_{budget:.0f}"))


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
    ap.add_argument("--budget", type=float, default=3600.0)
    ap.add_argument("--seeds", default="11-15")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)   # tests only
    a = ap.parse_args()
    cores = physical_cores()
    cpus = [c[0] for c in cores[1:]] or [c[0] for c in cores]
    if a.j > 0:
        cpus = cpus[: a.j]
    todo = [j for j in jobs(parse_seeds(a.seeds)) if not finished(*j, a.budget)]
    total = len(jobs(parse_seeds(a.seeds)))
    n_done = total - len(todo)
    if a.limit:
        todo = todo[: a.limit]
    waves = -(-len(todo) // max(1, len(cpus)))
    log(f"study: {total} runs of {a.budget:.0f} CPU-s, {n_done} already done, {len(todo)} to run "
        f"on {len(cpus)} cores (CPUs {cpus[0]}..{cpus[-1]}); about {waves * a.budget / 3600:.1f} hours",
        to_file=not a.dry_run)
    if a.dry_run:
        return
    os.makedirs(STATE, exist_ok=True)
    with open(os.path.join(STATE, "study.pid"), "w") as f:
        f.write(str(os.getpid()))
    running = {}                               # cpu -> (Popen, job)
    stop = {"flag": False}

    def on_signal(sig, frm):
        stop["flag"] = True
        for p, _ in running.values():
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)  # the runner checkpoints and exits
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    py = C.PYTHON
    queue = list(todo)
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
                   "--until-budget", f"{a.budget:.0f}", "--quiet"]
            for k, v in extra.items():
                cmd += ["--param", f"{k}={json.dumps(v)}"]
            out = open(os.path.join(rd, "stdout.txt"), "a")
            running[cpu] = (subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=os.path.dirname(CAMPAIGN)),
                            (inst, cfg, seed))
            log(f"start {inst} {cfg} seed {seed} on CPU {cpu}")
        time.sleep(5)
        for cpu in list(running):
            p, (inst, cfg, seed) = running[cpu]
            if p.poll() is None:
                continue
            del running[cpu]
            rd = run_dir(inst, cfg, seed)
            try:
                st = json.load(open(os.path.join(rd, "status.json")))
            except (OSError, ValueError):
                st = {}
            if p.returncode == 0 and st.get("budget_s", 0) >= a.budget - 1:
                open(os.path.join(rd, f"done_{a.budget:.0f}"), "w").write(json.dumps(st))
                log(f"done  {inst} {cfg} seed {seed}: score {st.get('score')}")
            else:
                log(f"stopped {inst} {cfg} seed {seed} (exit {p.returncode}, budget {st.get('budget_s')}); "
                    f"start study.py again to resume it")
    left = [j for j in jobs(parse_seeds(a.seeds)) if not finished(*j, a.budget)]
    log(f"study: {total - len(left)} of {total} runs done" + ("" if left else " -- all done; run ola_up"))


if __name__ == "__main__":
    main()
