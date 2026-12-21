#!/usr/bin/env python3
"""
study_gpu.py -- the cuda-torso part of the OLA 2027 seed study (added 9 Dec 2026), next to study.py.

cuda-torso (campaign/gpu/cuda_torso.py, the campaign's GPU re-run, unchanged) under seeds 11..15 on ESA's
three instances: 15 runs, one at a time on the GPU, in rounds of 1 and then 4 GPU-hours (wall-clock GPU time,
the campaign's budget for this method), about 60 hours in all. The host process sits on the hyper-thread
sibling of the first core, as in the campaign, so the CPU runs of study.py (on the other 31 cores) are not
disturbed.
Runs go to campaign/study/runs/<instance>/cuda_s<seed>/; each level's status is kept as done_<seconds>.
Starting it again resumes unfinished runs from their checkpoints and skips finished levels.

    python3 campaign/study/study_gpu.py [--levels 1,4] [--seeds 11-15] [--dry-run]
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
sys.path.insert(0, HERE)
import config as C                      # noqa: E402
from supervisor import physical_cores    # noqa: E402
from study import INSTANCES, RUNS, STATE, RETRIES, parse_seeds   # noqa: E402

CFG = "cuda"


def run_dir(inst, seed):
    return os.path.join(RUNS, inst, f"{CFG}_s{seed}")


def marker(inst, seed, budget):
    return os.path.join(run_dir(inst, seed), f"done_{budget}")


def log(msg, to_file=True):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    if to_file:
        os.makedirs(STATE, exist_ok=True)
        with open(os.path.join(STATE, "study_gpu.log"), "a") as f:
            f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="1,4", help="GPU-hours per run at the end of each round")
    ap.add_argument("--seeds", default="11-15")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check-done", action="store_true", help="exit 0 if every level is complete, else 1")
    ap.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)            # tests only
    ap.add_argument("--device", default="cuda", help=argparse.SUPPRESS)               # tests only
    ap.add_argument("--no-self-check", action="store_true", help=argparse.SUPPRESS)   # tests only
    ap.add_argument("--runner-arg", action="append", default=[], help=argparse.SUPPRESS)  # tests only
    a = ap.parse_args()
    budgets = [int(round(float(x) * 3600)) for x in a.levels.split(",")]
    jobs = [(inst, seed) for seed in parse_seeds(a.seeds) for inst in INSTANCES]
    if a.limit:
        jobs = jobs[: a.limit]
    if a.check_done:
        sys.exit(0 if all(os.path.exists(marker(*j, b)) for j in jobs for b in budgets) else 1)
    cores = physical_cores()
    gpu_cpu = cores[0][1] if len(cores[0]) > 1 else cores[0][0]
    bfile = os.path.join(C.STATE, "cuda_backend")
    backend = C.CUDA_TORSO_BACKEND or (open(bfile).read().strip() if os.path.exists(bfile) else "nvcc")
    eta_h, prev, left = 0.0, 0, []
    for b in budgets:
        n = sum(1 for j in jobs if not os.path.exists(marker(*j, b)))
        left.append(n)
        eta_h += n * (b - prev) / 3600
        prev = b
    log(f"study (GPU): cuda-torso, {len(jobs)} runs, levels {a.levels} GPU-hours, one at a time, host CPU {gpu_cpu}, "
        f"backend {backend}, python {C.GPU_PYTHON}; runs still to reach each level: {left}; "
        f"about {eta_h:.0f} hours left", to_file=not a.dry_run)
    if a.dry_run:
        return
    os.makedirs(STATE, exist_ok=True)
    with open(os.path.join(STATE, "study_gpu.pid"), "w") as f:
        f.write(str(os.getpid()))
    cur = {"p": None}
    stop = {"flag": False}

    def on_signal(sig, frm):
        stop["flag"] = True
        if cur["p"] is not None and cur["p"].poll() is None:
            cur["p"].send_signal(signal.SIGTERM)   # the runner checkpoints and exits
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for b in budgets:
        queue = [j for j in jobs if not os.path.exists(marker(*j, b))]
        tries = {}
        if queue:
            log(f"level {b / 3600:g} GPU-h: {len(queue)} runs to go")
        while queue and not stop["flag"]:
            inst, seed = queue.pop(0)
            rd = run_dir(inst, seed)
            os.makedirs(rd, exist_ok=True)
            cmd = ["taskset", "-c", str(gpu_cpu), C.GPU_PYTHON, os.path.join(CAMPAIGN, "gpu", "cuda_torso.py"),
                   "--instance", C.instance_path(inst), "--run-dir", rd, "--seed", str(seed),
                   "--until-budget", str(b), "--backend", backend, "--device", a.device]
            if a.no_self_check:
                cmd.append("--no-self-check")
            cmd += a.runner_arg
            log(f"start {inst} cuda-torso seed {seed} to {b / 3600:g} GPU-h")
            with open(os.path.join(rd, "stdout.txt"), "a") as out:
                cur["p"] = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=C.REPO)
                cur["p"].wait()
            try:
                st = json.load(open(os.path.join(rd, "status.json")))
            except (OSError, ValueError):
                st = {}
            if cur["p"].returncode == 0 and st.get("budget_s", 0) >= b - 1:
                with open(marker(inst, seed, b), "w") as f:
                    f.write(json.dumps(st))
                log(f"done  {inst} cuda-torso seed {seed} at {b / 3600:g} GPU-h: score {st.get('score')}")
            elif not stop["flag"] and tries.get((inst, seed), 0) < RETRIES:
                tries[(inst, seed)] = tries.get((inst, seed), 0) + 1
                queue.append((inst, seed))
                log(f"retry {inst} cuda-torso seed {seed} (exit {cur['p'].returncode}, budget {st.get('budget_s')})")
            else:
                log(f"stopped {inst} cuda-torso seed {seed} (exit {cur['p'].returncode}, budget {st.get('budget_s')}); "
                    f"start it again to resume")
        if stop["flag"]:
            break
    complete = [b for b in budgets if all(os.path.exists(marker(*j, b)) for j in jobs)]
    log("study (GPU): levels complete: " + (", ".join(f"{b / 3600:g} GPU-h" for b in complete) or "none")
        + (" -- all done" if len(complete) == len(budgets) else ""))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback
        log("study_gpu.py stopped by an error:\n" + traceback.format_exc())
        raise
