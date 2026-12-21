#!/usr/bin/env python3
"""Run development jobs one after another on one core (final code copy). Job: [tag, instance, budget_s, {params}, seed].
usage: sweep_py.py <core> <jobs.json>"""
import json, os, subprocess, sys
core, jobs = sys.argv[1], json.load(open(sys.argv[2]))
for tag, inst, budget, params, seed in jobs:
    d = f"/home/claude/pilot/runs/{tag}/{inst}/gbs"
    os.makedirs(d, exist_ok=True)
    try:
        s = json.load(open(d + "/status.json"))
        if s.get("state") == "slice-done" and s.get("budget_s", 0) >= budget - 1:
            continue
    except Exception:
        pass
    if os.path.exists(d + "/lock"):
        os.remove(d + "/lock")
    cmd = ["taskset", "-c", core, "python3", "campaign/run_method.py", "--method", "gbs", "--instance", f"data/{inst}.gr",
           "--run-dir", d, "--until-budget", str(budget), "--quiet", "--seed", str(seed)]
    for k, v in params.items():
        cmd += ["--param", f"{k}={json.dumps(v)}"]
    with open(d + "/stdout.txt", "a") as fh:
        subprocess.run(cmd, cwd=os.environ.get("CODE_DIR", "/home/claude/work/final"), stdout=fh, stderr=subprocess.STDOUT,
                       env=dict(os.environ, CAMPAIGN_CKPT_EVERY="45"))
open(f"/home/claude/pilot/{os.path.basename(sys.argv[2])}.done", "w").write("done\n")
