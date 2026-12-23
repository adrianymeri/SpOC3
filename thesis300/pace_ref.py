#!/usr/bin/env python3
"""Reference solvers of the treewidth community on the torso problem.

Runs a PACE 2017 heuristic-track solver (FlowCutter by Strasser, or the winner by Tamaki, Ohtsuka, Sato and Makii) on an
instance for a fixed CPU time on one core, turns the tree decomposition it prints into an elimination ordering, and
scores that ordering twice with the campaign's engine: read at its end, as the ESA score does, and read by torso
extraction, SpikeTorso's readout. The solvers minimise the width of the whole graph (the endpoint of the front, whose box
is 86 to 99.96 per cent of the score); they do not know the bi-objective score, so the second number is the fairest use
of them.

Phase K of the campaign (PROTOCOL.md): both solvers on every test instance, 1 CPU-hour each (PACE 2017 gave them 30
minutes; an hour matches every method's first level), once the supervisor's CPU phases are complete, on the cores they
have freed.

    thesis300/install_ref.sh                              once: fetch and build the two solvers at fixed commits
    python3 thesis300/pace_ref.py --all                   phase K; resumable; results/reference/<instance>.<solver>.json
    python3 thesis300/pace_ref.py --solver fc --seconds 180 --out <dir> synth-1 ...          named instances
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "campaign"))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torso_engine as te  # noqa: E402
import structure  # noqa: E402
import gbs_engine as ge  # noqa: E402
import config300 as C  # noqa: E402


REF = os.path.join(HERE, "ref")
BIN = {"fc": os.path.join(REF, "flow_cutter_pace17"), "tamaki": os.path.join(REF, "tamaki")}
JAVA = next((j for j in (os.path.join(REF, "jdk", "bin", "java"),) if os.path.exists(j)), "java")


def write_pace(eng, path):
    """The instance in PACE format: 'p tw n m', then one 1-based edge per line."""
    edges = [ln.split()[:2] for ln in open(eng.path) if ln.strip() and ln[0] not in "cp#%"]
    seen = set()
    for a, b in edges:
        a, b = int(a), int(b)
        if a != b:
            seen.add((min(a, b), max(a, b)))
    lo = min(a for a, _ in seen)
    with open(path, "w") as f:
        f.write(f"p tw {eng.n} {len(seen)}\n")
        for a, b in sorted(seen):
            f.write(f"{a - lo + 1} {b - lo + 1}\n")


def solve(solver, binary, gr, seconds, seed):
    """Run the solver for `seconds` CPU-seconds on this core; SIGTERM makes it print its best decomposition."""
    if solver == "fc":
        cmd = [binary, "-s", str(seed)]
    else:
        cmd = [JAVA, "-XX:ActiveProcessorCount=1", "-XX:+UseSerialGC", "-Xmx2500m", "-Xss512m", "-cp", binary,
               "tw.heuristic.MainDecomposer", "-s", str(seed)]
    p = subprocess.Popen(cmd, stdin=open(gr), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    stat = f"/proc/{p.pid}/stat"
    tick = os.sysconf("SC_CLK_TCK")
    import threading
    out = []
    th = threading.Thread(target=lambda: out.append(p.stdout.read()))
    th.start()
    while p.poll() is None:
        try:
            f = open(stat).read().rsplit(")", 1)[1].split()
            if (int(f[11]) + int(f[12])) / tick >= seconds:
                p.send_signal(signal.SIGTERM)
                break
        except (FileNotFoundError, IndexError):
            break
        time.sleep(0.2)
    try:
        p.wait(120)
    except subprocess.TimeoutExpired:
        p.kill()
    th.join()
    return out[0] if out else ""


def parse_td(text, n):
    bags, tree, width = {}, {}, None
    for ln in text.splitlines():
        if ln.startswith("s td"):
            width = int(ln.split()[3]) - 1
        elif ln.startswith("b "):
            x = ln.split()
            bags[int(x[1])] = [int(v) - 1 for v in x[2:]]
        elif ln and ln[0].isdigit():
            a, b = map(int, ln.split()[:2])
            tree.setdefault(a, []).append(b)
            tree.setdefault(b, []).append(a)
    return width, bags, tree


def orderings(bags, tree, n):
    """Elimination orderings of the decomposition: from the leaves to a root, each bag's vertices that the parent
    does not hold. Two roots: the largest bag and the first one."""
    big = max(bags, key=lambda b: len(bags[b]))
    for root in dict.fromkeys([big, next(iter(bags))]):
        order, seen, post, st = [], {root}, [], [(root, 0)]
        while st:
            v, par = st.pop()
            post.append((v, par))
            for u in tree.get(v, []):
                if u not in seen:
                    seen.add(u)
                    st.append((u, v))
        done = np.zeros(n, dtype=bool)
        for v, par in reversed(post):
            keep = set(bags[par]) if par else set()
            for x in bags[v]:
                if x not in keep and not done[x]:
                    done[x] = True
                    order.append(x)
        order += [x for x in range(n) if not done[x]]
        yield np.array(order, dtype=np.int32)


def run(name, a):
    eng = te.Engine(C.instance_path(name))
    eng.path = C.instance_path(name)
    S = structure.load(eng)
    dec = ge.Decoder(eng, np.ascontiguousarray(S["stat"][:, :12]), S["twin"], S["clique"])
    gr = os.path.join(a.out, f"{name}.{a.solver}.pace.gr")
    write_pace(eng, gr)
    t0 = time.time()
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    txt = solve(a.solver, a.bin or BIN[a.solver], gr, a.seconds, a.seed)
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (r1.ru_utime + r1.ru_stime) - (r0.ru_utime + r0.ru_stime)
    width, bags, tree = parse_td(txt, eng.n)
    if width is None:
        print(json.dumps({"instance": name, "solver": a.solver, "error": "no decomposition"}), flush=True)
        return
    plain, full, ends = te.Archive(eng.n), te.Archive(eng.n), []
    for perm in orderings(bags, tree, eng.n):
        deg, _ = eng.eval(perm, abort_cap=False)
        ends.append(int(deg.max()))
        plain.eval_add(eng, perm)
        full.eval_add(eng, perm)
        if (deg <= te.MAX_TW).all():
            cands, _ = dec.torsos(perm, deg, dec.arch_best(full), 64)
            for q, w, t in cands:
                full.eval_add(eng, q)
    res = {"instance": name, "solver": a.solver, "seconds": a.seconds, "seed": a.seed, "cpu_s": round(cpu, 1),
           "wall_s": round(time.time() - t0, 1), "td_width": width, "endpoint": min(ends),
           "score_end": plain.score(), "score_readout": full.score()}
    with open(os.path.join(a.out, f"{name}.{a.solver}.json"), "w") as f:
        json.dump(res, f)
    os.remove(gr)
    print(json.dumps(res), flush=True)


def phase_k(a):
    """Both solvers on every test instance, one job per free run core (the three long runs keep theirs)."""
    import supervisor300 as sv
    out = os.path.join(C.RESULTS, "reference")
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(os.path.join(HERE, "state", "TEST_UNLOCKED")):
        raise SystemExit("the test set is locked (thesis300/unlock_test.sh)")
    running = {tuple(k.split("/")) for k in (sv.read_json(os.path.join(C.STATE, "supervisor_status.json"), {}) or {}).get("running", {})}
    busy = [k for k in running if k not in set(C.LONG_RUNS)]
    if busy and not a.force:
        raise SystemExit(f"{len(busy)} campaign runs are active: phase K starts when the supervisor's CPU phases are complete")
    cpus = [c[0] for c in sv.physical_cores()[C.RESERVED_CORES:]][len(C.LONG_RUNS):]
    jobs = [(i, s) for i in list(C.TEST_ORDER) + list(C.PACE) + list(C.HARD) for s in ("fc", "tamaki")
            if not os.path.exists(os.path.join(out, f"{i}.{s}.json"))]
    print(f"phase K: {len(jobs)} runs of {a.seconds / 3600:g} CPU-hours on {len(cpus)} cores, about "
          f"{len(jobs) * a.seconds / 3600 / len(cpus) / 24:.1f} days", flush=True)
    active = {}
    while jobs or active:
        for cpu in cpus:
            p = active.get(cpu)
            if p is not None and p.poll() is not None:
                del active[cpu]
            if cpu not in active and jobs:
                i, s = jobs.pop(0)
                log = open(os.path.join(out, f"{i}.{s}.log"), "w")
                active[cpu] = subprocess.Popen(
                    [sys.executable, os.path.abspath(__file__), "--solver", s, "--seconds", str(a.seconds), "--seed", str(a.seed),
                     "--out", out, i], stdout=log, stderr=log, preexec_fn=lambda c=cpu: os.sched_setaffinity(0, {c}))
        time.sleep(2)
    done = len([f for f in os.listdir(out) if f.endswith(".json")])
    print(f"phase K done: {done} results in {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="phase K: both solvers on every test instance, 1 CPU-hour each")
    ap.add_argument("--force", action="store_true", help="with --all: do not wait for the supervisor's phases")
    ap.add_argument("--solver", choices=("fc", "tamaki"))
    ap.add_argument("--bin", default="")
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="")
    ap.add_argument("instances", nargs="*")
    a = ap.parse_args()
    a.seconds = a.seconds or (3600 if a.all else 180)
    if a.all:
        phase_k(a)
        return
    if not (a.solver and a.out and a.instances):
        ap.error("name a solver, an output folder and instances, or use --all")
    locked = not os.path.exists(os.path.join(HERE, "state", "TEST_UNLOCKED"))
    if locked and any(n in C._TEST_SET for n in a.instances):
        raise SystemExit("the test set is locked (thesis300/unlock_test.sh)")
    os.makedirs(a.out, exist_ok=True)
    for name in a.instances:
        run(name, a)


if __name__ == "__main__":
    main()
