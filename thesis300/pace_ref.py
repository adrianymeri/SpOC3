#!/usr/bin/env python3
"""Reference solvers of the treewidth community on the torso problem.

Runs a PACE 2017 heuristic-track solver (FlowCutter by Strasser, or the winner by Tamaki, Ohtsuka, Sato and Makii) on an
instance for a fixed CPU time on one core, turns the tree decomposition it prints into an elimination ordering, and
scores that ordering twice with the campaign's engine: read at its end, as the ESA score does, and read by torso
extraction, SpikeTorso's readout. The solvers minimise the width of the whole graph (the endpoint of the front, whose box
is 86 to 99.96 per cent of the score); they do not know the bi-objective score, so the second number is the fairest use
of them.

Phase K of the campaign (PROTOCOL.md): both solvers on every test instance, 1 CPU-hour each (PACE 2017 gave them 30
minutes; an hour matches every method's first level). The supervisor runs it like any other phase, one job per core,
once thesis300/install_ref.sh has built the solvers. A job cannot be checkpointed: one that is interrupted starts again.

    thesis300/install_ref.sh                              once: fetch and build the two solvers at fixed commits
    python3 thesis300/pace_ref.py --job <run dir> --solver fc --seconds 3600 S001             what the supervisor runs
    python3 thesis300/pace_ref.py --solver fc --seconds 180 --out <dir> synth-1 ...          named instances by hand

A result is results/reference/<instance>.<solver>.json; the two submissions behind its scores are kept in the run
folder (end.json, readout.json) in the format of every other stored submission and re-scored by aggregate300.py.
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


REF = C.REFERENCE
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


def solve(solver, binary, gr, seconds, seed, beat=None):
    """Run the solver for `seconds` CPU-seconds on this core; SIGTERM makes it print its best decomposition.
    beat() is called every few seconds while it runs."""
    if solver == "fc":
        cmd = [binary, "-s", str(seed)]
    else:
        cmd = [JAVA, "-XX:ActiveProcessorCount=1", "-XX:+UseSerialGC", "-Xmx2000m", "-Xss512m", "-cp", binary,
               "tw.heuristic.MainDecomposer", "-s", str(seed)]
    p = subprocess.Popen(cmd, stdin=open(gr), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    stat = f"/proc/{p.pid}/stat"
    tick = os.sysconf("SC_CLK_TCK")
    import threading
    out = []
    th = threading.Thread(target=lambda: out.append(p.stdout.read()))
    th.start()

    def stop(*_):                              # the supervisor stops the job: take the solver along, leave no result
        p.kill()
        os._exit(1)
    signal.signal(signal.SIGTERM, stop)
    last = 0.0
    while p.poll() is None:
        if beat is not None and time.time() - last > 5:
            beat()
            last = time.time()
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


def submission(eng, arch):
    return {"score": arch.score(), "decisionVector": arch.decision_vectors()}


def run(name, a, rd=None):
    """rd: the run folder of a phase-K job (heartbeat, status and the submissions go there)."""
    def beat():
        with open(os.path.join(rd, "heartbeat"), "w") as f:
            f.write(f"{time.time():.0f} {os.getpid()}\n")
    eng = te.Engine(C.instance_path(name))
    eng.path = C.instance_path(name)
    S = structure.load(eng)
    dec = ge.Decoder(eng, np.ascontiguousarray(S["stat"][:, :12]), S["twin"], S["clique"])
    gr = os.path.join(a.out, f"{name}.{a.solver}.pace.gr")
    write_pace(eng, gr)
    t0 = time.time()
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    txt = solve(a.solver, a.bin or BIN[a.solver], gr, a.seconds, a.seed, beat if rd else None)
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (r1.ru_utime + r1.ru_stime) - (r0.ru_utime + r0.ru_stime)
    width, bags, tree = parse_td(txt, eng.n)
    if width is None:
        raise SystemExit(f"{name}: {a.solver} printed no decomposition in {cpu:.0f} CPU-seconds")
    plain, full, ends = te.Archive(eng.n), te.Archive(eng.n), []
    # the readout is the frozen configuration's: with stars of parts at every width if that one reads them
    ws = np.arange(te.MAX_TW + 1, dtype=np.int32) if C.SPK.get("star") else None
    for perm in orderings(bags, tree, eng.n):
        deg, _ = eng.eval(perm, abort_cap=False)
        ends.append(int(deg.max()))
        plain.eval_add(eng, perm)
        full.eval_add(eng, perm)
        if (deg <= te.MAX_TW).all():
            cands, _ = dec.torsos(perm, deg, dec.arch_best(full), 64, ws)
            for q, w, t in cands:
                full.eval_add(eng, q)
    res = {"instance": name, "solver": a.solver, "seconds": a.seconds, "seed": a.seed, "cpu_s": round(cpu, 1),
           "wall_s": round(time.time() - t0, 1), "td_width": width, "endpoint": min(ends),
           "score_end": plain.score(), "score_readout": full.score(), "stars": ws is not None}
    if rd:
        for tag, arch in (("end", plain), ("readout", full)):
            write(os.path.join(rd, tag + ".json"), submission(eng, arch))
    write(os.path.join(a.out, f"{name}.{a.solver}.json"), res)
    os.remove(gr)
    if rd:                                     # last: the supervisor takes the job as done from here on
        write(os.path.join(rd, "status.json"), {"state": "slice-done", "budget_s": float(a.seconds), "cpu_s": res["cpu_s"],
                                                "score": full.score()})
    print(json.dumps(res), flush=True)


def write(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default="", help="run folder of a phase-K job (the supervisor passes it)")
    ap.add_argument("--solver", choices=("fc", "tamaki"))
    ap.add_argument("--bin", default="")
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="")
    ap.add_argument("instances", nargs="*")
    a = ap.parse_args()
    a.seconds = a.seconds or 180
    if a.job:
        a.out = os.path.join(C.RESULTS, "reference")
    if not (a.solver and a.out and a.instances):
        ap.error("name a solver, an output folder and instances")
    locked = not os.path.exists(os.path.join(C.STATE, C.UNLOCK))
    if locked and any(n in C._TEST_SET for n in a.instances):
        raise SystemExit("the test set is locked (thesis300/unlock_test.sh)")
    os.makedirs(a.out, exist_ok=True)
    for name in a.instances:
        run(name, a, a.job or None)


if __name__ == "__main__":
    main()
