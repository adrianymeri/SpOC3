#!/usr/bin/env python3
"""
generate300.py -- the 300 held-out test instances of the thesis campaign.

    python3 thesis300/generate300.py                 build data300/ and check it against the manifest
    python3 thesis300/generate300.py --check         check the files that are there, build nothing
    python3 thesis300/generate300.py --jobs 8        build in parallel
    python3 thesis300/generate300.py --only L017     build (and check) named instances

    name          made by                                               like
    S001..S100    generate.make_small(seed 11..110)                      small-graph
    M001..M100    generate.rewire_preserving(medium-graph, seed 11..110, 12)    medium-graph
    L001..L100    generate.rewire_preserving(large-graph, seed 11..110, 0.05)   large-graph

These are the constructions and parameters of synth-1..30 (generate.py, seeds
1..10 in each family); only the seeds are new. The 30 synthetic instances of
the OLA 2027 campaign are the development set of the thesis method; the 300
built here are its test set, and no method was run on any of them before the
method and the protocol were frozen (thesis300/PROTOCOL.md).

The graphs are not in the repository (about 250 MB of text). The manifest
thesis300/instances300.json is: for every instance the generator call, n, the
number of edges and the SHA-256 of the .gr file. This script rebuilds every
file and refuses to go on if a single byte differs from the manifest, so the
test set on the server is provably the one the manifest froze. (generate.py
reproduces synth-1..30 byte for byte under Python 3.9 to 3.13; should a future
Python ever order a set differently, the check fails loudly and the instances
are copied from the archive instead: see thesis300/README.md.)

--write-manifest creates the manifest. It was used once, on 13 November 2026,
and refuses to overwrite an existing manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

OUT_DIR = os.path.join(REPO, "data300")
MANIFEST = os.path.join(HERE, "instances300.json")

SEEDS = range(11, 111)            # 100 new seeds per family; 1..10 made synth-1..30
FAMILIES = [
    # letter, family, template, swaps per edge
    ("S", "small", None, None),
    ("M", "medium", "medium-graph", 12),
    ("L", "large", "large-graph", 0.05),
]


def plan():
    """[(name, family, template or None, seed, swaps)] in table order."""
    out = []
    for letter, family, template, swaps in FAMILIES:
        for k, seed in enumerate(SEEDS, 1):
            out.append((f"{letter}{k:03d}", family, template, seed, swaps))
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_one(entry):
    """Build one instance; returns its manifest record."""
    import generate
    from torso import Graph
    name, family, template, seed, swaps = entry
    os.makedirs(OUT_DIR, exist_ok=True)
    if template is None:
        graph, meta = generate.make_small(seed)
        call = f"generate.make_small({seed})"
    else:
        tpl = Graph.load(os.path.join(REPO, "data", template + ".gr"))
        graph, meta = generate.rewire_preserving(tpl, seed, swaps)
        call = f"generate.rewire_preserving({template}, {seed}, {swaps})"
    path = os.path.join(OUT_DIR, name + ".gr")
    tmp = path + ".tmp"
    graph.save(tmp)
    os.replace(tmp, path)
    rec = {"name": name, "family": family, "made_by": call, "seed": seed,
           "n": graph.n, "edges": graph.edge_count, "sha256": sha256_file(path)}
    for k in ("twin_classes", "vertices_in_twins", "cliques", "quotient_swaps"):
        if k in meta:
            rec[k] = meta[k]
    return rec


def load_manifest():
    with open(MANIFEST) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description="Build and check the 300 test instances.")
    ap.add_argument("--check", action="store_true", help="check existing files only")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--only", nargs="+", default=[], metavar="NAME")
    ap.add_argument("--write-manifest", action="store_true",
                    help="create thesis300/instances300.json (once; refuses to overwrite)")
    a = ap.parse_args()

    entries = plan()
    if a.only:
        known = {e[0]: e for e in entries}
        missing = [x for x in a.only if x not in known]
        if missing:
            raise SystemExit(f"not a test instance: {', '.join(missing)}")
        entries = [known[x] for x in a.only]

    if a.write_manifest:
        if os.path.exists(MANIFEST):
            raise SystemExit(f"{MANIFEST} exists: the test set is frozen")
        if a.only:
            raise SystemExit("--write-manifest needs the full set")

    if a.check:
        recs = None
    elif a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            recs = []
            for rec in pool.imap(build_one, entries):
                recs.append(rec)
                if len(recs) % 25 == 0:
                    print(f"  built {len(recs)}/{len(entries)}", flush=True)
    else:
        recs = []
        for e in entries:
            recs.append(build_one(e))
            if len(recs) % 25 == 0:
                print(f"  built {len(recs)}/{len(entries)}", flush=True)

    if a.write_manifest:
        names = [r["name"] for r in recs]
        shas = [r["sha256"] for r in recs]
        assert len(set(names)) == len(names) == 300
        assert len(set(shas)) == 300, "two test instances are the same file"
        dev = {}
        ddir = os.path.join(REPO, "data")
        for fn in sorted(os.listdir(ddir)):
            if fn.endswith(".gr"):
                dev[sha256_file(os.path.join(ddir, fn))] = fn
        clash = [(r["name"], dev[r["sha256"]]) for r in recs if r["sha256"] in dev]
        assert not clash, f"test instances equal to development instances: {clash}"
        doc = {"frozen": "2026-11-13",
               "note": "Test set of the thesis campaign. Built by thesis300/generate300.py; "
                       "see its docstring. Do not edit.",
               "python": sys.version.split()[0],
               "templates": {t: sha256_file(os.path.join(ddir, t + ".gr")) for t in ("medium-graph", "large-graph")},
               "instances": recs}
        with open(MANIFEST, "w") as f:
            json.dump(doc, f, indent=1)
            f.write("\n")
        print(f"manifest written: {len(recs)} instances")
        return

    man = load_manifest()
    by = {r["name"]: r for r in man["instances"]}
    bad = []
    for name, family, template, seed, swaps in entries:
        path = os.path.join(OUT_DIR, name + ".gr")
        if not os.path.exists(path):
            bad.append(f"{name}: file missing")
            continue
        got = sha256_file(path)
        if got != by[name]["sha256"]:
            bad.append(f"{name}: SHA-256 {got[:16]}... differs from the manifest's {by[name]['sha256'][:16]}...")
    if bad:
        for b in bad[:20]:
            print("  [FAIL]", b)
        raise SystemExit(f"{len(bad)} of {len(entries)} instances do not match the manifest")
    print(f"  [ok]   {len(entries)} test instances match thesis300/instances300.json byte for byte")


if __name__ == "__main__":
    main()
