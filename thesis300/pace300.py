#!/usr/bin/env python3
"""
pace300.py -- the out-of-family test family: 33 treewidth instances of PACE 2017.

The 300 test instances come from the generators that built the development instances. To say anything
beyond those generators, the campaign also runs on graphs it had no part in making: the instances of the
exact track of PACE 2017, the treewidth challenge of the Parameterized Algorithms and Computational
Experiments series (Dell, Komusiewicz, Talmon and Weller, IPEC 2017). They are primal (Gaifman) graphs
of SAT formulas, graphs of probabilistic models, road and transit networks; the challenge's organisers
published an optimal tree decomposition of each, so its exact treewidth is known.

Selection, fixed before any method ran on them: every instance of the exact track with at least 500
vertices (the development instances have 1,357 to 2,426) and treewidth at most 500 (above that every
ordering breaks the score's cap and no method can submit anything). That is 33 of the 200.

    thesis300/pace/exNNN.gr.xz        the instance files, byte for byte those of
                                      github.com/PACE-challenge/Treewidth-PACE-2017-instances
                                      (commit 44e40b0, gr/exact/; CC0)
    thesis300/instances_pace.json     per instance: the source graph, n, m, the exact treewidth (from the
                                      published decomposition, td/exact/), SHA-256 of the .gr.xz and of the
                                      converted file
    data_pace/exNNN.gr                built from the .gr.xz: the campaign's format, vertices 0..n-1

    python3 thesis300/pace300.py                   build data_pace/ and check every file against the manifest
    python3 thesis300/pace300.py --freeze CLONE    (once, before any run) select from a clone of the PACE
                                                   repository, copy the files, write the manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SRC = os.path.join(HERE, "pace")
OUT = os.path.join(REPO, "data_pace")
MANIFEST = os.path.join(HERE, "instances_pace.json")
PACE_COMMIT = "44e40b0ce87d2360f6114ba2aa503ef8df5e9256"
MIN_N = 500
MAX_TW = 500


def sha(b):
    return hashlib.sha256(b).hexdigest()


def convert(raw):
    """PACE .gr (header 'p tw n m', vertices 1..n) -> the campaign's edge list (vertices 0..n-1), with n and m."""
    n = m = None
    lines = []
    for line in raw.decode().splitlines():
        if not line.strip() or line.startswith("c"):
            continue
        if line.startswith("p"):
            p = line.split()
            n, m = int(p[2]), int(p[3])
            continue
        u, v = line.split()[:2]
        u, v = int(u) - 1, int(v) - 1
        if not (0 <= u < n and 0 <= v < n) or u == v:
            raise ValueError(f"bad edge {u + 1} {v + 1}")
        lines.append(f"{u} {v}\n")
    if n is None or len(lines) != m:
        raise ValueError("header and edge count disagree")
    return "".join(lines).encode(), n, m


def check_graph(text, n):
    """The campaign's loader takes n as the largest label + 1 and ignores nothing else: every vertex must
    appear in an edge, and the graph must be simple."""
    seen = set()
    edges = set()
    for line in text.decode().splitlines():
        u, v = map(int, line.split())
        seen.update((u, v))
        e = (min(u, v), max(u, v))
        if e in edges:
            raise ValueError(f"duplicate edge {e}")
        edges.add(e)
    if len(seen) != n or max(seen) != n - 1:
        raise ValueError("isolated vertices: n would not survive the format")


def freeze(clone):
    rows = []
    sources = {}
    with open(os.path.join(clone, "gr", "exact", "sources.txt")) as f:
        for line in f:
            p = line.split(None, 1)
            if len(p) == 2:
                sources[p[0][:-3]] = p[1].strip()
    os.makedirs(SRC, exist_ok=True)
    for fn in sorted(os.listdir(os.path.join(clone, "gr", "exact"))):
        if not fn.endswith(".gr.xz"):
            continue
        name = fn[:-6]
        raw_xz = open(os.path.join(clone, "gr", "exact", fn), "rb").read()
        text, n, m = convert(lzma.decompress(raw_xz))
        td_xz = open(os.path.join(clone, "td", "exact", name + ".td.xz"), "rb").read()
        tw = None
        for line in lzma.decompress(td_xz).decode().splitlines():
            if line.startswith("s td"):
                tw = int(line.split()[3]) - 1
                break
        if n < MIN_N or tw is None or tw > MAX_TW:
            continue
        check_graph(text, n)
        shutil.copyfile(os.path.join(clone, "gr", "exact", fn), os.path.join(SRC, fn))
        rows.append({"name": name, "n": n, "m": m, "treewidth": tw, "source": sources.get(name, ""),
                     "sha256_xz": sha(raw_xz), "sha256_td_xz": sha(td_xz), "sha256_gr": sha(text)})
    doc = {"what": "PACE 2017 exact-track treewidth instances with n >= 500 and treewidth <= 500",
           "repository": "https://github.com/PACE-challenge/Treewidth-PACE-2017-instances",
           "commit": PACE_COMMIT, "license": "CC0", "selection": {"min_n": MIN_N, "max_treewidth": MAX_TW},
           "frozen": "17 November 2026, before any method was run on these instances", "instances": rows}
    with open(MANIFEST, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"{len(rows)} instances frozen in {MANIFEST}")


def build():
    doc = json.load(open(MANIFEST))
    os.makedirs(OUT, exist_ok=True)
    bad = 0
    for r in doc["instances"]:
        raw_xz = open(os.path.join(SRC, r["name"] + ".gr.xz"), "rb").read()
        if sha(raw_xz) != r["sha256_xz"]:
            print(f"  {r['name']}: the .gr.xz differs from the manifest")
            bad += 1
            continue
        text, n, m = convert(lzma.decompress(raw_xz))
        if sha(text) != r["sha256_gr"] or n != r["n"] or m != r["m"]:
            print(f"  {r['name']}: the converted graph differs from the manifest")
            bad += 1
            continue
        dst = os.path.join(OUT, r["name"] + ".gr")
        if not (os.path.exists(dst) and sha(open(dst, "rb").read()) == r["sha256_gr"]):
            tmp = dst + ".tmp"
            with open(tmp, "wb") as f:
                f.write(text)
            os.replace(tmp, dst)
    print(f"{len(doc['instances']) - bad} of {len(doc['instances'])} PACE instances in {OUT} match the manifest")
    return bad


def names():
    """The family in the order a round visits it (the manifest's order)."""
    return [r["name"] for r in json.load(open(MANIFEST))["instances"]]


def treewidths():
    return {r["name"]: r["treewidth"] for r in json.load(open(MANIFEST))["instances"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", metavar="CLONE")
    a = ap.parse_args()
    if a.freeze:
        freeze(a.freeze)
    sys.exit(1 if build() else 0)
