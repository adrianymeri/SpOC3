#!/usr/bin/env python3
"""
audit300.py -- the neuromorphic audit of PROTOCOL.md, section 6, once, after the campaign.

On the first ten test instances of each family it takes three networks from the final checkpoint of SpikeTorso's run
(the specialists of the smallest, a middle and the largest width) and decodes each twice: with the engine
(campaign/engine/gbs_engine.c, the network that grows synapses) and with the relay decoder, which gets every degree from
spikes over the graph's own synapses (campaign/relay_snn.py). Both must fire the neurons in the same order. On the way
it counts the events of the three protocols of METHOD.md, section 4.1:

    P1  growing synapses                 spikes delivered; pair operations at the synapses
    P2  fixed synapses and relays        spikes over synapses
    P3  fixed synapses and element lists list reads and writes

    python3 thesis300/audit300.py        about half an hour on one core -> results/audit.csv, results/audit.json

A difference in an ordering is printed, marked in the table and makes the script end with code 1. Networks already in
results/audit.json are not decoded again.
"""

from __future__ import annotations

import csv
import json
import os
import pickle
import statistics
import sys
import time
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "campaign"))

import numpy as np  # noqa: E402

import config300 as C  # noqa: E402
import gbs_engine as ge  # noqa: E402
import torso_engine as te  # noqa: E402
from methods.gbsnn import GBS  # noqa: E402
from relay_snn import RelayDecoder  # noqa: E402

PER_FAMILY = 10
FIELDS = ["family", "instance", "n", "m", "width", "target", "same ordering", "P1 spikes delivered", "P1 pair operations",
          "synapses created", "P2 spikes", "P3 list reads and writes", "P2 / P1, spikes", "P2 / P1, all operations",
          "P3 / P1, spikes only", "P3 / P1, all operations"]


def checkpoint(run_dir):
    """The run's last readable checkpoint, or None."""
    for name in ("ckpt.pkl", "ckpt.prev.pkl"):
        try:
            with open(os.path.join(run_dir, name), "rb") as f:
                return pickle.load(f)
        except (OSError, EOFError, pickle.UnpicklingError):
            continue
    return None


def decoder(eng, params):
    """The decoder exactly as the run set it up (methods/gbsnn.py, _setup)."""
    m = GBS(SimpleNamespace(eng=eng), dict(params))
    m._setup()
    return m.dec


def network(eng, dec, rdec, w, sp):
    pol = sp["pol"] if isinstance(sp["pol"], ge.Policy) else ge.Policy.from_state(sp["pol"])
    tgt = int(sp["tgt"]) if sp.get("tgt") is not None else int(w)
    perm, deg, _ = dec.decode(pol, tgt, sp["bias"])
    p2, _, c = rdec.decode(pol, tgt, sp["bias"])
    same = p2 is not None and np.array_equal(perm, p2)
    d = deg.astype(np.int64)
    spikes, pairs = int(d.sum()), int((d * (d - 1) // 2).sum())        # Proposition 3: one spike per filled edge
    p3 = int(c["element_events"] + c["element_writes"])
    return {"n": eng.n, "m": eng.m, "width": int(w), "target": tgt, "same ordering": bool(same),
            "P1 spikes delivered": spikes, "P1 pair operations": pairs, "synapses created": 2 * (spikes - eng.m),
            "P2 spikes": int(c["synaptic_events"]), "P3 list reads and writes": p3,
            "P2 / P1, spikes": round(c["synaptic_events"] / max(1, spikes), 1),
            "P2 / P1, all operations": round(c["synaptic_events"] / max(1, spikes + pairs), 1),
            "P3 / P1, spikes only": round(p3 / max(1, spikes), 1),
            "P3 / P1, all operations": round(p3 / max(1, spikes + pairs), 1)}


def main():
    if not os.path.exists(os.path.join(C.STATE, C.UNLOCK)):
        sys.exit("the test set has not been opened: nothing to audit")
    os.makedirs(C.RESULTS, exist_ok=True)
    path = os.path.join(C.RESULTS, "audit.json")
    try:
        rows = json.load(open(path))
    except (OSError, ValueError):
        rows = []
    have = {(r["instance"], r["width"], r.get("checkpoint_budget_s")) for r in rows}
    insts = [i for f in C.FAMILIES for i in [x for x in C.TEST if C.FAMILY[x] == f][:PER_FAMILY]]
    missing = []
    for inst in insts:
        d = checkpoint(C.run_dir(inst, C.PROPOSED))
        spec = (d or {}).get("method_state", {}).get("spec")
        if not spec:
            missing.append(inst)
            continue
        ws = sorted(spec)
        budget = round(float(d["budget"]), 1)
        todo = [w for w in sorted({ws[0], ws[len(ws) // 2], ws[-1]}) if (inst, int(w), budget) not in have]
        if not todo:
            continue
        rows = [r for r in rows if r["instance"] != inst or r.get("checkpoint_budget_s") == budget]
        eng = te.Engine(C.instance_path(inst))
        dec = decoder(eng, d["params"])
        rdec = RelayDecoder(eng, dec)
        for w in todo:
            t0 = time.time()
            r = {"family": C.FAMILY[inst], "instance": inst, "checkpoint_budget_s": budget, **network(eng, dec, rdec, w, spec[w])}
            rows.append(r)
            print(f"{inst:12s} width {w:3d}: {'same ordering' if r['same ordering'] else 'DIFFERENT ORDERING'}; spikes P1 "
                  f"{r['P1 spikes delivered']:,}, P2 {r['P2 spikes']:,}; P3 {r['P3 list reads and writes']:,} ({time.time() - t0:.0f} s)", flush=True)
        with open(path + ".tmp", "w") as f:
            json.dump(rows, f, indent=1)
        os.replace(path + ".tmp", path)
    with open(os.path.join(C.RESULTS, "audit.csv"), "w", newline="") as f:
        out = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        out.writeheader()
        out.writerows(rows)
    bad = [r for r in rows if not r["same ordering"]]
    print(f"\n{len(rows)} networks decoded by both decoders, {len(rows) - len(bad)} with the same ordering"
          + (f"; no checkpoint for {', '.join(missing)}" if missing else ""))
    for f in C.FAMILIES:
        rr = [r for r in rows if r["family"] == f]
        if rr:
            md = lambda k: statistics.median(r[k] for r in rr)  # noqa: E731
            print(f"  {f:7s} {len(rr)} networks, medians: P1 delivers {md('P1 spikes delivered'):,.0f} spikes; P2 {md('P2 / P1, spikes'):,.1f} times as "
                  f"many ({md('P2 / P1, all operations'):,.1f} in all operations); P3 {md('P3 / P1, spikes only'):,.1f} ({md('P3 / P1, all operations'):,.1f})")
    if bad:
        print("DIFFERENT ORDERINGS:", [(r["instance"], r["width"]) for r in bad])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
