#!/usr/bin/env python3
"""
resources.py -- what the decompositions and the networks of the addendum's runs cost a spiking network: spikes, fan-in, rounds,
time steps, and an energy estimate (ADDENDUM-N.md, sections 5.3 and 5.4).

    python3 neuro/resources.py                 every final submission of neuro/runs/: resources of its endpoint ordering; the
                                               audit on the fixed sample
    python3 neuro/resources.py --no-audit      the resources only (fast)
    python3 neuro/resources.py --brian         the audit runs every learned network in Brian 2 as well (needs brian2)
    python3 neuro/resources.py --level 180     the submissions of another level than the last (development use)
    python3 neuro/resources.py --sample a,b    the audit on other instances than the fixed sample (development use)

For the endpoint ordering of every run (the decision vector with the smallest head):
    spikes       sum of the step degrees = edges of the filled graph (METHOD.md, Proposition 3)
    fan-in       the largest step degree of the whole ordering
    height       of its elimination tree: the rounds in which local competition executes it (Proposition 9)
    shortest     the fewest rounds for the same filled graph (Jess and Kees), with at most that width and those spikes
    n / shortest what executing a known ordering in parallel saves: one neuron at a time a known ordering takes n turns and
                 needs no competition at all, since every neuron can count until its turn comes
The audit (first two instances of every group, the three ESA instances, synth-1, synth-4 and synth-6; SpikeTorso-N's final
checkpoint):
    network      the learned endpoint network, with its 8-bit weights and 16-bit offsets, is run spike by spike
                 (neuro/thr_spikes.py) and must equal the decoder in every neuron, round, synapse, bid and time step. Its time
                 and its energy estimate stand beside those of the same network under a winner-take-all, one neuron per cycle
    execution    the shortest ordering of the submission's endpoint is executed by counters (neuro/chip.py) and must fire the
                 decoder's neurons in the decoder's rounds. Its time stands beside the same ordering executed one neuron at a time
"""
from __future__ import annotations

import csv
import json
import os
import pickle
import statistics as st
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "thesis300"))
sys.path.insert(0, HERE)

import par_engine as pe          # noqa: E402
import thr_engine as th          # noqa: E402
import thr_spikes                # noqa: E402
import chip                      # noqa: E402
import energy                    # noqa: E402
import config300 as C            # noqa: E402
import analyze_n as AN           # noqa: E402

ge, te = pe.ge, pe.te
RESULTS = os.path.join(HERE, "results")
SAME = ("rounds", "steps_without_bid", "elimination_deliveries", "pair_operations", "synapses_created", "bids_sent",
        "bids_delivered", "live_rounds", "live_steps_without_bid", "largest_round", "echo_steps", "live_echo_steps")


def endpoint(doc):
    dv = min(doc["decisionVector"], key=lambda v: v[-1])
    return np.asarray(dv[:-1], dtype=np.int32), int(dv[-1])


def resources_of(eng, perm, t):
    n = eng.n
    deg, _ = eng.eval(perm, abort_cap=False)
    r, q = pe.shortest(eng, perm, deg)
    dq, _ = eng.eval(q, abort_cap=False)
    hq = pe.height(eng, q)
    return {"n": n, "m": eng.m, "head": t, "width": int(deg[t:].max()) if t < n else 0, "fan_in": int(deg.max()),
            "spikes": int(deg.sum()), "height": pe.height(eng, perm), "shortest_rounds": hq, "shortest_fan_in": int(dq.max()),
            "shortest_spikes": int(dq.sum())}, q, dq


def audit_one(inst, rd):
    eng = te.Engine(C.instance_path(inst))
    n = eng.n
    ck = pickle.load(open(os.path.join(rd, "ckpt.pkl"), "rb"))
    p, spec = ck["params"], ck["method_state"]["spec"]
    out = {"instance": inst, "n": n}
    stat = np.zeros((n, 1), dtype=np.float32)
    dec = th.ThresholdDecoder(eng, stat, p["res"], p["step"], p["jump"])
    doc = json.load(open(os.path.join(rd, "best.json")))
    perm0, t = endpoint(doc)
    res, q, dq = resources_of(eng, perm0, t)
    # the endpoint network: the specialist whose rollout has the width of the submission's endpoint; else the narrowest one
    best = None
    for w in sorted(spec or {}):
        sp = spec[w]
        pol = ge.Policy.from_state(sp["pol"])
        W, B = th.chip_network(pol, sp["bias"], pol.ns, p["res"])
        perm, deg, bad = dec.decode_integers(W, B, 0)
        if bad < 0 and (best is None or int(deg.max()) < best[0]):
            best = (int(deg.max()), W, B)
        if bad < 0 and int(deg.max()) <= res["fan_in"]:
            break
    if best is not None:
        _, W, B = best
        dec.decode_integers(W, B, 0)                                 # once more for the clock (caches are warm)
        t0 = time.process_time()
        for _ in range(5):
            perm, deg, bad = dec.decode_integers(W, B, 0)
        cpu = (time.process_time() - t0) / 5
        c = dec.counts()
        r = thr_spikes.run(eng, W, B, p["res"], p["step"], p["jump"])
        ok = (r is not None and r["perm"] == perm.tolist() and r["deg"] == deg.tolist()
              and r["round_of"] == dec.round_of.tolist() and all(r["counts"][k] == c[k] for k in SAME))
        out["network"] = {"identical": bool(ok), "width": int(deg.max()), "rounds": c["rounds"], "weights": W.tolist(),
                          "largest_offset": 0 if B is None else int(np.abs(B).max()), "decoder_cpu_s": cpu,
                          "time_steps_together": th.time_steps(c, n), "time_steps_one_by_one": th.time_steps(c, n, False),
                          "winner_take_all_steps": th.sequential_steps(n), "elimination_deliveries": c["elimination_deliveries"],
                          "bids_delivered": c["bids_delivered"], "synapses_created": c["synapses_created"]}
        if r is not None:
            seq = energy.one_by_one_energy(deg, th.sequential_steps(n) // n, c["synapses_created"])
            if "--brian" in sys.argv:
                import brian_thr
                out["network"]["brian"] = brian_thr.compare(eng, W, B, p["res"], p["step"], p["jump"])
            out["network"].update({"counts": r["counts"],
                                   "energy_grown_J": energy.threshold_energy(r["counts"], n, crossbar=False)["total"],
                                   "energy_crossbar_J": energy.threshold_energy(r["counts"], n)["total"],
                                   "winner_take_all_energy_at_least_J": seq["total"], "cpu_energy_J": energy.cpu_energy(cpu)})
    # the shortest execution of the endpoint's decomposition (Proposition 14) by counters, against the decoder with local
    # competition whose thresholds are the positions
    pos = np.empty(n, dtype=np.int64)
    pos[q] = np.arange(n)
    dinf = pe.ParDecoder(eng, stat, window=float("inf"))
    dinf.inhibit_capped = True
    perm, deg, bad = dinf.decode(ge.Policy(1, 3), 0, (-pos).astype(np.float32))
    r = chip.run_execution(eng, q, tagged=True)                      # the neurons of a round fire together
    ok = r is not None and np.array_equal(r[0], perm) and np.array_equal(r[2], dinf.round_of) \
        and dinf.rounds == res["shortest_rounds"] and np.array_equal(r[1], deg)
    out["execution"] = {"identical": bool(ok), "rounds": dinf.rounds, "width": int(dq.max()),
                        "time_steps_together": r[3]["time_steps"] if r is not None else None,       # test, fire, echoes, update
                        "time_steps_one_by_one": 4 * n, "spikes": int(dq.sum())}
    return out


def main():
    global RESULTS
    AN.RUNS = os.path.abspath(AN.option("--runs", AN.RUNS))
    RESULTS = os.path.abspath(AN.option("--results", RESULTS))
    AN.TABLES = os.path.abspath(AN.option("--tables", AN.TABLES))
    AN.PREFIX = AN.option("--prefix", AN.PREFIX)
    source = AN.option("--source", "")
    os.makedirs(RESULTS, exist_ok=True)
    rows = AN.read_levels()
    top = int(AN.option("--level", max((k[3] for k in rows), default=0)))      # the last level unless --level is given
    if not rows:
        print("no stored level submissions in neuro/runs/ yet")
        return 0
    out = []
    for key in sorted(rows):
        inst, variant, seed, lv = key
        if lv != top or seed != 1:
            continue
        doc = json.load(open(rows[key]["file"]))
        if not doc["decisionVector"]:
            continue
        perm, t = endpoint(doc)
        res, _, _ = resources_of(te.Engine(C.instance_path(inst)), perm, t)
        out.append({"instance": inst, "group": "/".join(AN.group_of(inst)), "variant": variant, **res})
    with open(os.path.join(RESULTS, "resources.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    body = []
    for g, gname in AN.GROUPS:
        for variant in ("na", "spk"):
            sel = [r for r in out if r["variant"] == variant and g in r["group"].split("/")]
            if not sel:
                continue
            med = lambda k: st.median(r[k] for r in sel)     # noqa: E731
            ratio = st.median(r["n"] / r["shortest_rounds"] for r in sel)
            body.append([gname, AN.LABEL[variant], len(sel), f"{med('n'):.0f}", f"{med('width'):.0f}", f"{med('spikes'):,.0f}",
                         f"{med('height'):.0f}", f"{med('shortest_rounds'):.0f}", f"{ratio:.1f}"])
            print(f"{gname:<24} {AN.LABEL[variant]:<14} {len(sel)} endpoint orderings: median width {med('width'):.0f}, spikes "
                  f"{med('spikes'):,.0f}, tree height {med('height'):.0f}, shortest execution {med('shortest_rounds'):.0f} rounds, "
                  f"n / rounds {ratio:.1f}", flush=True)
    AN.write_table(AN.PREFIX + "resources.tex", ["Instances", "Method", "Runs", "n", "Width", "Spikes", "Tree height",
                                                   "Fewest rounds", "n / rounds"], body, source)
    if "--no-audit" in sys.argv:
        return 0
    sample = list(C.OFFICIAL) + [x for x in C.DEV_SYNTH if x in ("synth-1", "synth-4", "synth-6")]
    sample += [f"{x}{i:03d}" for x in "SML" for i in (1, 2)] + C.PACE[:2] + C.HARD[:2]
    if AN.option("--sample", ""):
        sample = AN.option("--sample", "").split(",")
    audits = []
    for inst in sample:
        rd = os.path.join(AN.RUNS, inst, "na")
        if not (os.path.exists(os.path.join(rd, "levels", f"L{top}s.json")) and os.path.exists(os.path.join(rd, "ckpt.pkl"))):
            continue
        a = audit_one(inst, rd)
        audits.append(a)
        net, ex = a.get("network", {}), a["execution"]
        print(f"audit {inst}: learned network equal spike by spike: {net.get('identical', 'not run')}"
              + (f", {net['time_steps_together']:,} time steps ({net['winner_take_all_steps']:,} under a winner-take-all)" if net else "")
              + (f", Brian 2 equal: {net['brian']['identical']} ({net['brian']['time_steps']:,} steps one by one)" if net.get("brian") else "")
              + f"; shortest ordering in {ex['rounds']} rounds, equal: {ex['identical']}", flush=True)
    with open(os.path.join(RESULTS, "audit.json"), "w") as f:
        json.dump(audits, f, indent=1)
    net_rows, energy_rows, ex_rows = [], [], []
    for a in audits:
        x, e = a.get("network"), a["execution"]
        if x and "energy_grown_J" in x:
            net_rows.append([a["instance"], f"{a['n']:,}", x["width"], f"{x['rounds']:,}", f"{x['time_steps_together']:,}",
                             f"{x['time_steps_one_by_one']:,}", f"{x['winner_take_all_steps']:,}",
                             f"{x['winner_take_all_steps'] / x['time_steps_together']:.1f}", f"{x['bids_delivered']:,}",
                             f"{x['elimination_deliveries']:,}", "yes" if x["identical"] else "NO"])
            energy_rows.append([a["instance"], f"{1e3 * x['energy_grown_J']:.2f}", f"{1e3 * x['energy_crossbar_J']:.2f}",
                                f"{1e3 * x['winner_take_all_energy_at_least_J']:.2f}", f"{1e3 * x['cpu_energy_J']:.1f}"])
        ex_rows.append([a["instance"], f"{a['n']:,}", e["width"], f"{e['rounds']:,}", f"{e['time_steps_together']:,}",
                        f"{e['time_steps_one_by_one']:,}", f"{e['time_steps_one_by_one'] / e['time_steps_together']:.1f}",
                        f"{e['spikes']:,}", "yes" if e["identical"] else "NO"])
    AN.write_table(AN.PREFIX + "network.tex", ["Instance", "n", "Width", "Rounds", "Steps", "one by one", "Winner-take-all",
                                                 "Factor", "Bids deliv.", "Elim. deliv.", "Equal"], net_rows, source)
    AN.write_table(AN.PREFIX + "energy.tex", ["Instance", "Grown (mJ)", "Crossbar (mJ)", "Winner-take-all, at least (mJ)",
                                                "Processor (mJ)"], energy_rows, source)
    AN.write_table(AN.PREFIX + "execution.tex", ["Instance", "n", "Width", "Rounds", "Steps", "one at a time", "Factor", "Spikes",
                                                   "Equal"], ex_rows, source)
    bad = [a["instance"] for a in audits if not a["execution"]["identical"] or not a.get("network", {}).get("identical", True)
           or not (a.get("network", {}).get("brian") or {"identical": True})["identical"]]
    print(f"audit: {len(audits)} instances, {len(bad)} with a difference {bad if bad else ''}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
