"""
energy.py -- what the counts of a rollout would cost on a digital neuromorphic chip, as an estimate.

(threshold_energy: the network with one adaptive threshold, neuro/thr_spikes.py; known_order_energy: a known ordering;
chip_energy: the first design's protocols, neuro/chip.py.)

No chip was used for this work. This file turns the event counts of neuro/chip.py into energy with the per-event
figures that Intel published for Loihi (Davies et al., "Loihi: a neuromorphic manycore processor with on-chip
learning", IEEE Micro 38(1), 2018, Table 2; pre-silicon measurements at 0.75 V):

    synaptic spike operation     23.6 pJ   (3.5 ns)
    synaptic update (learning)  120   pJ   (6.1 ns)
    neuron update, active        81   pJ   (8.4 ns)
    neuron update, inactive      52   pJ   (5.3 ns)

What the estimate counts (dynamic energy of events only):
    every live neuron is updated at every time step (a clocked chip), at the inactive cost, and at the active cost in
        the steps in which it sends a spike;
    every spike that crosses a synapse or a provisioned synaptic site is one synaptic spike operation;
    every synapse that a coincidence creates, and every synaptic site whose comparison is decided in the local
        competition, is one synaptic update.
What it leaves out: static power, the routing mesh, the host, and the time a chip needs per time step. It is a lower
bound on what the events cost at these figures, not a measurement, and it says nothing about another chip.

The processor's side is a measurement of CPU time multiplied by an assumed power per busy core (default 7.8 W: the
125 W design power of the campaign server's Xeon Gold 6130 over its 16 cores). Both sides are orders of magnitude.
"""
from __future__ import annotations

LOIHI_2018 = {"synaptic_spike_op_pJ": 23.6, "synaptic_update_pJ": 120.0, "neuron_active_pJ": 81.0,
              "neuron_inactive_pJ": 52.0}
CPU_WATT_PER_CORE = 125.0 / 16


def chip_energy(c, k=LOIHI_2018, crossbar=True):
    """Energy in joules of the counts c of chip.run, by component. crossbar: the echo of a receiver reaches every
    provisioned site of its row (a dense crossbar); False counts only the sites that see a coincidence (a chip that
    creates synapses)."""
    spikes = (c["threshold_spikes"] + c["inhibitory_spikes"] + c["competition_spikes"] + c["elimination_spikes"]
              + c["echo_spikes"] + c.get("counter_spikes", 0))
    deliveries = (c["threshold_spikes"] + c["inhibitory_deliveries"] + c["competition_deliveries"]
                  + c["elimination_deliveries"] + c.get("counter_spikes", 0)
                  + (c["echo_deliveries_crossbar"] if crossbar else 2 * c["pair_operations"]))
    updates = 2 * c["synapses_created"] + c["site_decisions"]
    pj = {
        "neurons": c["neuron_updates_clocked"] * k["neuron_inactive_pJ"]
        + spikes * (k["neuron_active_pJ"] - k["neuron_inactive_pJ"]),
        "competition": (c["threshold_spikes"] + c["inhibitory_deliveries"] + c["competition_deliveries"])
        * k["synaptic_spike_op_pJ"] + c["site_decisions"] * k["synaptic_update_pJ"],
        "elimination": (c["elimination_deliveries"] + c.get("counter_spikes", 0)
                        + (c["echo_deliveries_crossbar"] if crossbar else 2 * c["pair_operations"]))
        * k["synaptic_spike_op_pJ"] + 2 * c["synapses_created"] * k["synaptic_update_pJ"],
    }
    out = {name: v * 1e-12 for name, v in pj.items()}
    out["total"] = sum(out.values())
    out["spikes"] = spikes
    out["deliveries"] = deliveries
    out["synaptic_updates"] = updates
    return out


def threshold_energy(c, n, crossbar=True, k=LOIHI_2018):
    """Energy in joules of one rollout of the network with one adaptive threshold, from the counts of thr_spikes.run, spikes
    carrying their source. Every live neuron is updated in every time step; a spike is charged at its sender, and once for every
    synapse (or, on a crossbar, every provisioned site of the row that an echo reaches) that it crosses; the bit that the whole
    network shares is one inhibitory spike per round, delivered to every live neuron; the search for the first level is charged
    with half the neurons spiking in each of its 24 bits. Integer arithmetic inside a neuron update is not charged apart."""
    import thr_engine as th
    updates = th.START_STEPS * n + c["live_steps_without_bid"] + th.ROUND_STEPS * c["live_rounds"] + c["live_echo_steps"]
    echoes = c["elimination_deliveries"]                         # a receiver echoes every elimination spike it hears once
    start = 12 * n
    spikes = c["bids_sent"] + n + echoes + c["rounds"] + start
    crossings = (c["bids_delivered"] + c["elimination_deliveries"] + c["live_rounds"] + start
                 + (c["echo_deliveries_crossbar"] if crossbar else 2 * c["pair_operations"]))
    pj = (updates * k["neuron_inactive_pJ"] + spikes * (k["neuron_active_pJ"] - k["neuron_inactive_pJ"])
          + crossings * k["synaptic_spike_op_pJ"] + 2 * c["synapses_created"] * k["synaptic_update_pJ"])
    return {"total": pj * 1e-12, "neuron_updates": updates, "spikes": spikes, "deliveries": crossings}


def one_by_one_energy(deg, steps_per_neuron, synapses_created, k=LOIHI_2018):
    """The same for a network that fires one neuron per cycle of steps_per_neuron time steps, without the spikes of its
    competition (they depend on the potentials): at least this much. deg: the ordering's step degrees."""
    n = len(deg)
    updates = steps_per_neuron * (n * (n + 1) // 2)
    pj = (updates * k["neuron_inactive_pJ"] + int(sum(int(d) for d in deg)) * k["synaptic_spike_op_pJ"]
          + 2 * synapses_created * k["synaptic_update_pJ"])
    return {"total": pj * 1e-12, "neuron_updates": updates}


def cpu_energy(cpu_seconds, watt=CPU_WATT_PER_CORE):
    return cpu_seconds * watt
