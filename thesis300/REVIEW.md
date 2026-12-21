# Review of the thesis method by five specialists, and what was done about it

*21 December 2026. Everything here rests on development instances (the three ESA instances and synth-1 to
synth-30); the 300 test instances and the PACE family are still locked, and no method has run on them. Numbers are
from `METHOD.md` (sections cited), `PROTOCOL.md`, `dev/` and the sheet tabs Thesis300 and Thesis300 data.*

The review was run as five roles over the same material: a specialist in gradient-boosted trees, one in
neuromorphic computing and spiking networks, one in multi-objective optimisation, the problem's creator (who knows
how the instances were made and what the score rewards), and an orchestrator who collected every result and
decided what to run. Each role states what it finds strong, what it finds weak, what was done in this round, and what
is left.

## 1. The evidence, collected by the orchestrator

| Claim | Evidence | Where |
|---|---|---|
| SpikeTorso after 3 CPU-minutes beats the best of the nine other methods after 16 CPU-hours | 33 of 33 development instances; median lead 0.53% (small 0.03%, medium 0.79%, large 0.58%) | METHOD 6.2; Thesis300 data rows 1213 to 1245 |
| It passes the ESA leaderboard's first place on all three ESA instances | small-graph by 1 (3 min), large-graph by 5,641 (3 min), medium-graph by 4,587 (10 min; behind by 344 at 3 min) | METHOD 6.1; Thesis300 rows 89 to 92 |
| It beats the OLA 2027 study's longest runs (about 718.5 CPU-hours per run) | all three ESA instances, at the same run lengths as above | METHOD 6.1 |
| The decoder is exact | identical degrees to the engine; an independent numpy decoder picks the same neuron at every step; two fixed-synapse protocols give the same orderings | `campaign/tests/test_gbs_decoder.py`, `test_relay_snn.py` |
| The readout is exact and costs a few per cent of a rollout | Propositions 1 and 2; exhaustive test on 206 graphs and 601,920 orderings | METHOD 3 |
| Synapse creation is the cheap exact protocol | fixed synapses with relays cost 405 to 186,148 times its events; element lists 23 to 821 times | METHOD 4.1 |
| Frozen networks transfer within a family | no learning, about 25 s per large instance: ahead of the 16-hour best on 10 of 10 large instances and of the start anchor on 10 of 10; ahead of the 1-hour best on 9 of 10 medium; nothing on small | METHOD 6.8 |
| Scores are close to provable optimality on two families | certified gaps: small family median 0.56%, large 2.91%; medium 14.0% (bound weak) | METHOD 6.9 |

Not yet evidence: anything about the test set. The protocol's primary outcome (wins at 4 hours on 300 instances)
decides the thesis's main claim, and the dev numbers are the expectation it is read against.

## 2. Neuromorphic computing and spiking networks

**Strong.** The method is a real spiking formulation, not a network that only borrows the name: winner-take-all by
latency, one spike per neuron, inputs that are counts and spike times available at the neuron, and a coincidence
rule for structural plasticity that is exactly the elimination game. The decoder is event-driven and exact. The new
protocols answer the question a hardware reviewer asks first, "what if the chip cannot create synapses?", with
measurements: relays flood a component that spans the whole graph (10^5 times the events on large-graph), element
lists cut that to 10^2 to 10^3 times, and only growing synapses keep the cost at the filled graph's size. That turns
structural plasticity from a modelling convenience into the reason the network is cheap. The precision study
(12-bit weights lose nothing; 8 bits can lose 29 per cent on one network; `gbs-w8` learns under 8 bits) is the kind of
analysis hardware papers usually skip.

**Weak.** No chip was used, so there are no energy or latency numbers, and event counts are not energy on a clocked
chip (METHOD 4 says so). The separation in section 4.1 is measured, not proved. Learning is a CPU-side outer loop
(evolution strategies and node perturbation on one scalar per rollout), standard as rules go.

**Done in this round.** The relay decoder and the element-list decoder (`campaign/relay_snn.py`), their equivalence
tests, the cost table of section 4.1, and an audit in the protocol that repeats the equivalence and the counts on
test instances with the final networks.

**Left.** The step that would move this part from good to outstanding is one of: (a) a run on hardware with
synaptic rewiring (structural plasticity has run in software on SpiNNaker, Bogdan et al. 2018; on a chip without it
the filled graph can be pre-provisioned and gated, at the crossbar cost METHOD section 4 gives); or (b) a theorem: a lower bound on the spikes any
fixed-synapse protocol with bounded memory per neuron needs for exact elimination, matching P2 or P3 on some family.
The measured separation is the evidence such a theorem would explain. Neither is needed for the campaign.

## 3. Multi-objective optimisation

**Strong.** The method treats the front as one problem per width, which is the right decomposition for this
score, and the readout exploits it: every ordering is a tree decomposition, and every connected part with small
bags is a torso, so one pass gives a point at every width. Hypervolume subset selection is exact (dynamic
programming). The new certified ceiling is the first upper bound for this problem that depends on the width: five
bounds per width, among them a new lemma (a set whose non-adjacent pairs are joined by w + 1 disjoint paths keeps at
most w + 1 vertices in a torso of width w), all checked against exhaustive search. It proves some points optimal for
their width: on small-graph the points at widths 0, 1 and 15; on large-graph the six points at widths 299 to 499.

**Weak.** On the medium family the ceiling is far above every method (gap 10 to 14 per cent) because nothing
certifies the treewidth of its random part (lower bound 63 to 73, best widths found 229 to 294). On the small family
the remaining gap sits at widths 2 to 14, where the bounds are near zero but the best heads hold hundreds of
vertices. So "within 0.4 per cent of optimal" is true on small-graph and false as a family-wide statement for medium.

**Done in this round.** `bound_width.py` (packing, edge counting, connectivity, linked sets with max-flow pruning,
exact grid recognition), the score cap at 501 handled, certificates written, an exhaustive-search test
(`thesis300/tests/test_bound_width.py`), the development gap table, and the gap as a reported outcome of the campaign.

**Left.** Two bounds would tighten the ceiling where it is loose. For grid blocks, a vertex-isoperimetric argument
(a separator of s < k vertices in a k x k grid cuts off at most s(s - 1) vertices; with the balanced-separator lemma
this keeps at most 2(w + 1)^2 vertices of the grid in a torso of width w), worth an estimated two thousand of the
seven thousand still open on small-graph. For random parts, expansion or spectral certificates of treewidth; on these
graphs the low-degree vertices make the spectral gap small, so this is research, not a weekend's work. Exact
per-width optima on a few small instances (by integer programming) would show how much of each gap is the bound's.

## 4. Gradient-boosted trees

**Strong.** The trees' role was decided by results, as the thesis rule asks: regression trees in the neurons'
potentials are an option that phase A switches on only if it beats the linear potential on at least 23 of 33
instances with no negative family median. On the development ablations (three instances, one seed) trees were ahead
on all three by 2 to 1,141, inside the spread between seeds (seed 2 of the plain method beat trees on two of the
three), so the default stays linear and the rule, fixed in advance, will settle it on the campaign machine. The
gradient-boosting work of this thesis that does show a controlled effect is elsewhere and untouched: on the branch
`test/gbdt-novelty`, GBDT-guided growth in set space won 8 to 0 on medium-graph and 8 to 0 on large-graph against the
same search without trees (equal pass budget, isolated pools, p = 0.0078 each), while a GBDT move-ranker for the
endpoint lost (pooled 3 to 20, p = 0.00049), and both are reported.

**Weak.** Inside SpikeTorso the trees have not earned their place, and the thesis should not imply they have. The
best scores on all three ESA instances now belong to the spiking method, not to the GBDT-guided search (medium-graph:
-1,749,709 against the branch's -1,746,936).

**Done in this round.** Nothing changed in the trees, deliberately: changing the phase-A rule after seeing
development data would be a forking path.

**Left.** For the thesis text: a chapter on GBDT-guided set-space growth as a separate contribution, with its
controlled ablations, and a short account of why trees inside the neurons did not help. A likely reason, not yet measured: the
trees' only extra inputs are progress and target width, and the per-width specialists already condition on the target. A possible later study, not part of the campaign: distilling a learned spiking
network into a small tree ensemble to explain which inputs decide the firing order.

## 5. The problem's creator

**Strong.** The score rewards the endpoint (85 to 99.8 per cent of it is the elimination width of the whole graph)
and then a staircase of heads; the method's readout reads exactly that staircase. The test families come from the
generators of the development instances with new seeds, the PACE family adds graphs no generator made, and the
lock on the test set is enforced in code (`zeroshot300.py` refuses a test instance without the unlock file).

**Weak, found in this round.** small-graph is not a typical member of its family: it is eight square grids (8 x 8 to
15 x 15) joined by a tree, its treewidth is exactly 15, while the generator of synth-1 to synth-3, synth-8 to synth-14
and of the 100 small test instances makes one block of about 1,150 vertices with treewidth bound 5 and best width 10.
This is why the networks frozen on small-graph do not transfer to the small family, and it means the small test
family measures something different from the ESA small instance. The medium and large families are rewirings of one
template each, so they test new graphs with old statistics.

**Done in this round.** The structure is recorded (METHOD 6.8 and 6.9), the grid recognition gives small-graph's
exact treewidth, and phase Z decodes the PACE family with all three frozen sets so that transfer to unfamiliar
structure is measured, not assumed.

**Left.** An exploratory family outside the protocol, after the campaign, labelled as such: graphs built like
small-graph (grids joined by a tree), random regular graphs and planar triangulations, to show where the method and
the frozen networks stop working.

## 6. The orchestrator's synthesis

**What the thesis is about.** The problem fixes the direction: the spiking method beats every other method on every
development instance after minutes, so the thesis is centred on it, with the gradient-boosting work as a second,
smaller contribution. Its core is one idea in three layers: elimination with fill-in is a spiking network with
structural plasticity (exact, and the cheapest exact protocol), its decomposition is read as a whole front (exact,
one pass), and what it learns is a rule for a family of graphs (frozen networks transfer). The certified ceilings
say how much of each score is proved.

**Proposed chapters.** 1 Introduction. 2 Torso decompositions and the bi-objective score. 3 Torso extraction: the
readout theorem and its algorithm. 4 Certified per-width ceilings and the linked-set lemma. 5 Gradient-boosted
trees for set-space search (branch `test/gbdt-novelty`). 6 SpikeTorso: the spiking elimination network, its three
exact protocols and their costs. 7 Learning: per-width specialists, plasticity and transfer. 8 The pre-registered
campaign on 300 test instances and the PACE family. 9 Limitations and what hardware would need. Appendices: proofs,
protocol, reproducibility.

**Novelty, rated on the evidence so far** (10 is a result that changes a field; a strong thesis at a leading
department typically has one contribution at 8 or more and several at 6 to 7):

| Contribution | Rating | What would raise it |
|---|---:|---|
| Torso extraction as a readout (Propositions 1 and 2, one pass for all widths) | 7 | used by other methods in the campaign's readout controls (phase R) |
| Spiking elimination with structural plasticity, exact decoder, three protocols and their measured separation | 7.5 | a lower-bound theorem for fixed synapses, or a hardware run: 8.5 |
| Learning: per-width specialists with threshold plasticity | 5 | |
| Frozen networks transferring within a family | 6.5 | holding on the test families (phase Z): 7.5 |
| Certified per-width ceilings and the linked-set lemma | 6.5 | tighter medium bound; exact optima on small instances |
| Results | 8 on development | the primary outcome on the test set: the thesis's main claim stands or falls there |

Overall about 7.5 now. The two things that would carry it to 8 or more are not more tuning: the pre-registered test
result, and a theorem (or a chip) behind the claim that structural plasticity is what makes spiking elimination
cheap.

**Risks.** The test families resemble the development ones, so a test win says less about other graphs (the PACE
family and the exploratory family answer this in part). On the large synthetic family the start anchor alone
already beats the 16-hour best on half the instances, so wins there must be read with the anchor beside them, as the
protocol does. The ESA-instance comparisons are single runs. The medium ceiling is loose.

**Run plan.** (1) Bring the branch `thesis/gbs-spiking` up to date on the Mac from the bundle and push it. (2) On the
campaign server: install, phase A on the development set at 1 and 2 hours, apply the phase-A rule, record it in
`DEVIATIONS.md`, freeze. (3) Unlock; run phase Z (about 3 CPU-hours) and compute the ceilings; start phases B, P,
C, R, D, G with E alongside and the ESA long runs. Without phase F the campaign needs about 32,500 CPU-hours (48 days
on 28 cores) and 1,332 GPU-hours. (4) Fill the tabs Thesis300 and Thesis300 data from `aggregate300.py` as levels
complete; the development rows already there stay as the reference.
