# Statements in frozen files that the thesis words differently

The campaign's files cannot be changed while it runs. Four statements of `thesis300/METHOD.md` (sections 4.1 and 8) are not
repeated in the thesis as they stand; this note records why, so that the texts are not quoted against each other.

1. **Minimum spanning trees by a pipelined Kruskal's algorithm run "on a synapse graph that stays fixed while it runs", and
   "none uses synapse creation as the computation itself"** (METHOD.md, lines 894 to 897). The first half is wrong for this
   paper. Chong, Qu, Li and Zhang (arXiv 2505.10771, version 2) re-target the synapses of a source neuron while their spiking
   union-find runs ("modifies the synaptic connections of the source", section III-B), in simulation, and they name platforms
   with structural plasticity. They neither create synapses by a rule of coincidence nor prove what a network without rewiring
   would need. The thesis says: rewiring as an algorithmic step has been proposed before; here synapses are created by a local
   coincidence rule, the created synapses are the result, and the cost of not creating them is proved.

2. **"creating synapses during a computation is outside that model as far as I have read it"** (lines 898 to 901). The second
   version of the paper (Aimone, arXiv 2507.17886, 13 March 2026) says so itself: among the "cases which are not immediately
   compatible with the current formulation" it lists "Structural plasticity, such as adult neurogenesis, for which
   pre-allocation of synapses is not possible" (section 2.2). The thesis quotes that.

3. **The reference "Science Advances, 4 December 2026"** (lines 901 to 902, marked there as not yet read). The paper is
   J. B. Aimone, *A structure-trace framework for identifying neuromorphic computing advantages*, Science Advances 12, eaej6790
   (2026), https://www.science.org/doi/10.1126/sciadv.aej6790. It could not be opened with the tools used here. **It has to be
   read in full before the thesis is final**: if it treats circuits that change while they run, the related-work section
   (Chapter 3) and the claim of novelty have to be revised.

4. **Proposition 8** (section 4.1). The fixed network of that proposition is told, "at every elimination", the label of the neuron
   that fired. The statement does not say when; if the network could choose the times, the times could carry the information that
   the proof says has to cross the path. The proposition holds as stated for announcements at times fixed in advance, as in the
   network of section 4.2, whose cycles all have the same length. The thesis uses Proposition 8' of `ADDENDUM-N.md` instead: no
   announcements, a public ordering, only the step degrees as the task, and a bus that the fixed network may use.

Work that neither METHOD.md nor the first version of the addendum cited, and that the thesis has to discuss:

- Michail, Skretas and Spirakis, *Distributed computation and reconfiguration in actively dynamic networks* (PODC 2020; arXiv
  2003.03355): networks whose nodes may activate edges between nodes at distance two compute in logarithmic instead of linear
  time. The closest relative of Proposition 17.
- Chang, Buluc and Demmel, *Parallelizing the approximate minimum degree ordering algorithm* (arXiv 2504.17097, 2025), and Liu,
  *Modification of the minimum-degree algorithm by multiple elimination* (ACM TOMS 1985): many vertices of nearly smallest degree
  eliminated per round. The closest relatives of the adaptive threshold (Proposition 16).
- Kwisthout and Donselaar (2020), Date et al. (2021) and Verzi et al. (2018): complexity and computation of spiking networks.
- Kay, Date and Schuman (NICE 2020): spanning trees with a network that is reconfigured between iterations.

Nothing else in the frozen files is contradicted by the thesis. The thesis reports more than METHOD.md on three points, all
additions: the time of the network, the network under all constraints of a digital chip, and the energy estimate.
