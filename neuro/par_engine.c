/*
 * par_engine.c -- the elimination network with local competition (neuro/ADDENDUM-N.md, section 2).
 *
 * The registered experiment uses it for executions of known orderings (window = infinity) and for the shortest execution of a
 * decomposition (te_par_jk). With a finite window it is the learning network of the first design (section 8), which the
 * adaptive threshold of thr_engine.c replaced.
 *
 * The campaign's decoder (campaign/engine/gbs_engine.c) lets one neuron fire per cycle: the one with the highest
 * potential in the whole network, found by a winner-take-all over all neurons. Here many neurons fire per round,
 * and neighbours settle among themselves who goes first.
 *
 * The rule. Let M be the highest potential among the neurons that can fire (a neuron with more than MAX_TW live
 * synapses cannot: the score's cap). In a round, a neuron fires if
 *     (1) its potential is at least M - window, and
 *     (2) no live synaptic neighbour has a higher potential (ties: the lower index).
 * The neurons that fire in one round are pairwise unconnected, so their eliminations commute; within a round they
 * are written out in index order, and the result is an ordinary elimination ordering with exact step degrees.
 *
 *   window = +infinity   pure local competition: no quantity is shared by the whole network. An ordering whose
 *                        positions are the potentials is executed in as many rounds as its elimination tree is
 *                        high (ADDENDUM-N.md, Proposition 9).
 *   window = w >= 0      the network shares one number, M (on a chip: a common threshold that falls until a neuron
 *                        answers), and the neurons within w of it compete locally. window = 0 lets the neurons
 *                        that tie for the highest potential fire together.
 * The campaign's decoder is the other end of this family: one neuron per round.
 *
 * Neurons above the cap. By default a neuron that cannot fire is silent: it does not inhibit its neighbours either,
 * as in the campaign's decoder, whose winner-take-all holds only the neurons that can fire. With inhibit_capped it
 * still inhibits; that is the rule under which an ordering that respects the cap is executed exactly, and if it
 * ever leaves no neuron able to fire, that round is decided by the default rule.
 *
 * The file includes gbs_engine.c, which includes torso_engine.c: the graph, the elimination state, the dendritic
 * inputs and the potentials are the campaign's own code, unchanged, and neither libtorso.so nor libgbs.so is
 * affected. Only networks without trees are decoded here (the campaign's default).
 *
 * Inputs. The ten live inputs are those of gbs_engine.c with one difference: the two spike times are measured in
 * rounds (round / n), which a neuron can count itself, not in positions of the ordering, which no neuron knows.
 *
 * Event-driven. The neurons that can fire are kept in a priority queue; a round visits only those within the window.
 * A neuron that is held back remembers one neighbour of higher potential (its dominator) and is compared with all
 * its neighbours again only when that one no longer dominates it.
 *
 * Counters of the last decode (te_par_stats):
 *   [0] rounds                    [1] spikes delivered (sum of step degrees)
 *   [2] pair operations (sum of d(d-1)/2: the synaptic sites that see a coincidence)
 *   [3] synapses created (fill)   [4] the largest number of neurons firing in one round
 *   [5] neuron updates (potentials recomputed)
 *   [6] local comparisons the event-driven decoder made
 *   [7] candidate ends: sum over rounds of the live synapses of the neurons within the window (the synapses along
 *       which a chip has to compare potentials in that round)
 *   [8] sum over rounds of the live neurons (neuron updates of a clocked chip, per time step of a round)
 *   [9] sum over rounds of the neurons within the window
 *   [10] rounds that inhibit_capped left without a neuron able to fire (decided by the default rule)
 */
#include "../campaign/engine/gbs_engine.c"

static int LC_n = 0;
static int32_t *LC_dom, *LC_fire, *LC_stack;
static int64_t LC_stats[11];

void te_par_stats(int64_t *out) { memcpy(out, LC_stats, sizeof LC_stats); }

static void lc_alloc(int n) {
    if (LC_n >= n) return;
    free(LC_dom); free(LC_fire); free(LC_stack);
    LC_dom = xmalloc(sizeof(int32_t) * n); LC_fire = xmalloc(sizeof(int32_t) * n);
    LC_stack = xmalloc(sizeof(int32_t) * (n + 2));
    LC_n = n;
}

static inline int lc_above(int a, int b) {                 /* does a's potential beat b's */
    const float ka = Z_key[a], kb = Z_key[b];
    return ka > kb || (ka == kb && a < b);
}

/* a live neighbour of y whose potential beats y's (and, unless inhibit, that can fire), or -1 */
static inline int lc_scan(const S *s, int y, int inhibit) {
    const uint64_t *row = s->work + (size_t)y * s->W;
    for (int w = 0; w < s->W; w++) {
        uint64_t x = row[w] & s->alive[w];
        while (x) {
            const int v = w * 64 + __builtin_ctzll(x);
            x &= x - 1;
            if (v == y) continue;
            LC_stats[6]++;
            if ((inhibit || Z_dcur[v] <= MAX_TW) && lc_above(v, y)) return v;
        }
    }
    return -1;
}

/* is neuron y (alive, able to fire) held back by a neighbour; the dominator is remembered */
static inline int lc_held(const S *s, int y, int inhibit) {
    const int d0 = LC_dom[y];
    if (d0 >= 0) {
        LC_stats[6]++;
        if (Z_alive[d0] && (inhibit || Z_dcur[d0] <= MAX_TW) && lc_above(d0, y)) return 1;
    }
    LC_dom[y] = lc_scan(s, y, inhibit);
    return LC_dom[y] >= 0;
}

static int cmp_i32p(const void *a, const void *b) {
    const int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

/* One rollout. Arguments as te_gbs_decode's (no trees, no replay). window: see the top of the file (+infinity for
 * pure local competition). head (nhead vertices, or NULL) is eliminated first in the given order, one vertex per
 * round. round_of (n, or NULL) receives the round of every position of perm, counted from 1. Returns the first
 * position whose step degree exceeds MAX_TW, or -1; -2 on bad arguments. */
int te_par_decode(const G *g, const float *stat, int NS, const float *lw, const float *bias,
                  const int32_t *twin, const int32_t *clique, const int32_t *fill0, int target,
                  const int32_t *head, int nhead, float window, int inhibit_capped,
                  int32_t *perm, int32_t *deg, int32_t *round_of, float *xfire) {
    const int n = g->n;
    const int NL = NS + GBS_NLIVE, NF = NL + GBS_NGLOB;
    if (NF > GBS_MAXF || nhead < 0 || nhead > n || !(window >= 0.0f)) return -2;
    z_alloc(n);
    lc_alloc(n);
    memset(LC_stats, 0, sizeof LC_stats);
    memset(Z_stats, 0, sizeof Z_stats);
    const int inhibit = inhibit_capped ? 1 : 0;
    S *s = scratch_state(g);
    te_state_reset(g, s);

    DEC c;
    memset(&c, 0, sizeof c);
    c.n = n; c.NS = NS; c.NL = NL; c.NF = NF; c.target = target; c.ntrees = 0; c.depth = 1;
    c.nint = 1; c.nleaf = 2;
    c.g = g; c.stat = stat; c.lwl = lw + NS; c.twin = twin; c.clique = clique;
    c.prog = 0.0f; c.tg = target / 500.0f;

    int ncls = 0;
    if (twin) {
        for (int v = 0; v < n; v++) if (twin[v] + 1 > ncls) ncls = twin[v] + 1;
        memset(Z_cls_off, 0, sizeof(int32_t) * (ncls + 2));
        for (int v = 0; v < n; v++) Z_cls_off[twin[v] + 2]++;
        for (int k = 0; k < ncls; k++) Z_cls_off[k + 2] += Z_cls_off[k + 1];
        for (int v = 0; v < n; v++) Z_cls_mem[Z_cls_off[twin[v] + 1]++] = v;
        for (int k = 0; k < ncls; k++) {
            Z_cls_alive[k] = Z_cls_off[k + 1] - Z_cls_off[k];
            Z_invcls[k] = Z_cls_alive[k] ? 1.0f / (float)Z_cls_alive[k] : 0.0f;
        }
    }
    if (clique) {
        memset(Z_clq_alive, 0, sizeof(int32_t) * (n + 1));
        for (int v = 0; v < n; v++) if (clique[v] >= 0) Z_clq_alive[clique[v]]++;
    }
    for (int v = 0; v < n; v++) {
        const float *sv = stat + (size_t)v * NS;
        float a = bias ? bias[v] : 0.0f;
        for (int k = 0; k < NS; k++) a += lw[k] * sv[k];
        Z_sl[v] = a;
        Z_invd0[v] = g->deg0[v] ? 1.0f / (float)g->deg0[v] : 0.0f;
        Z_dcur[v] = g->deg0[v]; Z_el[v] = 0; Z_alive[v] = 1; Z_ft[v] = 1.0f; Z_lt[v] = 0.0f; Z_pos[v] = -1;
        const int64_t b0 = fill0 ? fill0[v] : (int64_t)g->deg0[v] * (g->deg0[v] - 1) / 2;
        Z_fb[v] = sqrtf((float)b0) * 0.01f;
        Z_os[v] = b0 ? 1.0f : 0.0f;
        LC_dom[v] = -1;
    }
    MH q = { Z_heap, Z_pos, Z_key, 0 };
    for (int v = 0; v < n; v++) {
        Z_key[v] = dec_potential(&c, v, 1, 0);
        LC_stats[5]++;
        if (Z_dcur[v] <= MAX_TW) { q.h[q.size] = v; q.pos[v] = q.size; q.size++; }
    }
    for (int i = q.size / 2 - 1; i >= 0; i--) mh_down(&q, i);

    const float inv_n = 1.0f / n;
    uint64_t *nb = g->nb;
    int done = 0, first = -1, rounds = 0, alive_cnt = n;
    while (done < n) {
        /* ---- who fires in this round */
        int nfire = 0;
        if (done < nhead) {
            const int u = head[done];
            if (u < 0 || u >= n || !Z_alive[u]) return -2;
            LC_fire[nfire++] = u;
        } else if (q.size > 0) {
            for (int pass = 0; pass < 2 && nfire == 0; pass++) {
                const int inh = pass == 0 ? inhibit : 0;   /* second pass: the default rule decides the round */
                if (pass == 1) LC_stats[10]++;
                const float thr = Z_key[q.h[0]] - window;  /* -infinity for pure local competition */
                int sp = 0;
                LC_stack[sp++] = 0;
                while (sp) {                               /* the queue's entries within the window */
                    const int i = LC_stack[--sp];
                    const int v = q.h[i];
                    if (Z_key[v] < thr) continue;          /* so is everything below it in the queue */
                    if (pass == 0) { LC_stats[9]++; LC_stats[7] += Z_dcur[v]; }
                    if (pass == 1) LC_dom[v] = -1;
                    if (!lc_held(s, v, inh)) LC_fire[nfire++] = v;
                    if (2 * i + 1 < q.size) LC_stack[sp++] = 2 * i + 1;
                    if (2 * i + 2 < q.size) LC_stack[sp++] = 2 * i + 2;
                }
                if (!inhibit) break;
            }
            if (nfire > 1) qsort(LC_fire, nfire, sizeof(int32_t), cmp_i32p);
        }
        if (nfire == 0) {                                  /* every live neuron is above the cap */
            int u = -1;
            for (int v = 0; v < n; v++) if (Z_alive[v] && (u < 0 || Z_dcur[v] < Z_dcur[u])) u = v;
            LC_fire[nfire++] = u;
        }
        rounds++;
        LC_stats[8] += alive_cnt;
        if (nfire > LC_stats[4]) LC_stats[4] = nfire;
        const float tp = rounds * inv_n;
        /* ---- they fire; their eliminations commute, written out in index order */
        for (int f = 0; f < nfire; f++) {
            const int u = LC_fire[f];
            if (xfire) {
                float *xo = xfire + (size_t)done * NF;
                const float *sv = stat + (size_t)u * NS;
                for (int k = 0; k < NS; k++) xo[k] = sv[k];
                dec_live(&c, u, xo + NS);
                xo[NL + 0] = done * inv_n; xo[NL + 1] = c.tg;
            }
            mh_remove(&q, u);
            Z_alive[u] = 0; alive_cnt--;
            int lo, hi;
            const int d = eliminate(s, u, nb, &lo, &hi);
            perm[done] = u; deg[done] = d;
            if (round_of) round_of[done] = rounds;
            if (d > MAX_TW && first < 0) first = done;
            done++;
            const int32_t *nu = g->nbr + g->off[u];
            for (int k = 0; k < g->deg0[u]; k++) Z_el[nu[k]]++;
            if (twin) Z_cls_alive[twin[u]]--;
            if (clique && clique[u] >= 0) Z_clq_alive[clique[u]]--;
            LC_stats[1] += d;
            LC_stats[2] += (int64_t)d * (d - 1) / 2;
            for (int w = lo; w <= hi; w++) {
                uint64_t xx = nb[w];
                while (xx) {
                    const int v = w * 64 + __builtin_ctzll(xx);
                    xx &= xx - 1;
                    int o;
                    const int dv = cur_degree_out(s, v, nb, &o);
                    LC_stats[3] += dv - (Z_dcur[v] - 1);                 /* synapses this spike gave v */
                    Z_dcur[v] = dv;
                    Z_fb[v] = sqrtf((float)((int64_t)o * (dv - o) + (int64_t)o * (o - 1) / 2)) * 0.01f;
                    Z_os[v] = dv ? (float)o / (float)dv : 0.0f;
                    if (Z_ft[v] >= 1.0f) Z_ft[v] = tp;
                    Z_lt[v] = tp;
                    Z_key[v] = dec_potential(&c, v, 0, 0);
                    LC_stats[5]++;
                    if (Z_dcur[v] <= MAX_TW) { if (Z_pos[v] < 0) mh_push(&q, v); else mh_fix(&q, v); }
                    else if (Z_pos[v] >= 0) mh_remove(&q, v);
                }
            }
            if (twin) {                                    /* twins that are not neighbours hear it too */
                const int k0 = Z_cls_off[twin[u]], k1 = Z_cls_off[twin[u] + 1];
                if (k1 - k0 > 1)
                    for (int k = k0; k < k1; k++) {
                        const int v = Z_cls_mem[k];
                        if (!Z_alive[v]) continue;
                        if (nb[v >> 6] & (1ULL << (v & 63))) continue;
                        Z_key[v] = dec_potential(&c, v, 0, 0);
                        LC_stats[5]++;
                        if (Z_pos[v] >= 0) mh_fix(&q, v);
                    }
            }
        }
    }
    LC_stats[0] = rounds;
    LC_stats[3] /= 2;                                      /* each created synapse was counted at both ends */
    return first;
}

/* The height of the elimination tree of an ordering (nodes on its longest root-to-leaf path), and, in level (n, or
 * NULL), the round in which each vertex fires when the ordering is executed with local competition and potentials
 * that are its positions: 1 for a leaf of the tree, else one more than the largest level of its children
 * (ADDENDUM-N.md, Proposition 9). */
int te_par_height(const G *g, const int32_t *perm, int32_t *level) {
    const int n = g->n;
    x_scratch(n);
    te_gbs_etree(g, perm, X_par);
    int32_t *lv = level ? level : X_stack;
    for (int v = 0; v < n; v++) lv[v] = 1;
    int h = n ? 1 : 0;
    for (int i = 0; i < n; i++) {                          /* children come before their parent */
        const int v = perm[i], p = X_par[v];
        if (lv[v] > h) h = lv[v];
        if (p >= 0 && lv[v] + 1 > lv[p]) lv[p] = lv[v] + 1;
    }
    return h;
}

/* ============================================================ the shortest tree of one decomposition
 *
 * Different orderings can build the same filled graph (the same bags, the same width, the same spikes) with
 * elimination trees of different heights; the height is the number of rounds the network needs. Among the perfect
 * elimination orderings of a chordal graph the shortest tree is obtained by eliminating, in every round, one
 * simplicial vertex of each class of simplicial twins (Jess and Kees 1982; Liu and Mirzaian 1989). te_par_jk does
 * that on the filled graph of perm: level (n, or NULL) receives each vertex's round, out (n, or NULL) the ordering
 * round by round (index order within a round). Returns the number of rounds: the fewest in which a network with
 * local competition can build this filled graph (ADDENDUM-N.md, Proposition 9 and Corollary 14).
 *
 * A vertex whose neighbours form a clique keeps that property when other vertices are removed, so a vertex is
 * tested again only while it is not yet simplicial, and only when one of its neighbours has been removed. */
static int JK_n = 0, JK_W = 0;
static uint64_t *JK_row, *JK_alive, *JK_taken, *JK_dirty;
static uint8_t *JK_simp;
static int32_t *JK_list;

static int jk_simplicial(int v, int W) {
    const uint64_t *rv = JK_row + (size_t)v * W;
    for (int w = 0; w < W; w++) {
        uint64_t x = rv[w] & JK_alive[w];
        while (x) {
            const int u = w * 64 + __builtin_ctzll(x);
            x &= x - 1;
            const uint64_t *ru = JK_row + (size_t)u * W;
            for (int k = 0; k < W; k++) {
                uint64_t miss = rv[k] & JK_alive[k] & ~ru[k];
                if (k == (u >> 6)) miss &= ~(1ULL << (u & 63));
                if (miss) return 0;
            }
        }
    }
    return 1;
}

int te_par_jk(const G *g, const int32_t *perm, const int32_t *deg, int32_t *level, int32_t *out) {
    const int n = g->n, W = g->W;
    te_gbs_torsos(g, perm, deg, NULL, 0, NULL, NULL, NULL, NULL);      /* the elimination tree (X_par) */
    y_prepare(g, perm);                                                /* higher neighbours as bitsets (Y_H) */
    if (JK_n < n || JK_W < W) {
        free(JK_row); free(JK_alive); free(JK_taken); free(JK_dirty); free(JK_simp); free(JK_list);
        JK_row = xmalloc((size_t)n * W * 8); JK_alive = xmalloc((size_t)W * 8); JK_taken = xmalloc((size_t)W * 8);
        JK_dirty = xmalloc((size_t)W * 8); JK_simp = xmalloc(n); JK_list = xmalloc(sizeof(int32_t) * n);
        JK_n = n; JK_W = W;
    }
    memcpy(JK_row, Y_H, (size_t)n * W * 8);                            /* the filled graph, both directions */
    for (int v = 0; v < n; v++) {
        const uint64_t *h = Y_H + (size_t)v * W;
        for (int w = 0; w < W; w++) {
            uint64_t x = h[w];
            while (x) {
                const int u = w * 64 + __builtin_ctzll(x);
                x &= x - 1;
                JK_row[(size_t)u * W + (v >> 6)] |= 1ULL << (v & 63);
            }
        }
    }
    alive_all(JK_alive, n, W);
    for (int v = 0; v < n; v++) JK_simp[v] = (uint8_t)jk_simplicial(v, W);
    int left = n, rounds = 0, k = 0;
    while (left > 0) {
        rounds++;
        memset(JK_taken, 0, (size_t)W * 8);
        memset(JK_dirty, 0, (size_t)W * 8);
        int nl = 0;
        for (int v = 0; v < n; v++) {                                  /* one of each class of simplicial twins */
            if (!JK_simp[v] || !((JK_alive[v >> 6] >> (v & 63)) & 1)) continue;
            const uint64_t *rv = JK_row + (size_t)v * W;
            int free_ = 1;
            for (int w = 0; w < W; w++) if (rv[w] & JK_taken[w]) { free_ = 0; break; }
            if (!free_) continue;
            JK_taken[v >> 6] |= 1ULL << (v & 63);
            JK_list[nl++] = v;
        }
        if (nl == 0) return -1;                                        /* not chordal: cannot happen for a filled graph */
        for (int i = 0; i < nl; i++) {
            const int v = JK_list[i];
            JK_alive[v >> 6] &= ~(1ULL << (v & 63));
            if (level) level[v] = rounds;
            if (out) out[k] = v;
            k++;
            const uint64_t *rv = JK_row + (size_t)v * W;
            for (int w = 0; w < W; w++) JK_dirty[w] |= rv[w];
        }
        left -= nl;
        for (int w = 0; w < W; w++) {                                  /* neighbours that were not simplicial yet */
            uint64_t x = JK_dirty[w] & JK_alive[w];
            while (x) {
                const int u = w * 64 + __builtin_ctzll(x);
                x &= x - 1;
                if (!JK_simp[u]) JK_simp[u] = (uint8_t)jk_simplicial(u, W);
            }
        }
    }
    return rounds;
}
