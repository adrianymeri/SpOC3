/*
 * gbs_engine.c -- the event-driven spiking decoder and the torso readout
 * of the GBS method (a spiking elimination network read by torso
 * extraction, methods/gbsnn.py). The readout is at the end of the file.
 *
 * The file includes torso_engine.c, so the graph, the elimination state and
 * the step degrees are the campaign engine's own code, unchanged; this
 * library (libgbs.so) only adds a decoder. Nothing in torso_engine.c is
 * modified, and libtorso.so is built from it exactly as before.
 *
 * The network. One neuron per vertex. A neuron's membrane potential is
 *
 *     u_v = bias_v + sum_k lw_k x_vk + sum_trees leaf_tree(x_v)
 *
 * where x_v are the neuron's dendritic inputs (below) and the trees, an
 * option that is off by default, are boosted regression trees of fixed depth. The neuron with the
 * highest potential among those whose current degree is <= MAX_TW fires: its
 * vertex is eliminated (the neuron is silent from then on), its spike reaches
 * its current neighbours, and those neighbours become pairwise connected
 * (the fill-in: new synapses between neurons that received the same spike).
 * bias_v is a per-neuron threshold offset; drawn at random per rollout it is
 * the threshold noise of a stochastic winner-take-all circuit, and the
 * learning rules correlate it with the outcome (node perturbation).
 *
 * Event-driven. A potential changes only when one of the neuron's inputs
 * changes: a spike from a current neighbour, the elimination of a twin, or a
 * global signal (the progress of the elimination) crossing one of the trees'
 * thresholds. Because trees are piecewise constant, a tree changes its
 * output only when one of its inputs crosses one of its thresholds. For
 * every input the thresholds of all trees are kept sorted, each neuron
 * remembers between which two of them its input lies, and on a crossing
 * only the trees that split at the crossed threshold are touched: an
 * oblivious tree (the same split on every node of a level, as CatBoost
 * grows them) flips one bit of its leaf address, any other tree is walked
 * again. The next neuron to fire is read from a priority queue. There is no
 * clocked pass over all neurons.
 *
 * Leaf values are summed as integers (units of 2^-24), so the incremental
 * sums equal a fresh evaluation exactly: with the caches switched off
 * (te_gbs_debug) the decoder returns the same ordering.
 *
 * Dendritic inputs x_v (NF = NS + GBS_NLIVE + GBS_NGLOB):
 *   static (NS, given per vertex by the caller)
 *   live   0 current degree /100
 *          1 (current degree - target) /100
 *          2 share of original neighbours already eliminated
 *          3 fill gained /100  (current degree - surviving original neighbours)
 *          4 time of the first spike received (step/n; 1 if none yet)
 *          5 time of the last spike received  (step/n; 0 if none yet)
 *          6 share of the neuron's twin class still alive
 *          7 clique quota deficit /100: (alive members of its big clique - 1 - target), 0 outside big cliques
 *          8 fill bound: sqrt(b)/100, b an upper bound on the fill edges the neuron's firing would
 *            create. Before its first spike b is the exact fill in the original graph. When a
 *            neighbour u fires, the receivers of u's spike become a clique; with o of the neuron's
 *            d neighbours outside that clique, b = o (d - o) + o (o - 1) / 2, and b = 0 means the
 *            neuron is simplicial (firing creates no synapse) until its next spike.
 *          9 share of its neighbours outside the clique of the last spike, o / d (before the first
 *            spike: 0 if simplicial in the original graph, else 1)
 *   global 0 progress (step/n)   1 target/500
 * The linear part ignores the two global inputs (they shift every potential
 * equally); trees may split on them.
 *
 * Trees: ntrees complete binary trees of depth `depth` in heap order; node k
 * has children 2k+1 (x[feat] <= thr) and 2k+2 (x[feat] > thr). An unused
 * split has thr = +inf. Leaves: ntrees * 2^depth values.
 */
#include "torso_engine.c"

#define GBS_NLIVE 10
#define GBS_NGLOB 2
#define GBS_MAXF 96
#define GBS_MAXT 64
#define GBS_FP 16777216.0f          /* 2^24 */

/* ------------------------------------------------------- max-heap on potential */
typedef struct { int32_t *h, *pos; float *key; int size; } MH;

static inline int mh_above(const MH *q, int a, int b) {
    float ka = q->key[a], kb = q->key[b];
    return ka > kb || (ka == kb && a < b);
}
static inline void mh_swap(MH *q, int i, int j) {
    int a = q->h[i], b = q->h[j];
    q->h[i] = b; q->h[j] = a; q->pos[b] = i; q->pos[a] = j;
}
static inline void mh_up(MH *q, int i) {
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (!mh_above(q, q->h[i], q->h[p])) break;
        mh_swap(q, i, p); i = p;
    }
}
static inline void mh_down(MH *q, int i) {
    for (;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < q->size && mh_above(q, q->h[l], q->h[m])) m = l;
        if (r < q->size && mh_above(q, q->h[r], q->h[m])) m = r;
        if (m == i) break;
        mh_swap(q, i, m); i = m;
    }
}
static inline void mh_push(MH *q, int v) { int i = q->size++; q->h[i] = v; q->pos[v] = i; mh_up(q, i); }
static inline void mh_remove(MH *q, int v) {
    int i = q->pos[v];
    if (i < 0) return;
    int last = --q->size;
    q->pos[v] = -1;
    if (i != last) {
        int w = q->h[last];
        q->h[i] = w; q->pos[w] = i;
        mh_up(q, i); mh_down(q, q->pos[w]);
    }
}
static inline void mh_fix(MH *q, int v) { int i = q->pos[v]; if (i >= 0) { mh_up(q, i); mh_down(q, q->pos[v]); } }

/* ------------------------------------------------------------ decoder scratch */
static int Z_n = 0;
static int32_t *Z_dcur, *Z_el, *Z_heap, *Z_pos, *Z_cls_off, *Z_cls_mem, *Z_cls_alive, *Z_clq_alive, *Z_bin;
static float *Z_key, *Z_ft, *Z_lt, *Z_sl, *Z_blo, *Z_bhi, *Z_invd0, *Z_invcls, *Z_fb, *Z_os;
static int64_t *Z_its;
static uint8_t *Z_alive, *Z_li;
static size_t Z_licap = 0;

static void z_alloc(int n) {
    if (Z_n >= n) return;
    free(Z_dcur); free(Z_el); free(Z_heap); free(Z_pos); free(Z_cls_off); free(Z_cls_mem);
    free(Z_cls_alive); free(Z_clq_alive); free(Z_key); free(Z_ft); free(Z_lt); free(Z_alive);
    free(Z_sl); free(Z_its); free(Z_blo); free(Z_bhi); free(Z_bin); free(Z_invd0); free(Z_invcls);
    free(Z_fb); free(Z_os);
    Z_fb = xmalloc(sizeof(float) * n); Z_os = xmalloc(sizeof(float) * n);
    Z_bin = xmalloc(sizeof(int32_t) * (size_t)n * GBS_NLIVE);
    Z_invd0 = xmalloc(sizeof(float) * n); Z_invcls = xmalloc(sizeof(float) * (n + 1));
    Z_sl = xmalloc(sizeof(float) * n); Z_its = xmalloc(sizeof(int64_t) * n);
    Z_blo = xmalloc(sizeof(float) * (size_t)n * GBS_NLIVE); Z_bhi = xmalloc(sizeof(float) * (size_t)n * GBS_NLIVE);
    Z_dcur = xmalloc(sizeof(int32_t) * n); Z_el = xmalloc(sizeof(int32_t) * n);
    Z_heap = xmalloc(sizeof(int32_t) * n); Z_pos = xmalloc(sizeof(int32_t) * n);
    Z_cls_off = xmalloc(sizeof(int32_t) * (n + 2)); Z_cls_mem = xmalloc(sizeof(int32_t) * n);
    Z_cls_alive = xmalloc(sizeof(int32_t) * (n + 1)); Z_clq_alive = xmalloc(sizeof(int32_t) * (n + 1));
    Z_key = xmalloc(sizeof(float) * n); Z_ft = xmalloc(sizeof(float) * n); Z_lt = xmalloc(sizeof(float) * n);
    Z_alive = xmalloc(n);
    Z_n = n;
}

int te_gbs_nlive(void) { return GBS_NLIVE; }
int te_gbs_nglob(void) { return GBS_NGLOB; }

/* counters of the last decode: [0] neuron updates (potentials recomputed),
 * [1] global events (a progress threshold crossed), [2] spikes delivered
 * (synaptic events), [3] tree walks (one tree re-evaluated for one neuron),
 * [4] leaf-address bit flips of oblivious trees. */
static int64_t Z_stats[5];
void te_gbs_stats(int64_t *out) { memcpy(out, Z_stats, sizeof Z_stats); }
/* debug: 1 = recompute every tree of a neuron at every update (no caches); the orderings must not change */
static int Z_debug = 0;
void te_gbs_debug(int on) { Z_debug = on; }

/* The trees of one decode, indexed for events. For input k (the GBS_NLIVE
 * live inputs, then progress) thr[k] holds the sorted distinct thresholds of
 * all trees; crossing threshold c of input k walks the trees in wmask[k][c]
 * again and flips, for the oblivious ones, the bits listed in
 * item[k][off[k][c] .. off[k][c+1]) (tree << 8 | bit of the leaf address). */
#define GBS_NEV (GBS_NLIVE + 1)
typedef struct {
    int n, NS, NL, NF, target, ntrees, depth, nint, nleaf;
    const G *g; const float *stat, *lwl; const int32_t *twin, *clique, *tfeat; const float *tthr;
    float prog, tg;
    int nthr[GBS_NEV]; float *thr[GBS_NEV]; uint64_t *wmask[GBS_NEV]; int32_t *off[GBS_NEV]; uint16_t *item[GBS_NEV];
    int64_t *ileaf;
    float x[GBS_MAXF];
} DEC;

static float *T_thr = NULL; static uint64_t *T_wmask = NULL; static int32_t *T_off = NULL; static uint16_t *T_item = NULL;
static int64_t *T_ileaf = NULL; static size_t T_cap = 0, T_leafcap = 0;

static inline int lower_bound_f(const float *a, int m, float x) {       /* number of thresholds < x */
    int lo = 0, hi = m;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (a[mid] < x) lo = mid + 1; else hi = mid; }
    return lo;
}

/* index the trees; returns 0, or -2 if a limit is exceeded */
static int dec_index_trees(DEC *c, const float *leaf) {
    const int T = c->ntrees, nint = c->nint, nleaf = c->nleaf, depth = c->depth, NS = c->NS, NL = c->NL;
    size_t per = (size_t)T * nint + 2;
    if (per * GBS_NEV > T_cap) {
        T_cap = per * GBS_NEV;
        free(T_thr); free(T_wmask); free(T_off); free(T_item);
        T_thr = xmalloc(sizeof(float) * T_cap); T_wmask = xmalloc(sizeof(uint64_t) * T_cap);
        T_off = xmalloc(sizeof(int32_t) * T_cap); T_item = xmalloc(sizeof(uint16_t) * T_cap);
    }
    if ((size_t)T * nleaf + 1 > T_leafcap) {
        T_leafcap = (size_t)T * nleaf + 1; free(T_ileaf); T_ileaf = xmalloc(sizeof(int64_t) * T_leafcap);
    }
    c->ileaf = T_ileaf;
    for (int i = 0; i < T * nleaf; i++) c->ileaf[i] = (int64_t)llrintf(leaf[i] * GBS_FP);
    for (int k = 0; k < GBS_NEV; k++) {
        c->thr[k] = T_thr + per * k; c->wmask[k] = T_wmask + per * k; c->off[k] = T_off + per * k;
        c->item[k] = T_item + per * k; c->nthr[k] = 0;
    }
    /* which event input does a split read, if any: live input j -> j, progress -> GBS_NLIVE */
#define EVK(f) ((f) >= NS && (f) < NL ? (f) - NS : ((f) == NL ? GBS_NLIVE : -1))
#define EVOK(k, th) ((th) > -INFINITY && (th) < INFINITY && ((k) < GBS_NLIVE || ((th) >= 0.0f && (th) < 1.0f)))
    for (int t = 0; t < T; t++)
        for (int i = 0; i < nint; i++) {
            int k = EVK(c->tfeat[(size_t)t * nint + i]); float th = c->tthr[(size_t)t * nint + i];
            if (k >= 0 && EVOK(k, th)) c->thr[k][c->nthr[k]++] = th;
        }
    for (int k = 0; k < GBS_NEV; k++) {                 /* sort, drop duplicates */
        float *a = c->thr[k]; int m = c->nthr[k];
        for (int i = 1; i < m; i++) { float x = a[i]; int j = i - 1; while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; } a[j + 1] = x; }
        int u = 0;
        for (int i = 0; i < m; i++) if (u == 0 || a[i] != a[u - 1]) a[u++] = a[i];
        c->nthr[k] = u;
        for (int i = 0; i <= u; i++) { c->wmask[k][i] = 0; c->off[k][i] = 0; }
    }
    uint8_t obliv[GBS_MAXT];
    for (int t = 0; t < T; t++) {
        const int32_t *f = c->tfeat + (size_t)t * nint; const float *th = c->tthr + (size_t)t * nint;
        int ob = 1;
        for (int d = 0; d < depth && ob; d++)
            for (int i = (1 << d); i < (2 << d) - 1; i++)
                if (f[i] != f[(1 << d) - 1] || th[i] != th[(1 << d) - 1]) { ob = 0; break; }
        obliv[t] = (uint8_t)ob;
    }
    /* two passes: count the flip items per threshold, then fill */
    for (int pass = 0; pass < 2; pass++) {
        for (int t = 0; t < T; t++) {
            const int32_t *f = c->tfeat + (size_t)t * nint; const float *th = c->tthr + (size_t)t * nint;
            if (obliv[t]) {
                for (int d = 0; d < depth; d++) {
                    int i = (1 << d) - 1, k = EVK(f[i]);
                    if (k < 0 || !EVOK(k, th[i])) continue;
                    int at = lower_bound_f(c->thr[k], c->nthr[k], th[i]);
                    if (pass == 0) c->off[k][at + 1]++;
                    else c->item[k][c->off[k][at]++] = (uint16_t)((t << 8) | (1 << (depth - 1 - d)));
                }
            } else if (pass == 0) {
                for (int i = 0; i < nint; i++) {
                    int k = EVK(f[i]);
                    if (k < 0 || !EVOK(k, th[i])) continue;
                    c->wmask[k][lower_bound_f(c->thr[k], c->nthr[k], th[i])] |= 1ULL << t;
                }
            }
        }
        for (int k = 0; k < GBS_NEV; k++) {
            if (pass == 0) { for (int i = 0; i < c->nthr[k]; i++) c->off[k][i + 1] += c->off[k][i]; }
            else { for (int i = c->nthr[k]; i > 0; i--) c->off[k][i] = c->off[k][i - 1]; c->off[k][0] = 0; }
        }
    }
#undef EVK
#undef EVOK
    return 0;
}

static inline void dec_live(const DEC *c, int v, float *xl) {
    int d0 = c->g->deg0[v], dc = Z_dcur[v], el = Z_el[v];
    xl[0] = dc * 0.01f;
    xl[1] = (dc - c->target) * 0.01f;
    xl[2] = (float)el * Z_invd0[v];
    xl[3] = (dc - (d0 - el)) * 0.01f;
    xl[4] = Z_ft[v];
    xl[5] = Z_lt[v];
    xl[6] = c->twin ? (float)Z_cls_alive[c->twin[v]] * Z_invcls[c->twin[v]] : 1.0f;
    xl[7] = (c->clique && c->clique[v] >= 0) ? (Z_clq_alive[c->clique[v]] - 1 - c->target) * 0.01f : 0.0f;
    xl[8] = Z_fb[v];
    xl[9] = Z_os[v];
}

static inline int dec_walk(DEC *c, int t) {                 /* leaf address of tree t for the inputs in c->x */
    const int32_t *f = c->tfeat + (size_t)t * c->nint; const float *th = c->tthr + (size_t)t * c->nint;
    int i = 0;
    for (int d = 0; d < c->depth; d++) i = 2 * i + 1 + (c->x[f[i]] > th[i]);
    Z_stats[3]++;
    return i - c->nint;
}

static inline void dec_fill_x(DEC *c, int v, const float *xl) {
    const float *sv = c->stat + (size_t)v * c->NS;
    for (int k = 0; k < c->NS; k++) c->x[k] = sv[k];
    for (int k = 0; k < GBS_NLIVE; k++) c->x[c->NS + k] = xl[k];
    c->x[c->NL] = c->prog; c->x[c->NL + 1] = c->tg;
}

/* every tree of neuron v from scratch; also where its live inputs lie among the thresholds */
static void dec_fresh(DEC *c, int v, const float *xl) {
    dec_fill_x(c, v, xl);
    uint8_t *li = Z_li + (size_t)v * c->ntrees;
    int64_t its = 0;
    for (int t = 0; t < c->ntrees; t++) { int a = dec_walk(c, t); li[t] = (uint8_t)a; its += c->ileaf[(size_t)t * c->nleaf + a]; }
    Z_its[v] = its;
    for (int k = 0; k < GBS_NLIVE; k++) {
        int b = lower_bound_f(c->thr[k], c->nthr[k], xl[k]);
        Z_bin[(size_t)v * GBS_NLIVE + k] = b;
        Z_blo[(size_t)v * GBS_NLIVE + k] = b > 0 ? c->thr[k][b - 1] : -INFINITY;
        Z_bhi[(size_t)v * GBS_NLIVE + k] = b < c->nthr[k] ? c->thr[k][b] : INFINITY;
    }
}

/* apply the crossing of thresholds [c0, c1) of event input k to neuron v; returns the trees to walk */
static inline uint64_t dec_cross(DEC *c, int v, int k, int c0, int c1) {
    uint64_t wm = 0;
    uint8_t *li = Z_li + (size_t)v * c->ntrees;
    int64_t its = Z_its[v];
    for (int cc = c0; cc < c1; cc++) {
        wm |= c->wmask[k][cc];
        for (int j = c->off[k][cc]; j < c->off[k][cc + 1]; j++) {
            int t = c->item[k][j] >> 8, old = li[t], nw = old ^ (c->item[k][j] & 255);
            li[t] = (uint8_t)nw;
            its += c->ileaf[(size_t)t * c->nleaf + nw] - c->ileaf[(size_t)t * c->nleaf + old];
            Z_stats[4]++;
        }
    }
    Z_its[v] = its;
    return wm;
}

static inline void dec_walk_mask(DEC *c, int v, uint64_t wm, const float *xl) {
    dec_fill_x(c, v, xl);
    uint8_t *li = Z_li + (size_t)v * c->ntrees;
    int64_t its = Z_its[v];
    while (wm) {
        int t = __builtin_ctzll(wm); wm &= wm - 1;
        int old = li[t], nw = dec_walk(c, t);
        li[t] = (uint8_t)nw;
        its += c->ileaf[(size_t)t * c->nleaf + nw] - c->ileaf[(size_t)t * c->nleaf + old];
    }
    Z_its[v] = its;
}

/* the potential of neuron v now; gm: trees to walk again whatever the live inputs did (global events) */
static inline float dec_potential(DEC *c, int v, int fresh, uint64_t gm) {
    float xl[GBS_NLIVE];
    dec_live(c, v, xl);
    float u = Z_sl[v];
    for (int k = 0; k < GBS_NLIVE; k++) u += c->lwl[k] * xl[k];
    Z_stats[0]++;
    if (!c->ntrees) return u;
    if (fresh || Z_debug) {
        dec_fresh(c, v, xl);
    } else {
        const float *blo = Z_blo + (size_t)v * GBS_NLIVE, *bhi = Z_bhi + (size_t)v * GBS_NLIVE;
        uint64_t wm = gm;
        for (int k = 0; k < GBS_NLIVE; k++)
            if (!((xl[k] > blo[k]) & (xl[k] <= bhi[k]))) {
                int ob = Z_bin[(size_t)v * GBS_NLIVE + k];
                int nb = lower_bound_f(c->thr[k], c->nthr[k], xl[k]);
                Z_bin[(size_t)v * GBS_NLIVE + k] = nb;
                Z_blo[(size_t)v * GBS_NLIVE + k] = nb > 0 ? c->thr[k][nb - 1] : -INFINITY;
                Z_bhi[(size_t)v * GBS_NLIVE + k] = nb < c->nthr[k] ? c->thr[k][nb] : INFINITY;
                wm |= dec_cross(c, v, k, ob < nb ? ob : nb, ob < nb ? nb : ob);
            }
        if (wm) dec_walk_mask(c, v, wm, xl);
    }
    return u + (float)Z_its[v] * (1.0f / GBS_FP);
}

/* Fill edges that eliminating each vertex would create in the original graph (0 = simplicial). */
void te_gbs_fill0(const G *g, int32_t *out) {
    const int n = g->n, W = g->W;
    for (int v = 0; v < n; v++) {
        const uint64_t *rv = g->adj0 + (size_t)v * W;
        int d = g->deg0[v];
        int64_t miss = 0;
        const int32_t *nu = g->nbr + g->off[v];
        for (int k = 0; k < d; k++) {
            const uint64_t *ru = g->adj0 + (size_t)nu[k] * W;
            int common = 0;
            for (int w = 0; w < W; w++) common += __builtin_popcountll(ru[w] & rv[w]);
            miss += d - 1 - common;
        }
        out[v] = (int32_t)(miss / 2);
    }
}

/* current degree of alive v, and how many of its neighbours lie outside the set nb */
static inline int cur_degree_out(const S *s, int v, const uint64_t *nb, int *outside) {
    const uint64_t *row = s->work + (size_t)v * s->W;
    int d = 0, o = 0;
    for (int w = 0; w < s->W; w++) {
        uint64_t x = row[w] & s->alive[w];
        d += __builtin_popcountll(x);
        o += __builtin_popcountll(x & ~nb[w]);
    }
    if (row[v >> 6] & (1ULL << (v & 63))) { d--; o -= !((nb[v >> 6] >> (v & 63)) & 1); }
    *outside = o;
    return d;
}

/* twin: class id per vertex in [0, n) or NULL; clique: big-clique id per
 * vertex (-1 outside) or NULL. Writes perm and the exact step degrees;
 * returns the first step whose degree exceeds MAX_TW, or -1. xfire (n * NF
 * floats, or NULL) receives the inputs of each neuron at the moment it fires.
 * fill0: te_gbs_fill0's output (or NULL: every neuron starts as not simplicial).
 * forced (or NULL): an ordering to replay (entries < 0: that step is free, so a
 * forced prefix followed by -1 fixes a head and lets the network order the rest) instead of letting the potentials
 * decide; with xfire it gives the inputs each vertex of that ordering had
 * when it was eliminated. */
int te_gbs_decode(const G *g, const float *stat, int NS, const float *lw,
                  int ntrees, int depth, const int32_t *tfeat, const float *tthr, const float *leaf,
                  const float *bias, const int32_t *twin, const int32_t *clique, const int32_t *fill0,
                  int target, const int32_t *forced, int32_t *perm, int32_t *deg, float *xfire) {
    const int n = g->n;
    const int NL = NS + GBS_NLIVE, NF = NL + GBS_NGLOB;
    if (NF > GBS_MAXF || depth > 8 || ntrees > GBS_MAXT || depth < 1) return -2;
    z_alloc(n);
    if ((size_t)n * (ntrees ? ntrees : 1) > Z_licap) {
        free(Z_li); Z_licap = (size_t)n * (ntrees ? ntrees : 1); Z_li = xmalloc(Z_licap);
    }
    memset(Z_stats, 0, sizeof Z_stats);
    S *s = scratch_state(g);
    te_state_reset(g, s);

    DEC c;
    c.n = n; c.NS = NS; c.NL = NL; c.NF = NF; c.target = target; c.ntrees = ntrees; c.depth = depth;
    c.nint = (1 << depth) - 1; c.nleaf = 1 << depth;
    c.g = g; c.stat = stat; c.lwl = lw + NS; c.twin = twin; c.clique = clique; c.tfeat = tfeat; c.tthr = tthr;
    c.prog = 0.0f; c.tg = target / 500.0f;
    if (ntrees && dec_index_trees(&c, leaf)) return -2;

    /* twin classes as member lists */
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
        Z_sl[v] = a;                                   /* the static part of the linear term, once */
        Z_invd0[v] = g->deg0[v] ? 1.0f / (float)g->deg0[v] : 0.0f;
        Z_dcur[v] = g->deg0[v]; Z_el[v] = 0; Z_alive[v] = 1; Z_ft[v] = 1.0f; Z_lt[v] = 0.0f; Z_pos[v] = -1;
        int64_t b0 = fill0 ? fill0[v] : (int64_t)g->deg0[v] * (g->deg0[v] - 1) / 2;
        Z_fb[v] = sqrtf((float)b0) * 0.01f;
        Z_os[v] = b0 ? 1.0f : 0.0f;
    }
    MH q = { Z_heap, Z_pos, Z_key, 0 };
    for (int v = 0; v < n; v++) {
        Z_key[v] = dec_potential(&c, v, 1, 0);
        if (Z_dcur[v] <= MAX_TW) { q.h[q.size] = v; q.pos[v] = q.size; q.size++; }
    }
    for (int i = q.size / 2 - 1; i >= 0; i--) mh_down(&q, i);

    const float inv_n = 1.0f / n;
    const int GK = GBS_NLIVE;                           /* the event input "progress" */
    int gnext = 0, first = -1;
    uint64_t *nb = g->nb;
    for (int i = 0; i < n; i++) {
        c.prog = i * inv_n;
        if (ntrees && gnext < c.nthr[GK] && c.prog > c.thr[GK][gnext]) {     /* progress crossed a threshold */
            int g0 = gnext;
            while (gnext < c.nthr[GK] && c.prog > c.thr[GK][gnext]) gnext++;
            q.size = 0;
            for (int v = 0; v < n; v++) {
                if (!Z_alive[v]) continue;
                uint64_t gm = Z_debug ? 0 : dec_cross(&c, v, GK, g0, gnext);
                Z_key[v] = dec_potential(&c, v, 0, gm);
                Z_pos[v] = -1;
                if (Z_dcur[v] <= MAX_TW) { q.h[q.size] = v; q.pos[v] = q.size; q.size++; }
            }
            for (int k = q.size / 2 - 1; k >= 0; k--) mh_down(&q, k);
            Z_stats[1]++;
        }
        int u;
        if (forced && forced[i] >= 0) {                  /* forced step; a negative entry leaves the choice free */
            u = forced[i];
            mh_remove(&q, u);
        } else if (q.size > 0) {
            u = q.h[0];
            mh_remove(&q, u);
        } else {                                         /* every alive vertex is above the cap */
            u = -1;
            for (int v = 0; v < n; v++) if (Z_alive[v] && (u < 0 || Z_dcur[v] < Z_dcur[u])) u = v;
        }
        if (xfire) {
            float *xo = xfire + (size_t)i * NF;
            const float *sv = stat + (size_t)u * NS;
            for (int k = 0; k < NS; k++) xo[k] = sv[k];
            dec_live(&c, u, xo + NS);
            xo[NL + 0] = c.prog; xo[NL + 1] = c.tg;
        }
        Z_alive[u] = 0;
        int lo, hi;
        int d = eliminate(s, u, nb, &lo, &hi);
        perm[i] = u; deg[i] = d;
        if (d > MAX_TW && first < 0) first = i;
        const int32_t *nu = g->nbr + g->off[u];
        for (int k = 0; k < g->deg0[u]; k++) Z_el[nu[k]]++;
        if (twin) Z_cls_alive[twin[u]]--;
        if (clique && clique[u] >= 0) Z_clq_alive[clique[u]]--;
        const float tp = (i + 1) * inv_n;
        Z_stats[2] += d;
        for (int w = lo; w <= hi; w++) {
            uint64_t xx = nb[w];
            while (xx) {
                int bb = __builtin_ctzll(xx); xx &= xx - 1;
                int v = w * 64 + bb;
                int o, dv = cur_degree_out(s, v, nb, &o);
                Z_dcur[v] = dv;
                Z_fb[v] = sqrtf((float)((int64_t)o * (dv - o) + (int64_t)o * (o - 1) / 2)) * 0.01f;
                Z_os[v] = dv ? (float)o / (float)dv : 0.0f;
                if (Z_ft[v] >= 1.0f) Z_ft[v] = tp;
                Z_lt[v] = tp;
                Z_key[v] = dec_potential(&c, v, 0, 0);
                if (Z_dcur[v] <= MAX_TW) { if (Z_pos[v] < 0) mh_push(&q, v); else mh_fix(&q, v); }
                else if (Z_pos[v] >= 0) mh_remove(&q, v);
            }
        }
        if (twin) {                                      /* twins that are not neighbours hear it too */
            int k0 = Z_cls_off[twin[u]], k1 = Z_cls_off[twin[u] + 1];
            if (k1 - k0 > 1)
                for (int k = k0; k < k1; k++) {
                    int v = Z_cls_mem[k];
                    if (!Z_alive[v]) continue;
                    if (nb[v >> 6] & (1ULL << (v & 63))) continue;     /* already updated */
                    Z_key[v] = dec_potential(&c, v, 0, 0);
                    if (Z_pos[v] >= 0) mh_fix(&q, v);
                }
        }
    }
    return first;
}

/* ============================================================ torso extraction
 *
 * An elimination ordering is a tree decomposition: the elimination tree E (the
 * parent of v is the first of v's neighbours at its elimination to be
 * eliminated after it) with bags B_v = {v} + those neighbours, |B_v| - 1 = the
 * step degree of v. Take any connected subtree T' of E whose nodes all have
 * step degree <= w, with top node r (the one eliminated last), and let
 * X = T' + A, A = the neighbours of r at its elimination. X is the union of
 * the bags of T', every component of G - X hangs on one bag of T', so the
 * torso of X is a subgraph of the filled graph on X and has width <= w: the
 * ordering [V - X][T'][A], each part in the ordering's own order, reaches
 * width w with a head of n - |X| vertices. The score reads an ordering only at
 * its end (the head is a prefix); the decomposition holds a torso for width w
 * wherever its tree has a connected part of small bags. te_gbs_torsos finds,
 * for every width at once, the largest such part (union-find over the tree's
 * edges in order of width) and returns the orderings that beat given head
 * sizes. The caller evaluates them with the engine like any other ordering.
 */
static int X_n = 0;
static int32_t *X_pos, *X_dv, *X_par, *X_anc, *X_uf, *X_sz, *X_top, *X_nnext, *X_enext, *X_stack;
static uint8_t *X_mark;
static int32_t X_nhead[MAX_TW + 2], X_ehead[MAX_TW + 2];
static int32_t X_bsize[MAX_TW + 1], X_btop[MAX_TW + 1], X_bwat[MAX_TW + 1];

static void x_scratch(int n) {
    if (X_n >= n) return;
    free(X_pos); free(X_dv); free(X_par); free(X_anc); free(X_uf); free(X_sz); free(X_top);
    free(X_nnext); free(X_enext); free(X_stack); free(X_mark);
    X_pos = xmalloc(sizeof(int32_t) * n); X_dv = xmalloc(sizeof(int32_t) * n);
    X_par = xmalloc(sizeof(int32_t) * n); X_anc = xmalloc(sizeof(int32_t) * n);
    X_uf = xmalloc(sizeof(int32_t) * n); X_sz = xmalloc(sizeof(int32_t) * n);
    X_top = xmalloc(sizeof(int32_t) * n); X_nnext = xmalloc(sizeof(int32_t) * n);
    X_enext = xmalloc(sizeof(int32_t) * n); X_stack = xmalloc(sizeof(int32_t) * n);
    X_mark = xmalloc(n);
    X_n = n;
}

/* The elimination tree of an ordering (Liu's algorithm on the original graph, with path compression). */
void te_gbs_etree(const G *g, const int32_t *perm, int32_t *parent) {
    const int n = g->n;
    x_scratch(n);
    for (int i = 0; i < n; i++) { X_pos[perm[i]] = i; parent[i] = -1; X_anc[i] = -1; }
    for (int i = 0; i < n; i++) {
        const int v = perm[i];
        for (int k = g->off[v]; k < g->off[v + 1]; k++) {
            int r = g->nbr[k];
            if (X_pos[r] >= i) continue;
            while (X_anc[r] != -1 && X_anc[r] != v) { int nx = X_anc[r]; X_anc[r] = v; r = nx; }
            if (X_anc[r] == -1) { X_anc[r] = v; parent[r] = v; }
        }
    }
}

static inline int x_find(int x) {
    while (X_uf[x] != x) { X_uf[x] = X_uf[X_uf[x]]; x = X_uf[x]; }
    return x;
}

/* The ordering [V - X][T'][A] for the subtree with top node r at width w0; returns n - |X|. */
static int x_build(const G *g, const int32_t *perm, int r, int w0, int32_t *out) {
    const int n = g->n;
    memset(X_mark, 0, n);
    X_mark[r] = 1;                                         /* 1 = T', 2 = A */
    for (int i = X_pos[r] - 1; i >= 0; i--) {              /* descendants come earlier */
        const int v = perm[i];
        if (X_dv[v] <= w0 && X_par[v] >= 0 && X_mark[X_par[v]] == 1) X_mark[v] = 1;
    }
    /* A: reached from r through vertices eliminated before r */
    int sp = 0;
    const int pr = X_pos[r];
    memset(X_anc, 0, sizeof(int32_t) * n);                 /* visited flags */
    X_anc[r] = 1; X_stack[sp++] = r;
    while (sp) {
        const int x = X_stack[--sp];
        for (int k = g->off[x]; k < g->off[x + 1]; k++) {
            const int u = g->nbr[k];
            if (X_anc[u]) continue;
            X_anc[u] = 1;
            if (X_pos[u] > pr) X_mark[u] = 2;
            else X_stack[sp++] = u;
        }
    }
    int k = 0;
    for (int i = 0; i < n; i++) if (!X_mark[perm[i]]) out[k++] = perm[i];
    const int head = k;
    for (int i = 0; i < n; i++) if (X_mark[perm[i]] == 1) out[k++] = perm[i];
    for (int i = 0; i < n; i++) if (X_mark[perm[i]] == 2) out[k++] = perm[i];
    return head;
}

/* perm, deg: an ordering and its step degrees (none above MAX_TW). best_t: head sizes to beat, per width
 * 0..MAX_TW (or NULL: none). tstar (MAX_TW + 1, or NULL) receives the smallest head the ordering's
 * decomposition holds for every width. Up to kmax orderings that beat best_t at some width are written to
 * out_perms (kmax * n), those with the largest summed improvement first, with the width from which each
 * holds (out_w) and its head size (out_t). Returns their number. */
int te_gbs_torsos(const G *g, const int32_t *perm, const int32_t *deg, const int32_t *best_t, int kmax,
                  int32_t *out_perms, int32_t *out_w, int32_t *out_t, int32_t *tstar) {
    const int n = g->n;
    x_scratch(n);
    te_gbs_etree(g, perm, X_par);
    for (int w = 0; w <= MAX_TW + 1; w++) { X_nhead[w] = -1; X_ehead[w] = -1; }
    for (int i = n - 1; i >= 0; i--) {                     /* buckets in ordering order */
        const int v = perm[i];
        int d = deg[i];
        if (d > MAX_TW) d = MAX_TW + 1;
        X_dv[v] = d;
    }
    for (int i = n - 1; i >= 0; i--) {
        const int v = perm[i], d = X_dv[v];
        X_nnext[v] = X_nhead[d]; X_nhead[d] = v;
        const int p = X_par[v];
        if (p >= 0) {
            const int e = d > X_dv[p] ? d : X_dv[p];
            X_enext[v] = X_ehead[e]; X_ehead[e] = v;
        }
    }
    int best = 0, btop = -1, bwat = -1;
    for (int w = 0; w <= MAX_TW; w++) {
        for (int v = X_nhead[w]; v >= 0; v = X_nnext[v]) {
            X_uf[v] = v; X_sz[v] = 1; X_top[v] = v;
            if (1 + w > best) { best = 1 + w; btop = v; bwat = w; }
        }
        for (int c = X_ehead[w]; c >= 0; c = X_enext[c]) {
            int a = x_find(c), b = x_find(X_par[c]);
            if (a == b) continue;
            if (X_sz[a] > X_sz[b]) { int t = a; a = b; b = t; }
            X_uf[a] = b;
            X_sz[b] += X_sz[a];
            if (X_pos[X_top[a]] > X_pos[X_top[b]]) X_top[b] = X_top[a];
            const int val = X_sz[b] + X_dv[X_top[b]];
            if (val > best) { best = val; btop = X_top[b]; bwat = w; }
        }
        X_bsize[w] = best; X_btop[w] = btop; X_bwat[w] = bwat;
        if (tstar) tstar[w] = best > 0 ? n - best : n;
    }
    if (!best_t || kmax <= 0) return 0;
    /* distinct subtrees that beat best_t somewhere, by summed improvement; a head that holds for a
     * width holds for every larger one, so the sizes to beat are the running minimum of best_t */
    int cnt = 0;
    int32_t cw[MAX_TW + 1], cg[MAX_TW + 1];
    int run = n;
    for (int w = 0; w <= MAX_TW; ) {
        int w2 = w;
        int64_t gain = 0;
        while (w2 <= MAX_TW && X_btop[w2] == X_btop[w] && X_bwat[w2] == X_bwat[w]) {
            const int t = n - X_bsize[w2];
            if (best_t[w2] < run) run = best_t[w2];
            if (X_bsize[w2] > 0 && t < run) gain += run - t;
            w2++;
        }
        if (gain > 0) { cw[cnt] = w; cg[cnt] = gain > 2000000000 ? 2000000000 : (int32_t)gain; cnt++; }
        w = w2;
    }
    int k = 0;
    while (k < kmax && k < cnt) {                          /* selection by gain */
        int bi = -1;
        for (int j = 0; j < cnt; j++) if (cg[j] > 0 && (bi < 0 || cg[j] > cg[bi])) bi = j;
        if (bi < 0) break;
        const int w = cw[bi];
        cg[bi] = 0;
        out_t[k] = x_build(g, perm, X_btop[w], X_bwat[w], out_perms + (size_t)k * n);
        out_w[k] = X_bwat[w];
        k++;
    }
    return k;
}

/* The archive's best head size for every width 0..MAX_TW (n where it holds none). */
void te_gbs_arch_best(const A *a, int32_t *out) { memcpy(out, a->best_t, sizeof(int32_t) * (MAX_TW + 1)); }

/* The ordering behind one claim: the torso that te_gbs_torsos reports for width w, written out as
 * [V - X][T'][A] in out. Returns its head size (n, out untouched, if the decomposition holds no torso for w).
 * The proposition guarantees its suffix; whether its head respects the cap of 500 only an evaluation can
 * tell, which is what the caller does before it relies on the claim. */
int te_gbs_torso_at(const G *g, const int32_t *perm, const int32_t *deg, int w, int32_t *out) {
    const int n = g->n;
    if (w < 0 || w > MAX_TW) return n;
    te_gbs_torsos(g, perm, deg, NULL, 0, NULL, NULL, NULL, NULL);
    if (X_bsize[w] <= 0 || X_btop[w] < 0) return n;
    return x_build(g, perm, X_btop[w], X_bwat[w], out);
}

/* ============================================================ star extraction
 *
 * Several connected parts of small bags can share one central set (METHOD.md, Proposition 6). Let U hold at most
 * w + 1 vertices and v_1 .. v_m be nodes of the elimination tree E with step degree <= w, none an ancestor of
 * another, with the higher neighbours hn(v_i) inside U and no vertex of U in the subtree of any v_i. Then U
 * together with the parts P_i (v_i and every descendant reached from it through nodes of step degree <= w) is a
 * torso of width <= w, reached by the ordering [V - X][P_1 .. P_m][U]. One part with U = hn(v_1) is te_gbs_torsos'
 * case. Which vertices fill U up to w + 1 is free as long as they lie outside the chosen subtrees, so a star
 * keeps sum |P_i| + min(w + 1, n - sum |subtree(v_i)|) vertices.
 *
 * Choosing the best tops is NP-hard (it contains k-Clique), so y_solve is greedy: parts that cost nothing (hn(v)
 * already in U) at once, then the part with the most vertices per vertex it adds to U; from two starts, the best
 * single part and nothing. What it returns is evaluated by the engine like every other ordering. */
static int Y_n = 0, Y_W = 0;
static uint64_t *Y_H, *Y_U, *Y_Ub, *Y_alive;
static int32_t *Y_sub, *Y_start, *Y_nxt, *Y_inv, *Y_S, *Y_cand, *Y_tops, *Y_topsb;
static uint8_t *Y_hasU, *Y_cov, *Y_chain, *Y_mark;

static void y_scratch(int n, int W) {
    if (Y_n >= n && Y_W >= W) return;
    free(Y_H); free(Y_U); free(Y_Ub); free(Y_alive); free(Y_sub); free(Y_start); free(Y_nxt); free(Y_inv);
    free(Y_S); free(Y_cand); free(Y_tops); free(Y_topsb); free(Y_hasU); free(Y_cov); free(Y_chain); free(Y_mark);
    if (n < Y_n) n = Y_n;
    if (W < Y_W) W = Y_W;
    Y_H = xmalloc((size_t)n * W * 8); Y_U = xmalloc((size_t)W * 8); Y_Ub = xmalloc((size_t)W * 8);
    Y_alive = xmalloc((size_t)W * 8);
    Y_sub = xmalloc(sizeof(int32_t) * n); Y_start = xmalloc(sizeof(int32_t) * n);
    Y_nxt = xmalloc(sizeof(int32_t) * n); Y_inv = xmalloc(sizeof(int32_t) * n);
    Y_S = xmalloc(sizeof(int32_t) * n); Y_cand = xmalloc(sizeof(int32_t) * n);
    Y_tops = xmalloc(sizeof(int32_t) * n); Y_topsb = xmalloc(sizeof(int32_t) * n);
    Y_hasU = xmalloc(n); Y_cov = xmalloc(n); Y_chain = xmalloc(n); Y_mark = xmalloc(n);
    Y_n = n; Y_W = W;
}

/* Higher neighbours of every vertex as bitsets, subtree sizes and a preorder of the elimination tree. Uses X_par
 * (te_gbs_etree) of the same ordering. */
static void y_prepare(const G *g, const int32_t *perm) {
    const int n = g->n, W = g->W;
    y_scratch(n, W);
    memset(Y_H, 0, (size_t)n * W * 8);
    memset(Y_sub, 0, sizeof(int32_t) * n);
    for (int k = 0; k < W; k++) Y_alive[k] = ~0ULL;
    for (int i = 0; i < n; i++) {
        const int v = perm[i], p = X_par[v];
        Y_alive[v >> 6] &= ~(1ULL << (v & 63));
        uint64_t *h = Y_H + (size_t)v * W;
        const uint64_t *a = g->adj0 + (size_t)v * W;
        for (int k = 0; k < W; k++) h[k] = (h[k] | a[k]) & Y_alive[k];
        Y_sub[v] += 1;
        if (p >= 0) {
            uint64_t *hp = Y_H + (size_t)p * W;
            for (int k = 0; k < W; k++) hp[k] |= h[k];
            Y_sub[p] += Y_sub[v];
        }
    }
    int cur = 0;
    for (int i = n - 1; i >= 0; i--) {
        const int v = perm[i], p = X_par[v];
        if (p < 0) { Y_start[v] = cur; cur += Y_sub[v]; }
        else { Y_start[v] = Y_nxt[p]; Y_nxt[p] += Y_sub[v]; }
        Y_nxt[v] = Y_start[v] + 1;
        Y_inv[Y_start[v]] = v;
    }
}

/* The greedy star for width w. Leaves the chosen tops in Y_topsb (their number in *ntops) and U in Y_Ub; returns
 * the head size n - |X| (n when no vertex has step degree <= w). */
static int y_solve(const G *g, const int32_t *perm, int w, int *ntops) {
    const int n = g->n, W = g->W;
    int vs = -1, bs = -1, nc = 0;
    *ntops = 0;
    memset(Y_S, 0, sizeof(int32_t) * n);
    for (int i = 0; i < n; i++) {
        const int v = perm[i];
        if (X_dv[v] > w) continue;
        const int s = ++Y_S[v], p = X_par[v];
        const int inside = p >= 0 && X_dv[p] <= w;
        if (inside) Y_S[p] += s;
        /* v with hn(v) = {p} + hn(p) is never better than its parent p while p can still be a top */
        Y_chain[v] = inside && X_dv[v] == X_dv[p] + 1;
        if (s + X_dv[v] > bs) { bs = s + X_dv[v]; vs = v; }
    }
    if (vs < 0) return n;
    for (int i = n - 1; i >= 0; i--) if (X_dv[perm[i]] <= w) Y_cand[nc++] = perm[i];     /* ancestors first */
    int best = -1;
    for (int start = 0; start < 2; start++) {
        int nu = 0, nt = 0, ncov = 0;
        int64_t used = 0;
        memset(Y_hasU, 0, n); memset(Y_cov, 0, n); memset(Y_U, 0, (size_t)W * 8);
        int next = start == 0 ? vs : -1;
        for (;;) {
            if (next < 0) {
                const int cap = w + 1 - nu;
                int bc = 0, bsz = 0, bv = -1;
                for (int j = 0; j < nc; j++) {
                    const int v = Y_cand[j];
                    if (Y_cov[v] | Y_hasU[v]) continue;
                    if (Y_chain[v]) { const int p = X_par[v]; if (!((Y_U[p >> 6] >> (p & 63)) & 1)) continue; }
                    const uint64_t *h = Y_H + (size_t)v * W;
                    int c = 0;
                    for (int k = 0; k < W; k++) c += __builtin_popcountll(h[k] & ~Y_U[k]);
                    if (c > cap) continue;
                    if (c == 0) {                              /* free: U does not change */
                        for (int s = Y_start[v]; s < Y_start[v] + Y_sub[v]; s++) Y_cov[Y_inv[s]] = 1;
                        ncov += Y_sub[v]; used += Y_S[v]; Y_tops[nt++] = v;
                    } else if (bv < 0 || (int64_t)Y_S[v] * bc > (int64_t)bsz * c) { bv = v; bc = c; bsz = Y_S[v]; }
                }
                next = bv;
            }
            if (next < 0) break;
            const uint64_t *h = Y_H + (size_t)next * W;
            for (int k = 0; k < W; k++) {
                uint64_t x = h[k] & ~Y_U[k];
                Y_U[k] |= x;
                while (x) {
                    int u = (k << 6) + __builtin_ctzll(x);
                    x &= x - 1;
                    nu++;
                    for (; u >= 0 && !Y_hasU[u]; u = X_par[u]) Y_hasU[u] = 1;
                }
            }
            for (int s = Y_start[next]; s < Y_start[next] + Y_sub[next]; s++) Y_cov[Y_inv[s]] = 1;
            ncov += Y_sub[next]; used += Y_S[next]; Y_tops[nt++] = next;
            next = -1;
        }
        const int room = n - ncov < w + 1 ? n - ncov : w + 1;
        const int val = (int)used + room;
        if (val > best) {
            best = val;
            *ntops = nt;
            memcpy(Y_topsb, Y_tops, sizeof(int32_t) * nt);
            memcpy(Y_Ub, Y_U, (size_t)W * 8);
        }
    }
    return n - best;
}

/* The ordering [V - X][parts][U] of the star y_solve has just left; returns its head size. */
static int y_build(const G *g, const int32_t *perm, int w, int ntops, int32_t *out) {
    const int n = g->n;
    memset(Y_mark, 0, n);                                  /* 1 part, 2 U and what fills it, 3 below a top but outside its part */
    memset(Y_cov, 0, n);
    for (int j = 0; j < ntops; j++) {
        const int v = Y_topsb[j];
        Y_mark[v] = 1;
        for (int s = Y_start[v]; s < Y_start[v] + Y_sub[v]; s++) Y_cov[Y_inv[s]] = 1;
    }
    for (int i = n - 1; i >= 0; i--) {
        const int v = perm[i], p = X_par[v];
        if (!Y_mark[v] && X_dv[v] <= w && p >= 0 && Y_mark[p] == 1) Y_mark[v] = 1;
    }
    int nu = 0;
    for (int v = 0; v < n; v++) if ((Y_Ub[v >> 6] >> (v & 63)) & 1) { Y_mark[v] = 2; nu++; }
    for (int i = n - 1; i >= 0 && nu < w + 1; i--) {       /* fill U with the latest free vertices */
        const int v = perm[i];
        if (!Y_mark[v] && !Y_cov[v]) { Y_mark[v] = 2; nu++; }
    }
    int k = 0;
    for (int i = 0; i < n; i++) if (!Y_mark[perm[i]]) out[k++] = perm[i];
    const int head = k;
    for (int i = 0; i < n; i++) if (Y_mark[perm[i]] == 1) out[k++] = perm[i];
    for (int i = 0; i < n; i++) if (Y_mark[perm[i]] == 2) out[k++] = perm[i];
    return head;
}

/* The full readout of an ordering: te_gbs_torsos for every width, and the greedy star for the nw widths ws
 * (ascending). tstar is lowered where a star holds more (and, a head that holds for a width holding for every larger
 * one, at the widths above). Up to kmax stars that beat best_t at their width are written out after te_gbs_torsos'
 * orderings, largest improvement first; out_* must have room for 2 kmax orderings. Returns the number of orderings. */
int te_gbs_read(const G *g, const int32_t *perm, const int32_t *deg, const int32_t *best_t, int kmax,
                int32_t *out_perms, int32_t *out_w, int32_t *out_t, int32_t *tstar, int nw, const int32_t *ws) {
    int k = te_gbs_torsos(g, perm, deg, best_t, kmax, out_perms, out_w, out_t, tstar);
    if (nw <= 0) return k;
    const int n = g->n;
    int32_t gain[MAX_TW + 1];
    int nt, run = n, w0 = 0;
    y_prepare(g, perm);
    for (int i = 0; i < nw; i++) {
        const int w = ws[i];
        gain[i] = 0;
        if (w < 0 || w > MAX_TW) continue;
        const int t = y_solve(g, perm, w, &nt);
        if (tstar && t < tstar[w]) tstar[w] = t;
        if (best_t) {
            for (; w0 <= w; w0++) if (best_t[w0] < run) run = best_t[w0];
            if (t < run) gain[i] = run - t;
        }
    }
    if (tstar) for (int w = 1; w <= MAX_TW; w++) if (tstar[w - 1] < tstar[w]) tstar[w] = tstar[w - 1];
    if (!best_t || kmax <= 0) return k;
    for (int j = 0; j < kmax; j++) {
        int bi = -1;
        for (int i = 0; i < nw; i++) if (gain[i] > 0 && (bi < 0 || gain[i] > gain[bi])) bi = i;
        if (bi < 0) break;
        gain[bi] = 0;
        y_solve(g, perm, ws[bi], &nt);
        out_t[k] = y_build(g, perm, ws[bi], nt, out_perms + (size_t)k * n);
        out_w[k] = ws[bi];
        k++;
    }
    return k;
}

/* The ordering behind the full readout's claim for width w: the larger of te_gbs_torso_at's torso and the star.
 * Returns its head size (n, out untouched, when the decomposition holds none). */
int te_gbs_read_at(const G *g, const int32_t *perm, const int32_t *deg, int w, int32_t *out) {
    const int t1 = te_gbs_torso_at(g, perm, deg, w, out);
    if (w < 0 || w > MAX_TW) return t1;
    int nt;
    y_prepare(g, perm);
    const int t2 = y_solve(g, perm, w, &nt);
    if (t2 >= t1) return t1;
    return y_build(g, perm, w, nt, out);
}

/* tests: the higher neighbours of v (1 per vertex in out) as y_prepare computes them, and the tree's subtree sizes */
void te_gbs_star_debug(const G *g, const int32_t *perm, const int32_t *deg, uint8_t *H, int32_t *sub) {
    const int n = g->n, W = g->W;
    te_gbs_torsos(g, perm, deg, NULL, 0, NULL, NULL, NULL, NULL);
    y_prepare(g, perm);
    for (int v = 0; v < n; v++) {
        sub[v] = Y_sub[v];
        for (int u = 0; u < n; u++) H[(size_t)v * n + u] = (Y_H[(size_t)v * W + (u >> 6)] >> (u & 63)) & 1;
    }
}
