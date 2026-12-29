/*
 * thr_engine.c -- the elimination network with one adaptive threshold (neuro/ADDENDUM-N.md, section 3).
 *
 * Every number in this network is an integer. Neuron v has the potential
 *
 *     U_v = B_v + sum_k W_k X_vk
 *
 * with eight shared 8-bit weights W_k, a 16-bit threshold offset B_v of its own, and eight inputs X_vk that it measures from
 * the spikes it receives. One threshold is common to all neurons. It has a level and an adaptation, threshold = level +
 * adaptation * step, and it is driven by one bit per time step: did any neuron bid?
 *
 *   bid       A neuron that may fire (at most MAX_TW live synapses: the score's cap) and whose potential is at or above the
 *             threshold bids: it sends one spike along its live synapses.
 *   no bid    The threshold falls: the adaptation is halved until it is zero, then the level drops by one step per time step.
 *   some bid  The round is decided. A neuron that hears the bid of a live synaptic neighbour of higher priority withdraws.
 *             Priorities are fixed (one direction bit per synaptic site, loaded once, the same for every graph); no potential
 *             is ever compared with another potential. The neurons that did not withdraw fire together: they are pairwise
 *             unconnected, so their eliminations commute. Each spike makes the neurons that received it pairwise connected
 *             (the fill-in). The level becomes the threshold of this round and the adaptation jumps to `jump`.
 *
 * With min-degree weights, step = one synapse and jump = 1, exactly the neurons of smallest degree bid in every round and a
 * rollout of R rounds takes exactly 5 R + K - d time steps after the first level has been found, K >= R of them spent on echoes
 * and d the smallest degree of the graph (ADDENDUM-N.md, Proposition 16).
 *
 * seq = 1 decodes the same integer network one neuron per round, the one with the highest potential (ties: the lower index):
 * the winner-take-all over the whole network that the adaptive threshold replaces.
 *
 * Inputs, in units of 1/res of a synapse (a share or a time of 1 counts as 100 synapses, the scale of gbs_engine.c):
 *   0 live synapses     1 the same minus the target width (a shift common to all neurons)
 *   2 share of the original synapses whose other end has fired     3 live synapses that are not original
 *   4 round of the first spike received / n (1 if none yet)        5 round of the last spike received / n (0 if none yet)
 *   8 square root of the bound on the fill its own firing would create     9 share of its synapses outside the last clique
 * Inputs 6 and 7 of gbs_engine.c (twin class, clique quota) are not a neuron's own measurement and do not exist here.
 * A neuron that receives several spikes in one round handles them in the order of the senders' indices.
 *
 * The decoder is event-driven and exact; neuro/thr_spikes.py runs the same network one time step at a time from the local
 * rules alone, and the two must agree in every neuron, round, synapse and time step (neuro/tests/test_threshold.py).
 * The file includes the campaign's engine unchanged (through par_engine.c); no file of the campaign is modified.
 *
 * Counters of the last decode (te_thr_stats):
 *   [0] rounds  [1] elimination spikes delivered  [2] pair operations  [3] synapses created  [4] most neurons fired in a round
 *   [5] potentials recomputed  [6] time steps without a bid  [7] bids delivered  [8] bids sent
 *   [9] live neurons, summed over the rounds  [10] live neurons, summed over the steps without a bid
 *   [11] live neurons times neurons that fire, summed over the rounds
 *   [12] the largest number of winners that one neuron hears in a round, summed over the rounds (it echoes them in turn)
 *   [13] live neurons times that number, summed over the rounds
 */
#include "par_engine.c"

static int TH_n = 0;
static int32_t *TH_rank, *TH_bid, *TH_ft, *TH_lt, *TH_heard;
static uint64_t *TH_hash, *TH_mask;
static int64_t TH_stats[14];

void te_thr_stats(int64_t *out) { memcpy(out, TH_stats, sizeof TH_stats); }

/* the fixed priorities: neurons ranked by a hash of their index (splitmix64), smaller first */
static uint64_t th_hash(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static int th_cmp_hash(const void *a, const void *b) {
    const int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    if (TH_hash[x] != TH_hash[y]) return TH_hash[x] < TH_hash[y] ? -1 : 1;
    return (x > y) - (x < y);
}
static int th_cmp_rank(const void *a, const void *b) { return TH_rank[*(const int32_t *)a] - TH_rank[*(const int32_t *)b]; }

static void th_alloc(int n, int W) {
    if (TH_n == n) return;
    free(TH_rank); free(TH_bid); free(TH_ft); free(TH_lt); free(TH_hash); free(TH_mask); free(TH_heard);
    TH_heard = xmalloc(sizeof(int32_t) * n);
    TH_rank = xmalloc(sizeof(int32_t) * n); TH_bid = xmalloc(sizeof(int32_t) * n);
    TH_ft = xmalloc(sizeof(int32_t) * n); TH_lt = xmalloc(sizeof(int32_t) * n);
    TH_hash = xmalloc(sizeof(uint64_t) * n); TH_mask = xmalloc(sizeof(uint64_t) * W);
    for (int v = 0; v < n; v++) { TH_hash[v] = th_hash((uint64_t)v); TH_bid[v] = v; }
    qsort(TH_bid, n, sizeof(int32_t), th_cmp_hash);
    for (int i = 0; i < n; i++) TH_rank[TH_bid[i]] = i;
    TH_n = n;
}

static inline int32_t th_isqrt(int64_t b) {                /* the integer nearest to sqrt(b) */
    int64_t r = (int64_t)sqrt((double)b);
    while (r * r > b) r--;
    while ((r + 1) * (r + 1) <= b) r++;
    return (int32_t)(b - r * r > r ? r + 1 : r);
}
static inline int32_t th_share(int64_t part, int64_t whole, int res) {      /* 100 res part / whole, rounded */
    return whole ? (int32_t)((200 * res * part + whole) / (2 * whole)) : 0;
}

/* A neuron's potential from its own counters. fb: input 8, os: input 9. */
static inline int64_t th_potential(const G *g, const int32_t *W, const int32_t *B, int v, int target, int res, int fb, int os) {
    const int d0 = g->deg0[v], d = Z_dcur[v], el = Z_el[v];
    return (int64_t)(B ? B[v] : 0) + (int64_t)W[0] * res * d + (int64_t)W[1] * res * (d - target)
         + (int64_t)W[2] * th_share(el, d0, res) + (int64_t)W[3] * res * (d - (d0 - el))
         + (int64_t)W[4] * TH_ft[v] + (int64_t)W[5] * TH_lt[v] + (int64_t)W[8] * fb + (int64_t)W[9] * os;
}

/* One rollout. W: ten integer weights in the order above ([6], [7] unused). B: threshold offsets (n) or NULL. fill0: the fill
 * of every vertex in the original graph (the probe of METHOD.md, section 4). head (nhead vertices, or NULL) is eliminated
 * first in the given order, one vertex per round. The first level is the highest initial potential (on a chip: one bit-serial
 * search). perm, deg, round_of receive the ordering, its step degrees and the round of every position, counted from 1.
 * Returns the first position whose step degree exceeds MAX_TW, or -1; -2 on bad arguments. The potentials of neurons that may
 * fire stay far below 2^24, so the float keys of the priority queue hold them exactly. */
int te_thr_decode(const G *g, const int32_t *W, const int32_t *B, const int32_t *fill0, int target, const int32_t *head,
                  int nhead, int res, int step, int jump, int seq, int32_t *perm, int32_t *deg, int32_t *round_of) {
    const int n = g->n;
    if (nhead < 0 || nhead > n || res < 1 || step < 1 || jump < 0) return -2;
    z_alloc(n); lc_alloc(n); th_alloc(n, g->W);
    memset(TH_stats, 0, sizeof TH_stats);
    S *s = scratch_state(g);
    te_state_reset(g, s);
    const int one = 100 * res;                              /* a share or a time of 1 */
    for (int v = 0; v < n; v++) {
        Z_dcur[v] = g->deg0[v]; Z_el[v] = 0; Z_alive[v] = 1; TH_ft[v] = one; TH_lt[v] = 0; Z_pos[v] = -1;
        TH_heard[v] = 0;
        Z_key[v] = (float)th_potential(g, W, B, v, target, res, th_isqrt((int64_t)fill0[v] * res * res), fill0[v] ? one : 0);
        TH_stats[5]++;
    }
    MH q = { Z_heap, Z_pos, Z_key, 0 };                     /* the neurons that may fire, highest potential first */
    for (int v = 0; v < n; v++) if (Z_dcur[v] <= MAX_TW) { q.h[q.size] = v; q.pos[v] = q.size; q.size++; }
    for (int i = q.size / 2 - 1; i >= 0; i--) mh_down(&q, i);

    uint64_t *nb = g->nb;
    int done = 0, first = -1, rounds = 0, live = n, started = 0;
    int64_t level = 0, adapt = 0;
    while (done < n) {
        int nfire = 0;
        if (done < nhead) {
            const int u = head[done];
            if (u < 0 || u >= n || !Z_alive[u]) return -2;
            LC_fire[nfire++] = u;
        } else if (q.size > 0 && seq) {
            LC_fire[nfire++] = q.h[0];
        } else if (q.size > 0) {
            const int64_t top = (int64_t)Z_key[q.h[0]];
            if (!started) { level = top; adapt = jump; started = 1; }
            int64_t e = 0;                                  /* time steps in which nobody bids */
            while (adapt > 0 && top < level + adapt * step) { adapt >>= 1; e++; }
            if (top < level + adapt * step) { const int64_t f = (level - top + step - 1) / step; level -= f * step; e += f; }
            TH_stats[6] += e; TH_stats[10] += e * live;
            level += adapt * step;                          /* the threshold at which this round is decided */
            adapt = jump;
            int sp = 0, nb_ = 0;
            LC_stack[sp++] = 0;
            while (sp) {                                    /* the queue's entries at or above it bid */
                const int i = LC_stack[--sp], v = q.h[i];
                if ((int64_t)Z_key[v] < level) continue;    /* so is everything below it in the queue */
                TH_bid[nb_++] = v; TH_stats[7] += Z_dcur[v];
                if (2 * i + 1 < q.size) LC_stack[sp++] = 2 * i + 1;
                if (2 * i + 2 < q.size) LC_stack[sp++] = 2 * i + 2;
            }
            TH_stats[8] += nb_;
            if (nb_ > 1) qsort(TH_bid, nb_, sizeof(int32_t), th_cmp_rank);
            memset(TH_mask, 0, sizeof(uint64_t) * s->W);
            for (int i = 0; i < nb_; i++) {                 /* a bidder withdraws if a connected bidder has higher priority */
                const int v = TH_bid[i];
                const uint64_t *row = s->work + (size_t)v * s->W;
                int withdraw = 0;
                for (int w = 0; w < s->W; w++) if (row[w] & TH_mask[w]) { withdraw = 1; break; }
                if (!withdraw) LC_fire[nfire++] = v;
                TH_mask[v >> 6] |= 1ULL << (v & 63);
            }
            if (nfire > 1) qsort(LC_fire, nfire, sizeof(int32_t), cmp_i32p);
        }
        if (nfire == 0) {                                   /* every live neuron is above the cap: the rollout is void */
            int u = -1;
            for (int v = 0; v < n; v++) if (Z_alive[v] && (u < 0 || Z_dcur[v] < Z_dcur[u])) u = v;
            LC_fire[nfire++] = u;
        }
        rounds++;
        TH_stats[9] += live; TH_stats[11] += (int64_t)live * nfire;
        if (nfire > TH_stats[4]) TH_stats[4] = nfire;
        const int32_t tp = (int32_t)((int64_t)one * rounds / n);
        const int before = live;
        int most = 1;                                       /* winners heard by one neuron: at most this many */
        for (int f = 0; f < nfire; f++) {
            const int u = LC_fire[f];
            mh_remove(&q, u);
            Z_alive[u] = 0; live--;
            int lo, hi;
            const int d = eliminate(s, u, nb, &lo, &hi);
            perm[done] = u; deg[done] = d; round_of[done] = rounds;
            if (d > MAX_TW && first < 0) first = done;
            done++;
            const int32_t *nu = g->nbr + g->off[u];
            for (int k = 0; k < g->deg0[u]; k++) Z_el[nu[k]]++;
            TH_stats[1] += d; TH_stats[2] += (int64_t)d * (d - 1) / 2;
            for (int w = lo; w <= hi; w++) {
                uint64_t xx = nb[w];
                while (xx) {
                    const int v = w * 64 + __builtin_ctzll(xx);
                    xx &= xx - 1;
                    int o;                                  /* its live synapses to neurons that did not receive this spike */
                    const int dv = cur_degree_out(s, v, nb, &o);
                    TH_stats[3] += dv - (Z_dcur[v] - 1);
                    Z_dcur[v] = dv;
                    if (TH_ft[v] == one) TH_ft[v] = tp;
                    TH_lt[v] = tp;
                    const int64_t b = (int64_t)o * (dv - o) + (int64_t)o * (o - 1) / 2;
                    Z_key[v] = (float)th_potential(g, W, B, v, target, res, th_isqrt(b * res * res), th_share(o, dv, res));
                    TH_stats[5]++;
                    if (nfire > 1 && ++TH_heard[v] > most) most = TH_heard[v];
                    if (dv <= MAX_TW) { if (Z_pos[v] < 0) mh_push(&q, v); else mh_fix(&q, v); }
                    else if (Z_pos[v] >= 0) mh_remove(&q, v);
                }
            }
        }
        TH_stats[12] += most; TH_stats[13] += (int64_t)before * most;
        if (nfire > 1) memset(TH_heard, 0, sizeof(int32_t) * n);
    }
    TH_stats[0] = rounds;
    TH_stats[3] /= 2;                                       /* each created synapse was counted at both ends */
    return first;
}
