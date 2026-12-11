/*
 * fakegpu_nccl.c — NCCL API interposer.
 *
 * Hooks NCCL symbols; world size defaults to FAKEGPU_NUM_DEVICES, rank to 0
 * (single-process multi-device simulation) unless FAKEGPU_NCCL_RANK is set.
 * Collective output buffers are filled with random bytes and latency is applied
 * based on size (via the bandwidth or fixed memcpy model).
 */
#include "fakegpu.h"
#include "fakegpu_nccl.h"
#include "nccl.h"
#include "fakegpu_topology.h"
#include "fakegpu_fabric.h"
#include <fcntl.h>
#include <math.h>
#include <unistd.h>

/* Named refusal: model has no measured P for this (n, S); not a duration. */

#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <string.h>

/* ---- world size / rank resolution --------------------------------------- */

/* ---- world size / rank resolution (per-comm where available) ------------- */

/* WORLD-rank (process) rank, NOT the communicator-local rank. torchrun sets RANK;
 * FAKEGPU_NCCL_RANK is kept for hand-written probes. Reading only the latter made
 * every process report global rank 0, so a trace could not distinguish a
 * subgroup's local rank 0 from the world's rank 0 -- the ambiguity that let
 * aliased subgroups hide. */
static int fg_nccl_rank_from_env(void)
{
    const char *s = getenv("RANK");
    if (!s || !*s) s = getenv("FAKEGPU_NCCL_RANK");
    if (s && *s) {
        int r = (int)strtol(s, NULL, 10);
        if (r >= 0) return r;
    }
    return 0;
}

static int fg_nccl_world_from_env(void)
{
    const char *s = getenv("WORLD_SIZE");
    if (s && *s) {
        int w = (int)strtol(s, NULL, 10);
        if (w > 0) return w;
    }
    return 1;
}


/* gpu-sim-torch-harness: fill the output buffer ONLY when the buffer is ours.
 *
 * Under real CUDA (the NCCL-only libfakenccl.so path) recvbuff is a device
 * pointer from the real allocator: an fg_fill from the host SIGSEGVs, and
 * writing at all would be wrong, because only the TIMING is simulated and the
 * data must stay exactly as the real kernels produced it.
 * FAKEGPU_NCCL_NO_FILL=1 disables the fill for every collective.
 */
/* Set by the data-correct transport (gpu-sim-n5h): when a collective really
 * moved data, fake bytes must not overwrite it. Consumed and cleared here
 * so the flag cannot leak into a later simulated collective. Same
 * single-global style as fg_cur_op; the interposer is already thread-loose. */
int fg_tport_skip_fill = 0;
static void fg_nccl_out_fill(void *buf, size_t nbytes)
{
    if (fg_tport_skip_fill) { fg_tport_skip_fill = 0; return; }
    const char *no_fill = getenv("FAKEGPU_NCCL_NO_FILL");
    if (buf && nbytes && !(no_fill && *no_fill))
        fg_fill(buf, nbytes);
}

static ncclComm_t fg_nccl_fake_comm(int nrank, int rank)
{
    int n = nrank > 0 ? nrank : (int)fg_cfg()->num_devices;
    if (n < 1) n = 1;
    struct fg_nccl_comm *c = (struct fg_nccl_comm *)malloc(sizeof(*c));
    if (!c) return NULL;
    c->nrank = n;
    c->rank  = rank;
    return (ncclComm_t)c;
}

/* ---- comm lifecycle ------------------------------------------------------ */

ncclResult_t ncclCommInitRank(ncclComm_t *comm, int nRanks, int rank,
                              unsigned long long commId)
{
    if (!comm) return ncclErrorInvalidArgument;
    (void)commId;
    /* nRanks defaults to FAKEGPU_NUM_DEVICES when <=0 (caller didn't specify) */
    int n = nRanks > 0 ? nRanks : fg_cfg()->num_devices;
    *comm = fg_nccl_fake_comm(n, rank);
    return *comm ? ncclSuccess : ncclSystemError;
}

ncclResult_t ncclCommInit32(ncclComm_t *comm, int nRanks, int rank,
                            unsigned long long commId)
{
    return ncclCommInitRank(comm, nRanks, rank, commId);
}

ncclResult_t ncclCommInitRankScalable(ncclComm_t *comm, int nRanks, int rank,
                                        unsigned long long commId)
{
    return ncclCommInitRank(comm, nRanks, rank, commId);
}

ncclResult_t ncclCommInitRankScalable2(ncclComm_t *comm, int nranks, int rank,
                                       unsigned long long commId, const int *topo)
{
    (void)topo;
    return ncclCommInitRank(comm, nranks, rank, commId);
}

ncclResult_t ncclCommDestroy(ncclComm_t comm)
{
    free(comm);  /* fg_nccl_fake_comm malloc'd the struct */
    return ncclSuccess;
}

ncclResult_t ncclCommDestroy_Handle(ncclComm_t comm)
{
    return ncclCommDestroy(comm);
}

ncclResult_t ncclCommFinalize(ncclComm_t comm)
{
    (void)comm;
    return ncclSuccess;
}

ncclResult_t ncclCommAbort(ncclComm_t comm)
{
    (void)comm;
    return ncclSuccess;
}

ncclResult_t ncclCommGetRank(ncclComm_t comm, int *rank)
{
    if (!rank) return ncclErrorInvalidArgument;
    *rank = comm ? ((struct fg_nccl_comm *)comm)->rank : fg_nccl_rank_from_env();
    return ncclSuccess;
}

ncclResult_t ncclCommGetNrThreads(int *nThreads, ncclComm_t comm)
{
    if (!nThreads) return ncclErrorInvalidArgument;
    *nThreads = 1;
    return ncclSuccess;
}

ncclResult_t ncclCommCount(const ncclComm_t comm, int *nThreads)
{
    if (!nThreads) return ncclErrorInvalidArgument;
    *nThreads = comm ? ((struct fg_nccl_comm *)comm)->nrank : 1;
    return ncclSuccess;
}

ncclResult_t ncclCommSplit(ncclComm_t comm, int color, int key,
                           ncclComm_t *newcomm)
{
    (void)color; (void)key;
    if (!newcomm) return ncclErrorInvalidArgument;
    int nr = comm ? ((struct fg_nccl_comm *)comm)->nrank : (int)fg_cfg()->num_devices;
    int rk = comm ? ((struct fg_nccl_comm *)comm)->rank  : 0;
    *newcomm = fg_nccl_fake_comm(nr, rk);
    return *newcomm ? ncclSuccess : ncclSystemError;
}

ncclResult_t ncclCommGetAsyncError(ncclComm_t comm, int *errorCode)
{
    (void)comm;
    if (!errorCode) return ncclErrorInvalidArgument;
    *errorCode = 0;
    return ncclSuccess;
}

/* ---- group --------------------------------------------------------------- */

ncclResult_t ncclGroupStart(void)
{
    return ncclSuccess;
}

ncclResult_t ncclGroupEnd(void)
{
    return ncclSuccess;
}

/* ---- point-to-point ------------------------------------------------------ */

/* Point-to-point ops used to simulate a copy and emit NOTHING, so a pipeline
 * parallel run produced no evidence at all: send/recv traffic was invisible in
 * the trace while every collective showed up. PP is entirely send/recv, so that
 * gap made the whole axis unobservable. Emit the event; leave the duration
 * unmodelled rather than inventing one (the fabric oracle models ring
 * collectives, and a p2p link cost is a different measurement nobody has taken).
 * The peer is encoded in the algorithm field as "p2p->N" so the stage graph can
 * be reconstructed from the trace alone. */
static void fg_nccl_trace(const char *op, int rank, int nranks, size_t count,
                          const char *dtype, size_t bytes, const char *algo,
                          double predicted, int bottleneck, const char *regime,
                          double enforced, double delta_pct);
static const char *fg_dtype_name(int datatype);
static fg_topo_t *fg_nccl_topo(void);
static size_t fg_dtype_size(int datatype);
static int fg_shortest_path(const fg_topo_t *t, int src, int dst, int *out, int *nout);
double fg_nccl_predict_p2p(const fg_topo_t *t, size_t count, int datatype,
                           int from_rank, int to_rank, int *bottleneck_link,
                           char *regime, size_t regimesz);

static size_t fg_dtype_bytes(int datatype, size_t count)
{
    switch (datatype) {
    case ncclInt8: case ncclUint8:   return count;
    case ncclInt32: case ncclUint32: return count * 4;
    case ncclInt64: case ncclUint64: return count * 8;
    case ncclFloat16: case ncclbfloat16: return count * 2;
    case ncclFloat32:                return count * 4;
    case ncclFloat64:                return count * 8;
    default:                         return count;
    }
}

static void fg_p2p_trace(const char *op, ncclComm_t comm, size_t count,
                         int datatype, int peer)
{
    int rk = comm ? ((struct fg_nccl_comm *)comm)->rank : fg_nccl_rank_from_env();
    int nr = comm ? ((struct fg_nccl_comm *)comm)->nrank : 1;
    char algo[32];
    snprintf(algo, sizeof algo, "p2p->%d", peer);

    /* A point-to-point transfer across a declared path costs
     *      S / min_bw + sum(latency)
     * from the SAME declared link parameters the ring model uses (see the ring
     * work in fg_nccl_predict). This is first-principles transfer time, not an
     * extrapolation of the measured phase-payload table, which is why p2p may be
     * modelled while large ring collectives are still refused. With no topology
     * declared the duration stays unmodelled -- an event without a cost, not an
     * invented cost. */
    double pred = FG_NCCL_REFUSED;
    int bl = -1;
    char regime[32] = "p2p-unmodelled";
    fg_topo_t *tp = fg_nccl_topo();
    if (tp) {
        snprintf(regime, sizeof regime, "p2p-link");
        pred = fg_nccl_predict_p2p(tp, count, datatype, rk, peer, &bl, regime,
                                   sizeof regime);
    }
    fg_nccl_trace(op, rk, nr, count, fg_dtype_name(datatype),
                  fg_dtype_bytes(datatype, count), algo, pred, bl, regime, -1.0, 0.0);
    if (pred != FG_NCCL_REFUSED && pred > 0) fg_sleep_ns((long)(pred * 1e9));
}

ncclResult_t ncclSend(const void *sendbuff, size_t count, int datatype,
                      int peer, ncclComm_t comm, void *stream)
{
    (void)stream;
    /* Data-correct path (gpu-sim-f50): the send really moves bytes to a
     * (k,src,dst)-keyed segment; the paired recv blocks for them. No world
     * barrier by design; the trace below still fires (timing untouched). */
    extern int fg_transport_send(const void *, size_t, int, int, int);
    int _tport_self = comm ? ((struct fg_nccl_comm *)comm)->rank
                           : fg_nccl_rank_from_env();
    fg_transport_send(sendbuff, count, datatype, _tport_self, peer);
    /* gpu-sim-smt7: fg_simulate_memcpy() takes BYTES (it divides by bandwidth);
     * these three p2p sites passed fg_simulate_memcpy(count) -- an ELEMENT count --
     * so every PP/CP transfer was charged 1/4 of its real cost at fp32, and the recv
     * fill below wrote `count` BYTES into a count*elem byte buffer, i.e. filled a
     * quarter of it. Same count-vs-bytes species as the three byte bugs of the DP
     * audit; p2p had simply never been audited because it moves no group total. */
    fg_simulate_memcpy(fg_dtype_bytes(datatype, count));
    fg_p2p_trace("send", comm, count, datatype, peer);
    return ncclSuccess;
}

ncclResult_t ncclRecv(void *recvbuff, size_t count, int datatype,
                      int peer, ncclComm_t comm, void *stream)
{
    (void)stream;
    /* Paired with the send above: blocks until the (k,src,dst) segment is
     * ready, then moves real bytes. Fill skipped via fg_tport_skip_fill. */
    extern int fg_transport_recv(void *, size_t, int, int, int);
    extern int fg_tport_skip_fill;
    int _tport_self = comm ? ((struct fg_nccl_comm *)comm)->rank
                           : fg_nccl_rank_from_env();
    if (fg_transport_recv(recvbuff, count, datatype, _tport_self, peer))
        fg_tport_skip_fill = 1;
    fg_simulate_memcpy(fg_dtype_bytes(datatype, count));
    fg_nccl_out_fill(recvbuff, fg_dtype_bytes(datatype, count));
    fg_p2p_trace("recv", comm, count, datatype, peer);
    return ncclSuccess;
}

ncclResult_t ncclSendRecv(void *recvbuf, size_t rcount, int rtype, int recvFrom,
                          const void *sendbuf, size_t scount, int stype,
                          int sendTo, ncclComm_t comm, void *stream)
{
    (void)sendbuf; (void)stype; (void)sendTo; (void)stream;
    fg_simulate_memcpy(fg_dtype_bytes(rtype, rcount > scount ? rcount : scount));
    fg_p2p_trace("sendrecv", comm, rcount, rtype, recvFrom);
    if (recvbuf && rcount) {
        if (rcount) fg_fill(recvbuf, rcount);
    }
    return ncclSuccess;
}

/* Point-to-point cost along the declared path between two ranks. Deliberately
 * NOT a ring model: a send has one source and one destination, so the cost is a
 * single transfer over the bottleneck link on the shortest path plus the summed
 * link latency. Refuses when the ranks are unconnected rather than guessing a
 * route. */
double fg_nccl_predict_p2p(const fg_topo_t *t, size_t count, int datatype,
                           int from_rank, int to_rank, int *bottleneck_link,
                           char *regime, size_t regimesz)
{
    if (bottleneck_link) *bottleneck_link = -1;
    if (!t || from_rank == to_rank) {
        if (regime && regimesz) snprintf(regime, regimesz, "p2p-link");
        return 0.0;
    }
    int u = -1, v = -1;
    for (int i = 0; i < t->n_ranks; i++) {
        if (t->ranks[i].rank == from_rank)
            u = fg_topo_dev_index(t, t->ranks[i].node_idx, t->ranks[i].dev_id);
        if (t->ranks[i].rank == to_rank)
            v = fg_topo_dev_index(t, t->ranks[i].node_idx, t->ranks[i].dev_id);
    }
    if (u < 0 || v < 0) {
        if (regime && regimesz) snprintf(regime, regimesz, "refused");
        return FG_NCCL_REFUSED;
    }
    int path[64];
    int plen = 0;
    if (fg_shortest_path(t, u, v, path, &plen) != 0) {
        if (regime && regimesz) snprintf(regime, regimesz, "refused");
        return FG_NCCL_REFUSED;
    }
    double S = (double)count * (double)fg_dtype_size(datatype);
    double bw_gbps = 1e9, lat_us = 0.0;
    for (int k = 0; k < plen; k++) {
        int li = path[k];
        double ebw = t->links[li].eff_bw_gbs;
        if (ebw < bw_gbps) { bw_gbps = ebw; if (bottleneck_link) *bottleneck_link = li; }
        lat_us += t->links[li].latency_us;
    }
    if (plen == 0 || bw_gbps <= 0) {
        if (regime && regimesz) snprintf(regime, regimesz, "refused");
        return FG_NCCL_REFUSED;
    }
    double transfer_s = S / (bw_gbps * 1e9);
    double latency_s = lat_us * 1e-6;
    if (regime && regimesz) snprintf(regime, regimesz, "p2p-link");
    return transfer_s + latency_s;
}

static fg_topo_t *fg_topo_cache = NULL;
static char fg_topo_path[4096] = "";

static fg_topo_t *fg_nccl_topo(void) {
    const char *p = getenv("GPUSIM_TOPOLOGY");
    if (!p || !*p) return NULL;
    if (fg_topo_cache && strcmp(p, fg_topo_path) == 0) return fg_topo_cache;
    char err[256];
    fg_topo_t *t = fg_topo_load(p, err, sizeof(err));
    if (!t) {
        fprintf(stderr, "fakegpu: corrupted topology: %s\n", err);
        exit(1);
    }
    if (fg_topo_cache) fg_topo_free(fg_topo_cache);
    fg_topo_cache = t;
    snprintf(fg_topo_path, sizeof(fg_topo_path), "%s", p);
    return t;
}

static size_t fg_dtype_size(int datatype) {
    switch (datatype) {
    case ncclInt8: return 1;
    case ncclFloat16: return 2;
    case ncclInt32: return 4;
    case ncclFloat32: return 4;
    case ncclInt64: return 8;
    case ncclFloat64: return 8;
    default: return 1;
    }
}

static const char *fg_dtype_name(int datatype) {
    switch (datatype) {
    case ncclInt8: return "int8";
    case ncclUint8: return "uint8";
    case ncclFloat16: return "float16";
    case ncclInt32: return "int32";
    case ncclFloat32: return "float32";
    case ncclInt64: return "int64";
    case ncclFloat64: return "float64";
    default: return "int8";
    }
}

static int fg_shortest_path(const fg_topo_t *t, int src, int dst, int *out, int *nout) {
    if (src == dst) { *nout = 0; return 0; }
    int n = t->n_dev;
    double *dist = calloc(n, sizeof(double));
    int *prev = calloc(n, sizeof(int));
    int *prevlink = calloc(n, sizeof(int));
    char *seen = calloc(n, 1);
    for (int i = 0; i < n; i++) { dist[i] = 1e18; prev[i] = -1; prevlink[i] = -1; }
    dist[src] = 0;
    int *la = calloc(t->n_links, sizeof(int));
    int *lb = calloc(t->n_links, sizeof(int));
    for (int li = 0; li < t->n_links; li++) {
        la[li] = fg_topo_dev_index(t, t->links[li].a_node, t->links[li].a_dev);
        lb[li] = fg_topo_dev_index(t, t->links[li].b_node, t->links[li].b_dev);
    }
    for (int iter = 0; iter < n; iter++) {
        int u = -1; double best = 1e18;
        for (int i = 0; i < n; i++) if (!seen[i] && dist[i] < best) { best = dist[i]; u = i; }
        if (u == -1) break;
        seen[u] = 1;
        if (u == dst) break;
        for (int li = 0; li < t->n_links; li++) {
            int v = -1;
            if (la[li] == u) v = lb[li];
            else if (lb[li] == u) v = la[li];
            if (v < 0 || seen[v]) continue;
            double w = t->links[li].latency_us;
            if (dist[u] + w < dist[v]) {
                dist[v] = dist[u] + w;
                prev[v] = u;
                prevlink[v] = li;
            }
        }
    }
    int ok = (dist[dst] < 1e17);
    if (ok) {
        int cnt = 0;
        int cur = dst;
        while (cur != src) {
            out[cnt++] = prevlink[cur];
            cur = prev[cur];
        }
        for (int i = 0; i < cnt/2; i++) {
            int tmp = out[i]; out[i] = out[cnt-1-i]; out[cnt-1-i] = tmp;
        }
        *nout = cnt;
    }
    free(dist); free(prev); free(prevlink); free(seen);
    free(la); free(lb);
    return ok ? 0 : -1;
}

double fg_nccl_predict(const fg_topo_t *t, const char *algo, size_t count, int datatype, int nranks, int *bottleneck_link, char *regime, size_t regimesz) {
    if (nranks <= 1) { *bottleneck_link = -1; snprintf(regime, regimesz, "bandwidth"); return 0.0; }
    int n = nranks;
    int *rank_dev = calloc(n, sizeof(int));
    fg_topo_rank_t *sorted = malloc(t->n_ranks * sizeof(fg_topo_rank_t));
    memcpy(sorted, t->ranks, t->n_ranks * sizeof(fg_topo_rank_t));
    for (int i = 0; i < t->n_ranks; i++)
        for (int j = i+1; j < t->n_ranks; j++)
            if (sorted[j].rank < sorted[i].rank) {
                fg_topo_rank_t tmp = sorted[i]; sorted[i] = sorted[j]; sorted[j] = tmp;
            }
    for (int i = 0; i < n; i++) {
        if (i < t->n_ranks) {
            rank_dev[i] = fg_topo_dev_index(t, sorted[i].node_idx, sorted[i].dev_id);
        } else {
            rank_dev[i] = (i < t->n_dev) ? i : 0;
        }
        if (rank_dev[i] < 0) rank_dev[i] = 0;
    }
    free(sorted);

    double dtype_sz = (double)fg_dtype_size(datatype);
    double S = (double)count * dtype_sz;

    int maxedges = n * n;
    int (*edges)[2] = calloc(maxedges, sizeof(*edges));
    int nedges = 0;
    int is_tree = (strcmp(algo, "tree_bcast") == 0);
    if (is_tree) {
        for (int i = 1; i < n; i++) {
            edges[nedges][0] = (i-1)/2;
            edges[nedges][1] = i;
            nedges++;
        }
    } else {
        for (int i = 0; i < n; i++) {
            edges[nedges][0] = i;
            edges[nedges][1] = (i+1) % n;
            nedges++;
        }
    }

    double *edge_bw = calloc(nedges, sizeof(double));
    double *edge_lat = calloc(nedges, sizeof(double));
    int (*edge_paths)[64] = calloc(nedges, sizeof(*edge_paths));
    int *edge_pathlen = calloc(nedges, sizeof(int));

    for (int e = 0; e < nedges; e++) {
        int u = rank_dev[edges[e][0]];
        int v = rank_dev[edges[e][1]];
        int path[64];
        int plen = 0;
        if (u == v) { plen = 0; }
        else {
            if (fg_shortest_path(t, u, v, path, &plen) != 0) {
                plen = -1;
            }
        }
        if (plen < 0) {
            edge_bw[e] = 0;
            edge_lat[e] = 0;
            edge_pathlen[e] = 0;
        } else {
            edge_pathlen[e] = plen;
            for (int k = 0; k < plen; k++) edge_paths[e][k] = path[k];
            if (plen == 0) {
                edge_bw[e] = 1e9;
                edge_lat[e] = 0;
            } else {
                double bw = 1e9;
                double lat = 0;
                for (int k = 0; k < plen; k++) {
                    int li = path[k];
                    double ebw = t->links[li].eff_bw_gbs;
                    if (ebw < bw) bw = ebw;
                    lat += t->links[li].latency_us;
                }
                edge_bw[e] = bw;
                edge_lat[e] = lat;
            }
        }
    }

    int worst = 0;
    for (int e = 1; e < nedges; e++) {
        if (edge_bw[e] < edge_bw[worst] || (edge_bw[e] == edge_bw[worst] && edge_lat[e] > edge_lat[worst])) {
            worst = e;
        }
    }

    double B_gbps = edge_bw[worst];
    if (B_gbps <= 0 || B_gbps > 1e8) B_gbps = 1e9;
    double alpha_us = edge_lat[worst];
    double B_Bps = B_gbps * 1e9;
    double alpha_s = alpha_us * 1e-6;

    double dur, bw_term, lat_term;
    int legacy = 0;
    /* gpu-sim-xq3: hoist loss/refusal semantics out of the legacy branch so
       both the analytical (default) and legacy paths share them. p>=1 => refused;
       0<p<1 => retransmit factor 1/(1-p) on the bandwidth term (expected number
       of transmissions of a packet under independent loss p). */
    int _loss_ppm = 0;
    if (is_tree) {
        if (t->n_links > 0) _loss_ppm = (int)t->links[0].loss_ppm;
    } else {
        if (worst < nedges && edge_pathlen[worst] > 0) {
            int _li = edge_paths[worst][0];
            if (_li >= 0 && _li < t->n_links) _loss_ppm = (int)t->links[_li].loss_ppm;
        }
    }
    if (_loss_ppm >= 1000000) {
        *bottleneck_link = -1;
        if (regime && regimesz) snprintf(regime, regimesz, "refused");
        return FG_NCCL_REFUSED;
    }
    const char *lt = getenv("GPUSIM_NCCL_LEGACY_TABLE");
    if (lt && *lt && strcmp(lt, "0") != 0) legacy = 1;

    if (legacy) {
    if (is_tree) {
        double logn = log2((double)n);
        if (n <= 1) logn = 1;
        int P_tree = (int)ceil((double)S / (double)FG_FAB_MAX_PAYLOAD);
        if (P_tree < 1) P_tree = 1;
        bw_term = logn * S / B_Bps;
        lat_term = logn * alpha_s * (double)P_tree;
        dur = bw_term + lat_term;
        /* retransmit factor applied after the legacy/analytical split (xq3) */
    } else {
        double bf, lf;
        /* gpu-sim-ggh: n=2 special case removed. bf=2*(n-1)/n, so n=2 -> 1.0
           (matches eut committed traces: 1.00 at every clean size). n>=3
           unchanged. Latency factor 2*(n-1) for ALL n (ring hop count). Mirrors
           epic_cluster/link_model.py; asserted by C/Python agreement test. */
        double chunk = (double)(n - 1) / (double)n;  /* ggh: drop n==2 special case; n=2 -> 1/2, bf=1.0 */
        double hops  = (double)(n - 1);  /* 2*(n-1) latency: ring hop count, all n */
        if (strcmp(algo, "ring_allreduce") == 0) { bf = 2.0*chunk; lf = 2.0*hops; }
        else if (strcmp(algo, "ring_allgather") == 0 || strcmp(algo, "ring_reduce_scatter") == 0 || strcmp(algo, "ring_alltoall") == 0) { bf = (double)(n-1)/n; lf = (double)n; }
        else { bf = 1.0; lf = 1.0; }
        /* pkb: pieces per phase P comes from the MEASURED phase-payload table below,
           not from a cap-derived formula (n>=3 refusal: a cap-derived P would be a
           derivation, and experiment gpu-sim-6kp measured these values). The old
           comment here claimed P = ceil(chunk(n)*S / FG_FAB_MAX_PAYLOAD), which the
           code has not done since the table landed -- corrected by gpu-sim-ggh review. */
        int P;
        if (n == 2 && S <= 4096) P = 1;           /* phase-payload table */
        else if (n == 2 && S <= 262144) P = 4;    /* phase-payload table */
        else if (n == 2 && S <= 2097152) P = 8;   /* phase-payload table */
        else {
            /* Outside the measured phase-payload table. The DEFAULT stays REFUSE:
               deriving P from a cap would invent a number the measurements do not
               support (gpu-sim-pkb), and the u2o gate depends on that rule.
               GPUSIM_ALLOW_EXTRAPOLATE=1 is an explicitly labelled opt-in for
               workloads whose messages are simply larger than anything measured --
               tensor parallelism all-reduces 8+ MB, so without this every TP
               collective is refused and carries no predicted cost at all. The
               regime string reads "extrapolated" so nothing downstream can mistake
               it for a measured point. */
            const char *ex = getenv("GPUSIM_ALLOW_EXTRAPOLATE");
            if (!ex || !*ex || strcmp(ex, "0") == 0) {
                *bottleneck_link = -1;
                if (regime && regimesz) snprintf(regime, regimesz, "refused");
                return FG_NCCL_REFUSED;
            }
            P = (int)ceil(((double)(n - 1) / (double)n) * S / (double)FG_FAB_MAX_PAYLOAD);
            if (P < 1) P = 1;
            if (regime && regimesz) snprintf(regime, regimesz, "extrapolated");
        }
        bw_term = bf * S / B_Bps;
        lat_term = lf * alpha_s * (double)P;
        dur = bw_term + lat_term;
        /* retransmit factor applied after the legacy/analytical split (xq3) */
    }

    } else {
        /* Analytical model (mirror epic_cluster/nccl_cost.py exactly). */
        if (is_tree) {
            int hops = (int)(2.0 * ceil(log2((double)(n > 1 ? n : 2))));
            if (n <= 1) hops = 1;
            bw_term = (double)hops * S / B_Bps;
            lat_term = (double)hops * alpha_s;
            dur = bw_term + lat_term;
        } else {
            int phases = 1;
            if (strcmp(algo, "ring_allreduce") == 0) phases = 2;
            int steps = n - 1;
            if (steps < 1) steps = 1;
            double per_step = S / (double)n;
            double hop_s = per_step / B_Bps;
            double phase_total, phase_lat;
            /* gpu-sim-xyy1: a ring phase pays steps hops of latency AND steps
             * hop-times of transfer -- NCCL's own ring model is
             * T = 2(n-1)*alpha + 2(n-1)/n * S/B, i.e. steps*(alpha+hop_s) per
             * phase.  The former two-branch form charged ONE alpha in the
             * bandwidth-dominated branch (alpha + steps*hop_s), short by
             * (steps-1)*alpha per phase: 60.0 us = 3.27% at A6's regime (50.4 MB,
             * 50 GB/s), ~42% just above hop_s == alpha, and non-monotone at the
             * switch (hop_s 4.999 us -> 69.993 us, 5.001 us -> 40.007 us -- a
             * FASTER link predicting a SLOWER phase).  Pipelining overlaps the
             * TRANSFER, never the pipeline fill: the last chunk still crosses
             * steps hops and each link still carries steps chunks per phase, so
             * the fill is steps*alpha in both regimes.  The switch is gone; the
             * `regime` label below still reports which side of hop_s == alpha a
             * row sits on, as a display label only. */
            phase_total = (double)steps * (alpha_s + hop_s);
            phase_lat = (double)steps * alpha_s;
            double phase_bw = phase_total - phase_lat;
            dur = phase_total * (double)phases;
            bw_term = phase_bw * (double)phases;
            lat_term = phase_lat * (double)phases;
        }
    }

    /* gpu-sim-xq3: retransmit factor 1/(1-p) on bandwidth term for 0<p<1,
       shared by both legacy and analytical paths. */
    if (_loss_ppm > 0 && _loss_ppm < 1000000) {
        double _p = _loss_ppm / 1e6;
        dur = bw_term * (1.0 / (1.0 - _p)) + lat_term;
    }

    int b_link = -1;
    int wpath_len = edge_pathlen[worst];
    if (wpath_len > 0) {
        b_link = edge_paths[worst][0];
        for (int k = 1; k < wpath_len; k++) {
            int li = edge_paths[worst][k];
            if (t->links[li].eff_bw_gbs < t->links[b_link].eff_bw_gbs) b_link = li;
            else if (t->links[li].eff_bw_gbs == t->links[b_link].eff_bw_gbs && t->links[li].latency_us > t->links[b_link].latency_us) b_link = li;
        }
    }

    *bottleneck_link = b_link;
    if (!legacy) {
        if (lat_term > bw_term) snprintf(regime, regimesz, "analytical_latency");
        else snprintf(regime, regimesz, "analytical_bandwidth");
    } else {
        if (lat_term > bw_term) snprintf(regime, regimesz, "latency");
        else snprintf(regime, regimesz, "bandwidth");
    }

    free(rank_dev); free(edge_bw); free(edge_lat); free(edge_paths); free(edge_pathlen); free(edges);
    return dur;
}

static void fg_nccl_trace(const char *op, int rank, int nranks, size_t count, const char *dtype, size_t bytes, const char *algo, double predicted, int bottleneck, const char *regime, double enforced, double delta_pct) {
    const char *p = getenv("GPUSIM_TRACE");
    char path[4096];
    if (p && *p) snprintf(path, sizeof(path), "%s", p);
    else snprintf(path, sizeof(path), "gpusim_trace.jsonl");
    /* gpu-sim-wtorn: N ranks append to ONE trace file. fopen+fprintf+fflush wrote
     * through stdio, which can split a line across several write() calls, so a dp=8
     * run produced torn lines (1 in 3186) and any per-rank comparison silently
     * dropped records. Build the whole line in a buffer and hand it to a single
     * write() on an O_APPEND descriptor: POSIX makes the offset update atomic and a
     * single write() of a regular file lands contiguously, so lines from concurrent
     * processes interleave only at line boundaries. */
    char line[1024];
    int n;
    struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
    long long ts_ns = (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
    if (predicted == FG_NCCL_REFUSED) {
        n = snprintf(line, sizeof line,
                     "{\"ts_ns\":%lld,\"rank\":%d,\"grank\":%d,\"nranks\":%d,\"op\":\"%s\",\"count\":%zu,\"dtype\":\"%s\",\"bytes\":%zu,\"algorithm\":\"%s\",\"predicted_s\":null,\"enforced_s\":null,\"delta_pct\":null,\"refused\":true,\"bottleneck_link\":%s,\"regime\":\"%s\"}\n",
                     ts_ns, rank, fg_nccl_rank_from_env(), nranks, op, count, dtype,
                     bytes, algo, bottleneck >= 0 ? "" : "null", regime);
        if (bottleneck >= 0)
            n = snprintf(line, sizeof line,
                         "{\"ts_ns\":%lld,\"rank\":%d,\"grank\":%d,\"nranks\":%d,\"op\":\"%s\",\"count\":%zu,\"dtype\":\"%s\",\"bytes\":%zu,\"algorithm\":\"%s\",\"predicted_s\":null,\"enforced_s\":null,\"delta_pct\":null,\"refused\":true,\"bottleneck_link\":%d,\"regime\":\"%s\"}\n",
                         ts_ns, rank, fg_nccl_rank_from_env(), nranks, op, count,
                         dtype, bytes, algo, bottleneck, regime);
    } else {
        if (enforced < 0) {
            n = snprintf(line, sizeof line,
                         "{\"ts_ns\":%lld,\"rank\":%d,\"grank\":%d,\"nranks\":%d,\"op\":\"%s\",\"count\":%zu,\"dtype\":\"%s\",\"bytes\":%zu,\"algorithm\":\"%s\",\"predicted_s\":%.9g,\"enforced_s\":null,\"delta_pct\":null,\"refused\":false,\"bottleneck_link\":%d,\"regime\":\"%s\"}\n",
                         ts_ns, rank, fg_nccl_rank_from_env(), nranks, op, count, dtype,
                         bytes, algo, predicted, bottleneck, regime);
        } else {
            n = snprintf(line, sizeof line,
                         "{\"ts_ns\":%lld,\"rank\":%d,\"grank\":%d,\"nranks\":%d,\"op\":\"%s\",\"count\":%zu,\"dtype\":\"%s\",\"bytes\":%zu,\"algorithm\":\"%s\",\"predicted_s\":%.9g,\"enforced_s\":%.9g,\"delta_pct\":%.9g,\"refused\":false,\"bottleneck_link\":%d,\"regime\":\"%s\"}\n",
                         ts_ns, rank, fg_nccl_rank_from_env(), nranks, op, count, dtype,
                         bytes, algo, predicted, enforced, delta_pct, bottleneck, regime);
        }
        if (bottleneck < 0) {
            if (enforced < 0) {
                n = snprintf(line, sizeof line,
                             "{\"ts_ns\":%lld,\"rank\":%d,\"grank\":%d,\"nranks\":%d,\"op\":\"%s\",\"count\":%zu,\"dtype\":\"%s\",\"bytes\":%zu,\"algorithm\":\"%s\",\"predicted_s\":%.9g,\"enforced_s\":null,\"delta_pct\":null,\"refused\":false,\"bottleneck_link\":null,\"regime\":\"%s\"}\n",
                             ts_ns, rank, fg_nccl_rank_from_env(), nranks, op, count,
                             dtype, bytes, algo, predicted, regime);
            } else {
                n = snprintf(line, sizeof line,
                             "{\"ts_ns\":%lld,\"rank\":%d,\"grank\":%d,\"nranks\":%d,\"op\":\"%s\",\"count\":%zu,\"dtype\":\"%s\",\"bytes\":%zu,\"algorithm\":\"%s\",\"predicted_s\":%.9g,\"enforced_s\":%.9g,\"delta_pct\":%.9g,\"refused\":false,\"bottleneck_link\":null,\"regime\":\"%s\"}\n",
                             ts_ns, rank, fg_nccl_rank_from_env(), nranks, op, count,
                             dtype, bytes, algo, predicted, enforced, delta_pct, regime);
            }
        }
    }
    if (n <= 0) return;
    if ((size_t)n >= sizeof line) n = (int)sizeof line - 1;
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return;
    ssize_t w = write(fd, line, (size_t)n);
    (void)w;
    close(fd);
}

/* ---- byte conventions (gpu-sim-smt7, complete as of 2026-10-25) -----------
 *
 * Five count-vs-bytes bugs were found in one day, all the same species: a count
 * that is PER-RANK used where a TOTAL belongs, or an element count used where BYTES
 * belong. Before adding a collective, satisfy this table.
 *
 *   op             caller's count means   collective total        recv buffer holds  trace `bytes`
 *   -------------  ---------------------  ----------------------  -----------------  -------------
 *   allreduce      elements (full)       count                   count              count*elem
 *   broadcast      elements (full)       count                   count              count*elem
 *   reduce         elements (full)       count                   count (root)       count*elem
 *   allgather      SEND count (shard)    count*nr                count*nr           count*nr*elem
 *   reducescatter  RECV count (shard)    count*nr                count  (shard!)    count*nr*elem
 *   alltoall       per-peer count        count*nr                count*nr           count*nr*elem
 *   send/recv      elements              count (one peer)        count              count*elem
 *   gather         per-rank count        count*nr                count*nr (root!)   count*nr*elem
 *
 * `bytes` is always the COLLECTIVE TOTAL (the cost model's convention); the FILL
 * size is always the recv buffer's size, which is NOT the total for reduce-scatter
 * (shard) and gather (root only). Conflating those two overflowed a shard buffer
 * once and silently under-filled an all-to-all once.
 *
 * Guards: tests/test_fallback_fill_bounds.py (9 cases). Deliberately unguarded:
 * ncclGather -- it is not exported and nothing calls it.
 */
/* ---- collectives --------------------------------------------------------- */

/* gpu-sim-torch-harness: the fallback path (no GPUSIM_TOPOLOGY loaded) still has
 * to emit a trace line, or a torch run against the simulated fabric produces
 * no evidence at all. fg_cur_op names the collective the caller is in. */
static const char *fg_cur_op = "collective";

static void fg_collective_out(void *recvbuff, size_t count, int datatype,
                            ncclComm_t comm)
{
    size_t bytes;
    switch (datatype) {
    case ncclInt8:    bytes = count * 1; break;
    case ncclUint8:   bytes = count * 1; break;
    case ncclInt32:   bytes = count * 4; break;
    case ncclUint32:  bytes = count * 4; break;
    case ncclInt64:   bytes = count * 8; break;
    case ncclUint64:  bytes = count * 8; break;
    case ncclFloat32: bytes = count * 4; break;
    case ncclFloat64: bytes = count * 8; break;
    case ncclFloat16: bytes = count * 2; break;
    default:          bytes = count; break;
    }
    /* gpu-sim-6wd-bytes: this used to inflate `bytes` by 1 + floor(log2 n)/2 "to
     * model fan-in/fan-out cost" and then hand the INFLATED count to
     * fg_nccl_out_fill(), i.e. write up to 2.5x past the end of recvbuff at n=8.
     * That is heap corruption, not modelling: reproduced at n=4 as glibc
     * "malloc(): corrupted top size", and the most likely cause of the SIGSEGVs
     * and partial traces previously blamed on the host (tp>1 at world=4, dp=8).
     * The byte column carries the PAYLOAD; fan-in is a cost concern, and the
     * topology path already reports payload while modelling cost separately. */
    int nr = comm ? ((struct fg_nccl_comm *)comm)->nrank : 1;
    /* gpu-sim-smt7: two different quantities live here and conflating them has
     * already cost two bugs today.
     *   bytes_total -- what the COLLECTIVE moves (used for the memcpy model and the
     *                  trace, which is a totals convention). For reduce-scatter and
     *                  all-to-all the caller's count is per-rank, so the total is
     *                  count*nr*elem; for all-gather the caller already hands us the
     *                  recv count, which IS the total.
     *   recv_bytes  -- the size of RECVBUF, which is what may be filled. A
     *                  reduce-scatter receives a SHARD (count*elem), an all-to-all
     *                  receives count*nr, an all-gather receives the whole thing.
     * Filling with bytes_total overflowed the shard buffer for reduce-scatter; filling
     * with count left all-to-all a quarter filled. Both were silent. */
    int is_rs = fg_cur_op && strcmp(fg_cur_op, "reducescatter") == 0;
    int is_a2a = fg_cur_op && strcmp(fg_cur_op, "alltoall") == 0;
    size_t bytes_total = bytes;
    if (nr > 1 && (is_rs || is_a2a))
        bytes_total = count * (size_t)nr * fg_dtype_size(datatype);
    size_t recv_bytes = is_rs ? count * fg_dtype_size(datatype) : bytes_total;
    fg_simulate_memcpy(bytes_total);
    fg_nccl_out_fill(recvbuff, recv_bytes);

    /* Fallback path: no declared topology, so no predicted duration -- but the
     * event itself is real and belongs in the trace (rank, op, bytes, when). */
    int rk = comm ? ((struct fg_nccl_comm *)comm)->rank : fg_nccl_rank_from_env();
    /* gpu-sim-smt4: `count` is NOT comparable across the two paths for all-gather.
     * The topology path is handed the per-rank SEND count (bytes = count*nr*elem);
     * this fallback path is handed the RECV count (bytes = count*elem). For the same
     * 74 all-gathers the two paths recorded sum(count) 2689280 vs 10757120 -- a
     * factor of nr -- while their BYTE columns agreed exactly. `bytes` is therefore
     * the canonical field; do not compare `count` across paths until the caller's
     * convention is pinned (that needs the torch-side call sites, not a guess here). */
    /* gpu-sim-smt6: `bytes` must be the PAYLOAD TOTAL on both paths, and for a
     * reduce-scatter it was not. NCCL's ncclReduceScatter takes recvcount, so this
     * fallback path saw the SHARD (P/dp) and recorded count*elem = P/dp, while the
     * topology path records rc*nr*elem = P (the totals convention, and what the cost
     * model charges). Measured effect: zero=3 at dp=4 read all-gather 21.51 MB but
     * reduce-scatter 5.38 MB, and at dp=8 all-gather 21.51 vs reduce-scatter 2.69 --
     * a spurious dp-dependence in the trace that the DP audit then had to explain.
     * Scale only reduce-scatter here; all-gather already receives a total (NCCL's
     * ncclAllGather takes the send count, but torch hands this shim the recv count,
     * which is why the same fix is not applied there and `count` stays the caller's).
     */
    fg_nccl_trace(fg_cur_op, rk, nr, count, fg_dtype_name(datatype), bytes_total,
                  "fallback", FG_NCCL_REFUSED, -1, "unmodelled", -1.0, 0.0);
}

ncclResult_t ncclAllReduce(const void *sendbuff, void *recvbuff, size_t count,
                           int datatype, int op, ncclComm_t comm, void *stream)
{
    fg_cur_op = "allreduce";
    (void)sendbuff; (void)op; (void)stream;
    /* Data-correct path (gpu-sim-n5h): when the transport takes the
     * collective, values are REALLY summed via /dev/shm. The trace line
     * below still fires (timing untouched); only the fill is skipped,
     * because fake bytes must never overwrite real ones. */
    extern int fg_transport_allreduce(const void *, void *, size_t, int,
                                      int, int, int);
    int _tport_nr = comm ? ((struct fg_nccl_comm *)comm)->nrank
                         : (int)fg_cfg()->num_devices;
    int _tport_rk = comm ? ((struct fg_nccl_comm *)comm)->rank : 0;
    int _tport_moved = fg_transport_allreduce(sendbuff, recvbuff, count,
                                              datatype, op, _tport_nr,
                                              _tport_rk);
    extern int fg_tport_skip_fill;
    if (_tport_moved) fg_tport_skip_fill = 1;
    fg_topo_t *t = fg_nccl_topo();
    if (t) {
        int nr = comm ? ((struct fg_nccl_comm *)comm)->nrank : (int)fg_cfg()->num_devices;
        int rk = comm ? ((struct fg_nccl_comm *)comm)->rank : 0;
        int bl = -1; char regime[32];
        double pred = fg_nccl_predict(t, "ring_allreduce", count, datatype, nr, &bl, regime, sizeof(regime));
        size_t bytes = count * fg_dtype_size(datatype);
        /* Enforce through the 3v6d.2 fabric calendar: compose the collective's
         * per-phase traffic as a real transfer so enforced time comes out of the
         * same per-link reservations the model prices. fg_nccl_predict stays as
         * the CHECK (both numbers are emitted; the caller asserts |delta|<=tol). */
        double enforced = -1.0;
        /* Per-collective start taken from THIS process's clock. first_start is a
         * per-run-id mark in shared memory: it survives into the next collective
         * (cumulative enforced_s) and, being set by whichever link transfers
         * first, cannot be cleared safely by a caller that only inspects one
         * link. Measuring from an entry stamp removes the shared state entirely,
         * so repeated collectives and multi-link transport are both safe without
         * a reset protocol. */
        uint64_t _coll_start = 0;
        if (pred != FG_NCCL_REFUSED) {
            const char *rid = getenv("GPUSIM_FABRIC_RUN_ID");
            char rbuf[64];
            if (!rid || !*rid) { snprintf(rbuf, sizeof(rbuf), "nccl-shared"); rid = rbuf; }
            int err = 0;
            fg_fab_t *f = fg_fab_attach(rid, 1, (rk >= 0 && rk < nr) ? rk : 0,
                                        nr > 0 ? nr : 1, 10000000000ULL, &err);
            if (f) {
                fg_fab_links_init(f, t->n_links > 0 ? t->n_links : 1);
                /* (gpu-sim-3v6d.3) first_start lives in the SHARED per-run-id
                 * header, so without a reset it survives into the NEXT
                 * collective on the same run id and enforced_s accumulates the
                 * whole run instead of one collective -- measured 0.0005% /
                 * 99.999% / 199.998% across three calls at one rid. Reset it at
                 * each collective entry, but only when the calendar is idle, so
                 * a reset cannot wipe a concurrent collective's mark. */
                /* Per-collective baseline: this collective's OWN reservation
                 * start, i.e. the link calendar's end if it is still busy, else
                 * now. first_start (a per-run-id mark) cannot serve: it survives
                 * into the next collective, so enforced_s became cumulative
                 * (0.0005% / 99.999% / 199.998% at one rid). Measuring from the
                 * reservation start keeps the queue wait out of THIS collective's
                 * enforced time, which is what fg_nccl_predict prices. */
                /* baseline is this collective's own first-hop reservation start,
                 * read back from the fabric after the first phase (see the
                 * _phase==0 branch below); using a pre-read here would include
                 * queue wait behind
                 * another rank sharing the run-id calendar. */
                double bw = 0.0, lat = 0.0;
                if (bl >= 0 && bl < t->n_links) { bw = t->links[bl].eff_bw_gbs; lat = t->links[bl].latency_us; }
                else if (t->n_links > 0) { bw = t->links[0].eff_bw_gbs; lat = t->links[0].latency_us; }
                if (bw <= 0.0) bw = 1.0;
                /* gj6k: the ring's packets are PIPELINED.  The old loop charged
                 * lat once per 1 MiB packet (_nhops * _P times: 602 at 8 ranks
                 * x 50.4 MB), so the calendar paid P-fold too much latency and
                 * could not see a doubled line rate.  A phase (reduce-scatter,
                 * allgather) is one contiguous stream on the bottleneck link:
                 * ONE latency + steps*per-step/bw.  fg_fab_transfer_ex has no
                 * 1 MiB cap (the cap is the message-slot size, not the priced
                 * length), so each phase is reserved as one window.
                 *
                 * ugo9: that pipelined form is only the bandwidth-dominated
                 * branch.  fg_nccl_predict switches on hop_s vs alpha_s
                 * (src/fakegpu_nccl.c, the analytical block): when one hop's
                 * transfer is SHORTER than the hop latency, hops serialise and
                 * the phase is steps*(alpha + hop).  A single window priced
                 * alpha + steps*hop even there, so a small message was charged
                 * ONE alpha instead of steps and the calendar ran FAST by
                 * (steps-1)*alpha per phase -- 30 us at n=8 over two phases.
                 * 1 MB at 100 Gb/s: analytical 2*7*(5+2.62)=106.7 us vs
                 * enforced 2*(5+18.35)=46.7 us.  Reserve steps windows of
                 * per_step each in that regime, so the calendar reproduces the
                 * analytical form in BOTH regimes; the reference is always the
                 * analytical side, never this one. */
                int _steps = (nr > 1) ? (nr - 1) : 1;
                size_t _per_step = (nr > 0) ? (bytes / (size_t)nr) : bytes;
                if (_per_step == 0) _per_step = bytes;
                size_t _phase_bytes = _per_step * (size_t)_steps;
                /* Same ratio and the same units as fg_nccl_predict: bw is GB/s
                 * here, so a hop's seconds are per_step / (bw * 1e9). */
                double _hop_s = (bw > 0.0) ? ((double)_per_step / (bw * 1e9)) : 0.0;
                double _alpha_s = (lat > 0.0) ? (lat * 1e-6) : 0.0;
                /* gpu-sim-xyy1: ONE window per ring step, always.  ugo9 reserved
                 * steps windows only when hops serialised (hop_s <= alpha) and a
                 * single window otherwise, mirroring the analytical switch -- and
                 * that switch was the defect: the single-window form prices the
                 * phase's fill as ONE alpha where NCCL's ring model charges
                 * steps*alpha.  A window per step charges each hop its own alpha
                 * and its own per_step/bw in BOTH regimes, which is the ring
                 * model's steps*(alpha+hop_s); fg_nccl_predict is collapsed the
                 * same way, so the calendar and the predictor are one formula. */
                int _windows = _steps;
                size_t _window_bytes = _per_step;
                int _link = (bl >= 0) ? bl : 0;
                int _trc = 0;
                for (int _phase = 0; _phase < 2; _phase++) {
                    for (int _w = 0; _w < _windows; _w++) {
                        uint64_t _hop_start = 0;
                        int _r = fg_fab_transfer_ex(f, 0, _window_bytes, bw, lat, 0.0, 0, 0, 0.0,
                                                 _link, &_hop_start);
                        if (_phase == 0 && _w == 0) _coll_start = _hop_start;
                        if (_r != 0) { _trc = _r; break; }
                    }
                    if (_trc != 0) break;
                }
                if (_trc == 0) {
                    uint64_t _final_busy = fg_fab_link_busy(f, _link);
                    enforced = (_final_busy > _coll_start)
                                   ? (double)(_final_busy - _coll_start) / 1e9 : 0.0;
                } else {
                    enforced = -1.0;
                }
                fg_fab_detach(f);
            }
        }
        double delta_pct = (pred > 0 && pred != FG_NCCL_REFUSED && enforced > 0)
                           ? (fabs(enforced - pred) / pred * 100.0) : 0.0;
        /* single writer, one schema (gpu-sim-3v6d.3 item 2): use fg_nccl_trace */
        fg_nccl_trace("allreduce", rk, nr, count, fg_dtype_name(datatype), bytes,
                      "ring_allreduce", pred, bl >= 0 ? bl : -1, regime,
                      enforced, delta_pct);
        /* Fill skipped via fg_tport_skip_fill when the transport moved data. */
        fg_nccl_out_fill(recvbuff, bytes);
        return ncclSuccess;
    }
    fg_collective_out(recvbuff, count, datatype, comm);
    return ncclSuccess;
}

ncclResult_t ncclAllReduce_v2(const void *sendbuff, void *recvbuff, size_t count,
                              int datatype, int op, ncclComm_t comm, void *stream)
{
    return ncclAllReduce(sendbuff, recvbuff, count, datatype, op, comm, stream);
}

ncclResult_t ncclBroadcast(const void *sendbuff, void *recvbuff, size_t count,
                           int datatype, int root, ncclComm_t comm, void *stream)
{
    fg_cur_op = "broadcast";
    (void)sendbuff; (void)root; (void)stream;
    fg_topo_t *t = fg_nccl_topo();
    if (t) {
        int nr = comm ? ((struct fg_nccl_comm *)comm)->nrank : (int)fg_cfg()->num_devices;
        int rk = comm ? ((struct fg_nccl_comm *)comm)->rank : 0;
        int bl = -1; char regime[32];
        double pred = fg_nccl_predict(t, "tree_bcast", count, datatype, nr, &bl, regime, sizeof(regime));
        if (pred != FG_NCCL_REFUSED) fg_sleep_ns((long)(pred * 1e9));
        size_t bytes = count * fg_dtype_size(datatype);
        fg_nccl_out_fill(recvbuff, bytes);
        fg_nccl_trace("broadcast", rk, nr, count, fg_dtype_name(datatype), bytes, "tree_bcast", pred, bl, regime, -1.0, 0.0);
        return ncclSuccess;
    }
    fg_collective_out(recvbuff, count, datatype, comm);
    return ncclSuccess;
}

ncclResult_t ncclBroadcast_v2(const void *sendbuff, void *recvbuff, size_t count,
                              int datatype, int root, ncclComm_t comm, void *stream)
{
    return ncclBroadcast(sendbuff, recvbuff, count, datatype, root, comm, stream);
}

ncclResult_t ncclBroadcast_v3(const void *sendbuff, void *recvbuff, size_t count,
                              int datatype, int root, ncclComm_t comm, void *stream,
                              int priority)
{
    (void)priority;
    return ncclBroadcast(sendbuff, recvbuff, count, datatype, root, comm, stream);
}

ncclResult_t ncclReduce(const void *sendbuff, void *recvbuff, size_t count,
                        int datatype, int op, int root, ncclComm_t comm,
                        void *stream)
{
    fg_cur_op = "reduce";
    (void)sendbuff; (void)op; (void)root; (void)stream;
    fg_topo_t *t = fg_nccl_topo();
    if (t) {
        int nr = comm ? ((struct fg_nccl_comm *)comm)->nrank : (int)fg_cfg()->num_devices;
        int rk = comm ? ((struct fg_nccl_comm *)comm)->rank : 0;
        int bl = -1; char regime[32];
        double pred = fg_nccl_predict(t, "ring_allreduce", count, datatype, nr, &bl, regime, sizeof(regime));
        if (pred != FG_NCCL_REFUSED) fg_sleep_ns((long)(pred * 1e9));
        size_t bytes = count * fg_dtype_size(datatype);
        fg_nccl_out_fill(recvbuff, bytes);
        fg_nccl_trace("reduce", rk, nr, count, fg_dtype_name(datatype), bytes, "ring_allreduce", pred, bl, regime, -1.0, 0.0);
        return ncclSuccess;
    }
    fg_collective_out(recvbuff, count, datatype, comm);
    return ncclSuccess;
}

ncclResult_t ncclReduce_v2(const void *sendbuff, void *recvbuff, size_t count,
                           int datatype, int op, int root, ncclComm_t comm,
                           void *stream)
{
    return ncclReduce(sendbuff, recvbuff, count, datatype, op, root, comm, stream);
}

ncclResult_t ncclReduce_v3(const void *sendbuff, void *recvbuff, size_t count,
                           int datatype, int op, int root, ncclComm_t comm,
                           void *stream, int priority)
{
    (void)priority;
    return ncclReduce(sendbuff, recvbuff, count, datatype, op, root, comm, stream);
}

ncclResult_t ncclAllGather(const void *sendbuff, void *recvbuff, size_t count,
                           int datatype, ncclComm_t comm, void *stream)
{
    fg_cur_op = "allgather";
    (void)sendbuff; (void)stream;
    /* Data-correct path (gpu-sim-f50): unblocks TP backward and ZeRO gather.
     * Real bytes via the shm segment; trace still fires, fill skipped. */
    extern int fg_transport_allgather(const void *, void *, size_t, int,
                                      int, int);
    extern int fg_tport_skip_fill;
    int _tport_nr = comm ? ((struct fg_nccl_comm *)comm)->nrank
                         : (int)fg_cfg()->num_devices;
    int _tport_rk = comm ? ((struct fg_nccl_comm *)comm)->rank : 0;
    if (fg_transport_allgather(sendbuff, recvbuff, count, datatype,
                               _tport_nr, _tport_rk))
        fg_tport_skip_fill = 1;
    fg_topo_t *t = fg_nccl_topo();
    if (t) {
        int nr = comm ? ((struct fg_nccl_comm *)comm)->nrank : (int)fg_cfg()->num_devices;
        int rk = comm ? ((struct fg_nccl_comm *)comm)->rank : 0;
        int bl = -1; char regime[32];
        double pred = fg_nccl_predict(t, "ring_allgather", count * (size_t)nr, datatype, nr, &bl, regime, sizeof(regime));
        if (pred != FG_NCCL_REFUSED) fg_sleep_ns((long)(pred * 1e9));
        size_t bytes = count * (size_t)nr * fg_dtype_size(datatype);
        fg_nccl_out_fill(recvbuff, bytes);
        fg_nccl_trace("allgather", rk, nr, count, fg_dtype_name(datatype), count * (size_t)nr * fg_dtype_size(datatype), "ring_allgather", pred, bl, regime, -1.0, 0.0);
        return ncclSuccess;
    }
    int nr = comm ? ((struct fg_nccl_comm *)comm)->nrank : 1;
    size_t full = count * (size_t)nr;
    fg_collective_out(recvbuff, full, datatype, comm);
    return ncclSuccess;
}

ncclResult_t ncclAllGather_v2(const void *sendbuff, void *recvbuff, size_t count,
                              int datatype, ncclComm_t comm, void *stream)
{
    return ncclAllGather(sendbuff, recvbuff, count, datatype, comm, stream);
}

ncclResult_t ncclReduceScatter(const void *sendbuff, void *recvbuff,
                               size_t recvcount, int datatype, int op,
                               ncclComm_t comm, void *stream)
{
    fg_cur_op = "reducescatter";
    (void)sendbuff; (void)op; (void)stream;
    /* Data-correct path (gpu-sim-f50): unblocks ZeRO-2/3 sharded grads.
     * Real reduce-then-shard via shm; trace still fires, fill skipped. */
    extern int fg_transport_reducescatter(const void *, void *, size_t, int,
                                          int, int, int);
    extern int fg_tport_skip_fill;
    {
        int _tport_nr = comm ? ((struct fg_nccl_comm *)comm)->nrank
                             : (int)fg_cfg()->num_devices;
        int _tport_rk = comm ? ((struct fg_nccl_comm *)comm)->rank : 0;
        if (fg_transport_reducescatter(sendbuff, recvbuff, recvcount,
                                       datatype, op, _tport_nr, _tport_rk))
            fg_tport_skip_fill = 1;
    }
    /* recvcount is BY VALUE in real NCCL. It was declared const size_t* here, so
     * torch's integer count was dereferenced as a pointer -- a guaranteed
     * coredump on any FSDP/ZeRO run (seen: SIGSEGV inside this function). A
     * pointer/scalar mismatch in an ABI shim is worse than a missing function:
     * the linker accepts it silently because the CALLER decides the convention. */
    size_t rc = recvcount;
    fg_topo_t *t = fg_nccl_topo();
    if (t) {
        int nr = comm ? ((struct fg_nccl_comm *)comm)->nrank : (int)fg_cfg()->num_devices;
        int rk = comm ? ((struct fg_nccl_comm *)comm)->rank : 0;
        int bl = -1; char regime[32];
        double pred = fg_nccl_predict(t, "ring_reduce_scatter", rc * (size_t)nr, datatype, nr, &bl, regime, sizeof(regime));
        if (pred != FG_NCCL_REFUSED) fg_sleep_ns((long)(pred * 1e9));
        size_t bytes = rc * (size_t)nr * fg_dtype_size(datatype);
        fg_nccl_out_fill(recvbuff, rc * fg_dtype_size(datatype));  /* recvbuf is the shard */
        fg_nccl_trace("reducescatter", rk, nr, rc, fg_dtype_name(datatype), bytes, "ring_reduce_scatter", pred, bl, regime, -1.0, 0.0);
        return ncclSuccess;
    }
    fg_collective_out(recvbuff, rc, datatype, comm);
    return ncclSuccess;
}

ncclResult_t ncclAllToAll(const void *sendbuff, void *recvbuff, size_t count,
                          int datatype, ncclComm_t comm, void *stream)
{
    fg_cur_op = "alltoall";
    (void)sendbuff; (void)stream;
    fg_topo_t *t = fg_nccl_topo();
    if (t) {
        int nr = comm ? ((struct fg_nccl_comm *)comm)->nrank : (int)fg_cfg()->num_devices;
        int rk = comm ? ((struct fg_nccl_comm *)comm)->rank : 0;
        int bl = -1; char regime[32];
        /* gpu-sim-smt7: NCCL's ncclAllToAll `count` is the PER-PEER send count, so a
         * rank receives count*nr elements and the payload total is count*nr*elem.
         * This recorded and filled count*elem -- 1/nr of the buffer, the same
         * shard-as-total error as the reduce-scatter. No current workload uses
         * all-to-all (no MoE), so this is preventive; it is the last site of this
         * family found by auditing every collective's byte convention. */
        size_t bytes = count * (size_t)nr * fg_dtype_size(datatype);
        double pred = fg_nccl_predict(t, "ring_alltoall", count * (size_t)nr, datatype, nr, &bl, regime, sizeof(regime));
        if (pred != FG_NCCL_REFUSED) fg_sleep_ns((long)(pred * 1e9));
        fg_nccl_out_fill(recvbuff, bytes);
        fg_nccl_trace("alltoall", rk, nr, count, fg_dtype_name(datatype), bytes, "ring_alltoall", pred, bl, regime, -1.0, 0.0);
        return ncclSuccess;
    }
    fg_collective_out(recvbuff, count, datatype, comm);
    return ncclSuccess;
}

ncclResult_t ncclAllToAll_v2(const void *sendbuff, void *recvbuff, size_t count,
                             int datatype, ncclComm_t comm, void *stream)
{
    fg_cur_op = "alltoall";
    return ncclAllToAll(sendbuff, recvbuff, count, datatype, comm, stream);
}

/* ---- op / version helpers ------------------------------------------------ */

ncclResult_t ncclRedOpCreate(ncclComm_t comm, int op, void *func, int datatype)
{
    (void)comm; (void)func; (void)datatype;
    return (ncclResult_t)op;
}

ncclResult_t ncclRedOpDestroy(int op)
{
    (void)op;
    return ncclSuccess;
}

ncclResult_t ncclGetVersion(int *version)
{
    if (!version) return ncclErrorInvalidArgument;
    *version = 212000; /* fake NCCL version 2.12 */
    return ncclSuccess;
}

ncclResult_t ncclGetUniqueId(unsigned long long *commId)
{
    if (!commId) return ncclErrorInvalidArgument;
    *commId = fg_rng_next();
    return ncclSuccess;
}

ncclResult_t ncclSetThreadPerBlock(int thrPerBlock)
{
    (void)thrPerBlock;
    return ncclSuccess;
}

const char *ncclGetErrorString(ncclResult_t code)
{
    switch (code) {
    case ncclSuccess:              return "no error";
    case ncclErrorInvalidNumber:   return "invalid number";
    case ncclErrorInvalidArgument: return "invalid argument";
    default:                       return "unknown error";
    }
}

/* ==========================================================================
 * Torch-compatible ABI surface.
 *
 * torch's libtorch_cuda references 51 nccl* symbols; the interposer exported
 * 38. The missing ones included ncclCommInitRankConfig -- the entry point
 * ProcessGroupNCCL actually calls -- so torch fell through to the REAL NCCL
 * and died in ncclSocketInit with no transport. Everything below exists so a
 * torch distributed program can run against the simulated fabric.
 *
 * Signatures follow nvidia/nccl/include/nccl.h. ncclUniqueId is 128 bytes
 * passed BY VALUE; getting that wrong corrupts the call, so it is declared
 * explicitly here rather than reused from the 8-byte shim typedef.
 * ========================================================================== */

typedef struct { char internal[128]; } fg_nccl_unique_id;

/* Opaque to us: torch allocates and passes it, we never read it. */
typedef struct fg_nccl_config fg_nccl_config_t;

ncclResult_t ncclGetUniqueId2(fg_nccl_unique_id *uniqueId)
{
    if (!uniqueId) return ncclErrorInvalidArgument;
    /* DISTINCT PER GROUP, IDENTICAL ACROSS RANKS.
     *
     * A constant id made every subgroup share one identity, so torch's comm cache
     * aliased them: with pp2/world4, group [2,3] was NEVER InitRank'd -- its
     * traffic was silently attributed to another group's comm. Every multi-axis
     * configuration (DP groups, TP groups, PP pairs) was affected, not just PP.
     *
     * The id must be (a) the same on every rank of a group, since torch compares
     * it during rendezvous, and (b) different for each group. A per-process
     * counter gives both: every rank creates its groups in the same order, so the
     * k-th call agrees across ranks, while different groups get different ids.
     * The counter is mixed with the world size so a differently-sized run does
     * not reuse an id that a previous run left in a shared store. */
    static unsigned long long fg_id_seq = 0;
    unsigned long long seq = ++fg_id_seq;
    unsigned long long world = (unsigned long long)fg_nccl_world_from_env();
    unsigned char *b = (unsigned char *)uniqueId->internal;
    unsigned long long mix = (seq * 0x9e3779b97f4a7c15ULL) ^ (world << 32) ^ 0x5a5a5a5a5a5a5a5aULL;
    for (size_t i = 0; i < sizeof(uniqueId->internal); i++) {
        b[i] = (unsigned char)(mix >> ((i % 8) * 8));
        mix = mix * 6364136223846793005ULL + 1442695040888963407ULL;
    }
    return ncclSuccess;
}

ncclResult_t ncclCommInitRankConfig(ncclComm_t *comm, int nranks,
                                    fg_nccl_unique_id commId, int rank,
                                    fg_nccl_config_t *config)
{
    (void)commId; (void)config;
    return ncclCommInitRank(comm, nranks, rank, 0ULL);
}

ncclResult_t ncclCommUserRank(const ncclComm_t comm, int *rank)
{
    if (!rank) return ncclErrorInvalidArgument;
    *rank = comm ? ((struct fg_nccl_comm *)comm)->rank : fg_nccl_rank_from_env();
    return ncclSuccess;
}

ncclResult_t ncclCommGetUniqueId(const ncclComm_t comm, fg_nccl_unique_id *id)
{
    (void)comm;
    return ncclGetUniqueId2(id);
}

const char *ncclGetLastError(ncclComm_t comm)
{
    (void)comm;
    return "";
}

/* Torch's NCCL allocator routes through these two. */
ncclResult_t ncclMemAlloc(void **ptr, size_t size)
{
    if (!ptr) return ncclErrorInvalidArgument;
    *ptr = malloc(size ? size : 1);
    return *ptr ? ncclSuccess : ncclSystemError;
}

ncclResult_t ncclMemFree(void *ptr)
{
    free(ptr);
    return ncclSuccess;
}

ncclResult_t ncclGroupSimulateEnd(int result)
{
    (void)result;
    return ncclSuccess;
}

ncclResult_t ncclRedOpCreatePreMulSum(ncclRedOp_t *op, void *scalar,
                                      int datatype, int residence,
                                      ncclComm_t comm)
{
    (void)scalar; (void)datatype; (void)residence; (void)comm;
    if (op) *op = 0;
    return ncclSuccess;
}

/* Collective spellings torch may use that the interposer did not export. */
ncclResult_t ncclBcast(void *buff, size_t count, int datatype, int root,
                       ncclComm_t comm, void *stream)
{
    return ncclBroadcast(buff, buff, count, datatype, root, comm, stream);
}

ncclResult_t ncclAlltoAll(const void *sendbuff, void *recvbuff, size_t count,
                          int datatype, ncclComm_t comm, void *stream)
{
    return ncclAllToAll_v2(sendbuff, recvbuff, count, datatype, comm, stream);
}

/*
 * Benign stubs. These are newer NCCL extension calls (windows, device comms,
 * signals) that torch references but a plain DDP/FSDP run does not exercise.
 * They return success so the dynamic linker and any feature probe succeed;
 * none of them is load-bearing for simulated timing.
 */
#define FG_NCCL_STUB(name, ...) \
    ncclResult_t name(__VA_ARGS__) { return ncclSuccess; }

ncclResult_t ncclCommRegister(const ncclComm_t comm, void *buff, size_t size, void **handle)
{ (void)comm; (void)buff; (void)size; if (handle) *handle = buff; return ncclSuccess; }

ncclResult_t ncclCommDeregister(const ncclComm_t comm, void *handle)
{ (void)comm; (void)handle; return ncclSuccess; }

ncclResult_t ncclCommWindowRegister(ncclComm_t comm, void *buff, size_t size,
                                     void **win, int flags)
{ (void)comm; (void)buff; (void)size; (void)flags; if (win) *win = buff; return ncclSuccess; }

ncclResult_t ncclCommWindowDeregister(ncclComm_t comm, void *win)
{ (void)comm; (void)win; return ncclSuccess; }

ncclResult_t ncclDevCommCreate(ncclComm_t comm, const void *req, void *devComm)
{ (void)comm; (void)req; (void)devComm; return ncclSuccess; }

ncclResult_t ncclDevCommDestroy(ncclComm_t comm, const void *devComm)
{ (void)comm; (void)devComm; return ncclSuccess; }

ncclResult_t ncclCommSuspend(ncclComm_t comm)
{ (void)comm; return ncclSuccess; }

ncclResult_t ncclCommResume(ncclComm_t comm)
{ (void)comm; return ncclSuccess; }

ncclResult_t ncclCommRevoke(ncclComm_t comm)
{ (void)comm; return ncclSuccess; }

ncclResult_t ncclCommGrow(ncclComm_t comm, int nranks, int rank, ncclComm_t *newcomm)
{ (void)comm; (void)nranks; (void)rank; if (newcomm) *newcomm = comm; return ncclSuccess; }

ncclResult_t ncclCommShrink(ncclComm_t comm, int *exclude, int n, ncclComm_t *newcomm)
{ (void)exclude; (void)n; if (newcomm) *newcomm = comm; return ncclSuccess; }

ncclResult_t ncclCommMemStats(ncclComm_t comm, size_t *used, size_t *limit)
{ (void)comm; if (used) *used = 0; if (limit) *limit = 0; return ncclSuccess; }

ncclResult_t ncclSignal(int ctx, void *buf, int off, void *handle)
{ (void)ctx; (void)buf; (void)off; (void)handle; return ncclSuccess; }

ncclResult_t ncclWaitSignal(int n, void **handles)
{ (void)n; (void)handles; return ncclSuccess; }

ncclResult_t ncclPutSignal(void *buf, int off, int ctx, void *handle)
{ (void)buf; (void)off; (void)ctx; (void)handle; return ncclSuccess; }

ncclResult_t ncclGetPeerDevicePointer(ncclComm_t comm, int rank, void *ptr, size_t size)
{ (void)comm; (void)rank; (void)ptr; (void)size; return ncclSuccess; }

ncclResult_t ncclGetLsaMultimemDevicePointer(ncclComm_t comm, void *ptr, void *out)
{ (void)comm; (void)ptr; if (out) *(void **)out = ptr; return ncclSuccess; }

ncclResult_t ncclWinGetUserPtr(void *win, void **ptr)
{ if (ptr) *ptr = win; return ncclSuccess; }

ncclResult_t ncclGather(const void *sendbuff, void *recvbuff, size_t count,
                        int datatype, int root, ncclComm_t comm, void *stream)
{
    fg_cur_op = "gather";
    (void)sendbuff; (void)stream;
    /* gpu-sim-smt7 (completeness pass): only the ROOT holds the gathered buffer, and
     * it holds count*nr elements -- falling through to fg_collective_out() recorded
     * count*elem (a shard-as-total error) and filled that much of the root's buffer.
     * NOT exported (shim/exports_nccl.map exports only the nccl* wildcard for the
     * functions torch actually calls, and nothing calls this one), so it has no guard
     * test; fixed anyway so the trap cannot move into a caller later. */
    int nr = comm ? ((struct fg_nccl_comm *)comm)->nrank : 1;
    int rk = comm ? ((struct fg_nccl_comm *)comm)->rank : fg_nccl_rank_from_env();
    size_t total = fg_dtype_bytes(datatype, count * (size_t)nr);
    if (rk == root) {
        fg_simulate_memcpy(total);
        fg_nccl_out_fill(recvbuff, total);
    }
    fg_nccl_trace("gather", rk, nr, count, fg_dtype_name(datatype), total,
                  "ring_gather", FG_NCCL_REFUSED, -1, "unmodelled", -1.0, 0.0);
    return ncclSuccess;
}

/* Multi-device init in one process: the shape FAKEGPU models natively. */
ncclResult_t ncclCommInitAll(ncclComm_t *comm, int ndev, const int *devlist)
{
    if (!comm || ndev < 1) return ncclErrorInvalidArgument;
    for (int i = 0; i < ndev; i++) {
        (void)devlist;
        comm[i] = fg_nccl_fake_comm(ndev, i);
        if (!comm[i]) return ncclSystemError;
    }
    return ncclSuccess;
}
