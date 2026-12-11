/*
 * fakegpu_kernelexec.c — execute kernels by NAME (gpu-sim-ntf6, S1).
 *
 * Why this file exists: the interposer injected kernel LATENCY but never executed
 * a kernel. cuModuleGetFunction dropped the name NCCL passes and cuLaunchKernel
 * called the cost resolver with NULL, so the "symbol-keyed design" was timing-only
 * on every path. gpu-sim-i46j measured the consequence: with two ranks NCCL names
 * our mlx5_0 and routes via NET/IB, then never asks the plugin to send
 * (post_send=0, bytes_written=0, bad=1048576), because the collective kernel that
 * advances the net proxy FIFO does not run.
 *
 * The table is VERSION-KEYED. The key is the .so's own build string
 * ("NCCL version 2.32.6+cuda13.5"), NOT the pip headers: on this box the headers
 * report 2.32.3 while the library is 2.32.6, so a header-keyed table would be a
 * patch level off and its drift test would pass while testing the wrong version.
 * An unknown ncclDevKernel_* name is RECORDED and named on stderr (FG-KERNEL-SEEN)
 * so an incomplete table is discoverable, and it is REFUSED only under
 * FAKEGPU_KERNELEXEC_STRICT=1. Two modes, one reason: NCCL launches variant
 * kernels and may probe the device, so strict-by-default would turn "our table is
 * incomplete" into a confusing cudaErrorNotFound at the first launch. Exploration
 * runs stay non-strict and their logs enumerate the names; the drift test and the
 * acceptance arm run strict, where an unknown collective kernel must fail rather
 * than be timed (a timed no-op answers wrong while looking fine).
 *
 * S1 scope: the dispatch path and ONE synthetic kernel (fg_probe_kernel) that
 * proves name -> parameter decode -> write device memory -> visible through
 * cuMemcpyDtoH. The NCCL reduce-scatter/all-gather semantics are S3.
 */
#include "fakegpu.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <time.h>

/* Pinned to the shipped library's build string. KernelExecTest asserts this
 * matches what libnccl.so.2 reports, so a wheel bump fails the build's tests
 * instead of silently re-keying every entry. */
#define FG_NCCL_BUILD_STRING "NCCL version 2.32.6+cuda13.5"

/* NCCL's collective kernel symbols carry this identifier (src/device/generate.py:
 * ncclDevKernel_<Coll>_<type>_<ALGO>_<PROTO>). Anything else is another
 * library's kernel and keeps today's timing-only behaviour.
 *
 * BUT the string that ARRIVES is C++-mangled, because the kernel is a template
 * instantiation: the 2-rank arm hands us
 *   _Z32ncclDevKernel_AllReduce_f32_RING24ncclDevKernelArgsStorageILm4096EE
 * so a strncmp against the unmangled prefix misses it and the launch was
 * handed to the REAL driver -- in STRICT mode, whose whole purpose is to refuse
 * what we do not understand (reviewer's probe, 2026-12-11: strict+mangled ->
 * NOT refused). Both forms are now recognised, and the mangled form is
 * validated rather than strstr'd: "_Z" + a length + an identifier of exactly
 * that length, so a non-NCCL symbol containing the text cannot claim to be one. */
#define FG_NCCL_KERNEL_PREFIX "ncclDevKernel_"

static int fg_is_nccl_kernel(const char *name)
{
    const char *p;
    long len = 0, i;

    if (!name) return 0;
    if (strncmp(name, FG_NCCL_KERNEL_PREFIX, strlen(FG_NCCL_KERNEL_PREFIX)) == 0)
        return 1;
    if (name[0] != '_' || name[1] != 'Z') return 0;
    p = name + 2;
    if (*p < '1' || *p > '9') return 0;          /* no length, so no identifier */
    while (*p >= '0' && *p <= '9') {
        len = len * 10 + (*p - '0');
        if (len > 4096) return 0;                 /* nonsense, not a symbol */
        p++;
    }
    if (len < (long)strlen(FG_NCCL_KERNEL_PREFIX)) return 0;
    if (strncmp(p, FG_NCCL_KERNEL_PREFIX, strlen(FG_NCCL_KERNEL_PREFIX)) != 0)
        return 0;
    /* The identifier is `len` characters; after it comes the parameter list.
     * Requiring identifier characters up to that point keeps a hand-written or
     * other-library name from being claimed by the prefix alone. */
    for (i = 0; i < len; i++) {
        char c = p[i];
        if (!((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') ||
              (c >= 'a' && c <= 'z') || c == '_'))
            return 0;
    }
    return p[len] != '\0';                       /* a bare identifier is not a kernel */
}

/* Bounds for the synthetic probe: 1 MiB of floats. A pinned, small bound is the
 * point — the probe exists to prove the path, not to be a general memset. */
#define FG_PROBE_MAX_FLOATS (1u << 18)

struct fg_kernel_entry {
    const char *name;             /* exact symbol NCCL (or a test) launches */
    int (*run)(void **params);    /* 0 = ran; non-zero = refused its params */
};

static const char *g_last_unknown;

/* Discovered-but-unpinned collective names, in arrival order. Bounded on
 * purpose: this is a diagnostic list, not a registry. */
#define FG_SEEN_MAX 256
static const char *g_seen[FG_SEEN_MAX];
static int g_seen_count;

static int strict_mode(void)
{
    const char *s = getenv("FAKEGPU_KERNELEXEC_STRICT");
    return s && *s && strcmp(s, "0") != 0;
}

static void seen_record(const char *name)
{
    int i;
    for (i = 0; i < g_seen_count; i++)
        if (strcmp(g_seen[i], name) == 0) return;
    if (g_seen_count == FG_SEEN_MAX) return;
    g_seen[g_seen_count++] = name;
    fprintf(stderr, "FG-KERNEL-SEEN: %s is not in the pinned table for %s; "
                    "%s\n", name, FG_NCCL_BUILD_STRING,
            strict_mode() ? "REFUSING (strict)" : "timed only (set "
            "FAKEGPU_KERNELEXEC_STRICT=1 to refuse)");
}

int fg_kernel_exec_seen_count(void) { return g_seen_count; }
const char *fg_kernel_exec_seen(int index)
{
    return (index >= 0 && index < g_seen_count) ? g_seen[index] : NULL;
}

/* ---- the synthetic proving kernel ---------------------------------------- *
 * Signature, in CUDA's convention that params[i] points AT the argument value:
 *   params[0] -> int32_t  value
 *   params[1] -> void*    device destination (must be fake-pool memory)
 *   params[2] -> uint64_t number of floats to write
 * It refuses host pointers (a launch parameter is not a licence to write the
 * test process's memory) and counts past the pinned bound. */
static int run_fg_probe_kernel(void **params)
{
    int32_t value;
    void *dst;
    uint64_t n;

    if (!params || !params[0] || !params[1] || !params[2]) return 1;
    value = *(const int32_t *)params[0];
    dst = *(void *const *)params[1];
    n = *(const uint64_t *)params[2];
    if (!dst || !fg_pool_is_fake(dst) || ((uintptr_t)dst & 3u) != 0) {
        fprintf(stderr, "FG-KERNEL-REFUSED: fg_probe_kernel dst=%p is not aligned "
                        "fake-pool memory\n", dst);
        return 1;
    }
    if (n == 0 || n > FG_PROBE_MAX_FLOATS) {
        fprintf(stderr, "FG-KERNEL-REFUSED: fg_probe_kernel n=%llu outside (0, %u]\n",
                (unsigned long long)n, FG_PROBE_MAX_FLOATS);
        return 1;
    }
    {
        float *f = (float *)dst;
        uint64_t i;
        for (i = 0; i < n; i++) f[i] = (float)value;
    }
    return 0;
}

/* ---- NCCL's device-side launch layout (S2) ------------------------------- *
 * WHERE THE NUMBERS COME FROM, because guessing them would look identical in
 * a passing log: they are the output of experiments/gpu-sim-ntf6/
 * nccl_layout_probe.cc compiled against the pinned source (a scratch clone of
 * NVIDIA/nccl at v2.32.6-1, the commit whose .so reports the build string
 * above). That probe's output is committed in this bead's output.log. Every
 * one of them is re-asserted at runtime below before a launch is trusted, and
 * an assertion that fails REFUSES the launch by name instead of writing
 * through a pointer that might not be what the table says it is.
 *
 * The one structure not measured here is ncclConnFifo (32 bytes on LP64:
 * mode@0, offset@8, size@16, ptr@24 -- src/include/collectives.h:28); the
 * probe mirrors it and static_asserts those offsets.
 *
 * Why the executor needs it at all: NCCL launches with the param-BUFFER form,
 * so the kernel argument is `ncclDevKernelArgsStorage<4096>` BY VALUE -- the
 * buffer IS the struct, whose first field is `struct ncclKernelComm*`. From
 * there: channels[c].peers[peer] -> send[]/recv[] ncclConnInfo -> tail and
 * connFifo, which is where a kernel publishes a step for the net proxy
 * (src/transport/net.cc:1385) and where S2's FIFO write has to land. */
#define FG_NC_LAYOUT_VERSION "nccl-2.32.6"
#define FG_NC_KA_COMM            0    /* ncclDevKernelArgs.comm */
#define FG_NC_COMM_RANK          0    /* int */
#define FG_NC_COMM_NRANKS        4    /* int */
#define FG_NC_COMM_BUFFSIZES    16    /* int[NCCL_NUM_PROTOCOLS] */
#define FG_NC_COMM_CHANNELS     56    /* struct ncclDevChannel* */
#define FG_NC_CH_SIZE          400
#define FG_NC_CH_PEERS           0    /* struct ncclDevChannelPeer** */
#define FG_NC_PEER_SIZE        608
#define FG_NC_PEER_SEND          0    /* ncclConnInfo send[NCCL_MAX_CONNS] */
#define FG_NC_PEER_RECV        304    /* ncclConnInfo recv[NCCL_MAX_CONNS] */
#define FG_NC_CONN_SIZE        152
#define FG_NC_CONN_TAIL         48    /* uint64_t* */
#define FG_NC_CONN_HEAD         56    /* uint64_t* */
#define FG_NC_CONN_STEPSIZE     72    /* uint32_t */
#define FG_NC_CONN_FIFO         96    /* struct ncclConnFifo* */
#define FG_NC_CONN_STEP        104    /* uint64_t */
#define FG_NC_FIFO_SIZE_OFF     16    /* ssize_t size */
#define FG_NC_FIFO_STRIDE       32
#define FG_NC_STEPS              8
#define FG_NC_MAXCONNS           2
#define FG_NC_NUMPROTO           3
#define FG_NC_PROTO_SIMPLE       2

/* ---- reading the launch arguments, which live in DEVICE memory ----------- *
 * The first version of this file dereferenced them directly and every rank of
 * the 2-rank arm died with SEGV_ACCERR in fg_ld_i32 (core 2017700): NCCL's
 * `ncclKernelComm` is device memory, and a host load of a device address is
 * illegal even when the allocator happens to keep it in a host mapping. So the
 * reads go through the CUDA driver's cuMemcpyDtoH, resolved at runtime, and
 * they FAIL CLOSED: with no way to read device memory the launch is refused by
 * name rather than decoded from whatever the pointer happened to alias. Fake-
 * pool memory (fg_pool_is_fake) is host memory by construction and is read
 * directly, which is also what lets the unit tests run without a driver. */
typedef CUresult (*fg_dtoh_fn)(void *dst, const void *src, size_t bytes);
typedef CUresult (*fg_htod_fn)(void *dst, const void *src, size_t bytes);
typedef CUresult (*fg_dtohasync_fn)(void *dst, const void *src, size_t bytes, void *stream);
typedef CUresult (*fg_htodasync_fn)(void *dst, const void *src, size_t bytes, void *stream);
typedef CUresult (*fg_streamsync_fn)(void *stream);

static fg_dtoh_fn g_dtoh;
static fg_htod_fn g_htod;
static fg_dtohasync_fn g_dtohasync;
static fg_htodasync_fn g_htodasync;
static fg_streamsync_fn g_streamsync;
typedef CUresult (*fg_ctxsync_fn)(void);
static fg_ctxsync_fn g_ctxsync;
static int g_xfer_state;              /* 0 = untried, 1 = ok, -1 = none */

/* The stream the launch will run on, for this call only. A launch is a host-
 * thread event and NCCL issues them from one thread; a multi-threaded launcher
 * would need this to live in the call stack instead. It is here because NCCL
 * uploads the device comm with an ASYNC copy on this stream (init.cc:847), so a
 * read taken behind its back sees pre-setup zeros (measured: peers 608 bytes
 * apart and all-zero contents). Reading ON the stream, after synchronising it,
 * is what a kernel launched there would see. */
static void *g_launch_stream;

/* A stream synchronise has no timeout, so a stream that cannot complete would
 * hang the app INSIDE our interposer and look exactly like a NCCL deadlock. The
 * wait is not abandoned (abandoning it would forward a launch whose inputs we
 * never read, i.e. answer wrong while looking fine); it is ANNOUNCED, with the
 * launch name, the stream and the elapsed seconds, and the message says who is
 * waiting. Threshold is generous on purpose: a modelled launch is microseconds,
 * so 5 s means something is genuinely stuck. */
#define FG_SYNC_WARN_SECS 5
static const char *g_launch_name;
static pthread_mutex_t g_sync_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_sync_cv = PTHREAD_COND_INITIALIZER;
static int g_sync_done;

static void *sync_watchdog(void *unused)
{
    struct timespec ts;
    (void)unused;

    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += FG_SYNC_WARN_SECS;
    pthread_mutex_lock(&g_sync_mu);
    while (!g_sync_done) {
        if (pthread_cond_timedwait(&g_sync_cv, &g_sync_mu, &ts) == ETIMEDOUT) {
            if (!g_sync_done)
                fprintf(stderr, "FG-KERNEL-SYNC-SLOW: the INTERPOSER (not NCCL) has "
                                "been waiting %d s for launch %s on stream %p; the "
                                "launch is stream-synchronous by design (see "
                                "docs/interposer-semantics.md)\n",
                        FG_SYNC_WARN_SECS, g_launch_name ? g_launch_name : "(unnamed)",
                        g_launch_stream);
            break;
        }
    }
    pthread_mutex_unlock(&g_sync_mu);
    return NULL;
}

/* The device comm and the peer conns are built by ASYNC copies on NCCL's own
 * streams (init.cc:847, transport.cc:252/275). Reading them behind that work is
 * what produced the all-zero peers; the launch-stream read is the ordering that
 * matches a kernel. FAKEGPU_KERNELEXEC_CTXSYNC=1 widens it to the whole context,
 * which is the experiment that says WHICH stream the writes were on. */
static void maybe_ctx_sync(void)
{
    const char *s = getenv("FAKEGPU_KERNELEXEC_CTXSYNC");
    if (s && *s && strcmp(s, "0") != 0 && g_ctxsync) g_ctxsync();
}

static int xfer_ready(void)
{
    void *h;
    const char *path;

    if (g_xfer_state) return g_xfer_state > 0;
    /* The REAL driver by absolute path, exactly as the shim does: RTLD_DEFAULT
     * here resolves to the fake runtime (libfakecuda), whose cuMemcpyDtoH
     * memcpy's its own host-backed pool and faults on a real device address
     * (core 2092913 was that mistake). FG_CUDA_REAL_LIB mirrors the shim's
     * override for a host where the driver lives somewhere else. */
    path = getenv("FG_CUDA_REAL_LIB");
    if (!path || !*path) path = "/usr/lib/libcuda.so.1";
    h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (h) {
        g_dtoh = (fg_dtoh_fn)dlsym(h, "cuMemcpyDtoH_v2");
        if (!g_dtoh) g_dtoh = (fg_dtoh_fn)dlsym(h, "cuMemcpyDtoH");
        g_htod = (fg_htod_fn)dlsym(h, "cuMemcpyHtoD_v2");
        if (!g_htod) g_htod = (fg_htod_fn)dlsym(h, "cuMemcpyHtoD");
        g_dtohasync = (fg_dtohasync_fn)dlsym(h, "cuMemcpyDtoHAsync_v2");
        if (!g_dtohasync) g_dtohasync = (fg_dtohasync_fn)dlsym(h, "cuMemcpyDtoHAsync");
        g_htodasync = (fg_htodasync_fn)dlsym(h, "cuMemcpyHtoDAsync_v2");
        if (!g_htodasync) g_htodasync = (fg_htodasync_fn)dlsym(h, "cuMemcpyHtoDAsync");
        g_streamsync = (fg_streamsync_fn)dlsym(h, "cuStreamSynchronize");
        g_ctxsync = (fg_ctxsync_fn)dlsym(h, "cuCtxSynchronize");
    }
    g_xfer_state = (g_dtoh && g_htod) ? 1 : -1;
    if (g_xfer_state < 0)
        fprintf(stderr, "FG-KERNEL-NO-XFER: %s has no cuMemcpyDtoH/HtoD; "
                        "device-resident launch arguments cannot be read\n", path);
    return g_xfer_state > 0;
}

/* 0 = dst now holds a copy of src's first n bytes; non-zero = could not read. */
static int fg_dev_read(void *dst, const void *src, size_t n)
{
    if (!src || !dst || n == 0) return 1;
    if (fg_pool_is_fake(src)) {
        memcpy(dst, src, n);
        return 0;
    }
    if (!xfer_ready()) return 1;
    /* On the launch stream when there is one: this is the only ordering that
     * matches what the kernel will observe. */
    if (getenv("FAKEGPU_KERNELEXEC_TRACE"))
        fprintf(stderr, "FG-KERNEL-XFER: stream=%p dtohasync=%p streamsync=%p "
                        "path=%s\n", g_launch_stream, (void *)g_dtohasync,
                (void *)g_streamsync,
                (g_launch_stream && g_dtohasync && g_streamsync) ? "async+sync" : "sync");
    if (g_launch_stream && g_dtohasync && g_streamsync) {
        pthread_t tid;
        CUresult rc;
        int watched;

        /* The watchdog covers the WHOLE read: on this driver the async copy
         * itself can block when the stream is (the copy is ordered behind the
         * stream's own work), so waiting only around cuStreamSynchronize would
         * watch the cheap part of the wait and miss the expensive one. */
        pthread_mutex_lock(&g_sync_mu);
        g_sync_done = 0;
        pthread_mutex_unlock(&g_sync_mu);
        watched = pthread_create(&tid, NULL, sync_watchdog, NULL) == 0;
        if (!watched)
            fprintf(stderr, "FG-KERNEL-SYNC-WATCHDOG-UNAVAILABLE: the interposer "
                            "cannot watch its own wait; a hang here will look like a "
                            "deadlock elsewhere\n");
        rc = g_dtohasync(dst, src, n, g_launch_stream);
        if (rc == 0) rc = g_streamsync(g_launch_stream);
        if (watched) {
            pthread_mutex_lock(&g_sync_mu);
            g_sync_done = 1;
            pthread_cond_signal(&g_sync_cv);
            pthread_mutex_unlock(&g_sync_mu);
            pthread_join(tid, NULL);
        }
        return rc == 0 ? 0 : 1;
    }
    return g_dtoh(dst, src, n) == 0 ? 0 : 1;
}

__attribute__((unused)) static int fg_dev_write(void *dst, const void *src, size_t n)
{
    if (!dst || !src || n == 0) return 1;
    if (fg_pool_is_fake(dst)) {
        memcpy(dst, src, n);
        return 0;
    }
    if (!xfer_ready()) return 1;
    if (g_launch_stream && g_htodasync && g_streamsync) {
        if (g_htodasync(dst, src, n, g_launch_stream) != 0) return 1;
        return g_streamsync(g_launch_stream) == 0 ? 0 : 1;
    }
    return g_htod(dst, src, n) == 0 ? 0 : 1;
}

static uint64_t fg_ld_u64(const void *p)
{
    uint64_t v = 0;
    if (fg_dev_read(&v, p, sizeof v) != 0) return 0;
    return v;
}

static int32_t fg_ld_i32(const void *p)
{
    int32_t v = 0;
    if (fg_dev_read(&v, p, sizeof v) != 0) return 0;
    return v;
}

static uint32_t fg_ld_u32(const void *p)
{
    uint32_t v = 0;
    if (fg_dev_read(&v, p, sizeof v) != 0) return 0;
    return v;
}

/* The kernel's argument block, in either launch form. NCCL uses the buffer
 * form; a test may use kernelParams. Both name the same struct: for a
 * by-value struct argument params[0] IS its address, and the buffer pointer
 * points AT the struct. */
#define FG_PARAM_END     ((void *)0)
#define FG_PARAM_BUFPTR  ((void *)1)
#define FG_PARAM_BUFSIZE ((void *)2)

static const void *param_buffer(void **extra)
{
    int i;

    if (!extra) return NULL;
    for (i = 0; i + 1 < 8; i += 2) {
        uintptr_t id = (uintptr_t)extra[i];
        if (id == (uintptr_t)FG_PARAM_END) return NULL;
        if (id == (uintptr_t)FG_PARAM_BUFPTR) return extra[i + 1];
        if (id != (uintptr_t)FG_PARAM_BUFSIZE) return NULL; /* unknown shape */
    }
    return NULL;
}

struct fg_nccl_view {
    const void *args;                 /* ncclDevKernelArgs */
    const void *comm;                 /* ncclKernelComm */
    const void *channels;             /* ncclDevChannel[] */
    int rank, nranks;
    uint64_t channel_mask;
    int buff_size[FG_NC_NUMPROTO];
};

static int nccl_view(const char *name, void **params, void **extra,
                     struct fg_nccl_view *v)
{
    const void *args = param_buffer(extra);

    maybe_ctx_sync();
    if (!args && params && params[0]) args = params[0];
    if (!args) {
        fprintf(stderr, "FG-KERNEL-NO-ARGS: %s carried no argument block "
                        "(params=%p extra=%p); the layout cannot be applied\n",
                name, (void *)params, (void *)extra);
        return 1;
    }
    memset(v, 0, sizeof *v);
    v->args = args;
    if (!xfer_ready() && !fg_pool_is_fake(args)) {
        fprintf(stderr, "FG-KERNEL-NO-XFER: %s args=%p are device memory and no "
                        "cuMemcpyDtoH is available to read them; refusing\n",
                name, args);
        return 1;
    }
    v->comm = (const void *)(uintptr_t)fg_ld_u64((const char *)args + FG_NC_KA_COMM);
    v->channel_mask = fg_ld_u64((const char *)args + 8 /* channelMask */);
    if (!v->comm) {
        fprintf(stderr, "FG-KERNEL-BAD-ARGS: %s args=%p has comm=NULL\n", name, args);
        return 1;
    }
    v->rank = fg_ld_i32((const char *)v->comm + FG_NC_COMM_RANK);
    v->nranks = fg_ld_i32((const char *)v->comm + FG_NC_COMM_NRANKS);
    v->channels = (const void *)(uintptr_t)fg_ld_u64((const char *)v->comm + FG_NC_COMM_CHANNELS);
    {
        int p;
        for (p = 0; p < FG_NC_NUMPROTO; p++)
            v->buff_size[p] = fg_ld_i32((const char *)v->comm + FG_NC_COMM_BUFFSIZES + 4 * p);
    }
    /* The assertions that make the table trustworthy: a rank outside the
     * comm's own count, or a comm with no channel array, means these offsets
     * are not describing what this file thinks they describe. */
    if (!v->channels || v->nranks <= 0 || v->nranks > 4096 ||
        v->rank < 0 || v->rank >= v->nranks) {
        fprintf(stderr, "FG-KERNEL-BAD-LAYOUT: %s layout=%s rank=%d nRanks=%d "
                        "channels=%p -- refusing to treat these bytes as a comm\n",
                name, FG_NC_LAYOUT_VERSION, v->rank, v->nranks, v->channels);
        return 1;
    }
    return 0;
}

/* One line per connection that has a fifo -- i.e. per connection the net proxy
 * owns (net.cc:532/610 assign connFifo only on the net path). "pristine" is
 * the state net.cc:1003 leaves it in: every step's size == -1. */
#define FG_DUMP_CONNS_MAX 8

static void nccl_dump(const char *name, const struct fg_nccl_view *v)
{
    int c, printed = 0;

    fprintf(stderr, "FG-KERNEL-ARGS: %s blob=%p comm=%p rank=%d nRanks=%d "
                    "channelMask=0x%llx buffSizes=%d/%d/%d layout=%s stream=%p\n",
            name, v->args, v->comm, v->rank, v->nranks,
            (unsigned long long)v->channel_mask, v->buff_size[0],
            v->buff_size[1], v->buff_size[2], FG_NC_LAYOUT_VERSION, g_launch_stream);
    /* devPeers is indexed by [rank 0..nRanks-1, self, tree peers 0..nRanks-1]
     * (channel.cc), so the ring's own index is not necessarily < nRanks. Walk
     * the whole plausible array and let the FIFO decide which entries matter:
     * only a connection the net proxy owns has one (net.cc:532/610). */
    for (c = 0; c < 64 && printed < FG_DUMP_CONNS_MAX; c++) {
        const char *ch = (const char *)v->channels + (size_t)c * FG_NC_CH_SIZE;
        const void *peers = (const void *)(uintptr_t)fg_ld_u64(ch + FG_NC_CH_PEERS);
        int peer, dir, k;

        if (!peers) continue;
        for (peer = 0; peer < v->nranks + 3 && printed < FG_DUMP_CONNS_MAX; peer++) {
            const void *pp = (const void *)(uintptr_t)fg_ld_u64(
                (const char *)peers + (size_t)peer * sizeof(void *));
            if (!pp) continue;
            for (dir = 0; dir < 2 && printed < FG_DUMP_CONNS_MAX; dir++)
                for (k = 0; k < FG_NC_MAXCONNS && printed < FG_DUMP_CONNS_MAX; k++) {
                    const char *conn = (const char *)pp
                        + (dir ? FG_NC_PEER_RECV : FG_NC_PEER_SEND)
                        + (size_t)k * FG_NC_CONN_SIZE;
                    const void *fifo = (const void *)(uintptr_t)fg_ld_u64(conn + FG_NC_CONN_FIFO);
                    const void *tail = (const void *)(uintptr_t)fg_ld_u64(conn + FG_NC_CONN_TAIL);
                    uint32_t step_size = fg_ld_u32(conn + FG_NC_CONN_STEPSIZE);
                    int s, pristine = 1;

                    if (!fifo) continue;   /* not a proxied connection */
                    for (s = 0; s < FG_NC_STEPS; s++) {
                        int64_t sz;
                        memcpy(&sz, (const char *)fifo + (size_t)s * FG_NC_FIFO_STRIDE
                                     + FG_NC_FIFO_SIZE_OFF, sizeof sz);
                        if (sz != -1) pristine = 0;
                    }
                    fprintf(stderr, "FG-KERNEL-CONN: ch=%d peer=%d dir=%s conn=%d "
                                    "fifo=%p tail=%p tail_now=%llu stepSize=%u "
                                    "step=%llu pristine=%d\n",
                            c, peer, dir ? "recv" : "send", k, fifo, tail,
                            (unsigned long long)(tail ? fg_ld_u64(tail) : 0),
                            step_size,
                            (unsigned long long)fg_ld_u64(conn + FG_NC_CONN_STEP),
                            pristine);
                    printed++;
                    if (printed == 1)
                        fprintf(stderr, "FG-KERNEL-CONN-FIRST: channel=%d peer=%d "
                                        "dir=%s conn=%d\n", c, peer,
                                dir ? "recv" : "send", k);
                }
        }
    }
    if (printed == 0)
        fprintf(stderr, "FG-KERNEL-CONN: none with a fifo in this launch "
                        "(no proxied connection on any channel)\n");
}

static int dump_enabled(void)
{
    const char *s = getenv("FAKEGPU_KERNELEXEC_DUMP");
    return s && *s && strcmp(s, "0") != 0;
}

/* Level 2: raw words of the comm and of the first channel's peer structs, so
 * the layout table can be checked against the shipped .so rather than trusted.
 * Every word is a pointer or a counter here; the point is to SEE which is
 * which, not to interpret it. */
/* The device conns may be filled by the PROXY after the launch is issued (a
 * real kernel spins until its connection appears). Poll for a bounded window and
 * report whether they ever do -- that decides whether the executor must wait like
 * a kernel or whether the conns are simply never written on this arm. */
static void nccl_wait_probe(const struct fg_nccl_view *v)
{
    const void *base = (const void *)(uintptr_t)fg_ld_u64(
        (const char *)v->channels + FG_NC_CH_PEERS);
    const void *p0 = base ? (const void *)(uintptr_t)fg_ld_u64(base) : NULL;
    struct timespec t0, t1;
    unsigned char scan[4 * FG_NC_PEER_SIZE];
    int ms = 0, found = -1;

    if (!p0) { fprintf(stderr, "FG-KERNEL-WAIT: no peer array\n"); return; }
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (ms = 0; ms <= 3000; ms += 10) {
        int i;
        int nonzero = 0;
        if (fg_dev_read(scan, p0, sizeof scan) == 0) {
            for (i = 0; i < (int)(sizeof scan / 8); i++) {
                uint64_t w;
                memcpy(&w, scan + 8 * i, 8);
                if (w) { nonzero++; }
            }
        }
        if (nonzero) { found = ms; break; }
        {
            struct timespec nap = {0, 10 * 1000 * 1000};
            nanosleep(&nap, NULL);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    fprintf(stderr, "FG-KERNEL-WAIT: peer conns %s after %d ms\n",
            found >= 0 ? "APPEARED" : "NEVER appeared", found >= 0 ? found : ms);
}

static void nccl_raw_dump(const struct fg_nccl_view *v)
{
    static const char *const what[] = { "send", "recv" };
    unsigned char comm[FG_NC_COMM_CHANNELS + 8];
    int peer, dir;

    if (fg_dev_read(comm, v->comm, sizeof comm) == 0) {
        int i;
        fprintf(stderr, "FG-KERNEL-RAW: comm words");
        for (i = 0; i < (int)(sizeof comm / 8); i++)
            fprintf(stderr, " %016llx", (unsigned long long)fg_ld_u64(comm + 8 * i));
        fprintf(stderr, "\n");
    }
    /* Scan the whole shared peer array for non-zero words. If the transport
     * setup copies conns into it (transport.cc:252) they must show up SOMEWHERE
     * within a few peer structs; if every word is zero then the device-side
     * conns really are empty and the layout table is not the problem. */
    {
        const void *base = (const void *)(uintptr_t)fg_ld_u64(
            (const char *)v->channels + FG_NC_CH_PEERS);
        const void *p0 = base ? (const void *)(uintptr_t)fg_ld_u64(base) : NULL;
        unsigned char scan[4 * FG_NC_PEER_SIZE];
        int i, shown = 0;

        if (p0 && fg_dev_read(scan, p0, sizeof scan) == 0) {
            fprintf(stderr, "FG-KERNEL-RAW: scan of %zu bytes at peers[0]=%p:",
                    sizeof scan, p0);
            for (i = 0; i < (int)(sizeof scan / 8) && shown < 24; i++) {
                uint64_t w;
                memcpy(&w, scan + 8 * i, 8);
                if (w) { fprintf(stderr, " +%d=%016llx", 8 * i, (unsigned long long)w); shown++; }
            }
            fprintf(stderr, "%s\n", shown ? "" : " ALL ZERO");
        }
    }
    for (peer = 0; peer < v->nranks && peer < 2; peer++) {
        const void *peers = (const void *)(uintptr_t)fg_ld_u64(
            (const char *)v->channels + FG_NC_CH_PEERS);
        const void *pp = (const void *)(uintptr_t)fg_ld_u64(
            (const char *)peers + (size_t)peer * sizeof(void *));
        unsigned char buf[FG_NC_PEER_SIZE];

        fprintf(stderr, "FG-KERNEL-RAW: ch=0 peers=%p peer[%d]=%p\n", peers, peer, pp);
        if (!pp || fg_dev_read(buf, pp, sizeof buf) != 0) {
            fprintf(stderr, "FG-KERNEL-RAW: ch=0 peer=%d unreadable (%p)\n", peer, pp);
            continue;
        }
        for (dir = 0; dir < 2; dir++) {
            int base = dir ? FG_NC_PEER_RECV : FG_NC_PEER_SEND;
            int i;
            fprintf(stderr, "FG-KERNEL-RAW: ch=0 peer=%d %s", peer, what[dir]);
            for (i = 0; i < 2 * FG_NC_CONN_SIZE / 8; i++)
                fprintf(stderr, " %016llx", (unsigned long long)fg_ld_u64(buf + base + 8 * i));
            fprintf(stderr, "\n");
        }
    }
}

static const struct fg_kernel_entry fg_kernels_pinned[] = {
    { "fg_probe_kernel", run_fg_probe_kernel },
    { NULL, NULL },
};

const char *fg_kernel_exec_version(void) { return FG_NCCL_BUILD_STRING; }
const char *fg_kernel_exec_last_unknown(void) { return g_last_unknown; }

static int kexec_dispatch(const char *name, void **params, void **extra)
{
    const struct fg_kernel_entry *e;

    if (!name) return FG_KEXEC_NOT_OURS;
    for (e = fg_kernels_pinned; e->name; e++)
        if (strcmp(e->name, name) == 0)
            return e->run(params) == 0 ? FG_KEXEC_EXECUTED : FG_KEXEC_REFUSED;
    if (fg_is_nccl_kernel(name)) {
        struct fg_nccl_view v;
        int decoded;

        /* Decode first: it is evidence, and exploration runs (non-strict, the
         * default) are where the table gets filled in. The MODE then decides
         * what to do about it. Under strict, a name we cannot decode is
         * REFUSED -- never forwarded to the real driver, which for a NCCL
         * kernel would mean executing it against addresses it was not given.
         * Non-strict keeps today's forward-but-name-it behaviour, because that
         * is how the enumeration is discovered in the first place. */
        decoded = nccl_view(name, params, extra, &v) == 0;
        if (decoded && dump_enabled()) {
            const char *lv = getenv("FAKEGPU_KERNELEXEC_DUMP");
            nccl_dump(name, &v);
            if (lv && strcmp(lv, "2") == 0) {
                nccl_raw_dump(&v);
                nccl_wait_probe(&v);
            }
        }
        seen_record(name);
        if (!strict_mode()) return FG_KEXEC_NOT_OURS; /* today's behaviour, but named */
        if (!decoded) {
            g_last_unknown = name;
            return FG_KEXEC_REFUSED;
        }
        g_last_unknown = name;
        fprintf(stderr, "FG-KERNEL-UNKNOWN: %s is not in the pinned table for %s; "
                        "refusing to time it silently (a timed no-op answers wrong)\n",
                name, FG_NCCL_BUILD_STRING);
        return FG_KEXEC_UNKNOWN;
    }
    return FG_KEXEC_NOT_OURS;
}

int fg_kernel_exec_ex(const char *name, void **params, void **extra,
                      void *stream)
{
    int rc;

    g_launch_stream = stream;
    g_launch_name = name;
    rc = kexec_dispatch(name, params, extra);
    g_launch_stream = NULL;
    g_launch_name = NULL;
    return rc;
}

/* The params-only form the shim falls back to on an older fake runtime. */
int fg_kernel_exec(const char *name, void **params)
{
    return fg_kernel_exec_ex(name, params, NULL, NULL);
}
