/* gpu-sim-ntf6: is the intercepted launch STREAM-ordered, or device-flushed?
 *
 * The model semantic (docs/interposer-semantics.md) is: "an intercepted launch
 * is stream-synchronous with respect to prior work on ITS stream; overlap
 * between the intercepted launch and earlier async work is not modelled". That
 * is a claim about WHICH work the executor's read sees, and it is testable
 * without NCCL: the executor reads the launch's comm struct out of device
 * memory, so an async copy queued ahead of the launch on the same stream must
 * be visible, and one queued on a DIFFERENT stream must not be.
 *
 * The third case is what separates stream ordering from a device-wide flush:
 * if a different-stream read also saw the write (or blocked waiting for it),
 * the implementation would be flushing the whole device -- which would make a
 * deadlock look like correctness.
 *
 *   phase A  copy rank=7 on S1; read on S1            -> must see 7
 *   phase B  reset rank=5; big copy + rank=7 on S1    -> read on S2 must see 5,
 *            (both still pending behind ~hundreds of MB)   and must return fast
 *   phase C  synchronise S1; read on S1                -> must see 7
 *
 * Build/run (needs a real driver and a GPU; CPU-side control, no queue):
 *   cc -O2 -Wall -Wextra -o stream_order_probe stream_order_probe.c -ldl
 *   ./stream_order_probe ./libfakegpu.so
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef void *CUdeviceptr_t;
typedef int (*init_fn)(unsigned);
typedef int (*devget_fn)(int *, int);
typedef int (*ctxcreate_fn)(void **, unsigned, int);
typedef int (*malloc_fn)(CUdeviceptr_t *, unsigned long long);
typedef int (*free_fn)(CUdeviceptr_t);
typedef int (*copy_fn)(CUdeviceptr_t, const void *, unsigned long long, void *);
typedef int (*streamcreate_fn)(void **, unsigned);
typedef int (*streamsync_fn)(void *);
typedef int (*ctxsync_fn)(void);
typedef int (*exec_fn)(const char *, void **, void **, void *);
typedef int (*hostfunc_fn)(void *, void (*)(void *), void *);
#include <pthread.h>

/* Blocks stream S1 deterministically until the probe releases it. A big copy
 * would make "is it still pending?" a timing race; a host callback that spins on
 * a flag makes it a fact. The callback must not call CUDA APIs, and it does not. */
static volatile int g_gate_closed;
static volatile int g_gate_entered;

static void gate_callback(void *unused)
{
    (void)unused;
    g_gate_entered = 1;
    while (g_gate_closed) { }
}

/* Releases a closed gate after a delay, so the executor's bounded wait can be
 * measured from the outside: the launch on that stream cannot make progress
 * until this fires, which is exactly the "app hangs inside the interposer"
 * case the warning exists for. */
static void *release_gate_later(void *arg)
{
    struct timespec ts;
    long *secs = (long *)arg;

    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += *secs;
    pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t c = PTHREAD_COND_INITIALIZER;
    pthread_mutex_lock(&m);
    pthread_cond_timedwait(&c, &m, &ts);   /* just a sleeps-with-timeout */
    pthread_mutex_unlock(&m);
    g_gate_closed = 0;
    return NULL;
}


/* Verbatim the symbol the 2-rank arm hands to cuModuleGetFunction; a control
 * built on a name NCCL never produces would test the wrong string. */
static const char *KERNEL =
    "_Z32ncclDevKernel_AllReduce_f32_RING24ncclDevKernelArgsStorageILm4096EE";

static long ms_since(const struct timespec *t0)
{
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (t1.tv_sec - t0->tv_sec) * 1000 + (t1.tv_nsec - t0->tv_nsec) / 1000000;
}

/* Run one launch and return the rank the executor decoded from device memory
 * (it prints "rank=<n>" in its dump); -1 if it did not decode at all. */
static int decoded_rank(exec_fn fn, void **extra, void *stream, char *why, size_t whyn)
{
    char line[1024];
    FILE *tmp = tmpfile();
    int saved, fd, rank = -1;

    if (!tmp) { snprintf(why, whyn, "tmpfile failed"); return -1; }
    fflush(stderr);
    saved = dup(2);
    fd = fileno(tmp);
    dup2(fd, 2);
    (void)fn(KERNEL, NULL, extra, stream);
    fflush(stderr);
    dup2(saved, 2);
    close(saved);
    rewind(tmp);
    why[0] = '\0';
    while (fgets(line, sizeof line, tmp)) {
        char *p = strstr(line, "FG-KERNEL-ARGS:");
        char *r = p ? strstr(p, "rank=") : NULL;
        if (r) { if (sscanf(r, "rank=%d", &rank) != 1) rank = -1; }
        else if (strstr(line, "FG-KERNEL-")) {
            /* keep the executor's own reasons (NO-ARGS / BAD-LAYOUT / NO-XFER) */
            size_t used = strlen(why);
            line[strcspn(line, "\n")] = '\0';
            snprintf(why + used, whyn - used, "%s%s", used ? " | " : "", line);
        }
    }
    fclose(tmp);
    /* Append, never overwrite: the executor's warnings (SYNC-SLOW, NO-ARGS) are
     * the evidence, and an earlier version dropped them whenever a decode
     * succeeded -- which made a real warning look like silence. */
    {
        size_t used = strlen(why);
        snprintf(why + used, whyn - used, "%s%s", used ? " | " : "",
                 rank >= 0 ? "rank found" : "no decode line");
        if (rank >= 0) snprintf(why + strlen(why), whyn - strlen(why), " rank=%d", rank);
    }
    return rank;
}

int main(int argc, char **argv)
{
    const char *execlib = argc > 1 ? argv[1] : "./libfakegpu.so";
    void *drv, *lib;
    init_fn p_init;
    devget_fn p_devget;
    ctxcreate_fn p_ctx;
    malloc_fn p_malloc;
    free_fn p_free;
    copy_fn p_htod;
    streamcreate_fn p_streamcreate;
    streamsync_fn p_sync;
    ctxsync_fn p_ctxsync;
    copy_fn p_htod_sync;
    hostfunc_fn p_hostfunc;
    exec_fn p_exec;
    void *ctx = NULL, *s1 = NULL, *s2 = NULL;
    CUdeviceptr_t comm = 0, chans = 0, args = 0;
    unsigned char *args_h;
    struct timespec t0;
    char why[512];
    int rc = 0, rank, dev = 0;

    setvbuf(stdout, NULL, _IONBF, 0);   /* the driver can abort a probe; keep the log */
    drv = dlopen("/usr/lib/libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!drv) { printf("FAIL: dlopen driver: %s\n", dlerror()); return 2; }
    p_init = (init_fn)dlsym(drv, "cuInit");
    p_devget = (devget_fn)dlsym(drv, "cuDeviceGet");
    p_ctx = (ctxcreate_fn)dlsym(drv, "cuCtxCreate_v2");
    p_malloc = (malloc_fn)dlsym(drv, "cuMemAlloc_v2");
    p_free = (free_fn)dlsym(drv, "cuMemFree_v2");
    p_htod = (copy_fn)dlsym(drv, "cuMemcpyHtoDAsync_v2");
    p_streamcreate = (streamcreate_fn)dlsym(drv, "cuStreamCreate");
    p_sync = (streamsync_fn)dlsym(drv, "cuStreamSynchronize");
    p_ctxsync = (ctxsync_fn)dlsym(drv, "cuCtxSynchronize");
    p_htod_sync = (copy_fn)dlsym(drv, "cuMemcpyHtoD_v2");
    /* cuLaunchHostFunc changed signature at 11.8 (the v1 took a CUstream and a
     * CUhostFn); the _v2 symbol is the one this driver exports. */
    p_hostfunc = (hostfunc_fn)dlsym(drv, "cuLaunchHostFunc");
    if (!p_init || !p_ctx || !p_malloc || !p_htod || !p_streamcreate || !p_sync) {
        printf("FAIL: driver is missing an entry point this probe needs\n");
        return 2;
    }
    /* Dump on, so the decoded fields are observable; the executor reads this
     * per launch, so setting it here is early enough. */
    setenv("FAKEGPU_KERNELEXEC_DUMP", "1", 1);
    lib = dlopen(execlib, RTLD_NOW | RTLD_LOCAL);
    if (!lib) { printf("FAIL: dlopen %s: %s\n", execlib, dlerror()); return 2; }
    p_exec = (exec_fn)dlsym(lib, "fg_kernel_exec_ex");
    if (!p_exec) { printf("FAIL: libfakegpu.so has no fg_kernel_exec_ex\n"); return 2; }

    if (p_init(0) != 0 || p_devget(&dev, 0) != 0 || p_ctx(&ctx, 0, dev) != 0) {
        printf("FAIL: no usable CUDA context (driver=%p)\n", drv);
        return 2;
    }
    if (p_streamcreate(&s1, 0) != 0 || p_streamcreate(&s2, 0) != 0) {
        printf("FAIL: cuStreamCreate\n");
        return 2;
    }
    /* MAXCHANNELS=64 x sizeof(ncclDevChannel)=400: the executor walks every
     * channel in the mask, so a short block is an out-of-bounds read. */
    if (p_malloc(&comm, 256) != 0 || p_malloc(&chans, 64 * 400) != 0 ||
        p_malloc(&args, 4096) != 0) {
        printf("FAIL: cuMemAlloc\n");
        return 2;
    }
    /* comm: rank@0, nRanks@4, buffSizes@16, channels@56 (the measured offsets). */
    {
        unsigned char host[256];
        unsigned long long ch = (unsigned long long)chans, ar = (unsigned long long)args;
        int nranks = 8, rank0 = 5, b[3] = {524288, 4915200, 4194304};

        memset(host, 0, sizeof host);
        memcpy(host + 0, &rank0, sizeof rank0);   /* rank: phase B resets to 5 */
        (void)dev; (void)ar;
        memcpy(host + 4, &nranks, sizeof nranks); /* nRanks = 8 (rank 5 and 7 both valid) */
        memcpy(host + 16, b, sizeof b);
        memcpy(host + 56, &ch, sizeof ch);
        (void)p_htod;   /* synchronous variant is the driver's plain cuMemcpyHtoD */
        {
            copy_fn p_htod_sync = (copy_fn)dlsym(drv, "cuMemcpyHtoD_v2");
            if (!p_htod_sync || p_htod_sync(comm, host, sizeof host, NULL) != 0) {
                printf("FAIL: could not initialise the comm struct\n");
                return 2;
            }
            /* cuMemAlloc does not zero: a channels block full of allocator
             * leftovers makes the executor dereference garbage as a peers
             * pointer (the driver segfaults on a bad async DtoH source, it does
             * not return an error). Zero it explicitly. */
            memset(host, 0, sizeof host);
            {
                unsigned char zero[64 * 400];
                memset(zero, 0, sizeof zero);
                if (p_htod_sync(chans, zero, sizeof zero, NULL) != 0) {
                    printf("FAIL: could not zero the channel block\n");
                    return 2;
                }
            }
            memset(host, 0, sizeof host);
            {
                unsigned long long cm = (unsigned long long)comm;
                int mask = 1;
                memcpy(host + 0, &cm, sizeof cm);  /* ncclDevKernelArgs.comm */
                memcpy(host + 8, &mask, sizeof mask); /* channelMask = 1 */
            }
            if (p_htod_sync(args, host, sizeof host, NULL) != 0) {
                printf("FAIL: could not initialise the args block\n");
                return 2;
            }
        }
    }
    args_h = (unsigned char *)malloc(4096);
    memset(args_h, 0, 4096);
    {
        unsigned long long c = (unsigned long long)comm, mask = 1;
        memcpy(args_h + 0, &c, sizeof c);
        memcpy(args_h + 8, &mask, sizeof mask);
    }
    {
        /* The param BUFFER form: pointer to the args block, size, end. NCCL's
         * form, and the only one that carries a real launch's arguments. */
        size_t size = 4096;
        void *extra[5];

        extra[0] = (void *)1;              /* CU_LAUNCH_PARAM_BUFFER_POINTER */
        extra[1] = (void *)(size_t)(unsigned long long)args;
        extra[2] = (void *)2;              /* CU_LAUNCH_PARAM_BUFFER_SIZE */
        extra[3] = &size;
        extra[4] = (void *)0;              /* CU_LAUNCH_PARAM_END */
        (void)extra;

        /* ---- phase A: the read is ordered after its own stream's copy ---- */
        {
            int seven = 7;
            p_htod(comm, &seven, 4, s1);
            rank = decoded_rank(p_exec, extra, s1, why, sizeof why);
            printf("phaseA same-stream copy -> %s (want rank=7)\n", why);
            if (rank != 7) { printf("FAIL: a same-stream copy was not visible\n"); rc = 1; }
        }
        /* ---- phase B: another stream's pending copy is NOT flushed in ---- */
        {
            int five = 5, seven = 7;
            struct timespec tb;
            long elapsed;
            int spin = 0;

            if (!p_htod_sync || !p_hostfunc) {
                printf("FAIL: this driver lacks cuMemcpyHtoD_v2/cuLaunchHostFunc\n");
                return 2;
            }
            p_ctxsync();                            /* settle: comm rank=7 now */
            if (p_htod_sync(comm, &five, 4, NULL) != 0) {
                printf("FAIL: could not reset rank to 5\n");
                return 2;
            }
            /* S1: a host callback that will not return, then a copy queued
             * behind it. The copy is PENDING for as long as we say. */
            g_gate_closed = 1;
            g_gate_entered = 0;
            if (p_hostfunc(s1, gate_callback, NULL) != 0) {
                printf("FAIL: cuLaunchHostFunc on S1\n");
                return 2;
            }
            p_htod(comm, &seven, 4, s1);            /* queued behind the gate */
            while (!g_gate_entered && spin++ < 100000000) { }
            if (!g_gate_entered) {
                printf("FAIL: the S1 host callback never ran\n");
                return 2;
            }
            clock_gettime(CLOCK_MONOTONIC, &tb);
            rank = decoded_rank(p_exec, extra, s2, why, sizeof why);
            elapsed = ms_since(&tb);
            printf("phaseB other-stream PENDING copy -> %s in %ld ms (want rank=5)\n",
                   why, elapsed);
            if (rank != 5) {
                printf("FAIL: a DIFFERENT stream saw pending work -- that is a global "
                       "flush, not stream ordering\n");
                rc = 1;
            }
            if (elapsed > 100) {
                printf("FAIL: the other-stream read took %ld ms -- it waited for a "
                       "stream it does not own\n", elapsed);
                rc = 1;
            }
            g_gate_closed = 0;                      /* let S1 proceed */
            (void)p_sync(s1);
        }
        /* ---- phase D: a launch on a BLOCKED stream announces its wait ---- *
         * The sync has no timeout, so a stream that cannot progress would hang
         * the app inside the interposer and look like a NCCL deadlock. The
         * warning must appear, name the interposer, and the read must still
         * complete once the stream does. */
        {
            pthread_t tid;
            int seven = 7;
            long hold = 7;             /* seconds: > the 5 s warning threshold */
            struct timespec td;
            long waited;

            g_gate_closed = 1;
            g_gate_entered = 0;
            if (p_hostfunc(s1, gate_callback, NULL) != 0) {
                printf("FAIL: cuLaunchHostFunc for the blocked-stream phase\n");
                return 2;
            }
            p_htod(comm, &seven, 4, s1);   /* waits behind the gate */
            while (!g_gate_entered) { }
            if (pthread_create(&tid, NULL, release_gate_later, &hold) != 0) {
                printf("FAIL: could not start the gate releaser\n");
                return 2;
            }
            clock_gettime(CLOCK_MONOTONIC, &td);
            rank = decoded_rank(p_exec, extra, s1, why, sizeof why);
            waited = ms_since(&td);
            pthread_join(tid, NULL);
            printf("phaseD blocked-stream launch -> %s after %ld ms "
                   "(want the FG-KERNEL-SYNC-SLOW warning, ~%ld s)\n",
                   strstr(why, "FG-KERNEL-SYNC-SLOW") ? "WARNED" : "no warning",
                   waited, hold);
            printf("phaseD captured: %s\n", why[0] ? why : "(nothing)");
            if (!strstr(why, "FG-KERNEL-SYNC-SLOW")) {
                printf("FAIL: a launch that waited %ld ms on its stream said nothing; "
                       "a hang inside the interposer would look like NCCL\n", waited);
                rc = 1;
            }
            if (!strstr(why, "INTERPOSER")) {
                printf("FAIL: the warning does not say the INTERPOSER is waiting\n");
                rc = 1;
            }
            if (rank != 7) {
                printf("FAIL: the read did not complete correctly after the wait\n");
                rc = 1;
            }
            (void)p_sync(s1);
        }

        /* ---- phase C: the same read after the stream settles sees it ---- */
        {
            p_sync(s1);
            rank = decoded_rank(p_exec, extra, s1, why, sizeof why);
            printf("phaseC after sync -> %s (want rank=7)\n", why);
            if (rank != 7) { printf("FAIL: the stream's own copy never landed\n"); rc = 1; }
        }
    }
    (void)t0;
    free(args_h);
    p_free(args);
    p_free(chans);
    p_free(comm);
    if (p_ctxsync) p_ctxsync();
    printf("RESULT: %s\n", rc ? "FAIL" : "PASS (stream-scoped, not device-flushed)");
    return rc;
}
