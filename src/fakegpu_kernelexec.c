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

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Pinned to the shipped library's build string. KernelExecTest asserts this
 * matches what libnccl.so.2 reports, so a wheel bump fails the build's tests
 * instead of silently re-keying every entry. */
#define FG_NCCL_BUILD_STRING "NCCL version 2.32.6+cuda13.5"

/* NCCL's collective kernel symbols all carry this prefix (src/device/generate.py:
 * ncclDevKernel_<Coll>_<type>_<ALGO>_<PROTO>). Anything else is another
 * library's kernel and keeps today's timing-only behaviour. */
#define FG_NCCL_KERNEL_PREFIX "ncclDevKernel_"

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

static const struct fg_kernel_entry fg_kernels_pinned[] = {
    { "fg_probe_kernel", run_fg_probe_kernel },
    { NULL, NULL },
};

const char *fg_kernel_exec_version(void) { return FG_NCCL_BUILD_STRING; }
const char *fg_kernel_exec_last_unknown(void) { return g_last_unknown; }

int fg_kernel_exec(const char *name, void **params)
{
    const struct fg_kernel_entry *e;

    if (!name) return FG_KEXEC_NOT_OURS;
    for (e = fg_kernels_pinned; e->name; e++)
        if (strcmp(e->name, name) == 0)
            return e->run(params) == 0 ? FG_KEXEC_EXECUTED : FG_KEXEC_REFUSED;
    if (strncmp(name, FG_NCCL_KERNEL_PREFIX, strlen(FG_NCCL_KERNEL_PREFIX)) == 0) {
        seen_record(name);
        if (!strict_mode()) return FG_KEXEC_NOT_OURS; /* today's behaviour, but named */
        g_last_unknown = name;
        fprintf(stderr, "FG-KERNEL-UNKNOWN: %s is not in the pinned table for %s; "
                        "refusing to time it silently (a timed no-op answers wrong)\n",
                name, FG_NCCL_BUILD_STRING);
        return FG_KEXEC_UNKNOWN;
    }
    return FG_KEXEC_NOT_OURS;
}
