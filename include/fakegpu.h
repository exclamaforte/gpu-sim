#ifndef FAKEGPU_INTERNAL_H
#define FAKEGPU_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "cuda_runtime.h"
#include "nccl.h"
#include "fakegpu_topology.h"

/*
 * Shared internal definitions for libfakegpu.so.
 * This header is NOT a public CUDA/NCCL API; it is only included by the
 * interposer's own source files. Public API shapes come from the shim headers.
 */

/* ---- config (populated once from env on first use) ----------------------- */

struct fg_config {
    int    num_devices;        /* FAKEGPU_NUM_DEVICES, default 1            */
    size_t device_mem_mb;      /* FAKEGPU_DEVICE_MEM_MB, default 256        */
    int    current_device;     /* last cudaSetDevice result                 */
    /* latencies (nanoseconds unless noted) */
    long   memcpy_latency_ns;   /* FAKEGPU_MEMCPY_LATENCY_US * 1000          */
    double kernel_latency_ms;   /* FAKEGPU_KERNEL_LATENCY_MS (ms, fractional) */
    double sync_latency_ms;     /* FAKEGPU_DEVICE_SYNC_LATENCY_MS (ms, fractional) */
    long   hostfunc_latency_us; /* FAKEGPU_HOST_FUNC_LATENCY_US              */
    double bandwidth_gbps;     /* FAKEGPU_BANDWIDTH_GBPS, 0 = fixed latency */
    uint64_t seed;              /* FAKEGPU_SEED, 0 = time based              */
    /* gpu-sim-urr: learned-cost-model attachment. The resolver maps a
     * launch to nanoseconds; NULL (the default: static zero-init, never
     * set from env) reproduces today's scalar path exactly, so CI stays
     * fast. It lives HERE, never in cudaDeviceProp (m64's sizeof guards
     * fail loudly on an insertion there). Deliberately NO problem_size:
     * cudaLaunchKernel has no such parameter, and grid*block does not
     * determine covered work for under/over-covered configs -- the
     * resolver derives it from its model artifact, keyed by kernel_name.
     * D_GPUSIM: the resolver CONSUMES predictions; it has no channel back
     * (takes inputs, returns ns; no out-params, no record access). */
    long (*cost_resolver)(const char *kernel_name,
                          int gridX, int gridY, int gridZ,
                          int blockX, int blockY, int blockZ,
                          unsigned int sharedMem);
};

void   fg_config_reload(void);          /* (re)read env into the config cache */
struct fg_config *fg_cfg(void);         /* accessor (lazy init) */
fg_topo_t *fg_topo(void);               /* topology accessor (may be NULL) */
/* ---- per-device cost resolver (gpu-sim-m3d.12) -------------------------- */
typedef long (*fg_cost_resolver_fn)(const char *kernel_name,
                                    int gridX, int gridY, int gridZ,
                                    int blockX, int blockY, int blockZ,
                                    unsigned int sharedMem);
fg_cost_resolver_fn fg_cost_resolver_for(int device_id);
void fg_set_cost_resolver_for(int device_id, fg_cost_resolver_fn resolver);

/* ---- random -------------------------------------------------------------- */

uint64_t fg_rng_next(void);             /* next 64-bit from thread-local xorshift */
void     fg_fill(void *buf, size_t nbytes);   /* write nbytes of random bytes */

/* ---- fake pointer pool --------------------------------------------------- */

void    fg_pool_init(void);             /* one-time: mmap pools for all devices */
void   *fg_pool_alloc(size_t size);     /* allocate from active device pool   */
int     fg_pool_is_fake(const void *p); /* non-zero if p is a fake device ptr */
/* gpu-sim-9hvm: the WHOLE range must be inside one fake pool.  A start-only
 * check misses a copy that begins in the pool and runs off its end. */
int     fg_pool_range_is_fake(const void *p, size_t len);

/* ---- opaque handle registry (streams/events/nccl comms) ------------------ */

typedef struct fg_handle { struct fg_handle *next; uint64_t id; void *ptr; } fg_handle_t;

fg_handle_t *fg_handle_make(int kind);  /* alloc a registry entry */
void         fg_handle_free(fg_handle_t *h);
void        *fg_handle_ptr(fg_handle_t *h);

#define FG_HANDLE_NAME 9  /* kernel symbol map: ptr = registrant key */
void         fg_handle_record_name(const void *key, const char *name);
const char  *fg_handle_find_name(const void *key);

/* ---- latency ------------------------------------------------------------- */

void fg_sleep_ns(long ns);              /* busy or nanosleep(0 => fast) */
void fg_simulate_memcpy(size_t bytes);  /* apply memcpy latency/bandwidth */
void fg_simulate_kernel(void);
/* gpu-sim-urr: launch-aware entry. name==NULL (or no resolver configured)
 * takes today's scalar path exactly. Resolver output flows ONLY into the
 * sleep below -- it has no channel back into any record (D_GPUSIM). */
void fg_simulate_kernel_resolved(const char *kernel_name,
                                 int gridX, int gridY, int gridZ,
                                 int blockX, int blockY, int blockZ,
                                 unsigned int sharedMem);

/* ---- kernel EXECUTION, not just timing (gpu-sim-ntf6) --------------------- *
 * Driver-API launches used to be anonymous: cuModuleGetFunction discarded the
 * name it was given and cuLaunchKernel passed NULL to the cost resolver, so no
 * kernel was ever executed and NCCL's collective kernels could not make the net
 * proxy advance (gpu-sim-i46j: post_send=0, bad=1048576). This is the dispatch
 * the captured name now reaches, keyed by the .so's BUILD STRING (not the pip
 * headers, which are a patch level behind -- keying on them would pass the drift
 * test while testing the wrong version).
 *
 * Return contract: EXECUTED (it ran the pinned semantics), NOT_OURS (caller keeps
 * today's timing-only behaviour), UNKNOWN (the name looks like one of NCCL's
 * collective kernels but is not in the pinned table: REFUSE loudly, never time it
 * silently -- a timed no-op produces a wrong answer that looks like a slow one),
 * REFUSED (the kernel's own parameters failed its preconditions). */
#define FG_KEXEC_EXECUTED   1
#define FG_KEXEC_NOT_OURS   0
#define FG_KEXEC_UNKNOWN  (-1)
#define FG_KEXEC_REFUSED  (-2)
int         fg_kernel_exec(const char *name, void **params);
/* The form a real NCCL reaches: it launches with the CU_LAUNCH_PARAM_BUFFER
 * "extra" list (src/enqueue/enqueue.cc:1963), so `params` is NULL and the
 * kernel's arguments live in the buffer `extra` names. Both are passed
 * through; fg_kernel_exec() is this call with extra == NULL. */
int         fg_kernel_exec_ex(const char *name, void **params, void **extra,
                              void *stream);
/* Enumeration, not judgement (the PI's warning: NCCL launches variant kernels,
 * so an incomplete table must be DISCOVERABLE, not fatal). Every ncclDevKernel_*
 * seen but not pinned is recorded once, printed as FG-KERNEL-SEEN, and TIMED --
 * today's behaviour -- unless FAKEGPU_KERNELEXEC_STRICT=1, which turns the
 * refusal on. The drift test runs strict; the exploration run does not. */
int         fg_kernel_exec_seen_count(void);
const char *fg_kernel_exec_seen(int index);
const char *fg_kernel_exec_version(void);      /* pinned build string of the .so */
const char *fg_kernel_exec_last_unknown(void); /* NULL, or the last refused name */
void fg_simulate_sync(void);
long fg_latency_active(void);

/* ---- module handle (runtime module == opaque fake handle) ----------------
   Stores a fake handle pointer in *out. Returns 0 (== cudaSuccess). */
int fg_module_load(void **out, const char *name);

/* ---- NCCL comm handle (internal to the NCCL interposer) ------------------ */
struct fg_nccl_comm { int nrank; int rank; };

#endif /* FAKEGPU_INTERNAL_H */
