/*
 * fakegpu_cudaforward.c — S2a: a libcuda FORWARDER that makes the launch path
 * observable (gpu-sim-ntf6).
 *
 * WHY: gpu-sim-i46j/ntf6 measured that NCCL launches through the DRIVER, and
 * that neither libfakegpu's cuLaunchKernel nor the fake driver saw a single call
 * (zero FG-KERNEL-SEEN, zero "fakecuda:" lines). libnccl has NO DT_NEEDED on
 * libcuda and no undefined cu* symbol: it dlopen()s libcuda.so.1 and binds the
 * driver through cuGetProcAddress. So the driver is the only place the launch
 * path can be instrumented, and it must be instrumented where NCCL looks.
 *
 * DESIGN: a libcuda.so.1 SHADOW (a directory earlier in LD_LIBRARY_PATH), not
 * LD_PRELOAD, because NCCL's dlsym on its own dlopen handle bypasses the global
 * scope that preloading only reorders. Behavior-carrying intercepts: exactly two,
 * cuModuleGetFunction (private name->handle table; a fake driver returned the
 * constant 0x5 for every function, so a handle could not carry identity) and
 * cuLaunchKernel/cuLaunchKernelEx (fg_kernel_exec, four-way contract). Every
 * OTHER launch variant is wrapped with a per-symbol counter plus a one-time
 * FG-KERNEL-VARIANT-SEEN line, then passed through untouched. A blind spot must
 * announce itself.
 *
 * THE CRUX: preloading alone would do NOTHING for NCCL. NCCL does not link the
 * launch symbols; it resolves them through cuGetProcAddress, and the real
 * driver's answer is the real pointer, bypassing the interposer. So
 * cuGetProcAddress (both the 4-argument v1 symbol and the 5-argument v2 symbol,
 * which is what <cuda.h> calls "cuGetProcAddress" in every CUDA >= 12 header) is
 * intercepted too: forward the query, then substitute our wrapper.
 *
 * VERSION DISCIPLINE (the ABI-mismatch shape, measured by
 * experiments/gpu-sim-ntf6/proc_probe.c on driver 615.78.08 / 13040): the
 * driver is allowed to answer with a DIFFERENT entry point per cudaVersion, and
 * it does -- at cudaVersion >= 13000, "cuLaunchHostFunc" resolves to the
 * 4-argument cuLaunchHostFunc_v2, not to the 3-argument symbol this wrapper
 * implements. A version whitelist alone would miss that (cuLaunchHostFunc is
 * "old"); so the gate is measured, not declared: substitute ONLY when the
 * pointer the driver returned is bit-identical to the entry point our wrapper
 * mirrors (dlsym of the same symbol, or of <symbol>_ptsz for a per-thread-stream
 * request). Anything else returns the REAL pointer untouched and is announced:
 *      FG-PROC-ADDRESS-DECLINED: <name> version=<v> reason=<reason>
 * A decline that announces itself is fine; a substitution that assumes ABI
 * compatibility is a random crash inside NCCL.
 *
 * FAIL CLOSED: if the real driver cannot be opened or a symbol we must call is
 * missing, every intercepted call names the symbol and its dlerror and returns
 * CUDA_ERROR_NOT_SUPPORTED. There is no silent-fake path here.
 */
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Deliberately NOT include/fakegpu.h: it pulls shim/cuda_runtime.h, whose CU
 * typedefs are the fake runtime's (void*) and collide with the real <cuda.h>
 * enums this file must speak. These four numbers mirror the header's contract
 * (gpu-sim-ntf6); tests/test_ntf6_kernel_exec.py asserts they still match. */
#define FG_KEXEC_EXECUTED   1
#define FG_KEXEC_NOT_OURS   0
#define FG_KEXEC_UNKNOWN  (-1)
#define FG_KEXEC_REFUSED  (-2)
/* NCCL does not pass kernelParams: enqueue.cc launches with the
 * CU_LAUNCH_PARAM_BUFFER "extra" form, so a name+params executor sees NULL
 * params on exactly the launches this bead exists for. The preferred entry
 * takes both; the params-only one is the fallback for an older fake runtime. */
typedef int (*fg_kexec_ex_fn)(const char *name, void **params, void **extra,
                             void *stream);
typedef int (*fg_kexec_fn)(const char *name, void **params);

/* ---- the real driver ----------------------------------------------------- *
 * Addressed by absolute path, never by the name "libcuda.so.1": under the
 * shadow install that name IS this library, and dlopen would hand back our own
 * object (every forwarded call would recurse). FG_CUDA_REAL_LIB overrides the
 * search for a host where the driver lives somewhere else. */
#define FG_REAL_LIB_ENV "FG_CUDA_REAL_LIB"
static const char *const g_real_candidates[] = {
    "/usr/lib/libcuda.so.1",
    "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    "/usr/lib64/libcuda.so.1",
    "/lib/x86_64-linux-gnu/libcuda.so.1",
    NULL
};
static void *g_real;
static int g_real_state;            /* 0 = untried, 1 = ok, -1 = failed */
static char g_fail[512];
static const char *g_real_path;
static int g_fail_lines;

static void real_open(void)
{
    const char *const *p;
    const char *env;

    if (g_real_state) return;
    env = getenv(FG_REAL_LIB_ENV);
    if (env && *env) {
        g_real = dlopen(env, RTLD_NOW | RTLD_LOCAL);
        if (g_real) g_real_path = env;
        else snprintf(g_fail, sizeof g_fail, "%s: %s", env, dlerror());
    }
    for (p = g_real_candidates; !g_real && p && *p; p++) {
        g_real = dlopen(*p, RTLD_NOW | RTLD_LOCAL);
        if (g_real) g_real_path = *p;
        else snprintf(g_fail, sizeof g_fail, "%s: %s", *p, dlerror());
    }
    if (!g_real) {
        g_real_state = -1;
        fprintf(stderr, "FG-CUDA-FORWARD-FAIL: cannot open the real driver "
                        "(tried %s and the configured paths): %s\n",
                FG_REAL_LIB_ENV, g_fail);
        return;
    }
    g_real_state = 1;
}

/* quiet = a probe for an optional symbol (e.g. <name>_ptsz); no FAIL line. */
static void *real_sym_quiet(const char *name)
{
    real_open();
    if (g_real_state != 1) return NULL;
    return dlsym(g_real, name);
}

static void *real_sym(const char *name)
{
    void *p = real_sym_quiet(name);
    if (!p && g_fail_lines++ < 64) {
        snprintf(g_fail, sizeof g_fail, "%s", dlerror() ? dlerror() : "not found");
        fprintf(stderr, "FG-CUDA-FORWARD-FAIL: missing symbol %s: %s\n",
                name, g_fail);
    }
    return p;
}

#define REAL_OR_FAIL(type, var, name, ret)                                    \
    type var = (type)real_sym(name);                                          \
    do { if (!var) return ret; } while (0)

/* ---- the kernel executor, resolved from the loaded fake runtime ---------- *
 * fg_kernel_exec owns the kernel-name table, the strict/default mode and (in
 * S3) the fake-pool writes. It must be the SAME instance libfakegpu.so exported,
 * not a private copy linked into this .so: a second copy would have its own
 * name census and its own pool registry, so a kernel this shim executed could
 * not be seen (or refused) by the library that allocated the buffer. Present
 * only where the simulation is running; a real-Driver consumer (the torch
 * matmul control) simply gets NOT_OURS, i.e. a transparent pass-through. */
static fg_kexec_ex_fn g_kexec_ex;
static fg_kexec_fn g_kexec;
static int g_kexec_state;           /* 0 = untried, 1 = ok, -1 = unavailable */

static int kexec_ready(void)
{
    void *h = NULL;
    const char *lib;

    if (g_kexec_state) return g_kexec_state > 0;
    lib = getenv("FG_KERNEL_EXEC_LIB");
    if (lib && *lib) h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    g_kexec_ex = h ? (fg_kexec_ex_fn)dlsym(h, "fg_kernel_exec_ex")
                   : (fg_kexec_ex_fn)dlsym(RTLD_DEFAULT, "fg_kernel_exec_ex");
    g_kexec = h ? (fg_kexec_fn)dlsym(h, "fg_kernel_exec")
                : (fg_kexec_fn)dlsym(RTLD_DEFAULT, "fg_kernel_exec");
    if (!g_kexec_ex && !g_kexec) {
        g_kexec_state = -1;
        fprintf(stderr, "FG-KERNEL-EXEC-UNAVAILABLE: fg_kernel_exec not found "
                        "(no fake runtime loaded; launches pass through)\n");
        return 0;
    }
    g_kexec_state = 1;
    return 1;
}

/* -3 = no executor in this process (as opposed to the executor's own codes). */
static int kexec_call(const char *name, void **params, void **extra,
                      void *stream)
{
    if (!kexec_ready()) return -3;
    if (g_kexec_ex) return g_kexec_ex(name, params, extra, stream);
    return g_kexec(name, params);
}

/* ---- the private name table ---------------------------------------------- *
 * Keyed by the REAL CUfunction value, because that is what the caller hands
 * back to us at launch time. Bounded on purpose: a diagnostic table, not a
 * registry. The name is copied (the caller's string need not outlive the
 * handle), and a handle the table has never seen is backfilled from the real
 * driver's cuFuncGetName -- NCCL may take a module path we do not intercept,
 * and a launch we cannot name is a launch that silently escapes the census. */
#define FG_NAMES_MAX 256
#define FG_NAME_LEN 96
static struct { CUfunction fn; char name[FG_NAME_LEN]; } g_names[FG_NAMES_MAX];
static int g_names_used;
#define FG_UNNAMED_MAX 16
static struct { CUfunction fn; } g_unnamed[FG_UNNAMED_MAX];
static int g_unnamed_used;
static unsigned long g_unnamed_launches;

static const char *name_of(CUfunction fn)
{
    int i;
    for (i = 0; i < g_names_used; i++)
        if (g_names[i].fn == fn) return g_names[i].name;
    return NULL;
}

static void remember(CUfunction fn, const char *name)
{
    size_t n;
    if (!name || g_names_used == FG_NAMES_MAX || name_of(fn)) return;
    g_names[g_names_used].fn = fn;
    n = strlen(name);
    if (n >= FG_NAME_LEN) n = FG_NAME_LEN - 1;
    memcpy(g_names[g_names_used].name, name, n);
    g_names[g_names_used].name[n] = '\0';
    g_names_used++;
}

/* NULL means "not ours / not nameable": the launch is passed through. The
 * announcement is once per handle, so a 20k-launch run stays readable. */
static const char *name_of_any(CUfunction fn)
{
    typedef CUresult (*pf_fnname)(const char **, CUfunction);
    pf_fnname getname;
    const char *name = name_of(fn);
    int i;

    if (name) return name;
    for (i = 0; i < g_unnamed_used; i++)
        if (g_unnamed[i].fn == fn) return NULL;
    getname = (pf_fnname)real_sym_quiet("cuFuncGetName");
    if (getname && getname(&name, fn) == CUDA_SUCCESS && name) {
        remember(fn, name);
        name = name_of(fn);
        if (name) return name;
    }
    if (g_unnamed_used < FG_UNNAMED_MAX) g_unnamed[g_unnamed_used++].fn = fn;
    fprintf(stderr, "FG-KERNEL-UNNAMED: handle=%p is not in the name table and "
                    "cuFuncGetName did not name it; launch passed through\n",
            (void *)fn);
    return NULL;
}

/* ---- launch dispatch ------------------------------------------------------ */
static unsigned long g_launch_total, g_launch_executed, g_launch_not_ours;
static unsigned long g_launch_unknown, g_launch_refused, g_launch_forwarded;
static unsigned long g_launch_unavailable;

/* Every distinct kernel name a launch carries, once. This is the enumeration:
 * the fake executor's own FG-KERNEL-SEEN only fires for names it already knows
 * the shape of (ncclDevKernel_*), so a launch it passes through under another
 * name would otherwise be invisible -- exactly the blind spot that made the
 * first two enumerations read "zero launches". */
#define FG_LAUNCH_NAMES_MAX 64
static struct { const char *name; unsigned long count; } g_launch_names[FG_LAUNCH_NAMES_MAX];
static int g_launch_names_used;

static void launch_name_seen(const char *name, const char *via)
{
    int i;
    for (i = 0; i < g_launch_names_used; i++)
        if (strcmp(g_launch_names[i].name, name) == 0) {
            g_launch_names[i].count++;
            return;
        }
    if (g_launch_names_used == FG_LAUNCH_NAMES_MAX) return;
    g_launch_names[g_launch_names_used].name = name;
    g_launch_names[g_launch_names_used].count = 1;
    g_launch_names_used++;
    fprintf(stderr, "FG-KERNEL-LAUNCH: %s via=%s\n", name, via);
}

/* 1 = handled by the fake executor, result is *out; 0 = forward to the real
 * driver (NOT_OURS, an unnamed handle, or no executor in this process). */
static int launch_decide(CUfunction f, void **params, void **extra,
                         void *stream, CUresult *out, const char *via)
{
    const char *name;
    int kx;

    g_launch_total++;
    if (!kexec_ready()) { g_launch_unavailable++; return 0; }
    name = name_of_any(f);
    if (!name) { g_unnamed_launches++; return 0; }
    launch_name_seen(name, via);
    kx = kexec_call(name, params, extra, stream);
    switch (kx) {
    case FG_KEXEC_EXECUTED: g_launch_executed++; *out = CUDA_SUCCESS; return 1;
    case FG_KEXEC_REFUSED:  g_launch_refused++;  *out = CUDA_ERROR_INVALID_VALUE; return 1;
    case FG_KEXEC_UNKNOWN:  g_launch_unknown++;  *out = CUDA_ERROR_NOT_FOUND; return 1;
    case FG_KEXEC_NOT_OURS:
    default:                g_launch_not_ours++; return 0;
    }
}

/* ---- wrapped-and-passed-through variants --------------------------------- */
#define FG_VARIANTS_MAX 16
static struct { const char *sym; unsigned long count; } g_variants[FG_VARIANTS_MAX];
static int g_variants_used;
static unsigned long g_unhandled;

static void variant_seen(const char *sym)
{
    int i;
    for (i = 0; i < g_variants_used; i++)
        if (strcmp(g_variants[i].sym, sym) == 0) { g_variants[i].count++; return; }
    if (g_variants_used == FG_VARIANTS_MAX) return;
    g_variants[g_variants_used].sym = sym;
    g_variants[g_variants_used].count = 1;
    g_variants_used++;
    fprintf(stderr, "FG-KERNEL-VARIANT-SEEN: %s (wrapped, see the census at exit)\n", sym);
}

/* ---- proc-address request census ----------------------------------------- *
 * NCCL's launch path is whatever it asks cuGetProcAddress for. Counting the
 * requests per name is evidence about that path, and the reason a decline is
 * visible instead of silent. */
#define FG_PROC_MAX 192
#define FG_PROC_NAME 64
struct fg_proc_row {
    char name[FG_PROC_NAME];
    unsigned long requests, substituted, declined;
    int last_decline_version, last_decline_reason;
    int printed_request;
};
static struct fg_proc_row g_proc[FG_PROC_MAX];
static int g_proc_used;
static unsigned long g_proc_total, g_proc_other;

static struct fg_proc_row *proc_row(const char *symbol)
{
    int i;
    if (!symbol || !*symbol) symbol = "(null)";
    for (i = 0; i < g_proc_used; i++)
        if (strcmp(g_proc[i].name, symbol) == 0) return &g_proc[i];
    if (g_proc_used == FG_PROC_MAX) { g_proc_other++; return NULL; }
    snprintf(g_proc[g_proc_used].name, FG_PROC_NAME, "%s", symbol);
    return &g_proc[g_proc_used++];
}

/* ---- the substitution that makes any of this observable ------------------ */
/* The real driver's prototypes, exactly as <cuda.h> declares them. A cast is
 * needed only because dlsym returns void*; none of these declarations changes a
 * signature (that is the point: a wrapper whose prototype drifted is a wrapper
 * that must decline, not one that casts). */
typedef CUresult (*pf_modulegetfn)(CUfunction *, CUmodule, const char *);
typedef CUresult (*pf_launch)(CUfunction, unsigned int, unsigned int, unsigned int,
                              unsigned int, unsigned int, unsigned int, unsigned int,
                              CUstream, void **, void **);
typedef CUresult (*pf_launch_ex)(const CUlaunchConfig *, CUfunction, void **, void **);
typedef CUresult (*pf_launch_coop)(CUfunction, unsigned int, unsigned int,
                                   unsigned int, unsigned int, unsigned int,
                                   unsigned int, unsigned int, CUstream, void **);
typedef CUresult (*pf_launch_coop_md)(CUDA_LAUNCH_PARAMS *, unsigned int,
                                      unsigned int);
typedef CUresult (*pf_launch_host)(CUstream, CUhostFn, void *);
/* The per-thread-default-stream siblings have the same ABI; separate typedefs
 * keep the substitution table honest about which one is being forwarded. */
typedef CUresult (*pf_launch_ptsz)(CUfunction, unsigned int, unsigned int,
                                   unsigned int, unsigned int, unsigned int,
                                   unsigned int, unsigned int, CUstream, void **,
                                   void **);
typedef CUresult (*pf_launch_ex_ptsz)(const CUlaunchConfig *, CUfunction,
                                      void **, void **);
typedef CUresult (*pf_launch_coop_ptsz)(CUfunction, unsigned int, unsigned int,
                                        unsigned int, unsigned int, unsigned int,
                                        unsigned int, unsigned int, CUstream,
                                        void **);
typedef CUresult (*pf_launch_host_ptsz)(CUstream, CUhostFn, void *);
/* The wrappers this file implements, forward-declared so the substitution table
 * can point at them. Definitions and the reason each exists are below. */
CUresult CUDAAPI cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name);
CUresult CUDAAPI cuLaunchKernel(CUfunction f, unsigned int gx, unsigned int gy,
                                unsigned int gz, unsigned int bx, unsigned int by,
                                unsigned int bz, unsigned int shmem, CUstream st,
                                void **kernelParams, void **extra);
CUresult CUDAAPI cuLaunchKernelEx(const CUlaunchConfig *cfg, CUfunction f,
                                  void **kernelParams, void **extra);
CUresult CUDAAPI cuLaunchCooperativeKernel(CUfunction f, unsigned int gx,
                                           unsigned int gy, unsigned int gz,
                                           unsigned int bx, unsigned int by,
                                           unsigned int bz, unsigned int shmem,
                                           CUstream st, void **kernelParams);
CUresult CUDAAPI cuLaunchHostFunc(CUstream st, CUhostFn fn, void *userData);
/* The header renames the unversioned name to the 5-argument v2 symbol for every
 * CUDA >= 12 compilation, so the 4-argument v1 form is declared by hand: it is
 * what an older caller (or an older static cudart) resolves. */
#undef cuGetProcAddress
extern CUresult CUDAAPI cuGetProcAddress(const char *symbol, void **pfn,
                                         int cudaVersion, cuuint64_t flags);
extern CUresult CUDAAPI cuGetProcAddress_v2(const char *symbol, void **pfn,
                                            int cudaVersion, cuuint64_t flags,
                                            CUdriverProcAddressQueryResult *symbolStatus);
/* Same ABI as their legacy siblings; only the stream mode differs. */
static CUresult CUDAAPI fg_launch_kernel_ptsz(CUfunction f, unsigned int gx,
                                              unsigned int gy, unsigned int gz,
                                              unsigned int bx, unsigned int by,
                                              unsigned int bz, unsigned int shmem,
                                              CUstream st, void **kernelParams,
                                              void **extra);
static CUresult CUDAAPI fg_launch_kernel_ex_ptsz(const CUlaunchConfig *cfg,
                                                 CUfunction f, void **kernelParams,
                                                 void **extra);
static CUresult CUDAAPI fg_launch_coop_ptsz(CUfunction f, unsigned int gx,
                                            unsigned int gy, unsigned int gz,
                                            unsigned int bx, unsigned int by,
                                            unsigned int bz, unsigned int shmem,
                                            CUstream st, void **kernelParams);
static CUresult CUDAAPI fg_launch_host_ptsz(CUstream st, CUhostFn fn, void *userData);

/* Each wrapped ASKED name, and the driver entry points this shim implements for
 * it. The substitution is by pointer IDENTITY against these references, so no
 * version table is consulted and no ABI is assumed: the driver says which entry
 * point a (name, version, flags) resolves to, and we hand out the wrapper that
 * mirrors THAT entry point -- or decline and hand back the real one.
 *
 * The cuGetProcAddress pair is why this is a list and not one pointer: at version
 * 11030 the driver answers with cuGetProcAddress (4 arguments), at 12000 with
 * cuGetProcAddress_v2 (5 arguments, the symbol <cuda.h> maps the name to).
 * Measured in the 2-rank arm: declining the 12000 answer left libcudart holding
 * the REAL v2 pointer, and every later query -- and therefore every launch --
 * escaped the census (FG-LAUNCH-CENSUS total=0 with NCCL fully initialised). */
/* ---- HtoD destination census (gpu-sim-ntf6 diagnostic) -------------------- *
 * WHY: NCCL publishes the device-side connection structures with an HtoD copy
 * during transport setup (src/transport.cc:252 copies each ncclConnInfo into the
 * device peer array). On the 2-rank arm those structures read as ALL ZERO at
 * launch time and never appear, so the question is which of two sentences is
 * true: NCCL never issued the copy (a target we have not found), or it did and
 * the bytes were lost on the way. Recording every destination answers it from
 * the run itself instead of from reasoning about the layout. */
typedef CUresult (CUDAAPI *pf_h2d_fn)(CUdeviceptr dst, const void *src, size_t n);
typedef CUresult (CUDAAPI *pf_h2d_async_fn)(CUdeviceptr dst, const void *src,
                                            size_t n, CUstream st);

#define FG_H2D_MAX 96
static struct { void *dst; size_t n; int async; } g_h2d[FG_H2D_MAX];
static int g_h2d_used;
static unsigned long g_h2d_total;

static void h2d_seen(void *dst, size_t n, int async)
{
    g_h2d_total++;
    if (g_h2d_used == FG_H2D_MAX) return;
    g_h2d[g_h2d_used].dst = dst;
    g_h2d[g_h2d_used].n = n;
    g_h2d[g_h2d_used].async = async;
    g_h2d_used++;
    fprintf(stderr, "FG-H2D-COPY: %s dst=%p bytes=%zu\n",
            async ? "async" : "sync", dst, n);
}

CUresult CUDAAPI cuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t n)
{
    pf_h2d_fn real = (pf_h2d_fn)real_sym_quiet("cuMemcpyHtoD_v2");
    h2d_seen((void *)(uintptr_t)dst, n, 0);
    return real ? real(dst, src, n) : CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemcpyHtoDAsync_v2(CUdeviceptr dst, const void *src, size_t n,
                                      CUstream st)
{
    pf_h2d_async_fn real = (pf_h2d_async_fn)real_sym_quiet("cuMemcpyHtoDAsync_v2");
    h2d_seen((void *)(uintptr_t)dst, n, 1);
    return real ? real(dst, src, n, st) : CUDA_ERROR_NOT_SUPPORTED;
}

/* ---- launch completion-status probe (gpu-sim-ntf6, PI 2026-12-11T12:13Z) -- *
 * WHY: on the old arm the NCCL collective kernel is FORWARDED to the real
 * driver (FG-LAUNCH-CENSUS forwarded=1) while the buffers it reads are
 * fake-runtime addresses.  The open question is whether that kernel RAN and
 * FAILED on those pointers -- a much stronger finding than 'the conns were
 * never populated' -- or ran and wrote somewhere we are not looking.  The
 * launch call itself returns success for an ASYNC fault, so ask the stream:
 * cuStreamSynchronize returns the deferred error.  The stream handle itself is
 * fake on this arm (the fake cudart allocated it), so a stream-sync rejection
 * is itself the answer: the launch never reached the GPU.  Both results are
 * printed, plus cuCtxSynchronize and cudaGetLastError for the context view.
 * Off by default (FGCUDA_LAUNCH_STATUS=1 enables it for the old-arm run):
 * synchronising every forwarded launch would serialise the matmul control,
 * which does not need it. */
typedef CUresult (CUDAAPI *pf_stream_sync_fn)(CUstream);
typedef CUresult (CUDAAPI *pf_ctx_sync_fn)(void);
typedef int (*pf_cuda_last_err_fn)(void);
static unsigned long g_status_checked, g_status_failed;

static const char *fg_status_name(CUresult r)
{
    switch ((int)r) {
    case 0:   return "CUDA_SUCCESS";
    case 1:   return "CUDA_ERROR_INVALID_VALUE";
    case 400: return "CUDA_ERROR_INVALID_HANDLE";
    case 700: return "CUDA_ERROR_ILLEGAL_ADDRESS";
    case 701: return "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES";
    case 719: return "CUDA_ERROR_LAUNCH_FAILED";
    default:  return "CUDA_ERROR_OTHER";
    }
}

static void launch_status_check(CUstream st, const char *via, CUresult launch_rc)
{
    pf_stream_sync_fn ssync;
    pf_ctx_sync_fn csync;
    pf_cuda_last_err_fn clast;
    CUresult src = CUDA_ERROR_NOT_SUPPORTED;
    CUresult crc = CUDA_ERROR_NOT_SUPPORTED;
    int cl = -1;

    if (!getenv("FGCUDA_LAUNCH_STATUS")) return;
    ssync = (pf_stream_sync_fn)real_sym_quiet("cuStreamSynchronize");
    csync = (pf_ctx_sync_fn)real_sym_quiet("cuCtxSynchronize");
    clast = (pf_cuda_last_err_fn)dlsym(RTLD_DEFAULT, "cudaGetLastError");
    if (ssync) src = ssync(st);
    if (csync) crc = csync();
    if (clast) cl = clast();
    g_status_checked++;
    if (launch_rc != CUDA_SUCCESS || src != CUDA_SUCCESS || crc != CUDA_SUCCESS)
        g_status_failed++;
    fprintf(stderr, "FG-KERNEL-STATUS: via=%s launch_rc=%d (%s) "
                    "stream_sync_rc=%d (%s) ctx_sync_rc=%d (%s) "
                    "cuda_last_error=%d\n",
            via, (int)launch_rc, fg_status_name(launch_rc),
            (int)src, fg_status_name(src), (int)crc, fg_status_name(crc), cl);
}

struct fg_wrap_variant { const char *ref; void *fn; };
struct fg_wrap {
    const char *name;
    struct fg_wrap_variant variants[4];
};

static const struct fg_wrap g_wraps[] = {
    { "cuModuleGetFunction", {
        { "cuModuleGetFunction", (void *)cuModuleGetFunction }, { NULL, NULL } } },
    { "cuLaunchKernel", {
        { "cuLaunchKernel", (void *)cuLaunchKernel },
        { "cuLaunchKernel_ptsz", (void *)fg_launch_kernel_ptsz },
        { NULL, NULL } } },
    { "cuLaunchKernelEx", {
        { "cuLaunchKernelEx", (void *)cuLaunchKernelEx },
        { "cuLaunchKernelEx_ptsz", (void *)fg_launch_kernel_ex_ptsz },
        { NULL, NULL } } },
    { "cuLaunchCooperativeKernel", {
        { "cuLaunchCooperativeKernel", (void *)cuLaunchCooperativeKernel },
        { "cuLaunchCooperativeKernel_ptsz", (void *)fg_launch_coop_ptsz },
        { NULL, NULL } } },
    { "cuLaunchHostFunc", {
        { "cuLaunchHostFunc", (void *)cuLaunchHostFunc },
        { "cuLaunchHostFunc_ptsz", (void *)fg_launch_host_ptsz },
        { NULL, NULL } } },
    /* Keeping this resolution inside the shim is what makes the census about the
     * consumer's real path instead of its first six calls. */
    { "cuMemcpyHtoD", {
        { "cuMemcpyHtoD_v2", (void *)cuMemcpyHtoD_v2 },
        { "cuMemcpyHtoD", (void *)cuMemcpyHtoD_v2 },
        { NULL, NULL } } },
    { "cuMemcpyHtoDAsync", {
        { "cuMemcpyHtoDAsync_v2", (void *)cuMemcpyHtoDAsync_v2 },
        { "cuMemcpyHtoDAsync", (void *)cuMemcpyHtoDAsync_v2 },
        { NULL, NULL } } },
    { "cuGetProcAddress", {
        { "cuGetProcAddress", (void *)cuGetProcAddress },
        { "cuGetProcAddress_v2", (void *)cuGetProcAddress_v2 },
        { NULL, NULL } } },
    { NULL, { { NULL, NULL } } }
};

static const struct fg_wrap *find_wrap(const char *symbol)
{
    const struct fg_wrap *w;
    for (w = g_wraps; w->name; w++)
        if (strcmp(w->name, symbol) == 0) return w;
    return NULL;
}

enum { FG_DECLINE_ABI = 0, FG_DECLINE_NO_REF = 1 };
static const char *const g_decline_reason[] = {
    "entry-point-differs", "reference-unavailable"
};

static void proc_decline(struct fg_proc_row *row, const char *symbol, int version,
                         int reason)
{
    if (!row) return;
    row->declined++;
    if (row->last_decline_version == version && row->last_decline_reason == reason)
        return;                        /* count every one, print the first */
    row->last_decline_version = version;
    row->last_decline_reason = reason;
    fprintf(stderr, "FG-PROC-ADDRESS-DECLINED: %s version=%d reason=%s\n",
            symbol, version, g_decline_reason[reason]);
}

/* Called after the real query has answered. Substitutes only when the driver's
 * answer IS one of the entry points this shim implements, and then only with the
 * wrapper that mirrors THAT entry point. */
static void proc_substitute(const char *symbol, void **pfn, int version,
                            cuuint64_t flags)
{
    const struct fg_wrap *w;
    struct fg_proc_row *row = proc_row(symbol);
    const struct fg_wrap_variant *v;
    int any_ref = 0;

    g_proc_total++;
    if (row) row->requests++;
    if (!symbol || !pfn || !*pfn) return;
    if (row && !row->printed_request) {
        row->printed_request = 1;
        fprintf(stderr, "FG-PROC-ADDRESS-REQUEST: %s version=%d flags=0x%llx "
                        "entry=%p\n", symbol, version,
                (unsigned long long)flags, *pfn);
    }
    w = find_wrap(symbol);
    if (!w) return;                    /* not ours: the real pointer is the answer */
    for (v = w->variants; v->ref; v++) {
        void *ref = real_sym_quiet(v->ref);
        if (!ref) continue;
        any_ref = 1;
        if (*pfn != ref) continue;
        *pfn = v->fn;
        row->substituted++;
        if (row->substituted == 1)
            fprintf(stderr, "FG-PROC-ADDRESS-SUBSTITUTED: %s version=%d "
                            "entry=%s\n", symbol, version, v->ref);
        return;
    }
    proc_decline(row, symbol, version,
                 any_ref ? FG_DECLINE_ABI : FG_DECLINE_NO_REF);
}

/* The two exported entry points; declared with the substitution table above so
 * the table can point at them. */
typedef CUresult (*pf_getproc_v1)(const char *, void **, int, cuuint64_t);
typedef CUresult (*pf_getproc_v2)(const char *, void **, int, cuuint64_t,
                                  CUdriverProcAddressQueryResult *);

CUresult CUDAAPI cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion,
                                  cuuint64_t flags)
{
    REAL_OR_FAIL(pf_getproc_v1, real, "cuGetProcAddress", CUDA_ERROR_NOT_SUPPORTED);
    CUresult r = real(symbol, pfn, cudaVersion, flags);
    if (r == CUDA_SUCCESS) proc_substitute(symbol, pfn, cudaVersion, flags);
    else {
        struct fg_proc_row *row = proc_row(symbol);
        g_proc_total++;
        if (row) row->requests++;
    }
    return r;
}

CUresult CUDAAPI cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion,
                                     cuuint64_t flags,
                                     CUdriverProcAddressQueryResult *symbolStatus)
{
    REAL_OR_FAIL(pf_getproc_v2, real, "cuGetProcAddress_v2", CUDA_ERROR_NOT_SUPPORTED);
    CUresult r = real(symbol, pfn, cudaVersion, flags, symbolStatus);
    if (r == CUDA_SUCCESS) proc_substitute(symbol, pfn, cudaVersion, flags);
    else {
        struct fg_proc_row *row = proc_row(symbol);
        g_proc_total++;
        if (row) row->requests++;
    }
    return r;
}

/* ---- the two behaviour-carrying intercepts ------------------------------- */

CUresult CUDAAPI cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod,
                                     const char *name)
{
    REAL_OR_FAIL(pf_modulegetfn, real, "cuModuleGetFunction",
                 CUDA_ERROR_NOT_SUPPORTED);
    CUresult r = real(hfunc, hmod, name);
    if (r == CUDA_SUCCESS && hfunc) remember(*hfunc, name);
    return r;
}

CUresult CUDAAPI cuLaunchKernel(CUfunction f, unsigned int gx, unsigned int gy,
                                unsigned int gz, unsigned int bx, unsigned int by,
                                unsigned int bz, unsigned int shmem, CUstream st,
                                void **kernelParams, void **extra)
{
    CUresult out;
    variant_seen("cuLaunchKernel");
    if (launch_decide(f, kernelParams, extra, st, &out, "cuLaunchKernel")) return out;
    REAL_OR_FAIL(pf_launch, real, "cuLaunchKernel", CUDA_ERROR_NOT_SUPPORTED);
    g_launch_forwarded++;
    {
        CUresult real_rc = real(f, gx, gy, gz, bx, by, bz, shmem, st, kernelParams,
                                extra);
        launch_status_check(st, "cuLaunchKernel", real_rc);
        return real_rc;
    }
}

static CUresult CUDAAPI fg_launch_kernel_ptsz(CUfunction f, unsigned int gx,
                                              unsigned int gy, unsigned int gz,
                                              unsigned int bx, unsigned int by,
                                              unsigned int bz, unsigned int shmem,
                                              CUstream st, void **kernelParams,
                                              void **extra)
{
    CUresult out;
    variant_seen("cuLaunchKernel_ptsz");
    if (launch_decide(f, kernelParams, extra, st, &out, "cuLaunchKernel_ptsz")) return out;
    REAL_OR_FAIL(pf_launch_ptsz, real, "cuLaunchKernel_ptsz",
                 CUDA_ERROR_NOT_SUPPORTED);
    g_launch_forwarded++;
    {
        CUresult real_rc = real(f, gx, gy, gz, bx, by, bz, shmem, st, kernelParams,
                                extra);
        launch_status_check(st, "cuLaunchKernel_ptsz", real_rc);
        return real_rc;
    }
}

CUresult CUDAAPI cuLaunchKernelEx(const CUlaunchConfig *cfg, CUfunction f,
                                  void **kernelParams, void **extra)
{
    CUresult out;
    variant_seen("cuLaunchKernelEx");
    if (launch_decide(f, kernelParams, extra, cfg ? cfg->hStream : NULL, &out,
                      "cuLaunchKernelEx")) return out;
    REAL_OR_FAIL(pf_launch_ex, real, "cuLaunchKernelEx", CUDA_ERROR_NOT_SUPPORTED);
    g_launch_forwarded++;
    {
        CUresult real_rc = real(cfg, f, kernelParams, extra);
        launch_status_check(cfg ? cfg->hStream : NULL, "cuLaunchKernelEx", real_rc);
        return real_rc;
    }
}

static CUresult CUDAAPI fg_launch_kernel_ex_ptsz(const CUlaunchConfig *cfg,
                                                 CUfunction f, void **kernelParams,
                                                 void **extra)
{
    CUresult out;
    variant_seen("cuLaunchKernelEx_ptsz");
    if (launch_decide(f, kernelParams, extra, cfg ? cfg->hStream : NULL, &out,
                      "cuLaunchKernelEx_ptsz")) return out;
    REAL_OR_FAIL(pf_launch_ex_ptsz, real, "cuLaunchKernelEx_ptsz",
                 CUDA_ERROR_NOT_SUPPORTED);
    g_launch_forwarded++;
    {
        CUresult real_rc = real(cfg, f, kernelParams, extra);
        launch_status_check(cfg ? cfg->hStream : NULL, "cuLaunchKernelEx_ptsz", real_rc);
        return real_rc;
    }
}

CUresult CUDAAPI cuLaunchCooperativeKernel(CUfunction f, unsigned int gx,
                                           unsigned int gy, unsigned int gz,
                                           unsigned int bx, unsigned int by,
                                           unsigned int bz, unsigned int shmem,
                                           CUstream st, void **kernelParams)
{
    REAL_OR_FAIL(pf_launch_coop, real, "cuLaunchCooperativeKernel",
                 CUDA_ERROR_NOT_SUPPORTED);
    variant_seen("cuLaunchCooperativeKernel");
    g_unhandled++;
    return real(f, gx, gy, gz, bx, by, bz, shmem, st, kernelParams);
}

static CUresult CUDAAPI fg_launch_coop_ptsz(CUfunction f, unsigned int gx,
                                            unsigned int gy, unsigned int gz,
                                            unsigned int bx, unsigned int by,
                                            unsigned int bz, unsigned int shmem,
                                            CUstream st, void **kernelParams)
{
    REAL_OR_FAIL(pf_launch_coop_ptsz, real, "cuLaunchCooperativeKernel_ptsz",
                 CUDA_ERROR_NOT_SUPPORTED);
    variant_seen("cuLaunchCooperativeKernel_ptsz");
    g_unhandled++;
    return real(f, gx, gy, gz, bx, by, bz, shmem, st, kernelParams);
}

/* Pass-through with a census line, per the S2a design: no hand-rolled launch
 * struct (cuda.h owns CUDA_LAUNCH_PARAMS), no substitution for it either -- a
 * deprecated multi-device launch is not a path this bead needs to see, and
 * announcing it is enough. */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
CUresult CUDAAPI cuLaunchCooperativeKernelMultiDevice(CUDA_LAUNCH_PARAMS *launchParamsList,
                                                      unsigned int numDevices,
                                                      unsigned int flags)
{
    REAL_OR_FAIL(pf_launch_coop_md, real, "cuLaunchCooperativeKernelMultiDevice",
                 CUDA_ERROR_NOT_SUPPORTED);
    variant_seen("cuLaunchCooperativeKernelMultiDevice");
    g_unhandled++;
    return real(launchParamsList, numDevices, flags);
}
#pragma GCC diagnostic pop

CUresult CUDAAPI cuLaunchHostFunc(CUstream st, CUhostFn fn, void *userData)
{
    REAL_OR_FAIL(pf_launch_host, real, "cuLaunchHostFunc", CUDA_ERROR_NOT_SUPPORTED);
    variant_seen("cuLaunchHostFunc");
    g_unhandled++;
    return real(st, fn, userData);
}

static CUresult CUDAAPI fg_launch_host_ptsz(CUstream st, CUhostFn fn, void *userData)
{
    REAL_OR_FAIL(pf_launch_host_ptsz, real, "cuLaunchHostFunc_ptsz",
                 CUDA_ERROR_NOT_SUPPORTED);
    variant_seen("cuLaunchHostFunc_ptsz");
    g_unhandled++;
    return real(st, fn, userData);
}

/* ---- the forwarding surface --------------------------------------------- *
 * A shadow of libcuda.so.1 must ANSWER a dlsym for every symbol a consumer
 * resolves directly. NCCL and libcudart both dlopen libcuda.so.1 and mostly
 * bind through cuGetProcAddress, but libcudart also dlsyms a driver table off
 * the handle and refuses to initialise when one entry is absent (measured:
 * experiments/gpu-sim-ntf6/dlsym_census.c, "undefined symbol:
 * cuDevicePrimaryCtxGetState", then 23, then 50 names as it got further).
 *
 * The surface is therefore GENERATED from the driver it forwards to, not
 * maintained by hand: scripts/gen_cudaforward_tramps.py emits one TRAMPOLINE
 * per exported cu* symbol (a tail jump through a per-symbol slot, so the
 * caller's ABI passes through untouched -- the driver answers cuMemAlloc with
 * the legacy 32-bit symbol while cuGetProcAddress("cuMemAlloc") answers with
 * cuMemAlloc_v2, and a fixed C prototype would be wrong for one of the two)
 * plus the hidden slot the constructor fills. A driver update that adds a
 * symbol is forwarded without touching this file; the runtime census prints
 * present=, missing= and the driver path, which is what a record quotes.
 *
 * Fail closed: a symbol whose slot cannot be resolved points at
 * fg_missing_symbol, which returns CUDA_ERROR_NOT_SUPPORTED, and the name is
 * printed once by the constructor. No silent fake. */
struct fg_forward { const char *name; void **slot; };
typedef CUresult (*pf_any)(void);
static CUresult fg_missing_symbol(void) { return CUDA_ERROR_NOT_SUPPORTED; }

#include "../build/fgcudaforward_table.h"

/* The names THIS file implements (not forwarded). They have no slot; the
 * presence check covers them so a driver that stopped exporting one is named
 * by the census instead of failing at the first call. */
static const char *const g_implemented_names[] = {
    "cuModuleGetFunction",
    "cuLaunchKernel",
    "cuLaunchKernelEx",
    "cuLaunchCooperativeKernel",
    "cuLaunchCooperativeKernelMultiDevice",
    "cuLaunchHostFunc",
    "cuGetProcAddress",
    "cuGetProcAddress_v2",
    NULL
};

__attribute__((constructor)) static void forward_census(void)
{
    const struct fg_forward *f;
    const char *const *n;
    int present = 0, missing = 0;

    real_open();
    for (f = g_generated_forward; f->name; f++) {
        void *p = real_sym_quiet(f->name);
        if (p) {
            present++;
            *f->slot = p;
        } else {
            missing++;
            *f->slot = (void *)fg_missing_symbol;
            fprintf(stderr, "FG-CUDA-FORWARD-SYMBOL-MISSING: %s (the real "
                            "driver does not export it; calls that need it "
                            "are refused, not faked)\n", f->name);
        }
    }
    for (n = g_implemented_names; *n; n++) {
        if (real_sym_quiet(*n)) present++;
        else {
            missing++;
            fprintf(stderr, "FG-CUDA-FORWARD-SYMBOL-MISSING: %s (implemented "
                            "here, but the real driver does not export it)\n", *n);
        }
    }
    fprintf(stderr, "FG-CUDA-FORWARD-SYMBOL-CENSUS: present=%d missing=%d "
                    "requested=%d forwarded=%d driver=%s\n", present, missing,
            present + missing,
            (int)(sizeof g_generated_forward / sizeof g_generated_forward[0]) - 1,
            g_real_path ? g_real_path : "(unavailable)");
}

/* ---- the census at exit -------------------------------------------------- */
__attribute__((destructor)) static void census_at_exit(void)
{
    int i;

    fprintf(stderr, "FG-PROC-ADDRESS-CENSUS: total_requests=%lu names=%d other=%lu\n",
            g_proc_total, g_proc_used, g_proc_other);
    for (i = 0; i < g_proc_used; i++)
        fprintf(stderr, "FG-PROC-ADDRESS-CENSUS: name=%s requests=%lu "
                        "substituted=%lu declined=%lu\n",
                g_proc[i].name, g_proc[i].requests, g_proc[i].substituted,
                g_proc[i].declined);
    fprintf(stderr, "FG-LAUNCH-CENSUS: total=%lu executed=%lu not_ours=%lu "
                    "unknown=%lu refused=%lu unnamed=%lu unavailable=%lu "
                    "forwarded=%lu\n",
            g_launch_total, g_launch_executed, g_launch_not_ours, g_launch_unknown,
            g_launch_refused, g_unnamed_launches, g_launch_unavailable,
            g_launch_forwarded);
    fprintf(stderr, "FG-KERNEL-NAME-CENSUS: remembered=%d unnamed_handles=%d\n",
            g_names_used, g_unnamed_used);
    for (i = 0; i < g_launch_names_used; i++)
        fprintf(stderr, "FG-KERNEL-LAUNCH-CENSUS: %s launches=%lu\n",
                g_launch_names[i].name, g_launch_names[i].count);
    for (i = 0; i < g_variants_used; i++)
        fprintf(stderr, "FG-KERNEL-VARIANT-CENSUS: %s=%lu\n",
                g_variants[i].sym, g_variants[i].count);
    fprintf(stderr, "FG-KERNEL-VARIANT-CENSUS: unhandled_launch_variants=%lu\n",
            g_unhandled);
    if (g_status_checked)
        fprintf(stderr, "FG-KERNEL-STATUS-CENSUS: checked=%lu failed=%lu\n",
                g_status_checked, g_status_failed);
    if (g_real_path)
        fprintf(stderr, "FG-H2D-CENSUS: copies=%lu recorded=%d\n",
            g_h2d_total, g_h2d_used);
    fprintf(stderr, "FG-CUDA-FORWARD-CENSUS: real_driver=%s calls=%lu\n",
                g_real_path, g_launch_total);
}
