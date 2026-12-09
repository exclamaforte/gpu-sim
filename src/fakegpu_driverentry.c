/*
 * fakegpu_driverentry.c — gpu-sim-smhb: the runtime's cudaGetDriverEntryPoint*
 * surface, forwarded to the fake driver, with the request log that DERIVES the
 * forwarding table.
 *
 * WHY THIS FILE EXISTS
 * --------------------
 * The bead's words were "fake-runtime cudaGetDriverEntryPoint* forwarding", and
 * 7q3w.6's note originally claimed NCCL loads its driver functions through the
 * RUNTIME's cudaGetDriverEntryPointByVersion().  The branch MEASURED that false
 * for the pinned wheel (NOTES.md "Mechanism correction"; 7q3w.6 NOTES.md:82):
 * libnccl v2.32.6 embeds a static cudart (no libcudart dependency; local
 * cudaGetDriverEntryPointByVersion/cudaMalloc symbols), and the runtime request
 * log carries only the arm's own asks while NCCL's ~30 driver asks arrive at
 * the fake DRIVER's cuGetProcAddress.  So this file is the APP-facing half of
 * the surface -- the arm, and any app built against the fake runtime, asks the
 * runtime for driver entry points -- and NCCL's own asks are answered by the
 * fake driver's init/proc-address surface (src/fakecuda.c), never by our
 * runtime.  The request log below is still what the bead's forwarding table is
 * built from, and the exports are what make the arm's asks arrive here at all.
 *
 * WHAT IT DOES
 * ------------
 *  1. It exports cudaGetDriverEntryPoint and cudaGetDriverEntryPointByVersion
 *     (the names NCCL asks the runtime for) and logs EVERY request by name,
 *     with the requested ABI version, who answered it and whether it was
 *     supported.  The forwarding table in the bead's artifact is built from
 *     that log, never typed from the docs.
 *  2. Symbols whose semantics are the RUNTIME's memory — the pool that
 *     allocated the buffer NCCL will register — are answered HERE.  The fake
 *     driver links its own copy of the pool (a different arena in the same
 *     process), so forwarding cuMemGetHandleForAddressRange would export
 *     nothing.  The self-answered set is recorded in the log as source=self.
 *  3. Every other symbol is forwarded to the fake driver DSO named by
 *     $FAKEGPU_DRIVER_DSO (default: libfakecuda.so).  That is where the init
 *     surface NCCL checks (cuDriverGetVersion, cuInit, device queries) lives.
 *  4. A symbol nobody can answer is reported with a NULL pointer and
 *     supported=0 — the honest answer, and exactly what the negative-control
 *     arm measures when the driver DSO is unavailable.
 *
 * The request log is one line per request, appended with a single write() so
 * the two NCCL ranks can share it without interleaving:
 *
 *   SMHB_REQ fn=<get|getver> symbol=<name> ver=<n> source=<self|driver|none> supported=<0|1>
 *
 * plus one SMHB_DRIVER line per process with the DSO path and whether it
 * loaded, and SMHB_INIT lines for the runtime-version calls NCCL makes
 * directly.  Set FAKEGPU_DRIVER_REQ_LOG to the file to append to; the lines
 * still go to stderr so a captured rank log carries them too.
 */
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ---- the pool that owns the memory (fakegpu_pool.c) ---------------------- */
int  fg_pool_dmabuf_fd(void *ptr, size_t len, int *out_fd, uint64_t *out_off);

/* ---- the runtime's own implementations (fakegpu_cuda.c) ------------------
 * Declared, not included: fakegpu_cuda.c is built against the shim's
 * cuda_runtime.h, whose CU* typedefs deliberately do not match the driver
 * ABI.  Only the ADDRESSES of these functions are used (the entry-point
 * table hands them to the driver ABI's callers); the driver ABI and the
 * runtime ABI agree at the register level for these pointer/int signatures. */
extern int cudaMalloc(void **devPtr, size_t size);
extern int cudaFree(void *devPtr);
extern int cudaMallocHost(void **ptr, size_t size);
extern int cudaMemcpyHtoD(void *dst, const void *src, size_t count);
extern int cudaMemcpyDtoH(void *dst, const void *src, size_t count);
extern int cudaMemcpyDtoD(void *dst, const void *src, size_t count);
extern int cudaMemsetD8(void *devPtr, unsigned char value, size_t count);

/* ---- request log --------------------------------------------------------- */
static int smhb_log_fd = -2;            /* -2 = not opened, -1 = disabled */

static void smhb_log_line(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void smhb_log_line(const char *fmt, ...)
{
    char buf[512];
    va_list ap;
    int n;
    va_start(ap, fmt);
    n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if (n > (int)sizeof(buf) - 2) n = (int)sizeof(buf) - 2;
    if (n > 0 && buf[n - 1] != '\n') { buf[n++] = '\n'; buf[n] = '\0'; }
    fwrite(buf, 1, (size_t)n, stderr);
    if (smhb_log_fd == -2) {
        const char *path = getenv("FAKEGPU_DRIVER_REQ_LOG");
        smhb_log_fd = -1;
        if (path && *path)
            smhb_log_fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    }
    if (smhb_log_fd >= 0) {
        ssize_t w = write(smhb_log_fd, buf, (size_t)n);
        (void)w;
    }
}

/* ---- the fake driver DSO ------------------------------------------------- */
typedef int (*smhb_gep_fn)(const char *, void **, unsigned long long, int *);
typedef int (*smhb_gep_ver_fn)(const char *, void **, unsigned int,
                               unsigned long long, int *);
typedef int (*smhb_drvver_fn)(int *);

static void  *smhb_dso;            /* NULL = untried, (void*)-1 = failed      */
static smhb_gep_fn     smhb_drv_gep;
static smhb_gep_ver_fn smhb_drv_gep_ver;
static smhb_drvver_fn  smhb_drv_drvver;

static int smhb_driver_open(void)
{
    const char *path;
    if (smhb_dso == (void *)-1) return 0;
    if (smhb_dso) return 1;
    path = getenv("FAKEGPU_DRIVER_DSO");
    if (!path || !*path) path = "libfakecuda.so";
    smhb_dso = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!smhb_dso) {
        smhb_log_line("SMHB_DRIVER dso=%s loaded=0 error=%s", path,
                      dlerror() ? dlerror() : "(unknown)");
        smhb_dso = (void *)-1;
        return 0;
    }
    smhb_drv_gep = (smhb_gep_fn)dlsym(smhb_dso, "cudaGetDriverEntryPoint");
    smhb_drv_gep_ver = (smhb_gep_ver_fn)dlsym(smhb_dso,
                                              "cudaGetDriverEntryPointByVersion");
    smhb_drv_drvver = (smhb_drvver_fn)dlsym(smhb_dso, "cuDriverGetVersion");
    smhb_log_line("SMHB_DRIVER dso=%s loaded=1 gep=%p gepver=%p drvver=%p",
                  path, (void *)smhb_drv_gep, (void *)smhb_drv_gep_ver,
                  (void *)smhb_drv_drvver);
    return 1;
}

/* ---- the runtime's cuMemGetHandleForAddressRange, at the driver ABI ------
 * This is the export 7q3w.6 built (fg_pool_dmabuf_fd: a dup of the arena's
 * memfd plus the file offset); it must be answered by the library that owns
 * the arena, i.e. this one. */
static int smhb_export_range(void *handle, unsigned long long dptr, size_t size,
                             int handleType, unsigned long long flags)
{
    if (!handle) return CUDA_ERROR_INVALID_VALUE;
    if (handleType == (int)CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD) {
        int fd = -1;
        uint64_t off = 0;
        if (fg_pool_dmabuf_fd((void *)(uintptr_t)dptr, size, &fd, &off) == 0) {
            *(int *)handle = fd;
            return CUDA_SUCCESS;
        }
        return CUDA_ERROR_INVALID_VALUE;
    }
    (void)flags;
    return CUDA_ERROR_INVALID_VALUE;
}

/* ---- the pool-owning symbols the runtime answers itself ------------------
 * Every entry here is a driver function whose RESULT depends on which arena
 * holds the address.  The runtime's cudaMalloc allocated it, so the runtime
 * must answer.  The names cover the versioned aliases NCCL may ask for; a
 * name that is not listed is forwarded (source=driver) and shows up in the
 * request log, which is how this list was derived. */
static void *smhb_self_symbol(const char *s)
{
    if (!s) return NULL;
    /* the export this bead exists for (7q3w.6's real-fd path) */
    if (!strcmp(s, "cuMemGetHandleForAddressRange"))
        return (void *)smhb_export_range;
    /* device memory: allocation and copies must stay in ONE arena */
    if (!strcmp(s, "cuMemAlloc") || !strcmp(s, "cuMemAlloc_v2"))
        return (void *)cudaMalloc;
    if (!strcmp(s, "cuMemFree") || !strcmp(s, "cuMemFree_v2"))
        return (void *)cudaFree;
    if (!strcmp(s, "cuMemAllocHost") || !strcmp(s, "cuMemAllocHost_v2"))
        return (void *)cudaMallocHost;
    if (!strcmp(s, "cuMemcpyHtoD") || !strcmp(s, "cuMemcpyHtoD_v2"))
        return (void *)cudaMemcpyHtoD;
    if (!strcmp(s, "cuMemcpyDtoH") || !strcmp(s, "cuMemcpyDtoH_v2"))
        return (void *)cudaMemcpyDtoH;
    if (!strcmp(s, "cuMemcpyDtoD") || !strcmp(s, "cuMemcpyDtoD_v2"))
        return (void *)cudaMemcpyDtoD;
    if (!strcmp(s, "cuMemsetD8") || !strcmp(s, "cuMemsetD8_v2"))
        return (void *)cudaMemsetD8;
    return NULL;
}

/* ---- the exported entry-point API --------------------------------------- */
static int smhb_answer(const char *fn, const char *symbol, unsigned int ver,
                       void **funcPtr, int *supported,
                       unsigned long long flags)
{
    void *self;
    int sup = 0;
    const char *source = "none";

    if (!funcPtr) return 1; /* CUDA_ERROR_INVALID_VALUE */
    *funcPtr = NULL;
    if (supported) *supported = 0;

    self = smhb_self_symbol(symbol);
    if (self) {
        *funcPtr = self;
        sup = 1;
        source = "self";
    } else if (smhb_driver_open()) {
        int drv_sup = 0;
        void *p = NULL;
        int rc = -1;
        if (smhb_drv_gep_ver && !strcmp(fn, "getver"))
            rc = smhb_drv_gep_ver(symbol, &p, ver, flags, &drv_sup);
        else if (smhb_drv_gep)
            rc = smhb_drv_gep(symbol, &p, flags, &drv_sup);
        if (rc == 0 && p) {
            *funcPtr = p;
            sup = 1;
            source = "driver";
        }
    }
    if (supported) *supported = sup;
    smhb_log_line("SMHB_REQ fn=%s symbol=%s ver=%u source=%s supported=%d",
                  fn, symbol ? symbol : "(null)", ver, source, sup);
    return 0;
}

int cudaGetDriverEntryPoint(const char *symbol, void **funcPtr,
                            unsigned long long flags, int *supported)
{
    return smhb_answer("get", symbol, 0u, funcPtr, supported, flags);
}

int cudaGetDriverEntryPointByVersion(const char *symbol, void **funcPtr,
                                     unsigned int cudaVersion,
                                     unsigned long long flags, int *supported)
{
    return smhb_answer("getver", symbol, cudaVersion, funcPtr, supported, flags);
}

/* ---- runtime init surface NCCL also asks for directly --------------------
 * NCCL dlsyms these two on the runtime; the real libcudart exports both and
 * libfakegpu.so did not.  When the driver DSO is loadable the driver version
 * is DERIVED from its cuDriverGetVersion; the 13040 constant is the model's
 * fallback (the same value the fake driver serves) and is logged as such. */
int cudaDriverGetVersion(int *driverVersion)
{
    if (!driverVersion) return 1;
    if (smhb_driver_open() && smhb_drv_drvver && smhb_drv_drvver(driverVersion) == 0) {
        smhb_log_line("SMHB_INIT cudaDriverGetVersion source=driver value=%d",
                      *driverVersion);
        return 0;
    }
    *driverVersion = 13040;
    smhb_log_line("SMHB_INIT cudaDriverGetVersion source=model value=%d",
                  *driverVersion);
    return 0;
}

int cudaRuntimeGetVersion(int *runtimeVersion)
{
    if (!runtimeVersion) return 1;
    *runtimeVersion = 13040;
    smhb_log_line("SMHB_INIT cudaRuntimeGetVersion source=model value=%d",
                  *runtimeVersion);
    return 0;
}
