#define _GNU_SOURCE
#include "fakegpu_topology.h"

/* minimal declarations to avoid cuda_runtime.h conflict */
struct fg_config { int num_devices; int current_device; };
struct fg_config *fg_cfg(void);
void *fg_pool_alloc(size_t size);
int fg_pool_dmabuf_fd(void *ptr, size_t len, int *out_fd, uint64_t *out_off);
void fg_fill(void *dst, size_t n);
void fg_sleep_ns(long ns);

#include "cuda.h"

#include <dlfcn.h>
#include <link.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


/* ---- synthetic cudart export table (diagnostic) --------------------------
 * Static cudart resolves driver entry points through the table returned by
 * cuGetExportTable, not through dlsym. We cannot see the table's layout, so
 * each slot gets a tiny trampoline that stashes its SLOT INDEX in r10 and
 * jumps to fc_tbl_dispatch, which logs (slot, args) and returns a chosen
 * value. That turns the opaque ABI into something we can map slot -> name
 * empirically, without ever loading the real driver at run time.
 */
#include <sys/mman.h>

static long fc_tbl_calls[8192];

long fc_tbl_dispatch(long a1, long a2, long a3, long a4, long a5) {
    long idx;
    __asm__ volatile("mov %%r10, %0" : "=r"(idx));
    if (idx >= 0 && idx < 8192) fc_tbl_calls[idx]++;
    fprintf(stderr, "fakecuda: table slot %ld args=(%ld,%ld,%ld,%ld,%ld)\n",
            idx, a1, a2, a3, a4, a5);
    return 0;
}

static void *fc_export_table(void) {
    static void *tbl[8192];
    static int init = 0;
    if (!init) {
        size_t codelen = 8192 * 11;
        unsigned char *code = mmap(NULL, (codelen + 4095) & ~(size_t)4095,
                                   PROT_READ | PROT_WRITE | PROT_EXEC,
                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (code == MAP_FAILED) {
            for (int i = 0; i < 8192; i++) tbl[i] = (void *)0; /* will crash: no exec mem */
        } else {
            for (int i = 0; i < 8192; i++) {
                unsigned char *p = code + (size_t)i * 11;
                p[0] = 0x41; p[1] = 0xba;                 /* mov $imm32, %r10d */
                p[2] = (unsigned char)(i & 0xff);
                p[3] = (unsigned char)((i >> 8) & 0xff);
                p[4] = (unsigned char)((i >> 16) & 0xff);
                p[5] = (unsigned char)((i >> 24) & 0xff);
                p[6] = 0xe9;                              /* jmp rel32 */
                long rel = (long)((unsigned char *)&fc_tbl_dispatch - (p + 11));
                p[7] = (unsigned char)(rel & 0xff);
                p[8] = (unsigned char)((rel >> 8) & 0xff);
                p[9] = (unsigned char)((rel >> 16) & 0xff);
                p[10] = (unsigned char)((rel >> 24) & 0xff);
                tbl[i] = p;
            }
        }
        init = 1;
    }
    return tbl;
}


/* ---- option (a): real driver ONLY for the cuGetExportTable handshake -------
 * 3-alt-iii: the handle is opened with the REAL dlopen (dlvsym on RTLD_NEXT),
 * never through our interposed dlopen, so the interception does not recurse
 * into itself. Nothing else in the shim forwards to the real driver.
 *
 * The path is ABSOLUTE on purpose (smhb): opening "libcuda.so.1" by name
 * resolves through LD_LIBRARY_PATH, and in an arm whose fakecuda dir maps
 * libcuda.so.1 -> libfakecuda.so that name is THIS library -- the "real"
 * handle was the fake, so cuGetExportTable called itself and the process died
 * in stack overflow (measured: 130k uuid lines, rank rc=139).
 */
static void *fc_real_cuda_handle(void) {
    static void *h = NULL;
    static int tried = 0;
    if (!tried) {
        tried = 1;
        void *(*rdlopen)(const char *, int) = dlvsym(RTLD_NEXT, "dlopen", "GLIBC_2.2.5");
        void *(*rdlmopen)(Lmid_t, const char *, int) = dlvsym(RTLD_NEXT, "dlmopen", "GLIBC_2.3.4");
        const char *p = getenv("GPUSIM_REAL_CUDA_PATH");
        if (!p || !*p) p = "/usr/lib/libcuda.so.1";
        /* A NEW NAMESPACE, not the global one (smhb): the real driver's export
         * table is a set of function pointers that call the driver internally
         * by name, and in the global scope those names bind to THIS fake
         * driver -- the real tables then see fake devices and cudart reports
         * CUDA_ERROR_INITIALIZATION_ERROR (measured with a real libcudart).
         * A private namespace keeps the real driver's internal calls inside
         * itself.  GPUSIM_REAL_CUDA_NAMESPACE=0 falls back for comparison. */
        const char *ns = getenv("GPUSIM_REAL_CUDA_NAMESPACE");
        if (rdlmopen && (!ns || strcmp(ns, "0") != 0)) h = rdlmopen(LM_ID_NEWLM, p, RTLD_NOW | RTLD_LOCAL);
        else if (rdlopen) h = rdlopen(p, RTLD_NOW | RTLD_LOCAL);
        fprintf(stderr, "fakecuda: AUDIT real-driver-handle path=%s open=%s (dlmopen=%s)\n",
                p, h ? "OK" : "FAILED", (rdlmopen && (!ns || strcmp(ns, "0") != 0)) ? "new-namespace" : "global");
    }
    return h;
}

/* Names whose implementation must be the REAL driver's.  cudart validates the
 * device and context identities it receives against the real driver's export
 * tables, so a model-owned CUdevice (an integer ordinal) makes those tables
 * fail (measured: "initialization error" (3) with 2 model devices, "integrity
 * checks failed" (103) with 1).  Delegating the identity/init/context surface
 * keeps cudart's world self-consistent while the POOL still owns memory. */
static const char *const fc_delegate_names[] = {
    "cuInit", "cuDeviceGet", "cuDeviceGetCount", "cuDeviceGetName", "cuDeviceGetUuid",
    "cuDeviceTotalMem", "cuDeviceTotalMem_v2", "cuDeviceGetPCIBusId",
    "cuDevicePrimaryCtxRetain", "cuDevicePrimaryCtxRelease", "cuDevicePrimaryCtxGetState",
    "cuDevicePrimaryCtxSetFlags", "cuDevicePrimaryCtxReset",
    "cuCtxCreate", "cuCtxCreate_v2", "cuCtxDestroy", "cuCtxDestroy_v2",
    "cuCtxGetCurrent", "cuCtxSetCurrent", "cuCtxGetDevice", "cuCtxGetApiVersion",
    "cuCtxPushCurrent", "cuCtxPushCurrent_v2", "cuCtxPopCurrent", "cuCtxPopCurrent_v2",
    "cuCtxSynchronize", "cuCtxSynchronize_v2",
    NULL
};

static void *fc_real_sym(const char *symbol) {
    void *h = fc_real_cuda_handle();
    if (!h || !symbol) return NULL;
    void *(*rdsym)(void *, const char *) = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    if (!rdsym) return NULL;
    void *f = rdsym(h, symbol);
    if (!f) {                      /* drivers export the _v2 names for many */
        size_t n = strlen(symbol);
        if (n < 3 || strcmp(symbol + n - 3, "_v2") != 0) {
            char v2[256];
            snprintf(v2, sizeof v2, "%s_v2", symbol);
            f = rdsym(h, v2);
        }
    }
    return f;
}

static void *fc_delegate(const char *symbol) {
    if (!symbol) return NULL;
    for (int i = 0; fc_delegate_names[i]; i++)
        if (!strcmp(symbol, fc_delegate_names[i])) return fc_real_sym(symbol);
    return NULL;
}

static int fc_real_export_table(const void *uuid, const void **out) {
    void *h = fc_real_cuda_handle();
    if (!h) return 0;
    void *(*rdsym)(void *, const char *) = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    if (!rdsym) return 0;
    CUresult (*realGetExportTable)(const void **, const CUuuid *) =
        (CUresult (*)(const void **, const CUuuid *))rdsym(h, "cuGetExportTable");
    if (realGetExportTable) {
        /* The table's functions are the REAL driver's, and they fail with
         * CUDA_ERROR_INITIALIZATION_ERROR unless the real driver was cuInit'ed
         * -- but cudart resolves cuInit BY NAME through this fake driver, so
         * the real driver never sees it (measured: cudawrap.cc:370 "Cuda
         * failure 'initialization error'" right after the last table).
         * Initialise the real driver lazily, once, before serving a table. */
        static int real_inited = 0;
        if (!real_inited) {
            real_inited = 1;
            CUresult (*realInit)(unsigned int) =
                (CUresult (*)(unsigned int))rdsym(h, "cuInit");
            CUresult ir = realInit ? realInit(0) : CUDA_ERROR_NOT_FOUND;
            fprintf(stderr, "fakecuda: AUDIT real-driver cuInit rc=%d\n", (int)ir);
        }
    }
    if (!realGetExportTable) {
        fprintf(stderr, "fakecuda: AUDIT real cuGetExportTable not resolvable\n");
        return 0;
    }
    CUresult r = realGetExportTable(out, (const CUuuid *)uuid);
    fprintf(stderr, "fakecuda: AUDIT export-table served-by=REAL-DRIVER rc=%d table=%p uuid=%.8s\n",
            (int)r, out ? *out : NULL, (const char *)uuid);
    return (r == CUDA_SUCCESS) ? 1 : 0;
}

CUresult cuGetExportTable(const void **ppExportTable, const CUuuid *pExportTableId) {
    if (pExportTableId) {
        const unsigned char *b = (const unsigned char *)pExportTableId;
        fprintf(stderr, "fakecuda: cuGetExportTable uuid=%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x\n",
                b[0],b[1],b[2],b[3],b[4],b[5],b[6],b[7],b[8],b[9],b[10],b[11],b[12],b[13],b[14],b[15]);
    }
    /* Option (a): the REAL driver serves this ONE handshake. Set
       GPUSIM_REAL_EXPORT_TABLE=0 for the 3-alt-ii negative control. */
    const char *rt = getenv("GPUSIM_REAL_EXPORT_TABLE");
    if (!rt || strcmp(rt, "0") != 0) {
        const void *tbl = NULL;
        if (fc_real_export_table(pExportTableId, &tbl)) {
            if (ppExportTable) *ppExportTable = tbl;
            fprintf(stderr, "fakecuda: cuGetExportTable -> 0 (SUCCESS, served-by=REAL-DRIVER handshake only)\n");
            return CUDA_SUCCESS;
        }
    }
    if (getenv("GPUSIM_EXPORT_TABLE")) {
        if (ppExportTable) *ppExportTable = fc_export_table();
        fprintf(stderr, "fakecuda: cuGetExportTable -> 0 (SUCCESS, synthetic stub table)\n");
        return CUDA_SUCCESS;
    }
    if (ppExportTable) *ppExportTable = NULL;
    fprintf(stderr, "fakecuda: cuGetExportTable -> 500 (NOT_FOUND, real driver disabled)\n");
    return CUDA_ERROR_NOT_FOUND;
}

/* ---- device count / topology -------------------------------------------- */

/* Positive control (PI's item 4): a counter for a call the shim demonstrably
   serves, so a zero elsewhere means "not called" rather than "counter broken". */
unsigned long FC_AUDIT_DEVATTR_CALLS = 0;

static fg_topo_t *fc_topo = NULL;
static int fc_loaded = 0;

static void fc_load_topo(void) {
    if (fc_loaded) return;
    fc_loaded = 1;
    const char *p = getenv("GPUSIM_TOPOLOGY");
    if (p && *p) {
        char err[256];
        fc_topo = fg_topo_load(p, err, sizeof(err));
        if (!fc_topo) {
            fprintf(stderr, "fakecuda: corrupted topology: %s\n", err);
            exit(1);
        }
    }
}

static int fc_device_count(void) {
    fc_load_topo();
    if (fc_topo) return fc_topo->n_dev > 0 ? fc_topo->n_dev : 1;
    const char *e = getenv("GPUSIM_NUM_DEVICES");
    if (!e) e = getenv("FAKEGPU_NUM_DEVICES");
    if (e && *e) {
        int n = atoi(e);
        if (n > 0) return n;
    }
    return 1;
}

static int fc_sm_count(int dev) {
    fc_load_topo();
    if (fc_topo && dev < fc_topo->n_dev) return (int)fc_topo->devs[dev].sm_count;
    return 80;
}
static int fc_clock(int dev) {
    fc_load_topo();
    if (fc_topo && dev < fc_topo->n_dev) return (int)fc_topo->devs[dev].clock_mhz * 1000;
    return 1000000;
}
static unsigned long long fc_mem(int dev) {
    fc_load_topo();
    if (fc_topo && dev < fc_topo->n_dev) return fc_topo->devs[dev].mem_bytes;
    return (unsigned long long)16ULL * 1024 * 1024 * 1024;
}

/* ---- global fake context ------------------------------------------------- */

static CUcontext fc_ctx = (CUcontext)0x1;
static CUcontext fc_current = NULL;
static int fc_current_device = 0;

/* ---- basic init ---------------------------------------------------------- */

CUresult cuInit(unsigned int Flags) {
    fprintf(stderr,"fakecuda: %s\n", "cuInit");
    (void)Flags;
    fprintf(stderr,"fakecuda: cuInit\n");
    return CUDA_SUCCESS;
}

CUresult cuDriverGetVersion(int *driverVersion) {
    fprintf(stderr,"fakecuda: %s\n", "cuDriverGetVersion");
    if (!driverVersion) return CUDA_ERROR_INVALID_VALUE;
    *driverVersion = 13040;
    return CUDA_SUCCESS;
}

/* cuGetErrorString/cuGetErrorName: NCCL's cudaPfnFuncLoader asks for both with
 * ignore=0 (cudawrap.cc: LOAD_SYM(cuGetErrorString, 6000, 0)), so a driver
 * surface that cannot NAME its own errors stops NCCL before the transport
 * choice -- measured here as "Cuda failure 'named symbol not found'" at
 * cudawrap.cc:370 with getProcAddress cuGetErrorString -> (nil).  The strings
 * are the driver's real ones because NCCL prints them into its own log. */
static const struct { CUresult code; const char *name, *str; } fc_errs[] = {
    { CUDA_SUCCESS,                     "CUDA_SUCCESS",                     "no error" },
    { CUDA_ERROR_INVALID_VALUE,         "CUDA_ERROR_INVALID_VALUE",         "invalid argument" },
    { CUDA_ERROR_OUT_OF_MEMORY,         "CUDA_ERROR_OUT_OF_MEMORY",         "out of memory" },
    { CUDA_ERROR_NOT_INITIALIZED,       "CUDA_ERROR_NOT_INITIALIZED",       "initialization error" },
    { CUDA_ERROR_DEINITIALIZED,         "CUDA_ERROR_DEINITIALIZED",         "driver shutting down" },
    { CUDA_ERROR_NO_DEVICE,             "CUDA_ERROR_NO_DEVICE",             "no CUDA-capable device is detected" },
    { CUDA_ERROR_INVALID_DEVICE,        "CUDA_ERROR_INVALID_DEVICE",        "invalid device ordinal" },
    { CUDA_ERROR_INVALID_CONTEXT,       "CUDA_ERROR_INVALID_CONTEXT",       "device ordinal is not valid" },
    { CUDA_ERROR_INVALID_HANDLE,        "CUDA_ERROR_INVALID_HANDLE",        "invalid resource handle" },
    { CUDA_ERROR_NOT_FOUND,             "CUDA_ERROR_NOT_FOUND",             "named symbol not found" },
    { CUDA_ERROR_NOT_READY,             "CUDA_ERROR_NOT_READY",             "device not ready" },
    { CUDA_ERROR_ILLEGAL_ADDRESS,       "CUDA_ERROR_ILLEGAL_ADDRESS",       "an illegal memory access was encountered" },
    { CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES", "too many resources requested for launch" },
    { CUDA_ERROR_LAUNCH_TIMEOUT,        "CUDA_ERROR_LAUNCH_TIMEOUT",        "the launch timed out and was terminated" },
    { CUDA_ERROR_LAUNCH_FAILED,         "CUDA_ERROR_LAUNCH_FAILED",         "unspecified launch failure" },
    { CUDA_ERROR_UNKNOWN,               "CUDA_ERROR_UNKNOWN",               "unknown error" },
};

CUresult cuGetErrorName(CUresult error, const char **pstr) {
    if (!pstr) return CUDA_ERROR_INVALID_VALUE;
    for (size_t i = 0; i < sizeof(fc_errs) / sizeof(fc_errs[0]); i++)
        if (fc_errs[i].code == error) { *pstr = fc_errs[i].name; return CUDA_SUCCESS; }
    *pstr = "CUDA_ERROR_UNKNOWN";
    return CUDA_SUCCESS;
}

CUresult cuGetErrorString(CUresult error, const char **pstr) {
    if (!pstr) return CUDA_ERROR_INVALID_VALUE;
    for (size_t i = 0; i < sizeof(fc_errs) / sizeof(fc_errs[0]); i++)
        if (fc_errs[i].code == error) { *pstr = fc_errs[i].str; return CUDA_SUCCESS; }
    *pstr = "unknown error";
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetCount(int *count) {
    fprintf(stderr,"fakecuda: %s\n", "cuDeviceGetCount");
    if (!count) return CUDA_ERROR_INVALID_VALUE;
    *count = fc_device_count();
    fprintf(stderr, "fakecuda: AUDIT cuDeviceGetCount served-by=SHIM value=%d\n", *count);
    return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    fprintf(stderr,"fakecuda: %s\n", "cuDeviceGet");
    if (!device) return CUDA_ERROR_INVALID_VALUE;
    if (ordinal < 0 || ordinal >= fc_device_count()) return CUDA_ERROR_INVALID_VALUE;
    *device = (CUdevice)ordinal;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev) {
    fprintf(stderr,"fakecuda: %s\n", "cuDeviceGetAttribute");
    if (!pi) return CUDA_ERROR_INVALID_VALUE;
    /* The real driver's values when it answers, because cudart validates its
     * device identity against the real tables; the model's canned values are
     * the fallback.  Overrides: NCCL arms its DMA-BUF registration path only
     * when these two say 1, and the pool can export a real memfd
     * (7q3w.6), so the model claims them -- that claim is the measurement. */
    {
        CUresult (*realfn)(int *, CUdevice_attribute, CUdevice) =
            (CUresult (*)(int *, CUdevice_attribute, CUdevice))fc_real_sym("cuDeviceGetAttribute");
        if (realfn) {
            CUresult r = realfn(pi, attrib, dev);
            if (r == CUDA_SUCCESS) {
                if (attrib == CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED ||
                    attrib == CU_DEVICE_ATTRIBUTE_DMA_BUF_MMAP_SUPPORTED) {
                    *pi = 1;
                    fprintf(stderr, "fakecuda: AUDIT attrib=%d forced=1 (model: pool exports a real memfd)\n", (int)attrib);
                }
                return CUDA_SUCCESS;
            }
            fprintf(stderr, "fakecuda: AUDIT real cuDeviceGetAttribute attrib=%d rc=%d, using model value\n",
                    (int)attrib, (int)r);
        }
    }
    switch (attrib) {
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *pi = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X: *pi = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y: *pi = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: *pi = 64; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: *pi = 2147483647; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y: *pi = 65535; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: *pi = 65535; break;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: *pi = 49152; break;
    case CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY: *pi = 65536; break;
    case CU_DEVICE_ATTRIBUTE_WARP_SIZE: *pi = 32; break;
    case CU_DEVICE_ATTRIBUTE_MAX_PITCH: *pi = 2147483647; break;
    case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK: *pi = 65536; break;
    case CU_DEVICE_ATTRIBUTE_CLOCK_RATE: *pi = fc_clock(dev); break;
    case CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT: *pi = 512; break;
    case CU_DEVICE_ATTRIBUTE_GPU_OVERLAP: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *pi = fc_sm_count(dev); break;
    case CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_INTEGRATED: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_MODE: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_WIDTH: *pi = 65536; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_WIDTH: *pi = 65536; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_HEIGHT: *pi = 65536; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH: *pi = 4096; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT: *pi = 4096; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH: *pi = 4096; break;
    case CU_DEVICE_ATTRIBUTE_SURFACE_ALIGNMENT: *pi = 512; break;
    case CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_ECC_ENABLED: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: *pi = dev; break; /* not real but nonzero */
    case CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: *pi = dev; break;
    case CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_TCC_DRIVER: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: *pi = 1215000; break;
    case CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: *pi = 384; break;
    case CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: *pi = 4194304; break;
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: *pi = 2048; break;
    case CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *pi = 9; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_CAN_TEX2D_GATHER: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_WIDTH: *pi = 16384; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_LAYERS: *pi = 2048; break;
    case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_GATHER_WIDTH: *pi = 16384; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_GATHER_HEIGHT: *pi = 16384; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH_ALTERNATE: *pi = 8192; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT_ALTERNATE: *pi = 8192; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH_ALTERNATE: *pi = 8192; break;
    case CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT: *pi = 32; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_WIDTH: *pi = 32768; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_WIDTH: *pi = 32768; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_LAYERS: *pi = 2046; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_WIDTH: *pi = 16384; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_WIDTH: *pi = 65536; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_HEIGHT: *pi = 32768; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_WIDTH: *pi = 65536; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_HEIGHT: *pi = 32768; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_DEPTH: *pi = 16384; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_WIDTH: *pi = 16384; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_LAYERS: *pi = 2048; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_WIDTH: *pi = 65536; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_HEIGHT: *pi = 32768; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_LAYERS: *pi = 2048; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_WIDTH: *pi = 32768; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_WIDTH: *pi = 32768; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_LAYERS: *pi = 2046; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LINEAR_WIDTH: *pi = 134217728; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_WIDTH: *pi = 65536; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_HEIGHT: *pi = 32768; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_PITCH: *pi = 1048544; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_WIDTH: *pi = 16384; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_HEIGHT: *pi = 16384; break;
    default:
        fprintf(stderr, "fakecuda: cuDeviceGetAttribute unknown attrib=%d (returning 0)\n", (int)attrib);
        *pi = 0;
        break;
    }
    FC_AUDIT_DEVATTR_CALLS++;
    fprintf(stderr, "fakecuda: AUDIT cuDeviceGetAttribute served-by=SHIM attrib=%d value=%d count=%lu\n",
            (int)attrib, *pi, FC_AUDIT_DEVATTR_CALLS);
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
    fprintf(stderr,"fakecuda: %s\n", "cuDeviceGetName");
    if (!name || len <= 0) return CUDA_ERROR_INVALID_VALUE;
    snprintf(name, len, "FakeGPU %d", dev);
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev) {
    fprintf(stderr,"fakecuda: %s\n", "cuDeviceGetPCIBusId");
    if (!pciBusId || len <= 0) return CUDA_ERROR_INVALID_VALUE;
    snprintf(pciBusId, len, "0000:%02x:00.0", dev & 0xff);
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetUuid(CUuuid *uuid, CUdevice dev) {
    fprintf(stderr,"fakecuda: %s\n", "cuDeviceGetUuid");
    if (!uuid) return CUDA_ERROR_INVALID_VALUE;
    memset(uuid, 0, sizeof(*uuid));
    uuid->bytes[0] = (unsigned char)(dev + 1);
    return CUDA_SUCCESS;
}

CUresult cuDeviceTotalMem(size_t *bytes, CUdevice dev) {
    fprintf(stderr,"fakecuda: %s\n", "cuDeviceTotalMem");
    if (!bytes) return CUDA_ERROR_INVALID_VALUE;
    *bytes = (size_t)fc_mem(dev);
    return CUDA_SUCCESS;
}

/* ---- context ------------------------------------------------------------- */

CUresult cuCtxCreate(CUcontext *pctx, CUctxCreateParams *ctxCreateParams, unsigned int flags, CUdevice dev) {
    fprintf(stderr,"fakecuda: %s\n", "cuCtxCreate");
    (void)ctxCreateParams; (void)flags; (void)dev;
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    *pctx = fc_ctx;
    fc_current = fc_ctx;
    return CUDA_SUCCESS;
}
CUresult cuCtxDestroy(CUcontext ctx) {
    fprintf(stderr,"fakecuda: %s\n", "cuCtxDestroy"); (void)ctx; return CUDA_SUCCESS; }
CUresult cuCtxSetCurrent(CUcontext ctx) {
    fprintf(stderr,"fakecuda: %s\n", "cuCtxSetCurrent"); fc_current = ctx;
    fg_cfg()->current_device = fc_current_device;
    return CUDA_SUCCESS; }
CUresult cuCtxGetCurrent(CUcontext *pctx) {
    fprintf(stderr,"fakecuda: %s\n", "cuCtxGetCurrent");
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    *pctx = fc_current ? fc_current : fc_ctx;
    if (!fc_current) fc_current = fc_ctx;
    return CUDA_SUCCESS;
}
CUresult cuCtxPushCurrent(CUcontext ctx) {
    fprintf(stderr,"fakecuda: %s\n", "cuCtxPushCurrent"); fc_current = ctx; return CUDA_SUCCESS; }
CUresult cuCtxPopCurrent(CUcontext *pctx) {
    fprintf(stderr,"fakecuda: %s\n", "cuCtxPopCurrent");
    if (pctx) *pctx = fc_current;
    fc_current = NULL;
    return CUDA_SUCCESS;
}
CUresult cuCtxSynchronize(void) {
    fprintf(stderr,"fakecuda: %s\n", "cuCtxSynchronize"); return CUDA_SUCCESS; }
CUresult cuCtxGetDevice(CUdevice *device) {
    fprintf(stderr,"fakecuda: %s\n", "cuCtxGetDevice");
    if (!device) return CUDA_ERROR_INVALID_VALUE;
    *device = 0;
    return CUDA_SUCCESS;
}
CUresult cuCtxGetApiVersion(CUcontext ctx, unsigned int *version) {
    fprintf(stderr,"fakecuda: %s\n", "cuCtxGetApiVersion");
    (void)ctx;
    if (version) *version = 12000;
    return CUDA_SUCCESS;
}

/* primary context (NCCL often uses these) */
CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev) {
    fprintf(stderr,"fakecuda: %s\n", "cuDevicePrimaryCtxRetain");
    fc_current_device = (int)dev;
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    *pctx = fc_ctx;
    return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRelease(CUdevice dev) {
    fprintf(stderr,"fakecuda: %s\n", "cuDevicePrimaryCtxRelease"); (void)dev; return CUDA_SUCCESS; }
CUresult cuDevicePrimaryCtxSetFlags(CUdevice dev, unsigned int flags) {
    fprintf(stderr,"fakecuda: %s\n", "cuDevicePrimaryCtxSetFlags"); (void)dev; (void)flags; return CUDA_SUCCESS; }
CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags, int *active) {
    fprintf(stderr,"fakecuda: %s\n", "cuDevicePrimaryCtxGetState");
    (void)dev;
    if (flags) *flags = 0;
    if (active) *active = 1;
    return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxReset(CUdevice dev) {
    fprintf(stderr,"fakecuda: %s\n", "cuDevicePrimaryCtxReset"); (void)dev; return CUDA_SUCCESS; }

/* ---- memory -------------------------------------------------------------- */

CUresult cuMemAlloc(CUdeviceptr *dptr, size_t bytesize) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemAlloc");
    if (!dptr) return CUDA_ERROR_INVALID_VALUE;
    void *p = fg_pool_alloc(bytesize ? bytesize : 1);
    if (!p) return CUDA_ERROR_OUT_OF_MEMORY;
    *dptr = (CUdeviceptr)p;
    return CUDA_SUCCESS;
}
CUresult cuMemFree(CUdeviceptr dptr) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemFree"); (void)dptr; return CUDA_SUCCESS; }
CUresult cuMemAllocHost(void **pp, size_t bytesize) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemAllocHost");
    if (!pp) return CUDA_ERROR_INVALID_VALUE;
    void *p = fg_pool_alloc(bytesize ? bytesize : 1);
    if (!p) return CUDA_ERROR_OUT_OF_MEMORY;
    *pp = p;
    return CUDA_SUCCESS;
}
CUresult cuMemFreeHost(void *p) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemFreeHost"); (void)p; return CUDA_SUCCESS; }
CUresult cuMemHostAlloc(void **pp, size_t bytesize, unsigned int Flags) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemHostAlloc");
    (void)Flags;
    return cuMemAllocHost(pp, bytesize);
}
CUresult cuMemHostRegister(void *p, size_t bytesize, unsigned int Flags) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemHostRegister");
    (void)p; (void)bytesize; (void)Flags;
    return CUDA_SUCCESS;
}
CUresult cuMemHostUnregister(void *p) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemHostUnregister"); (void)p; return CUDA_SUCCESS; }
CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemcpyHtoD");
    if (dstDevice && srcHost && ByteCount) memcpy((void *)dstDevice, srcHost, ByteCount);
    return CUDA_SUCCESS;
}
CUresult cuMemcpyHtoDAsync(CUdeviceptr dst, const void *src, size_t n, CUstream s) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemcpyHtoDAsync"); (void)s; return cuMemcpyHtoD(dst, src, n); }
CUresult cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemcpyDtoH");
    if (dstHost && srcDevice && ByteCount) memcpy(dstHost, (void *)srcDevice, ByteCount);
    return CUDA_SUCCESS;
}
CUresult cuMemcpyDtoHAsync(void *dst, CUdeviceptr src, size_t n, CUstream s) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemcpyDtoHAsync"); (void)s; return cuMemcpyDtoH(dst, src, n); }
CUresult cuMemcpyDtoD(CUdeviceptr dst, CUdeviceptr src, size_t n) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemcpyDtoD");
    if (dst && src && n) memcpy((void *)dst, (void *)src, n);
    return CUDA_SUCCESS;
}
CUresult cuMemcpyPeer(CUdeviceptr dst, CUcontext dstCtx, CUdeviceptr src, CUcontext srcCtx, size_t n) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemcpyPeer");
    (void)dstCtx; (void)srcCtx;
    if (dst && src && n) memcpy((void *)dst, (void *)src, n);
    return CUDA_SUCCESS;
}
CUresult cuMemcpyPeerAsync(CUdeviceptr dst, CUcontext dstCtx, CUdeviceptr src, CUcontext srcCtx, size_t n, CUstream s) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemcpyPeerAsync");
    (void)s;
    return cuMemcpyPeer(dst, dstCtx, src, srcCtx, n);
}
CUresult cuMemsetD8(CUdeviceptr dst, unsigned char uc, size_t n) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemsetD8");
    if (dst && n) memset((void *)dst, uc, n);
    return CUDA_SUCCESS;
}
CUresult cuMemsetD32(CUdeviceptr dst, unsigned int val, size_t n) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemsetD32"); (void)dst; (void)val; (void)n; return CUDA_SUCCESS; }

CUresult cuMemGetHandleForAddressRange(void *handle, CUdeviceptr dptr, size_t size, CUmemRangeHandleType handleType, unsigned long long flags) {
    fprintf(stderr,"fakecuda: %s\n", "cuMemGetHandleForAddressRange");
    /* gpu-sim-7q3w.6: this used to return CUDA_SUCCESS and write NOTHING, which
     * is the worst possible answer -- NCCL reads an uninitialised int and
     * registers whatever fd it happens to hold. A handle we cannot produce is
     * now an ERROR (CUDA_ERROR_INVALID_VALUE), and the one we CAN produce is a
     * real memfd dup of the pool arena (see fg_pool_dmabuf_fd). */
    if (!handle) return CUDA_ERROR_INVALID_VALUE;
    /* The negative control for the arm: the SAME run with the pool export
     * refused must not reach registration (otherwise "the export is ours" is
     * not what made it work). */
    const char *refuse = getenv("GPUSIM_EXPORT_REFUSE");
    if (refuse && strcmp(refuse, "0") != 0) {
        fprintf(stderr, "fakecuda: AUDIT cuMemGetHandleForAddressRange REFUSED by GPUSIM_EXPORT_REFUSE\n");
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    if (handleType == CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD) {
        int fd = -1;
        uint64_t off = 0;
        if (fg_pool_dmabuf_fd((void *)(uintptr_t)dptr, size, &fd, &off) == 0) {
            *(int *)handle = fd;
            fprintf(stderr, "fakecuda: AUDIT export DMA_BUF_FD dptr=%llx size=%zu fd=%d off=%llu (pool memfd)\n",
                    (unsigned long long)dptr, size, fd, (unsigned long long)off);
            return CUDA_SUCCESS;
        }
        fprintf(stderr, "fakecuda: AUDIT export REFUSED dptr=%llx size=%zu (not pool memory)\n",
                (unsigned long long)dptr, size);
        return CUDA_ERROR_INVALID_VALUE;
    }
    (void)flags;
    return CUDA_ERROR_INVALID_VALUE;
}

/* ---- streams / events ---------------------------------------------------- */

CUresult cuStreamCreate(CUstream *phStream, unsigned int Flags) {
    fprintf(stderr,"fakecuda: %s\n", "cuStreamCreate");
    if (!phStream) return CUDA_ERROR_INVALID_VALUE;
    *phStream = (CUstream)0x2;
    return CUDA_SUCCESS;
}
CUresult cuStreamCreateWithPriority(CUstream *phStream, unsigned int flags, int priority) {
    fprintf(stderr,"fakecuda: %s\n", "cuStreamCreateWithPriority");
    (void)priority;
    return cuStreamCreate(phStream, flags);
}
CUresult cuStreamDestroy(CUstream hStream) {
    fprintf(stderr,"fakecuda: %s\n", "cuStreamDestroy"); (void)hStream; return CUDA_SUCCESS; }
CUresult cuStreamSynchronize(CUstream hStream) {
    fprintf(stderr,"fakecuda: %s\n", "cuStreamSynchronize"); (void)hStream; return CUDA_SUCCESS; }
CUresult cuStreamQuery(CUstream hStream) {
    fprintf(stderr,"fakecuda: %s\n", "cuStreamQuery"); (void)hStream; return CUDA_SUCCESS; }
CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags) {
    fprintf(stderr,"fakecuda: %s\n", "cuStreamWaitEvent"); (void)hStream; (void)hEvent; (void)Flags; return CUDA_SUCCESS; }

CUresult cuEventCreate(CUevent *phEvent, unsigned int Flags) {
    fprintf(stderr,"fakecuda: %s\n", "cuEventCreate");
    if (!phEvent) return CUDA_ERROR_INVALID_VALUE;
    *phEvent = (CUevent)0x3;
    return CUDA_SUCCESS;
}
CUresult cuEventDestroy(CUevent hEvent) {
    fprintf(stderr,"fakecuda: %s\n", "cuEventDestroy"); (void)hEvent; return CUDA_SUCCESS; }
CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {
    fprintf(stderr,"fakecuda: %s\n", "cuEventRecord"); (void)hEvent; (void)hStream; return CUDA_SUCCESS; }
CUresult cuEventSynchronize(CUevent hEvent) {
    fprintf(stderr,"fakecuda: %s\n", "cuEventSynchronize"); (void)hEvent; return CUDA_SUCCESS; }
CUresult cuEventElapsedTime(float *pMilliseconds, CUevent hStart, CUevent hEnd) {
    fprintf(stderr,"fakecuda: %s\n", "cuEventElapsedTime");
    (void)hStart; (void)hEnd;
    if (pMilliseconds) *pMilliseconds = 0.0f;
    return CUDA_SUCCESS;
}

/* ---- modules / launch ---------------------------------------------------- */

CUresult cuModuleLoad(CUmodule *module, const char *fname) {
    fprintf(stderr,"fakecuda: %s\n", "cuModuleLoad");
    if (!module) return CUDA_ERROR_INVALID_VALUE;
    *module = (CUmodule)0x4;
    return CUDA_SUCCESS;
}
CUresult cuModuleLoadData(CUmodule *module, const void *image) {
    fprintf(stderr,"fakecuda: %s\n", "cuModuleLoadData");
    if (!module) return CUDA_ERROR_INVALID_VALUE;
    *module = (CUmodule)0x4;
    return CUDA_SUCCESS;
}
CUresult cuModuleLoadDataEx(CUmodule *module, const void *image, unsigned int numOptions, CUjit_option *options, void **optionValues) {
    fprintf(stderr,"fakecuda: %s\n", "cuModuleLoadDataEx");
    (void)numOptions; (void)options; (void)optionValues;
    return cuModuleLoadData(module, image);
}
CUresult cuModuleUnload(CUmodule hmod) {
    fprintf(stderr,"fakecuda: %s\n", "cuModuleUnload"); (void)hmod; return CUDA_SUCCESS; }
CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name) {
    fprintf(stderr,"fakecuda: %s\n", "cuModuleGetFunction");
    (void)hmod; (void)name;
    if (!hfunc) return CUDA_ERROR_INVALID_VALUE;
    *hfunc = (CUfunction)0x5;
    return CUDA_SUCCESS;
}
CUresult cuLaunchKernel(CUfunction f, unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ, unsigned int sharedMemBytes, CUstream hStream, void **kernelParams, void **extra) {
    fprintf(stderr,"fakecuda: %s\n", "cuLaunchKernel");
    (void)f; (void)gridDimX; (void)gridDimY; (void)gridDimZ; (void)blockDimX; (void)blockDimY; (void)blockDimZ; (void)sharedMemBytes; (void)hStream; (void)kernelParams; (void)extra;
    return CUDA_SUCCESS;
}

/* ---- pointer attributes -------------------------------------------------- */

CUresult cuPointerGetAttribute(void *data, CUpointer_attribute attribute, CUdeviceptr ptr) {
    fprintf(stderr,"fakecuda: %s\n", "cuPointerGetAttribute");
    (void)attribute; (void)ptr;
    if (data) memset(data, 0, 8);
    return CUDA_SUCCESS;
}

/* ---- occupancy (optional) ------------------------------------------------ */

CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize) {
    fprintf(stderr,"fakecuda: %s\n", "cuOccupancyMaxActiveBlocksPerMultiprocessor");
    (void)func; (void)blockSize; (void)dynamicSMemSize;
    if (numBlocks) *numBlocks = 1;
    return CUDA_SUCCESS;
}

CUresult cudaGetDriverEntryPoint(const char *symbol, void **funcPtr, unsigned long long flags, int *supported);
CUresult cudaGetDriverEntryPointByVersion(const char *symbol, void **funcPtr, unsigned int cudaVersion, unsigned long long flags, int *supported);

/* ---- cuGetProcAddress ----------------------------------------------------- */

static void *fc_lookup(const char *symbol) {
    if (!symbol) return NULL;
    /* identity/init/context: the real driver's (see fc_delegate_names) */
    {
        void *r = fc_delegate(symbol);
        if (r) return r;
    }
    /* init */
    if (!strcmp(symbol, "cuInit")) return (void *)cuInit;
    if (!strcmp(symbol, "cudaGetDriverEntryPoint") || !strcmp(symbol, "cudaGetDriverEntryPoint_ptsz") ||
        !strcmp(symbol, "cudaGetDriverEntryPointFlags"))
        return (void *)cudaGetDriverEntryPoint;
    if (!strcmp(symbol, "cudaGetDriverEntryPointByVersion") || !strcmp(symbol, "cudaGetDriverEntryPointByVersion_ptsz"))
        return (void *)cudaGetDriverEntryPointByVersion;
    if (!strcmp(symbol, "cuGetExportTable")) return (void *)cuGetExportTable;
    if (!strcmp(symbol, "cuGetProcAddress") || !strcmp(symbol, "cuGetProcAddress_v2") ||
        !strcmp(symbol, "cuGetProcAddress_ptsz") || !strcmp(symbol, "cuGetProcAddress_v2_ptsz"))
        return (void *)cuGetProcAddress;
    if (!strcmp(symbol, "cuDriverGetVersion")) return (void *)cuDriverGetVersion;
    if (!strcmp(symbol, "cuGetErrorString")) return (void *)cuGetErrorString;
    if (!strcmp(symbol, "cuGetErrorName")) return (void *)cuGetErrorName;
    if (!strcmp(symbol, "cuDeviceGetCount")) return (void *)cuDeviceGetCount;
    if (!strcmp(symbol, "cuDeviceGet")) return (void *)cuDeviceGet;
    if (!strcmp(symbol, "cuDeviceGetAttribute")) return (void *)cuDeviceGetAttribute;
    if (!strcmp(symbol, "cuDeviceGetName")) return (void *)cuDeviceGetName;
    if (!strcmp(symbol, "cuDeviceGetPCIBusId")) return (void *)cuDeviceGetPCIBusId;
    if (!strcmp(symbol, "cuDeviceGetUuid")) return (void *)cuDeviceGetUuid;
    if (!strcmp(symbol, "cuDeviceTotalMem") || !strcmp(symbol, "cuDeviceTotalMem_v2")) return (void *)cuDeviceTotalMem;
    /* context */
    if (!strcmp(symbol, "cuCtxCreate") || !strcmp(symbol, "cuCtxCreate_v2")) return (void *)cuCtxCreate;
    if (!strcmp(symbol, "cuCtxDestroy") || !strcmp(symbol, "cuCtxDestroy_v2")) return (void *)cuCtxDestroy;
    if (!strcmp(symbol, "cuCtxSetCurrent")) return (void *)cuCtxSetCurrent;
    if (!strcmp(symbol, "cuCtxGetCurrent")) return (void *)cuCtxGetCurrent;
    if (!strcmp(symbol, "cuCtxPushCurrent") || !strcmp(symbol, "cuCtxPushCurrent_v2")) return (void *)cuCtxPushCurrent;
    if (!strcmp(symbol, "cuCtxPopCurrent") || !strcmp(symbol, "cuCtxPopCurrent_v2")) return (void *)cuCtxPopCurrent;
    if (!strcmp(symbol, "cuCtxSynchronize")) return (void *)cuCtxSynchronize;
    if (!strcmp(symbol, "cuCtxGetDevice")) return (void *)cuCtxGetDevice;
    if (!strcmp(symbol, "cuCtxGetApiVersion")) return (void *)cuCtxGetApiVersion;
    if (!strcmp(symbol, "cuDevicePrimaryCtxRetain")) return (void *)cuDevicePrimaryCtxRetain;
    if (!strcmp(symbol, "cuDevicePrimaryCtxRelease")) return (void *)cuDevicePrimaryCtxRelease;
    if (!strcmp(symbol, "cuDevicePrimaryCtxSetFlags")) return (void *)cuDevicePrimaryCtxSetFlags;
    if (!strcmp(symbol, "cuDevicePrimaryCtxGetState")) return (void *)cuDevicePrimaryCtxGetState;
    if (!strcmp(symbol, "cuDevicePrimaryCtxReset")) return (void *)cuDevicePrimaryCtxReset;
    /* memory */
    if (!strcmp(symbol, "cuMemAlloc") || !strcmp(symbol, "cuMemAlloc_v2")) return (void *)cuMemAlloc;
    if (!strcmp(symbol, "cuMemFree") || !strcmp(symbol, "cuMemFree_v2")) return (void *)cuMemFree;
    if (!strcmp(symbol, "cuMemAllocHost") || !strcmp(symbol, "cuMemAllocHost_v2")) return (void *)cuMemAllocHost;
    if (!strcmp(symbol, "cuMemFreeHost")) return (void *)cuMemFreeHost;
    if (!strcmp(symbol, "cuMemHostAlloc")) return (void *)cuMemHostAlloc;
    if (!strcmp(symbol, "cuMemHostRegister") || !strcmp(symbol, "cuMemHostRegister_v2")) return (void *)cuMemHostRegister;
    if (!strcmp(symbol, "cuMemHostUnregister")) return (void *)cuMemHostUnregister;
    if (!strcmp(symbol, "cuMemcpyHtoD") || !strcmp(symbol, "cuMemcpyHtoD_v2")) return (void *)cuMemcpyHtoD;
    if (!strcmp(symbol, "cuMemcpyHtoDAsync")) return (void *)cuMemcpyHtoDAsync;
    if (!strcmp(symbol, "cuMemcpyDtoH") || !strcmp(symbol, "cuMemcpyDtoH_v2")) return (void *)cuMemcpyDtoH;
    if (!strcmp(symbol, "cuMemcpyDtoHAsync")) return (void *)cuMemcpyDtoHAsync;
    if (!strcmp(symbol, "cuMemcpyDtoD") || !strcmp(symbol, "cuMemcpyDtoD_v2")) return (void *)cuMemcpyDtoD;
    if (!strcmp(symbol, "cuMemcpyPeer")) return (void *)cuMemcpyPeer;
    if (!strcmp(symbol, "cuMemcpyPeerAsync")) return (void *)cuMemcpyPeerAsync;
    if (!strcmp(symbol, "cuMemsetD8") || !strcmp(symbol, "cuMemsetD8_v2")) return (void *)cuMemsetD8;
    if (!strcmp(symbol, "cuMemsetD32") || !strcmp(symbol, "cuMemsetD32_v2")) return (void *)cuMemsetD32;
    if (!strcmp(symbol, "cuMemGetHandleForAddressRange")) return (void *)cuMemGetHandleForAddressRange;
    /* streams */
    if (!strcmp(symbol, "cuStreamCreate")) return (void *)cuStreamCreate;
    if (!strcmp(symbol, "cuStreamCreateWithPriority")) return (void *)cuStreamCreateWithPriority;
    if (!strcmp(symbol, "cuStreamDestroy") || !strcmp(symbol, "cuStreamDestroy_v2")) return (void *)cuStreamDestroy;
    if (!strcmp(symbol, "cuStreamSynchronize")) return (void *)cuStreamSynchronize;
    if (!strcmp(symbol, "cuStreamQuery")) return (void *)cuStreamQuery;
    if (!strcmp(symbol, "cuStreamWaitEvent")) return (void *)cuStreamWaitEvent;
    /* events */
    if (!strcmp(symbol, "cuEventCreate")) return (void *)cuEventCreate;
    if (!strcmp(symbol, "cuEventDestroy") || !strcmp(symbol, "cuEventDestroy_v2")) return (void *)cuEventDestroy;
    if (!strcmp(symbol, "cuEventRecord")) return (void *)cuEventRecord;
    if (!strcmp(symbol, "cuEventSynchronize")) return (void *)cuEventSynchronize;
    if (!strcmp(symbol, "cuEventElapsedTime")) return (void *)cuEventElapsedTime;
    /* modules */
    if (!strcmp(symbol, "cuModuleLoad")) return (void *)cuModuleLoad;
    if (!strcmp(symbol, "cuModuleLoadData")) return (void *)cuModuleLoadData;
    if (!strcmp(symbol, "cuModuleLoadDataEx")) return (void *)cuModuleLoadDataEx;
    if (!strcmp(symbol, "cuModuleUnload")) return (void *)cuModuleUnload;
    if (!strcmp(symbol, "cuModuleGetFunction")) return (void *)cuModuleGetFunction;
    if (!strcmp(symbol, "cuLaunchKernel")) return (void *)cuLaunchKernel;
    /* pointer */
    if (!strcmp(symbol, "cuPointerGetAttribute")) return (void *)cuPointerGetAttribute;
    if (!strcmp(symbol, "cuOccupancyMaxActiveBlocksPerMultiprocessor")) return (void *)cuOccupancyMaxActiveBlocksPerMultiprocessor;
    return NULL;
}

/* ---- GPUSIM_DELEGATE_ALL: measure what cudart accepts --------------------
 * NCCL's cudart (static, CUDA 13.0) rejects the hybrid driver with
 * cudaErrorSoftwareValidityNotEstablished (103) AFTER the real export tables
 * and BEFORE it calls any device function, while the system's 13.3 cudart
 * initialises the same driver fully.  That shape is consistent with a check on
 * the RESOLVED FUNCTION POINTERS (ours live in this DSO, the real ones in the
 * driver).  This mode delegates every name cudart resolves to the real driver
 * except the pool set below, so the hypothesis is measured, not assumed. */
static const char *const fc_keep_names[] = {
    "cuMemGetHandleForAddressRange", "cuMemGetHandleForAddressRange_v2",
    "cuMemAlloc", "cuMemAlloc_v2", "cuMemFree", "cuMemFree_v2",
    "cuMemAllocHost", "cuMemAllocHost_v2", "cuMemFreeHost", "cuMemHostAlloc",
    "cuMemHostRegister", "cuMemHostRegister_v2", "cuMemHostUnregister",
    "cuMemcpyHtoD", "cuMemcpyHtoD_v2", "cuMemcpyHtoDAsync", "cuMemcpyDtoH",
    "cuMemcpyDtoH_v2", "cuMemcpyDtoHAsync", "cuMemcpyDtoD", "cuMemcpyDtoD_v2",
    "cuMemsetD8", "cuMemsetD8_v2", "cuPointerGetAttribute",
    "cuDeviceGetAttribute", "cudaGetDriverEntryPoint", "cudaGetDriverEntryPoint_ptsz",
    "cudaGetDriverEntryPointByVersion", "cudaGetDriverEntryPointByVersion_ptsz",
    "cuGetProcAddress", "cuGetProcAddress_v2", "cuGetExportTable",
    NULL
};
static int fc_keep(const char *symbol) {
    for (int i = 0; fc_keep_names[i]; i++) if (!strcmp(symbol, fc_keep_names[i])) return 1;
    return 0;
}

CUresult cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, cuuint64_t flags, CUdriverProcAddressQueryResult *result) {
    fprintf(stderr,"fakecuda: %s\n", "cuGetProcAddress");
    if (!pfn) return CUDA_ERROR_INVALID_VALUE;
    const char *da = getenv("GPUSIM_DELEGATE_ALL");
    void *f = (da && strcmp(da, "0") != 0 && !fc_keep(symbol)) ? NULL : fc_lookup(symbol);
    if (!f) {
        /* DELEGATE: cudart (the one NCCL embeds is static) asks the driver for
         * its complete init surface by name -- cuLibraryLoadData,
         * cuModuleGetLoadingMode, cuLinkCreate, ... -- and treats a refusal as
         * a failed initialisation (measured: cudaGetDevice -> "initialization
         * error").  This fake owns only the pool, so every name it does not
         * model comes from the real driver, in its private namespace. */
        void *h = fc_real_cuda_handle();
        if (h) {
            static CUresult (*realGPA)(const char *, void **, int, cuuint64_t, CUdriverProcAddressQueryResult *) = NULL;
            static int asked = 0;
            if (!asked) {
                asked = 1;
                void *(*rdsym)(void *, const char *) = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
                if (rdsym) realGPA = (CUresult (*)(const char *, void **, int, cuuint64_t, CUdriverProcAddressQueryResult *))rdsym(h, "cuGetProcAddress");
            }
            if (realGPA) {
                void *rf = NULL;
                CUresult rr = realGPA(symbol, &rf, cudaVersion, flags, result);
                if (rr == CUDA_SUCCESS && rf) { f = rf; fprintf(stderr, "fakecuda: delegated procaddress %s -> %p\n", symbol, rf); }
            }
        }
    }
    fprintf(stderr,"fakecuda: getProcAddress %s -> %p\n", symbol, f);
    if (!f) fprintf(stderr,"fakecuda: missing symbol %s\n", symbol);
    *pfn = f;
    if (result) *result = f ? CU_GET_PROC_ADDRESS_SUCCESS : CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    return f ? CUDA_SUCCESS : CUDA_ERROR_NOT_FOUND;
}





CUresult cudaGetDriverEntryPoint(const char *symbol, void **funcPtr, unsigned long long flags, int *supported) {
    (void)flags;
    if (funcPtr) *funcPtr = fc_lookup(symbol);
    if (supported) *supported = (fc_lookup(symbol) != NULL) ? 1 : 0;
    fprintf(stderr, "fakecuda: cudaGetDriverEntryPoint %s -> %p supported=%d\n", symbol ? symbol : "(null)", funcPtr ? *funcPtr : NULL, supported ? *supported : -1);
    return CUDA_SUCCESS;
}
CUresult cudaGetDriverEntryPointByVersion(const char *symbol, void **funcPtr, unsigned int cudaVersion, unsigned long long flags, int *supported) {
    (void)cudaVersion;
    return cudaGetDriverEntryPoint(symbol, funcPtr, flags, supported);
}

/* ---- interpose dlopen to keep real libcuda out of process --------------- */

static void *real_dlopen(const char *f, int flags) {
    static void *(*p)(const char *, int) = NULL;
    if (!p) p = dlvsym(RTLD_NEXT, "dlopen", "GLIBC_2.2.5");
    return p(f, flags);
}
static void *real_dlsym(void *h, const char *s) {
    static void *(*p)(void *, const char *) = NULL;
    if (!p) p = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    return p(h, s);
}
static int real_dlclose(void *h) {
    static int (*p)(void *) = NULL;
    if (!p) p = dlvsym(RTLD_NEXT, "dlclose", "GLIBC_2.2.5");
    return p(h);
}

void *dlopen(const char *filename, int flags) {
    if (filename && strstr(filename, "libcuda.so")) {
        return (void *)0xdeadbeef;
    }
    return real_dlopen(filename, flags);
}

void *dlsym(void *handle, const char *symbol) {
    if (handle == (void *)0xdeadbeef) {
        void *f = fc_lookup(symbol);
        fprintf(stderr, "fakecuda: dlsym(fakehandle) %s -> %p\n", symbol ? symbol : "(null)", f);
        return f;
    }
    return real_dlsym(handle, symbol);
}

int dlclose(void *handle) {
    if (handle == (void *)0xdeadbeef) return 0;
    return real_dlclose(handle);
}
