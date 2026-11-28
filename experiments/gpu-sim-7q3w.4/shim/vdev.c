/* vdev.c -- libcuda.so.1 that presents N virtual B300 devices ALIASING the one real GPU.
 *
 * PI ruling (gpu-sim-7q3w.4, 2026-11-22): identity and topology are modelled, arithmetic
 * is real. So this shim answers the ENUMERATION, IDENTITY, MEMORY-ACCOUNTING and
 * PEER-ACCESS questions with B300 answers, and lets every context, stream, allocation
 * and kernel launch through to the single real device behind it.
 *
 * What it deliberately does NOT model:
 *   - compute capability: forwarded. A virtual sm_100 would make torch build kernels the
 *     real GPU cannot run; "arithmetic is real" is the whole point of aliasing.
 *   - free memory: forwarded. Identity says 288 GiB (cuDeviceTotalMem), but the allocator
 *     sees the real free bytes -- reporting 288 GiB free would over-commit and die with a
 *     real OOM, which is a worse lie than an honest size.
 *
 * Everything not overridden here is a trampoline into the real driver (forwarders.S,
 * generated from the real driver's export list by gen_forwarders.py).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <link.h>
#include <cuda.h>

/* cuda.h maps the legacy names onto their _v2 spellings; the real driver exports BOTH,
 * and so must this shim (a caller may dlsym either), so the macros come back off.
 */
#undef cuDeviceTotalMem
#undef cuMemGetInfo
#undef cuCtxCreate
#undef cuDevicePrimaryCtxRelease
#undef cuDevicePrimaryCtxSetFlags
#undef cuGetProcAddress
#undef cuDeviceGetUuid

#include "b300_spec.h"    /* D1 is the only source of these values */

/* s2vc PER-NODE VIEW: a process on one machine must see that machine's devices,
 * not the whole cluster.  NCCL refuses more than 32 devices per process
 * (ncclNvmlMaxDevices), so an 8x8 model can only be presented one node at a time;
 * this is also what a real cluster looks like from inside a process.  Unset means
 * the whole cluster (the earlier behaviour). */
static unsigned vdev_view_node(void) {
    const char *e = getenv("VDEV_VIEW_NODE");
    if (!e) return 0;
    int n = atoi(e);
    return (n < 0 || n >= B300_NODES) ? 0u : (unsigned)n;
}
static int vdev_per_node_view(void) { return getenv("VDEV_VIEW_NODE") != NULL; }
static unsigned vdev_view_count(void) {
    return vdev_per_node_view() ? (unsigned)B300_NVDEV : (unsigned)B300_NVDEV_TOTAL;
}
/* a view index -> the global index the spec defines */
static unsigned vdev_global(unsigned i) {
    return vdev_per_node_view() ? vdev_view_node() * (unsigned)B300_NVDEV + i : i;
}

static unsigned vdev_node(void) {
    const char *e = getenv("VDEV_NODE");
    int n = e ? atoi(e) : 0;
    if (n < 0 || n >= B300_NODES) n = 0;
    return (unsigned)n;
}
#define VDEV_BUS_BASE (B300_PCI_BUS_BASE + vdev_node() * B300_PCI_BUS_NODE_STRIDE)

extern void *fwd_real_handle;
static CUresult (*real_cuInit)(unsigned);
static CUresult (*real_cuDriverGetVersion)(int *);
static CUresult (*real_cuDeviceGetCount)(int *);
static CUresult (*real_cuDeviceGet)(CUdevice *, int);
static CUresult (*real_cuDeviceGetName)(char *, int, CUdevice);
static CUresult (*real_cuDeviceGetAttribute)(int *, CUdevice_attribute, CUdevice);
static CUresult (*real_cuDeviceGetByPCIBusId)(CUdevice *, const char *);
static CUresult (*real_cuMemGetInfo_v2)(size_t *, size_t *);
static CUresult (*real_cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
static CUresult (*real_cuDevicePrimaryCtxRelease_v2)(CUdevice);
static CUresult (*real_cuDevicePrimaryCtxGetState)(CUdevice, unsigned *, int *);
static CUresult (*real_cuDevicePrimaryCtxSetFlags_v2)(CUdevice, unsigned);
static CUresult (*real_cuCtxCreate_v2)(CUcontext *, unsigned, CUdevice);
static CUresult (*real_cuGetProcAddress)(const char *, void **, int, cuuint64_t,
                                         CUdriverProcAddressQueryResult *);
static CUresult (*real_cuGetProcAddress_v2)(const char *, void **, int, cuuint64_t,
                                            CUdriverProcAddressQueryResult *);

/* Own RTLD_LOCAL handle: with RTLD_GLOBAL the real driver's own internal PLT calls
 * resolve to OUR symbols (they are earlier in the global scope), and cuInit calling
 * itself through that loop is a stack overflow, measured once with gdb. */
static void *need(const char *n) {
    static void *h;
    if (!h) {
        const char *p = getenv("VDEV_REAL_CUDA");
        h = dlopen(p ? p : "/usr/lib/libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!h) { fprintf(stderr, "vdev: cannot load the real driver: %s\n", dlerror()); abort(); }
    }
    void *p = dlsym(h, n);
    if (!p) fprintf(stderr, "vdev: real driver lacks %s\n", n);
    return p;
}

__attribute__((constructor)) static void vdev_init(void) {
    real_cuInit = need("cuInit");
    real_cuDriverGetVersion = need("cuDriverGetVersion");
    real_cuDeviceGetCount = need("cuDeviceGetCount");
    real_cuDeviceGet = need("cuDeviceGet");
    real_cuDeviceGetName = need("cuDeviceGetName");
    real_cuDeviceGetAttribute = need("cuDeviceGetAttribute");
    real_cuDeviceGetByPCIBusId = need("cuDeviceGetByPCIBusId");
    real_cuMemGetInfo_v2 = need("cuMemGetInfo_v2");
    real_cuDevicePrimaryCtxRetain = need("cuDevicePrimaryCtxRetain");
    real_cuDevicePrimaryCtxRelease_v2 = need("cuDevicePrimaryCtxRelease_v2");
    real_cuDevicePrimaryCtxGetState = need("cuDevicePrimaryCtxGetState");
    real_cuDevicePrimaryCtxSetFlags_v2 = need("cuDevicePrimaryCtxSetFlags_v2");
    real_cuCtxCreate_v2 = need("cuCtxCreate_v2");
    real_cuGetProcAddress = need("cuGetProcAddress");
    real_cuGetProcAddress_v2 = need("cuGetProcAddress_v2");
}

/* ---------- enumeration and identity ---------- */
/* The modelled cluster exists iff the spec says so.  Asking the REAL driver whether
 * a device exists is asking the process we are spoofing: inside the namespace the
 * device tree is ours, and the real cuInit answers CUDA_ERROR_NO_DEVICE (100) even
 * though cuDeviceGetCount below answers the spec's count.  Measured: init_rc=100 with
 * count=8 in the same process, and torch refuses the whole cluster on that one rc.
 * So: best-effort the real init for its side effects, but the VERDICT is the view. */
CUresult cuInit(unsigned flags) {
    if (flags) return CUDA_ERROR_INVALID_VALUE;
    if (real_cuInit) {
        CUresult rc = real_cuInit(flags);
        if (rc != CUDA_SUCCESS && getenv("VDEV_DEBUG_INIT")) {
            fprintf(stderr, "vdev: real cuInit=%d ignored; the view has %u device(s)\n",
                    (int)rc, vdev_view_count());
        }
    }
    return vdev_view_count() ? CUDA_SUCCESS : CUDA_ERROR_NO_DEVICE;
}

CUresult cuDriverGetVersion(int *v) { return real_cuDriverGetVersion(v); }

CUresult cuDeviceGetCount(int *n) { if (!n) return CUDA_ERROR_INVALID_VALUE; *n = vdev_view_count(); return CUDA_SUCCESS; }

CUresult cuDeviceGet(CUdevice *d, int ordinal) {
    if (!d) return CUDA_ERROR_INVALID_VALUE;
    if (ordinal < 0 || ordinal >= vdev_view_count()) return CUDA_ERROR_INVALID_DEVICE;
    *d = ordinal;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
    (void)dev;
    if (!name || len <= 0) return CUDA_ERROR_INVALID_VALUE;
    snprintf(name, (size_t)len, "%s", B300_NAME);
    return CUDA_SUCCESS;
}

/* Distinct UUID and PCI bus id per virtual device: without this, NCCL and torch dedupe
 * the "devices" into one, and the illusion is that of a single GPU. */
CUresult cuDeviceGetUuid(CUuuid *uuid, CUdevice dev) {
    /* also exported as _v2 by the real driver; the forwarder covers that spelling */
    if (!uuid) return CUDA_ERROR_INVALID_VALUE;
    memset(uuid, 0, sizeof *uuid);
    snprintf((char *)uuid->bytes, sizeof uuid->bytes,
             "%s-N%u-D%02u", B300_UUID_PREFIX, VDEV_NODE_OF(vdev_global((unsigned)dev)), VDEV_LOCAL_OF(vdev_global((unsigned)dev)));
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetPCIBusId(char *bus, int len, CUdevice dev) {
    if (!bus || len <= 0) return CUDA_ERROR_INVALID_VALUE;
    /* s2vc: node stride + local index, matching nvml's fill_pci exactly. */
    snprintf(bus, (size_t)len, "0000:%02x:00.0",
             (unsigned)(B300_PCI_BUS_BASE
                        + VDEV_NODE_OF(vdev_global((unsigned)dev)) * B300_PCI_BUS_NODE_STRIDE
                        + VDEV_LOCAL_OF(vdev_global((unsigned)dev))));
    if (getenv("VDEV_DEBUG_PCI"))
        fprintf(stderr, "VDEV_DRIVER_BUSID dev=%d -> %s\n", (int)dev, bus);
    return CUDA_SUCCESS;
}

/* The REVERSE of cuDeviceGetPCIBusId, and it must accept exactly what that function
 * publishes.  Measured in gpu-sim-qtd8 (job 20261129t054516-83a75ad4): the shim published
 * 0000:0b:00.0..0000:12:00.0 and this call -- unimplemented, so trampolined to the real
 * driver, which has never heard of those buses -- returned CUDA_ERROR_INVALID_DEVICE for
 * every one.  A driver that cannot resolve its own published identity is a contradiction
 * of exactly the class the runtime's validity check reports (count 8 from the driver,
 * 1 from the runtime, in one process), so the fix is to answer from the SAME spec values:
 * domain 0, slot 0, function 0, bus = VDEV_BUS_BASE + device.  View-aware by construction:
 * VDEV_BUS_BASE already moves with VDEV_NODE, so a node's own buses resolve and no other
 * node's do.  Both spellings the real driver accepts are resolved ("0000:0b:00.0" and
 * "0b:00.0"); anything else is forwarded, so a real bus id still works when one is asked
 * for.  There is deliberately NO second copy of the bus arithmetic here -- a duplicated
 * formula is how these two functions drift apart again.
 */
CUresult cuDeviceGetByPCIBusId(CUdevice *dev, const char *pciBusId) {
    if (!dev || !pciBusId) return CUDA_ERROR_INVALID_VALUE;
    unsigned domain = 0, bus = 0, slot = 0, func = 0;
    int n = sscanf(pciBusId, "%x:%x:%x.%x", &domain, &bus, &slot, &func);
    if (n != 4) {
        domain = 0;
        n = sscanf(pciBusId, "%x:%x.%x", &bus, &slot, &func);
        if (n != 3) return CUDA_ERROR_INVALID_VALUE;
    }
    if (domain == 0 && slot == 0 && func == 0 && bus >= VDEV_BUS_BASE &&
        bus < VDEV_BUS_BASE + (unsigned)B300_NVDEV) {
        *dev = (CUdevice)(bus - VDEV_BUS_BASE);
        return CUDA_SUCCESS;
    }
    if (real_cuDeviceGetByPCIBusId) return real_cuDeviceGetByPCIBusId(dev, pciBusId);
    return CUDA_ERROR_INVALID_DEVICE;
}

CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
    (void)dev;
    if (!bytes) return CUDA_ERROR_INVALID_VALUE;
    *bytes = (size_t)B300_TOTAL_MEM_BYTES;
    return CUDA_SUCCESS;
}
CUresult cuDeviceTotalMem(size_t *bytes, CUdevice dev) { return cuDeviceTotalMem_v2(bytes, dev); }

CUresult cuDeviceGetAttribute(int *value, CUdevice_attribute attr, CUdevice dev) {
    if (!value) return CUDA_ERROR_INVALID_VALUE;
    /* ENTRY, not just the forwarded branch: zero forwarded lines in a full run
     * would otherwise be ambiguous between "nobody asked" and "the work is not
     * flowing through this copy at all", and those have opposite fixes. */
    if (getenv("VDEV_DEBUG_ATTR"))
        fprintf(stderr, "VDEV_ATTR_ENTER dev=%d attr=%d\n", (int)dev, (int)attr);
    switch (attr) {
        case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *value = B300_SM_COUNT; return CUDA_SUCCESS;
        /* s2vc: the PCI identity attributes are PART OF THE MODEL, not a measured
         * property of the card.  Forwarding them returned the real GPU's bus, which
         * is the value NCCL put into '0000:01:00.0' in every run: the frames were
         * ncclCommInitRankFunc -> commAlloc -> ncclNvmlDeviceGetHandleByPciBusId,
         * so the id was never obtained from the runtime, the driver's PCI-bus-id
         * call, or NVML's PciInfo (all three traced at ZERO calls) -- it came from
         * THIS attribute query, forwarded. */
        case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID:
            *value = (int)(B300_PCI_BUS_BASE
                           + VDEV_NODE_OF(vdev_global((unsigned)dev)) * B300_PCI_BUS_NODE_STRIDE
                           + VDEV_LOCAL_OF(vdev_global((unsigned)dev)));
            return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: *value = 0; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: *value = 0; return CUDA_SUCCESS;
        default: break;   /* compute capability, memory clocks, everything measured: real */
    }
    CUdevice real_dev = 0;   /* aliasing: every virtual device IS device 0 */
    if (real_cuDeviceGetAttribute) {
        CUresult rc = real_cuDeviceGetAttribute(value, attr, real_dev);
        if (getenv("VDEV_DEBUG_ATTR"))
            fprintf(stderr, "VDEV_DRV_ATTR dev=%d attr=%d rc=%d value=%d\n",
                    (int)dev, (int)attr, (int)rc, (int)*value);
        return rc;
    }
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuMemGetInfo_v2(size_t *free_b, size_t *total_b) {
    if (!free_b || !total_b) return CUDA_ERROR_INVALID_VALUE;
    size_t f = 0, t = 0;
    CUresult rc = real_cuMemGetInfo_v2(&f, &t);
    if (rc != CUDA_SUCCESS) return rc;
    *free_b = f;            /* real free: the allocator must not over-commit */
    *total_b = (size_t)B300_TOTAL_MEM_BYTES;   /* identity */
    return CUDA_SUCCESS;
}
CUresult cuMemGetInfo(size_t *f, size_t *t) { return cuMemGetInfo_v2(f, t); }

/* ---------- contexts: created on the REAL device, per virtual device ---------- */
#define MAX_CTX (B300_NVDEV_TOTAL)   /* MAX, not the view: the table must hold any view */
static CUcontext ctx_of[MAX_CTX];

CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    if (dev < 0 || dev >= vdev_view_count()) return CUDA_ERROR_INVALID_DEVICE;
    CUresult rc = real_cuDevicePrimaryCtxRetain(pctx, 0);
    if (rc == CUDA_SUCCESS) ctx_of[dev] = *pctx;
    return rc;
}

CUresult cuDevicePrimaryCtxRelease_v2(CUdevice dev) {
    (void)dev;
    return real_cuDevicePrimaryCtxRelease_v2(0);
}
CUresult cuDevicePrimaryCtxRelease(CUdevice dev) { return cuDevicePrimaryCtxRelease_v2(dev); }

CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned *flags, int *active) {
    (void)dev;
    return real_cuDevicePrimaryCtxGetState(0, flags, active);
}

CUresult cuDevicePrimaryCtxSetFlags_v2(CUdevice dev, unsigned flags) {
    (void)dev;
    return real_cuDevicePrimaryCtxSetFlags_v2(0, flags);
}

CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned flags, CUdevice dev) {
    if (dev < 0 || dev >= vdev_view_count()) return CUDA_ERROR_INVALID_DEVICE;
    return real_cuCtxCreate_v2(pctx, flags, 0);   /* alias to the real device */
}
CUresult cuCtxCreate(CUcontext *pctx, unsigned flags, CUdevice dev) { return cuCtxCreate_v2(pctx, flags, dev); }

/* ---------- the resolver torch actually uses ---------- */
static void *override_for(const char *name) {
    struct { const char *n; void *p; } table[] = {
        {"cuInit", (void *)cuInit}, {"cuDriverGetVersion", (void *)cuDriverGetVersion},
        {"cuDeviceGetCount", (void *)cuDeviceGetCount}, {"cuDeviceGet", (void *)cuDeviceGet},
        {"cuDeviceGetName", (void *)cuDeviceGetName}, {"cuDeviceGetUuid", (void *)cuDeviceGetUuid},
        {"cuDeviceGetPCIBusId", (void *)cuDeviceGetPCIBusId},
        /* s2vc: the _v2 spelling is what NCCL/torch actually call; leaving it to the
         * forwarder returned the REAL gpu bus id, which NVML then could not resolve. */
        {"cuDeviceGetPCIBusId_v2", (void *)cuDeviceGetPCIBusId},
        /* gpu-sim-qtd8: the reverse lookup must accept exactly what the forward
         * spelling publishes, or the shim contradicts its own identity. */
        {"cuDeviceGetByPCIBusId", (void *)cuDeviceGetByPCIBusId},
        {"cuDeviceGetAttribute", (void *)cuDeviceGetAttribute},
        {"cuDeviceTotalMem_v2", (void *)cuDeviceTotalMem_v2},
        {"cuDeviceTotalMem", (void *)cuDeviceTotalMem},
        {"cuMemGetInfo_v2", (void *)cuMemGetInfo_v2}, {"cuMemGetInfo", (void *)cuMemGetInfo},
        {"cuDevicePrimaryCtxRetain", (void *)cuDevicePrimaryCtxRetain},
        {"cuDevicePrimaryCtxRelease_v2", (void *)cuDevicePrimaryCtxRelease_v2},
        {"cuDevicePrimaryCtxRelease", (void *)cuDevicePrimaryCtxRelease},
        {"cuDevicePrimaryCtxGetState", (void *)cuDevicePrimaryCtxGetState},
        {"cuDevicePrimaryCtxSetFlags_v2", (void *)cuDevicePrimaryCtxSetFlags_v2},
        {"cuCtxCreate_v2", (void *)cuCtxCreate_v2}, {"cuCtxCreate", (void *)cuCtxCreate},
    };
    for (size_t i = 0; i < sizeof table / sizeof table[0]; i++)
        if (strcmp(table[i].n, name) == 0) return table[i].p;
    return NULL;
}

CUresult cuGetProcAddress_v2(const char *name, void **fn, int ver, cuuint64_t flags,
                            CUdriverProcAddressQueryResult *status) {
    void *mine = override_for(name);
    /* s2vc: NCCL's wheel statically links a CUDA runtime (nm shows a LOCAL
     * cudaDeviceGetPCIBusId at 0x3544d0 and getBusId calls it directly), so its
     * bus id cannot be intercepted at the symbol level.  If it resolves driver
     * entry points HERE instead, this log names what it asked for and whether we
     * answered -- the difference between unreachable and reachable-but-filled-
     * elsewhere. */
    if (getenv("VDEV_DEBUG_PROC"))
        fprintf(stderr, "VDEV_PROC %s -> %s\n", name, mine ? "ours" : "real");
    if (mine) {
        if (fn) *fn = mine;
        if (status) *status = CU_GET_PROC_ADDRESS_SUCCESS;
        return CUDA_SUCCESS;
    }
    if (real_cuGetProcAddress_v2) return real_cuGetProcAddress_v2(name, fn, ver, flags, status);
    return real_cuGetProcAddress(name, fn, ver, flags, status);
}

/* the header's own spelling: cuGetProcAddress IS the v2 entry point */
CUresult cuGetProcAddress(const char *name, void **fn, int ver, cuuint64_t flags,
                          CUdriverProcAddressQueryResult *status) {
    return cuGetProcAddress_v2(name, fn, ver, flags, status);
}
