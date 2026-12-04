/* cudart.c -- libcudart interposer for the 7q3w.4 virtual B300 node.
 *
 * WHY THIS EXISTS (PI measurement, 2026-11-22 17:43Z): torch is NOT statically
 * linked against cudart.  libtorch_cuda.so imports cudaGetDeviceCount and has
 * NEEDED libcudart.so.13; a three-line interposer on cudaGetDeviceCount binds.
 * With the NVML shim returning 8, device_count() is 8, but torch.cuda.init()
 * then fails 'invalid device ordinal' because cudart still sees one real device.
 * This shim makes cudart's count/properties/set/get agree with the NVML view.
 *
 * WHAT IS MODELLED: count, name, HBM capacity, PCI bus id, SM count.
 * WHAT IS FORWARDED: compute capability (the real GPU is 12.0; a virtual 10.3
 * would build kernels this GPU cannot run), free memory (the allocator must see
 * real free bytes), and every function not overridden (the real libcudart is
 * still the NEEDED library; this shim only preempts the named entry points).
 *
 * Install with LD_PRELOAD (not as libcudart.so.13): the real runtime must still
 * load, and the overrides call its functions directly.
 */
#define _GNU_SOURCE
#include "b300_spec.h"
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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

#include <string.h>

/* gpu-sim-qtd8: when this library stands in AS libcudart.so.13 -- torch's DT_NEEDED names
 * it, so the RUNTIME answers from here and the driver's count and the runtime's count can
 * agree in one process -- the real runtime can no longer be reached by soname: a lookup of
 * "libcudart.so.13" matches OUR map and hands the shim back to itself (measured: every
 * forwarded call recursed and python died with SIGSEGV).  The generated forwarders load the
 * real library with dlmopen into a new namespace and export qtd8_real_cudart_handle() for
 * it; dlsym(RTLD_DEFAULT) finds that function ONLY when the forwarders are linked, so the
 * original LD_PRELOAD-only build keeps its old path.
 *
 * A weak DATA symbol was tried first and is wrong here: an undefined weak variable in a
 * shared library did not read as NULL, and every arm that preloads the shim without the
 * forwarders (A and C) started dying in cudaGetDeviceProperties -- measured, then removed.
 */
static void *real_cudart(void) {
    static void *ns = NULL;
    static int looked = 0;
    if (!looked) {
        looked = 1;
        void *(*get)(void) = (void *(*)(void))dlsym(RTLD_DEFAULT, "qtd8_real_cudart_handle");
        if (get) ns = get();          /* the dlmopen namespace, when forwarders are linked */
    }
    if (ns) return ns;
    static void *h = NULL;
    if (!h) {
        /* s2vc: NEVER resolve the real runtime by name once this shim occupies
         * that name -- dlopen("libcudart.so.13") then returns OURSELVES, so every
         * override called itself and died of stack exhaustion inside dlsym.
         * CUDA_REAL_LIB is an absolute path to an untouched (soname-rewritten)
         * copy of the wheel's library.  RTLD_DEEPBIND keeps the real runtime's
         * own internal calls bound to itself. */
        const char *p = getenv("CUDA_REAL_LIB");
        h = dlopen(p ? p : "libcudart.so.13",
                   RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
        if (!h) {
            fprintf(stderr, "cudart shim: cannot load the real runtime (%s): %s\n",
                    p ? p : "libcudart.so.13", dlerror());
        }
        /* tbc7: THE HANDLE MUST NOT BE US. Everything above is advice; this is the guard.  When this shim
         * is installed under the name libcudart.so.13 -- which experiments/gpu-sim-7q3w.2/arm_2rank.sh:51
         * and gpu-sim-7q3w.3/gpu_arm.sh:111 both do, and which the 7q3w.4 template did until this bead --
         * dlopen("libcudart.so.13") returns OUR OWN object, every override calls itself, and the process dies
         * of stack exhaustion inside dlsym with no message at all (measured: coredumpctl 1486361 shows
         * "cudaSetDevice (libcudart.so.13 + 0xf300)" -> +0xf30c repeating).  Compare the object the handle
         * actually resolves to against our own, and REFUSE with a sentence the next person can act on. */
        if (h) {
            Dl_info self_info, got_info;
            void *probe = dlsym(h, "cudaSetDevice");
            if (probe && dladdr((void *) real_cudart, &self_info) &&
                dladdr(probe, &got_info) && self_info.dli_fbase == got_info.dli_fbase) {
                fprintf(stderr,
                        "cudart shim: REFUSING to resolve RTLD_NEXT to itself: the library loaded as the "
                        "real runtime (%s) IS this shim. Do not install this shim as libcudart.so.13; set "
                        "CUDA_REAL_LIB to an untouched copy of the real runtime instead.\n",
                        p ? p : "libcudart.so.13");
                abort();
            }
        }
    }
    return h;
}
#define REAL(name) dlsym(real_cudart(), name)

static __thread int vdev_current = 0;

static unsigned vdev_node(void) {
    const char *e = getenv("VDEV_NODE");
    int n = e ? atoi(e) : 0;
    if (n < 0 || n >= B300_NODES) n = 0;
    return (unsigned)n;
}
/* One formula for every runtime surface.  It used to be flat (VDEV_BUS_BASE +
 * device, with VDEV_BUS_BASE reading VDEV_NODE -- which the harness never sets),
 * so cudaGetDeviceProperties and cudaDeviceGetAttribute reported NODE 0's bus for
 * every device while cudaDeviceGetPCIBusId was view-aware: the runtime surface
 * disagreed with itself inside one rank (reviewer, 6d01b647). */
#define VDEV_BUS_OF(i) (B300_PCI_BUS_BASE + \
                        VDEV_NODE_OF(vdev_global((unsigned)(i))) * B300_PCI_BUS_NODE_STRIDE + \
                        VDEV_LOCAL_OF(vdev_global((unsigned)(i))))

cudaError_t cudaGetDeviceCount(int *count) {
    if (!count) return cudaErrorInvalidValue;
    *count = vdev_view_count();
    return cudaSuccess;
}

cudaError_t cudaSetDevice(int device) {
    if (device < 0 || device >= vdev_view_count()) return cudaErrorInvalidDevice;
    typedef cudaError_t (*F)(int);
    F f = (F)REAL("cudaSetDevice");
    if (!f) return cudaErrorUnknown;
    cudaError_t rc = f(0);   /* every virtual device aliases the one real GPU */
    if (rc == cudaSuccess) vdev_current = device;
    return rc;
}

cudaError_t cudaGetDevice(int *device) {
    if (!device) return cudaErrorInvalidValue;
    *device = vdev_current;
    return cudaSuccess;
}

cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *prop, int device) {
    if (!prop) return cudaErrorInvalidValue;
    if (device < 0 || device >= vdev_view_count()) return cudaErrorInvalidDevice;
    typedef cudaError_t (*F)(struct cudaDeviceProp *, int);
    F f = (F)REAL("cudaGetDeviceProperties");
    if (!f) return cudaErrorUnknown;
    cudaError_t rc = f(prop, 0);   /* real properties first: capability, limits */
    if (rc != cudaSuccess) return rc;
    snprintf(prop->name, sizeof prop->name, "%s", B300_NAME);
    prop->totalGlobalMem = (size_t)B300_TOTAL_MEM_BYTES;
    prop->multiProcessorCount = B300_SM_COUNT;
    prop->pciDomainID = 0;
    prop->pciBusID = (int)VDEV_BUS_OF(device);
    prop->pciDeviceID = 0;
    /* distinct UUID per virtual device, as the driver shim does, so consumers
     * that dedupe by UUID do not collapse the eight devices into one. */
    memset(&prop->uuid, 0, sizeof prop->uuid);
    snprintf((char *)prop->uuid.bytes, sizeof prop->uuid.bytes,
             "%s-N%u-D%02u", B300_UUID_PREFIX,
             VDEV_NODE_OF(vdev_global((unsigned)device)),
             VDEV_LOCAL_OF(vdev_global((unsigned)device)));
    if (getenv("VDEV_DEBUG_PCI"))
        fprintf(stderr, "VDEV_PROPS dev=%d pciBusID=%d name=%s\n",
                device, prop->pciBusID, prop->name);
    return cudaSuccess;
}

cudaError_t cudaDeviceGetAttribute(int *value, enum cudaDeviceAttr attr, int device) {
    if (!value) return cudaErrorInvalidValue;
    if (device < 0 || device >= vdev_view_count()) return cudaErrorInvalidDevice;
    switch (attr) {
        case cudaDevAttrMultiProcessorCount: *value = B300_SM_COUNT; return cudaSuccess;
        case cudaDevAttrPciDomainId: *value = 0; return cudaSuccess;
        case cudaDevAttrPciBusId: *value = (int)VDEV_BUS_OF(device); return cudaSuccess;
        case cudaDevAttrPciDeviceId: *value = 0; return cudaSuccess;
        default: break;
    }
    typedef cudaError_t (*F)(int *, enum cudaDeviceAttr, int);
    F f = (F)REAL("cudaDeviceGetAttribute");
    cudaError_t rc = f ? f(value, attr, 0) : cudaErrorUnknown;
    if (getenv("VDEV_DEBUG_ATTR"))
        fprintf(stderr, "VDEV_RT_ATTR dev=%d attr=%d rc=%d value=%d\n",
                device, (int)attr, (int)rc, (int)*value);
    return rc;
}

cudaError_t cudaDeviceGetPCIBusId(char *pciBusId, int len, int device) {
    if (!pciBusId || len <= 0) return cudaErrorInvalidValue;
    if (device < 0 || device >= vdev_view_count()) return cudaErrorInvalidDevice;
    /* s2vc: node stride + local index, exactly like nvml's fill_pci and the
     * driver API -- a flat BASE+device disagreed with NVML and made NCCL's
     * nvmlDeviceGetHandleByPciBusId miss. */
    snprintf(pciBusId, (size_t)len, "0000:%02x:00.0", (unsigned)VDEV_BUS_OF(device));
    if (getenv("VDEV_DEBUG_PCI"))
        fprintf(stderr, "VDEV_RUNTIME_BUSID dev=%d -> %s\n", device, pciBusId);
    return cudaSuccess;
}

cudaError_t cudaMemGetInfo(size_t *freeMem, size_t *totalMem) {
    if (!freeMem || !totalMem) return cudaErrorInvalidValue;
    typedef cudaError_t (*F)(size_t *, size_t *);
    F f = (F)REAL("cudaMemGetInfo");
    if (!f) return cudaErrorUnknown;
    size_t f_real = 0, t_real = 0;
    cudaError_t rc = f(&f_real, &t_real);
    if (rc != cudaSuccess) return rc;
    *freeMem = f_real;                     /* real free: do not over-commit */
    *totalMem = (size_t)B300_TOTAL_MEM_BYTES;   /* B300 identity */
    return cudaSuccess;
}
