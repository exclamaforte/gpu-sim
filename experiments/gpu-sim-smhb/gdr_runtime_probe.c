/* gpu-sim-smhb: ask the fake RUNTIME for the driver entry point, like NCCL does.
 *
 * The bridge this asserts is the one 7q3w.6 closed: the runtime forwards
 * cudaGetDriverEntryPoint("cuMemGetHandleForAddressRange") to a handler that
 * writes a REAL memfd for memory the FAKE RUNTIME allocated. 7q3w.3's arm never
 * asked (measured: zero cudaGetDriverEntryPoint asks in its whole log), so its
 * "capability probe returned fd<0" was its own deliberately invalid fd, not a
 * verdict on the driver.
 *
 * ORDER MATTERS AND IS ASSERTED: the allocation comes from cudaMalloc (the
 * runtime), the fd from the runtime's entry point, and only then is the fd
 * registered. A counter that moves for a host pointer would prove nothing.
 *
 * argv: <libfakecuda.so> <libibverbs.so.1>
 * stdout: "ASSERT ok: ..." / "ASSERT FAIL: ..." lines, "RESULT: PASS|FAIL".
 */
#include <dlfcn.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

/* The ABI constants come from the REAL CUDA header, never from a hand-rolled
 * copy: an arm that passes its own wrong enum value and blames the driver is
 * the 7q3w.3 defect one layer up.  This probe was measured doing exactly that
 * -- it carried `#define CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD 0x2` while the
 * header says 0x1 (cuda.h:4347), so the handler saw an unknown handle type,
 * refused, and never called the export.  The build now gets -I $CUDA_INC and
 * uses the header's values, so a wrong constant cannot compile. */
#include <cuda.h>

/* The verbs side's struct layout ALSO comes from the header the shim is built
 * against (tests/test_smhb_gdr_through_runtime.py passes the same -I): a
 * hand-rolled `struct ibv_mr { void *addr; ... }` read the wrong offsets, so
 * the probe dereferenced a NULL it had invented. */
#include "nccl/ibvcore.h"

static int failures;
static void check(int ok, const char *what, const char *detail)
{
    printf("ASSERT %s: %s%s%s\n", ok ? "ok" : "FAIL", what,
           detail ? " -- " : "", detail ? detail : "");
    /* stdout is block-buffered when it is not a tty: an arm whose result must
     * be read in order against the library's stderr diagnostics has to flush. */
    fflush(stdout);
    if (!ok) failures++;
}

static void *must_sym(void *h, const char *name)
{
    void *p = dlsym(h, name);
    if (!p) { fprintf(stderr, "missing symbol %s: %s\n", name, dlerror()); exit(2); }
    return p;
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s libfakecuda.so libibverbs.so.1\n", argv[0]); return 2; }
    void *hg = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    if (!hg) { fprintf(stderr, "dlopen %s: %s\n", argv[1], dlerror()); return 2; }
    void *hi = dlopen(argv[2], RTLD_NOW | RTLD_GLOBAL);
    if (!hi) { fprintf(stderr, "dlopen %s: %s\n", argv[2], dlerror()); return 2; }

    /* RTLD_DEFAULT, not the handle: a NEGATIVE CONTROL preloads its own
     * cudaGetDriverEntryPoint and must be able to shadow the runtime's. */
    /* the fake RUNTIME's allocator (its pool is what the export handler can turn into a memfd) */
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t) =
        (CUresult (*)(CUdeviceptr *, size_t))must_sym(hg, "cuMemAlloc_v2")  /* the exported name; plain cuMemAlloc is not in this lib */;
    CUresult (*entry)(const char *, void **, unsigned long long, int *) =
        (CUresult (*)(const char *, void **, unsigned long long, int *))dlsym(RTLD_DEFAULT, "cudaGetDriverEntryPoint");
    if (!entry) entry = (CUresult (*)(const char *, void **, unsigned long long, int *))must_sym(hg, "cudaGetDriverEntryPoint");

    /* the SHIM's own prototype, over the SHIM's own struct layout (see the
     * #include above): a hand-rolled ibv_mr read the wrong offsets and made
     * mr->addr NULL, which this probe then dereferenced -- measured as a
     * SIGSEGV after the registration assertion PASSED. */
    struct ibv_mr *(*reg_dmabuf)(struct ibv_pd *, uint64_t, size_t, uint64_t, int, int) =
        (struct ibv_mr *(*)(struct ibv_pd *, uint64_t, size_t, uint64_t, int, int))must_sym(hi, "ibv_reg_dmabuf_mr");
    uint64_t *attempts = (uint64_t *)must_sym(hi, "fakeib_dmabuf_attempts");
    uint64_t *registrations = (uint64_t *)must_sym(hi, "fakeib_dmabuf_registrations");

    const size_t LEN = 1u << 20;
    char buf[192];

    /* (2) POPULATION: the memory is allocated by the FAKE RUNTIME's pool -- not a
     * host pointer, which would make a moving counter prove nothing about export. */
    CUdeviceptr dptr = 0;
    CUresult rc = cuMemAlloc(&dptr, LEN);
    void *dev = (void *)(uintptr_t)dptr;
    snprintf(buf, sizeof buf, "rc=%d dptr=0x%llx len=%zu", (int)rc,
             (unsigned long long)dptr, LEN);
    check(rc == CUDA_SUCCESS && dptr != 0, "the buffer came from the fake RUNTIME's pool (cuMemAlloc)", buf);
    if (!dev) { printf("RESULT: FAIL (%d failures)\n", failures); return 1; }

    /* non-trivial contents: a zero-filled buffer transfers identically through a broken path */
    unsigned char *p = (unsigned char *)dev;
    for (size_t i = 0; i < LEN; i++) p[i] = (unsigned char)(i * 131u + 17u);

    /* (1) THE ASK, by name, exactly as NCCL makes it. The runtime prints the ask
     * on stderr, which is the LINE the arm asserts on. */
    void *fp = NULL;
    int supported = 0;
    rc = entry("cuMemGetHandleForAddressRange", &fp, 0, &supported);
    snprintf(buf, sizeof buf, "rc=%d fp=%p supported=%d", (int)rc, fp, supported);
    check(rc == CUDA_SUCCESS && fp != NULL && supported == 1,
          "cudaGetDriverEntryPoint forwards cuMemGetHandleForAddressRange", buf);
    if (!fp) { printf("RESULT: FAIL (%d failures)\n", failures); return 1; }

    /* (1) THE HANDLE: a real fd for runtime-allocated memory. */
    int fd = -1;
    rc = ((CUresult (*)(void *, CUdeviceptr, size_t, int, unsigned long long))fp)(
        &fd, (CUdeviceptr)(uintptr_t)dev, LEN, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
    snprintf(buf, sizeof buf, "rc=%d fd=%d handleType=0x%x", (int)rc, fd,
             (unsigned)CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD);
    check(rc == CUDA_SUCCESS && fd >= 0, "the forwarded entry point hands back a REAL fd", buf);
    /* DISCRIMINATOR: the same export asked of the DRIVER's own symbol in the same
     * process, on the same pointer. If this one succeeds while the forwarded one
     * fails, the runtime's handler and the driver's export are not the same path. */
    {
        int dfd = -1;
        CUresult (*direct)(void *, CUdeviceptr, size_t, int, unsigned long long) =
            (CUresult (*)(void *, CUdeviceptr, size_t, int, unsigned long long))
                dlsym(hg, "cuMemGetHandleForAddressRange");
        CUresult drc = direct ? direct(&dfd, (CUdeviceptr)(uintptr_t)dev, LEN,
                                       CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0) : -1;
        snprintf(buf, sizeof buf, "rc=%d fd=%d", (int)drc, dfd);
        printf("DIAGNOSTIC: direct driver export on the same pointer -- %s\n", buf);
        if (drc == CUDA_SUCCESS && dfd >= 0 && fd < 0) {
            fprintf(stderr, "DISCRIMINATOR: direct export works, forwarded does not -> the runtime's "
                            "handler is NOT the driver's export path\n");
        }
    }
    if (fd < 0) { printf("RESULT: FAIL (%d failures)\n", failures); return 1; }

    /* (2) THE COUNTER, for that fd. */
    uint64_t a0 = *attempts, r0 = *registrations;
    struct ibv_mr *mr = reg_dmabuf(NULL, 0, LEN, (uint64_t)(uintptr_t)dev, fd, 0);
    snprintf(buf, sizeof buf, "mr=%p regs %llu->%llu errno=%d", (void *)mr,
             (unsigned long long)r0, (unsigned long long)*registrations, errno);
    check(mr != NULL && *registrations == r0 + 1,
          "registering THAT fd moves the dmabuf counter", buf);
    if (!mr) { printf("RESULT: FAIL (%d failures)\n", failures); return 1; }

    /* (3) THE BYTES, both directions, through the MR mapping. A NULL mapping
     * is a measured REFUSAL, reported as such -- never a crash: an arm that
     * dies cannot say which assertion it was on. */
    unsigned char *map = (unsigned char *)mr->addr;
    check(map && memcmp(map, dev, LEN) == 0, "the MR maps the same bytes as the runtime allocation",
          map ? NULL : "mr->addr is NULL");
    if (!map) { printf("RESULT: FAIL (%d failures)\n", failures); return 1; }
    map[0] = 0xA5; map[LEN - 1] = 0x5A;
    check(p[0] == 0xA5 && p[LEN - 1] == 0x5A, "writes through the MR are visible through the runtime pointer", NULL);
    p[1] = 0x3C;
    check(map[1] == 0x3C, "writes through the runtime pointer are visible through the MR", NULL);
    check(memcmp(map, dev, LEN) == 0, "transfer through the MR is byte-identical", NULL);

    printf("RESULT: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
