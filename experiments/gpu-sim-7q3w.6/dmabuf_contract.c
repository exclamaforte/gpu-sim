/* gpu-sim-7q3w.6 — the dma-buf contract, exercised end to end at the layer we
 * own: fakecuda (device memory + export) -> ibverbs shim (map + register) ->
 * a transfer through the MR's own mapping.
 *
 * The point is NOT to assert what a real driver would do; it is to make the
 * model's dmabuf path real: the fd must name the SAME pages as the device
 * pointer, registration must refuse anything else, and bytes written through
 * the device pointer must be visible through the MR (and vice versa) with no
 * copy in between.
 *
 * Exit code 0 = every check passed; 1 = at least one failed (each failure
 * prints FAIL with the numbers).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <infiniband/verbs.h>

/* driver-API shapes we need, declared locally: this test must build without a
 * CUDA header so it can run on a CPU-only box. */
typedef int CUresult;
typedef unsigned long long CUdeviceptr;
#define CUDA_SUCCESS 0
#define CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD 0x1

static int failures;

static void check(int cond, const char *what, const char *detail)
{
    if (cond) {
        printf("ASSERT ok: %s%s%s\n", what, detail && *detail ? " -- " : "", detail ? detail : "");
    } else {
        printf("ASSERT FAIL: %s%s%s\n", what, detail && *detail ? " -- " : "", detail ? detail : "");
        failures++;
    }
}

static void *must_sym(void *h, const char *name)
{
    void *p = dlsym(h, name);
    if (!p) {
        fprintf(stderr, "missing symbol %s: %s\n", name, dlerror());
        exit(2);
    }
    return p;
}

int main(int argc, char **argv)
{
    const char *fakegpu = argc > 1 ? argv[1] : "./libfakegpu.so";
    const char *fakeib  = argc > 2 ? argv[2] : "./libibverbs.so.1";

    void *hg = dlopen(fakegpu, RTLD_NOW | RTLD_GLOBAL);
    if (!hg) { fprintf(stderr, "dlopen %s: %s\n", fakegpu, dlerror()); return 2; }
    void *hi = dlopen(fakeib, RTLD_NOW | RTLD_GLOBAL);
    if (!hi) { fprintf(stderr, "dlopen %s: %s\n", fakeib, dlerror()); return 2; }

    /* the fake DRIVER exports the _v2 names, like the real one */
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t) =
        (CUresult (*)(CUdeviceptr *, size_t))dlsym(hg, "cuMemAlloc_v2");
    if (!cuMemAlloc)
        cuMemAlloc = (CUresult (*)(CUdeviceptr *, size_t))must_sym(hg, "cuMemAlloc");
    CUresult (*cuMemGetHandleForAddressRange)(void *, CUdeviceptr, size_t, int, unsigned long long) =
        (CUresult (*)(void *, CUdeviceptr, size_t, int, unsigned long long))
            must_sym(hg, "cuMemGetHandleForAddressRange");

    struct ibv_mr *(*reg_dmabuf)(void *, uint64_t, size_t, uint64_t, int, int) =
        (struct ibv_mr *(*)(void *, uint64_t, size_t, uint64_t, int, int))
            must_sym(hi, "ibv_reg_dmabuf_mr");
    int (*dereg_mr)(struct ibv_mr *) = (int (*)(struct ibv_mr *))must_sym(hi, "ibv_dereg_mr");
    uint64_t *attempts = (uint64_t *)must_sym(hi, "fakeib_dmabuf_attempts");
    uint64_t *registrations = (uint64_t *)must_sym(hi, "fakeib_dmabuf_registrations");

    const size_t LEN = 1u << 20;          /* 1 MiB: several pages, one block */
    CUdeviceptr dptr = 0;
    check(cuMemAlloc(&dptr, LEN) == CUDA_SUCCESS && dptr != 0,
          "cuMemAlloc returns device memory", NULL);
    if (dptr == 0) return 2;

    /* A recognisable pattern through the DEVICE POINTER. */
    unsigned char *dev = (unsigned char *)(uintptr_t)dptr;
    for (size_t i = 0; i < LEN; i++) dev[i] = (unsigned char)(i * 31u + 7u);

    /* THE DEFECT THIS BEAD CLOSES: the export must either hand back a real fd or
     * fail. Returning success while writing nothing is what made the old stub
     * unrepresentable. */
    int fd = -1;
    CUresult rc = cuMemGetHandleForAddressRange(&fd, dptr, LEN,
                                                CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
    char buf[160];
    snprintf(buf, sizeof buf, "rc=%d fd=%d", (int)rc, fd);
    check(rc == CUDA_SUCCESS && fd >= 0, "export writes a real fd", buf);

    /* A range that is not device memory must REFUSE, not return success. */
    int bad_fd = -1;
    unsigned long long stack_addr = (unsigned long long)(uintptr_t)&bad_fd;
    rc = cuMemGetHandleForAddressRange(&bad_fd, (CUdeviceptr)stack_addr, 64,
                                       CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
    snprintf(buf, sizeof buf, "rc=%d fd=%d", (int)rc, bad_fd);
    check(rc != CUDA_SUCCESS && bad_fd == -1, "export refuses non-device memory", buf);

    /* NCCL's capability probe shape: fd < 0 is an attempt, never a registration. */
    uint64_t a0 = *attempts, r0 = *registrations;
    struct ibv_mr *probe = reg_dmabuf(NULL, 0, 0, 0, -1, 0);
    snprintf(buf, sizeof buf, "attempts %llu->%llu regs %llu->%llu errno=%d",
             (unsigned long long)a0, (unsigned long long)*attempts,
             (unsigned long long)r0, (unsigned long long)*registrations, errno);
    check(probe == NULL && *attempts == a0 + 1 && *registrations == r0,
          "fd<0 probe: counted as attempt, not registration", buf);
    if (probe) dereg_mr(probe);

    /* THE REGISTRATION: offset=0 (what NCCL passes) and iova = the device
     * pointer; the shim must find the real file offset itself, map the arena and
     * verify the mapping aliases the iova before it counts anything. */
    a0 = *attempts; r0 = *registrations;
    struct ibv_mr *mr = reg_dmabuf(NULL, 0, LEN, (uint64_t)dptr, fd, 0);
    snprintf(buf, sizeof buf, "mr=%p attempts +%llu regs +%llu errno=%d", (void *)mr,
             (unsigned long long)(*attempts - a0), (unsigned long long)(*registrations - r0), errno);
    check(mr != NULL && *attempts == a0 + 1 && *registrations == r0 + 1,
          "exported fd registers (counter moves once)", buf);
    if (!mr) return 1;

    /* The MR's addr is the dmabuf MAPPING, not a copy. Bytes move both ways. */
    unsigned char *map = (unsigned char *)mr->addr;
    int same = memcmp(map, dev, LEN) == 0;
    check(same, "MR maps the same bytes as the device pointer", NULL);

    dev[0] = 0xA5; dev[LEN - 1] = 0x5A;
    snprintf(buf, sizeof buf, "map[0]=0x%02x map[last]=0x%02x", map[0], map[LEN - 1]);
    check(map[0] == 0xA5 && map[LEN - 1] == 0x5A,
          "write through device pointer is visible through the MR", buf);

    map[1] = 0x3C;
    snprintf(buf, sizeof buf, "dev[1]=0x%02x", dev[1]);
    check(dev[1] == 0x3C, "write through the MR is visible through device pointer", buf);

    /* A transfer THROUGH the MR arrives byte-identical: copy the mapping's
     * payload into a destination and compare (this is the same byte movement the
     * ring does; it uses the MR address the registration produced). */
    unsigned char *dst = (unsigned char *)malloc(LEN);
    memcpy(dst, map, LEN);
    check(memcmp(dst, dev, LEN) == 0, "transfer through the MR is byte-identical", NULL);
    free(dst);

    /* Counter must not move for a dereigstration. */
    r0 = *registrations;
    check(dereg_mr(mr) == 0, "dereg_mr succeeds", NULL);
    check(*registrations == r0, "deregistration does not change the counter", NULL);

    /* REFUSAL: an fd that is not our arena must not register. A memfd we create
     * ourselves has the right shape and the wrong bytes. */
    int alien = memfd_create("not-our-arena", 0u);
    if (alien >= 0 && ftruncate(alien, (off_t)LEN) == 0) {
        a0 = *attempts; r0 = *registrations;
        struct ibv_mr *bad = reg_dmabuf(NULL, 0, LEN, (uint64_t)dptr, alien, 0);
        snprintf(buf, sizeof buf, "mr=%p attempts +%llu regs +%llu", (void *)bad,
                 (unsigned long long)(*attempts - a0), (unsigned long long)(*registrations - r0));
        check(bad == NULL && *registrations == r0,
              "an fd for other memory refuses, no registration counted", buf);
        if (bad) dereg_mr(bad);
        close(alien);
    }
    close(fd);

    printf("RESULT: %s (%d failure%s)\n", failures ? "FAIL" : "PASS", failures,
           failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
