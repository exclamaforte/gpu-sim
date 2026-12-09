/* nccl_gdr_arm.c -- gpu-sim-smhb: NCCL's GDR/dmabuf path, made OURS.
 *
 * Two ranks, two processes, real NCCL (v2.32.6) on the fake CUDA layer.  The
 * bead's three acceptance assertions are all measured HERE, at arm level:
 *
 *   1. the runtime's cudaGetDriverEntryPointByVersion answers NCCL's ask for
 *      cuMemGetHandleForAddressRange (the arm asks the same way NCCL does and
 *      shows the request in the runtime's log);
 *   2. the export produces a REAL fd for memory cudaMalloc (the fake runtime)
 *      allocated, and the ibverbs shim registers it (dmabuf_registrations > 0
 *      is asserted by the launcher from the shim's own counter dump, and the
 *      arm asserts the buffer is fake-runtime memory first);
 *   3. a transfer through that registered MR is BYTE-IDENTICAL to the source
 *      (ncclSend/ncclRecv between the two ranks, memcmp of the received
 *      pattern).
 *
 * Machine-checkable output (one line per assertion):
 *   ARM ok buffer fake-runtime ptr=<p> bytes=<n>
 *   ARM ok entrypoint ask symbol=cuMemGetHandleForAddressRange supported=1
 *   ARM ok runtime export fd=<n> file_bytes=<n>
 *   ARM ok p2p byte-identical rank=<r> bytes=<n>
 *   ARM ok allreduce n=<n> bad=0
 *   ARM OK rank=<r>          (or ARM FAIL ... / exit 1)
 *
 * The framework (unique-id file, one device per rank, UTS namespaces) is the
 * same recipe 7q3w.3 proved: rank 0 writes $NCCL_ARM_DIR/id.bin atomically,
 * rank 1 polls for it.
 */
#define _GNU_SOURCE
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <errno.h>
#include <nccl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int failures;
#define CHECK(cond, ...) do {                                          \
    if (!(cond)) { fprintf(stderr, "ARM FAIL %s:%d: ", __FILE__, __LINE__); \
                   fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); \
                   failures++; }                                       \
} while (0)
#define OKLINE(...) do { printf("ARM ok "); printf(__VA_ARGS__); printf("\n"); } while (0)

#define NCCLCHECK(call) do {                                           \
    ncclResult_t r_ = (call);                                          \
    if (r_ != ncclSuccess) {                                            \
        fprintf(stderr, "ARM FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, \
                #call, ncclGetErrorString(r_));                        \
        failures++;                                                    \
    }                                                                  \
} while (0)

#define CUDACHECK(call) do {                                           \
    cudaError_t e_ = (call);                                           \
    if (e_ != cudaSuccess) {                                           \
        fprintf(stderr, "ARM FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, \
                #call, cudaGetErrorString(e_));                        \
        failures++;                                                    \
    }                                                                  \
} while (0)

typedef int (*gep_ver_fn)(const char *, void **, unsigned int,
                          unsigned long long, int *);
typedef int (*export_fn)(void *handle, unsigned long long dptr, size_t size,
                         int handle_type, unsigned long long flags);
typedef int (*pool_is_fake_fn)(const void *p);

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int write_id(const char *dir, ncclUniqueId *uid)
{
    char path[512], tmp[512];
    snprintf(path, sizeof path, "%s/id.bin", dir);
    snprintf(tmp, sizeof tmp, "%s/id.bin.tmp", dir);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    int ok = fwrite(uid, sizeof *uid, 1, f) == 1;
    fclose(f);
    if (!ok) return -1;
    return rename(tmp, path);
}

static int wait_id(const char *dir, ncclUniqueId *uid, double timeout_s)
{
    char path[512];
    snprintf(path, sizeof path, "%s/id.bin", dir);
    double deadline = now_s() + timeout_s;
    while (now_s() < deadline) {
        FILE *f = fopen(path, "rb");
        if (f) {
            size_t n = fread(uid, sizeof *uid, 1, f);
            fclose(f);
            if (n == 1) return 0;
        }
        struct timespec ts = {0, 20 * 1000 * 1000};
        nanosleep(&ts, NULL);
    }
    return -1;
}

/* deterministic pattern: rank 0 and rank 1 differ, and the receiver can build
 * the sender's expected bytes without talking to it */
static void fill_pattern(unsigned char *p, size_t n, int owner)
{
    uint64_t x = 0x9e3779b97f4a7c15ull ^ (uint64_t)(owner + 1) * 0xbf58476d1ce4e5b9ull;
    for (size_t i = 0; i < n; i++) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        p[i] = (unsigned char)(x & 0xff);
    }
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s <rank> <world> [bytes]\n", argv[0]);
        return 2;
    }
    int rank = atoi(argv[1]);
    int world = atoi(argv[2]);
    size_t bytes = argc > 3 ? (size_t)strtoull(argv[3], NULL, 10) : (1u << 20);

    const char *dir = getenv("NCCL_ARM_DIR");
    if (!dir || !*dir) { fprintf(stderr, "ARM FAIL NCCL_ARM_DIR unset\n"); return 2; }
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    /* ---- the ask, exactly as NCCL makes it ------------------------------- */
    void *rt = dlopen("libcudart.so.13", RTLD_NOW | RTLD_LOCAL);
    CHECK(rt != NULL, "dlopen libcudart.so.13: %s", dlerror());
    gep_ver_fn gep = rt ? (gep_ver_fn)dlsym(rt, "cudaGetDriverEntryPointByVersion") : NULL;
    CHECK(gep != NULL, "runtime exports cudaGetDriverEntryPointByVersion");
    if (!gep) return 1;

    void *p = NULL;
    int supported = -1;
    int rc = gep("cuMemGetHandleForAddressRange", &p, 11070u, 0ull, &supported);
    CHECK(rc == 0 && p != NULL && supported == 1,
          "entrypoint cuMemGetHandleForAddressRange -> rc=%d ptr=%p supported=%d",
          rc, p, supported);
    if (rc == 0 && p && supported == 1)
        OKLINE("entrypoint ask symbol=cuMemGetHandleForAddressRange supported=1");

    /* ---- device memory from the FAKE runtime ----------------------------- */
    int cuda_dev = 0;
    if (getenv("ARM_CUDA_DEV")) cuda_dev = atoi(getenv("ARM_CUDA_DEV"));
    CUDACHECK(cudaSetDevice(cuda_dev));
    {
        int ndev = -1;
        CUDACHECK(cudaGetDeviceCount(&ndev));
        printf("ARM note rank=%d cuda_device=%d devices_visible=%d\n", rank, cuda_dev, ndev);
        CHECK(ndev >= world, "only %d CUDA devices visible for world %d", ndev, world);
    }

    unsigned char *d_send = NULL, *d_recv = NULL;
    CUDACHECK(cudaMalloc((void **)&d_send, bytes));
    CUDACHECK(cudaMalloc((void **)&d_recv, bytes));
    if (!d_send || !d_recv) return 1;

    /* the memory NCCL will register must be the fake runtime's pool */
    pool_is_fake_fn is_fake = rt ? (pool_is_fake_fn)dlsym(rt, "fg_pool_is_fake") : NULL;
    CHECK(is_fake != NULL, "runtime exports fg_pool_is_fake");
    if (is_fake) {
        int f1 = is_fake(d_send), f2 = is_fake(d_recv);
        CHECK(f1 && f2, "cudaMalloc memory is fake-runtime memory (send=%d recv=%d)", f1, f2);
        if (f1 && f2)
            OKLINE("buffer fake-runtime ptr=%p bytes=%zu", (void *)d_send, bytes);
    }

    /* the runtime-side export on THAT SAME memory: a real fd or nothing */
    if (p) {
        export_fn ex = (export_fn)p;
        int fd = -1;
        rc = ex(&fd, (unsigned long long)(uintptr_t)d_send, bytes, 0x1 /* DMA_BUF_FD */, 0ull);
        CHECK(rc == 0 && fd >= 0, "runtime export of the arm's own buffer -> rc=%d fd=%d", rc, fd);
        if (rc == 0 && fd >= 0) {
            struct stat st;
            long long fsz = fstat(fd, &st) == 0 ? (long long)st.st_size : -1;
            OKLINE("runtime export fd=%d file_bytes=%lld", fd, fsz);
            close(fd);
        }
    }

    /* ---- NCCL ------------------------------------------------------------ */
    ncclUniqueId uid;
    if (rank == 0) {
        NCCLCHECK(ncclGetUniqueId(&uid));
        if (write_id(dir, &uid) != 0) { perror("write id"); return 2; }
    } else if (wait_id(dir, &uid, 120.0) != 0) {
        fprintf(stderr, "ARM FAIL rank %d: no ncclUniqueId from rank 0\n", rank);
        return 2;
    }

    ncclComm_t comm = NULL;
    NCCLCHECK(ncclCommInitRank(&comm, world, uid, rank));
    if (failures) return 1;
    OKLINE("init rank=%d world=%d", rank, world);

    unsigned char *h_send = malloc(bytes), *h_expect = malloc(bytes), *h_recv = malloc(bytes);
    if (!h_send || !h_expect || !h_recv) { perror("malloc"); return 2; }
    fill_pattern(h_send, bytes, rank);          /* what I send */
    fill_pattern(h_expect, bytes, 1 - rank);    /* what the peer sends */
    CUDACHECK(cudaMemcpy(d_send, h_send, bytes, cudaMemcpyHostToDevice));

    /* warmup: the first collective pays QP setup, MR registration, topology */
    NCCLCHECK(ncclAllReduce(d_send, d_recv, bytes, ncclUint8, ncclSum, comm, NULL));
    CUDACHECK(cudaDeviceSynchronize());

    /* ---- the data path: peer-to-peer, byte-identical --------------------- */
    int peer = 1 - rank;
    ncclGroupStart();
    NCCLCHECK(ncclSend(d_send, bytes, ncclUint8, peer, comm, NULL));
    NCCLCHECK(ncclRecv(d_recv, bytes, ncclUint8, peer, comm, NULL));
    ncclGroupEnd();
    CUDACHECK(cudaDeviceSynchronize());
    CUDACHECK(cudaMemcpy(h_recv, d_recv, bytes, cudaMemcpyDeviceToHost));
    {
        size_t bad = 0;
        for (size_t i = 0; i < bytes; i++) if (h_recv[i] != h_expect[i]) bad++;
        CHECK(bad == 0, "%zu of %zu bytes differ from the peer's source pattern", bad, bytes);
        if (bad == 0)
            OKLINE("p2p byte-identical rank=%d bytes=%zu", rank, bytes);
        else
            printf("ARM bad p2p rank=%d bad=%zu bytes=%zu\n", rank, bad, bytes);
    }

    /* ---- the collective path still works -------------------------------- */
    {
        size_t n = bytes / sizeof(float);
        float *f_in = NULL, *f_out = NULL;
        CUDACHECK(cudaMalloc((void **)&f_in, bytes));
        CUDACHECK(cudaMalloc((void **)&f_out, bytes));
        float *hf = malloc(bytes), *ho = malloc(bytes);
        if (f_in && f_out && hf && ho) {
            for (size_t i = 0; i < n; i++) hf[i] = (float)(rank + 1);
            CUDACHECK(cudaMemcpy(f_in, hf, bytes, cudaMemcpyHostToDevice));
            NCCLCHECK(ncclAllReduce(f_in, f_out, n, ncclFloat, ncclSum, comm, NULL));
            CUDACHECK(cudaDeviceSynchronize());
            CUDACHECK(cudaMemcpy(ho, f_out, bytes, cudaMemcpyDeviceToHost));
            size_t bad = 0;
            for (size_t i = 0; i < n; i++) if (ho[i] != 3.0f) bad++;
            CHECK(bad == 0, "%zu of %zu allreduce elements are not 3.0", bad, n);
            if (bad == 0) OKLINE("allreduce n=%zu bad=0", n);
            cudaFree(f_in);
            cudaFree(f_out);
            free(hf);
            free(ho);
        }
    }

    ncclCommDestroy(comm);
    cudaFree(d_send);
    cudaFree(d_recv);
    free(h_send);
    free(h_expect);
    free(h_recv);
    if (failures) { fprintf(stderr, "ARM FAILED: %d failure(s)\n", failures); return 1; }
    OKLINE("ARM OK rank=%d", rank);
    return 0;
}
