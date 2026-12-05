/* gpu-sim-9pa0: busbw of a REAL NCCL ring all-reduce behind the interposer, per rank.
 *
 *   nccl_allreduce_bw <rank> <world> <nbytes> <iters>
 *
 * Every rank prints ONE line the record parses:
 *   BW rank=<r> world=<w> nbytes=<n> iters=<i> elapsed_s=<t> busbw_gbps=<b> bad=<k>
 * with busbw = 2*(world-1)/world * nbytes*iters / elapsed  (NCCL's own all-reduce busbw formula, so the
 * number can be compared with nccl-tests rather than with a formula invented here).
 *
 * This is a MEASUREMENT program, not a correctness program: 7q3w.5 already asserts exact numerics. The
 * value check here exists only so a fast wrong answer cannot be reported as a fast right one (bad= must be 0).
 */
#include <cuda_runtime.h>
#include <nccl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int failures;
#define CK(cond, ...) do { if (!(cond)) { fprintf(stderr, "BW FAIL "); fprintf(stderr, __VA_ARGS__); \
    fprintf(stderr, "\n"); return 2; } } while (0)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

static int write_id(const char *dir, const ncclUniqueId *uid) {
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

static int wait_id(const char *dir, ncclUniqueId *uid, double timeout_s) {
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

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <rank> <world> <nbytes> <iters>\n", argv[0]);
        return 2;
    }
    int rank = atoi(argv[1]);
    int world = atoi(argv[2]);
    size_t nbytes = (size_t) strtoull(argv[3], NULL, 10);
    int iters = atoi(argv[4]);
    CK(nbytes > 0 && iters > 0, "nbytes/iters must be positive");
    const char *dir = getenv("NCCL_ARM_DIR");
    CK(dir && *dir, "NCCL_ARM_DIR unset");
    setvbuf(stdout, NULL, _IONBF, 0);

    ncclUniqueId uid;
    if (rank == 0) {
        ncclResult_t r = ncclGetUniqueId(&uid);
        CK(r == ncclSuccess, "ncclGetUniqueId: %s", ncclGetErrorString(r));
        CK(write_id(dir, &uid) == 0, "cannot write the unique id");
    } else {
        CK(wait_id(dir, &uid, 120.0) == 0, "rank %d: no ncclUniqueId from rank 0", rank);
    }

    cudaError_t ce = cudaSetDevice(0);
    CK(ce == cudaSuccess, "cudaSetDevice: %s", cudaGetErrorString(ce));
    int ndev = -1;
    cudaGetDeviceCount(&ndev);
    printf("BW note rank=%d ndev=%d world=%d\n", rank, ndev, world);

    float *d_in = NULL, *d_out = NULL;
    if (cudaMalloc((void **) &d_in, nbytes) != cudaSuccess ||
        cudaMalloc((void **) &d_out, nbytes) != cudaSuccess) {
        fprintf(stderr, "BW FAIL rank %d: cudaMalloc\n", rank);
        return 2;
    }
    float *h = malloc(nbytes);
    if (!h) { fprintf(stderr, "BW FAIL malloc\n"); return 2; }
    size_t nfloat = nbytes / sizeof(float);
    for (size_t i = 0; i < nfloat; i++) h[i] = 1.0f;
    cudaMemcpy(d_in, h, nbytes, cudaMemcpyHostToDevice);

    ncclComm_t comm = NULL;
    ncclResult_t r = ncclCommInitRank(&comm, world, uid, rank);
    CK(r == ncclSuccess, "rank %d: ncclCommInitRank: %s", rank, ncclGetErrorString(r));

    /* warmup: the first collective pays QP/MR setup and NCCL's graph search; neither is the claim here */
    for (int i = 0; i < 2; i++) {
        r = ncclAllReduce(d_in, d_out, nfloat, ncclFloat, ncclSum, comm, NULL);
        CK(r == ncclSuccess, "warmup ncclAllReduce: %s", ncclGetErrorString(r));
    }
    ce = cudaDeviceSynchronize();
    CK(ce == cudaSuccess, "warmup sync: %s", cudaGetErrorString(ce));

    double t0 = now_s();
    for (int i = 0; i < iters; i++) {
        r = ncclAllReduce(d_in, d_out, nfloat, ncclFloat, ncclSum, comm, NULL);
        CK(r == ncclSuccess, "ncclAllReduce: %s", ncclGetErrorString(r));
    }
    ce = cudaDeviceSynchronize();
    if (ce != cudaSuccess) { fprintf(stderr, "BW FAIL sync: %s\n", cudaGetErrorString(ce)); return 2; }
    double elapsed = now_s() - t0;

    cudaMemcpy(h, d_out, nbytes, cudaMemcpyDeviceToHost);
    float expected = (float) rank + 1.0f;
    (void) expected;
    size_t bad = 0;
    for (size_t i = 0; i < nfloat; i++)
        if (h[i] != (float) world) bad++;      /* every rank contributed 1.0 */
    double busbw = (elapsed > 0.0)
        ? (2.0 * (double) (world - 1) / (double) world) * ((double) nbytes * iters) / elapsed / 1e9
        : 0.0;
    printf("BW rank=%d world=%d nbytes=%zu iters=%d elapsed_s=%.6f busbw_gbps=%.3f bad=%zu\n",
           rank, world, nbytes, iters, elapsed, busbw, bad);
    ncclCommDestroy(comm);
    (void) failures;
    return bad == 0 ? 0 : 1;
}
