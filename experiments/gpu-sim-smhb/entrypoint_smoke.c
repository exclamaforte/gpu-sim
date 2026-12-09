/* entrypoint_smoke.c -- gpu-sim-smhb: the runtime's driver-entry forwarding,
 * measured without NCCL first.
 *
 * It mirrors what NCCL v2.32.6 does: dlopen the RUNTIME (libcudart.so.13,
 * which this arm installs as libfakegpu.so), dlsym
 * cudaGetDriverEntryPointByVersion, and ask it for driver functions by name.
 * Then it uses what came back:
 *
 *   cuMemGetHandleForAddressRange  on memory cudaMalloc allocated  -> a real fd
 *   cuDriverGetVersion                                              -> a version
 *   cuInit                                                          -> CUDA_SUCCESS
 *
 * Prints ASSERT ok / ASSERT FAIL lines and exits non-zero on any failure.
 * FAKEGPU_DRIVER_REQ_LOG (if set) receives the runtime's request log.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int failures;
#define OK(cond, ...) do {                                              \
    if (cond) { printf("ASSERT ok: "); printf(__VA_ARGS__); printf("\n"); } \
    else      { printf("ASSERT FAIL: "); printf(__VA_ARGS__); printf("\n"); \
                failures++; }                                           \
} while (0)

typedef int (*gep_ver_fn)(const char *, void **, unsigned int,
                          unsigned long long, int *);
typedef int (*cudaMalloc_fn)(void **, size_t);
typedef int (*export_fn)(void *handle, unsigned long long dptr, size_t size,
                         int handle_type, unsigned long long flags);
typedef int (*drvver_fn)(int *);

int main(void)
{
    void *rt = dlopen("libcudart.so.13", RTLD_NOW | RTLD_LOCAL);
    if (!rt) { printf("ASSERT FAIL: dlopen libcudart.so.13: %s\n", dlerror());
               return 1; }
    printf("ASSERT ok: runtime opened as libcudart.so.13\n");

    gep_ver_fn gep = (gep_ver_fn)dlsym(rt, "cudaGetDriverEntryPointByVersion");
    OK(gep != NULL, "runtime exports cudaGetDriverEntryPointByVersion");
    if (!gep) return 1;

    /* -- the ask NCCL makes: the dmabuf export, by name -- */
    void *p = NULL;
    int supported = -1;
    int rc = gep("cuMemGetHandleForAddressRange", &p, 11070u, 0ull, &supported);
    OK(rc == 0 && p != NULL && supported == 1,
       "ask cuMemGetHandleForAddressRange -> ptr=%p supported=%d rc=%d",
       p, supported, rc);
    export_fn ex = (export_fn)p;

    /* -- the init surface NCCL checks -- */
    p = NULL; supported = -1;
    rc = gep("cuInit", &p, 12000u, 0ull, &supported);
    OK(rc == 0 && p != NULL && supported == 1,
       "ask cuInit -> answered (ptr=%p supported=%d)", p, supported);

    p = NULL; supported = -1;
    rc = gep("cuDriverGetVersion", &p, 12000u, 0ull, &supported);
    OK(rc == 0 && p != NULL && supported == 1,
       "ask cuDriverGetVersion -> answered (ptr=%p supported=%d)", p, supported);

    if (p) {
        drvver_fn dv = (drvver_fn)p;
        int v = -1;
        rc = dv(&v);
        OK(rc == 0 && v > 0, "cuDriverGetVersion returns %d (rc=%d)", v, rc);
    }
    if (ex == NULL) { printf("FAIL: no export function; cannot test the fd\n"); return 1; }

    /* -- allocate through the runtime and export THAT memory -- */
    cudaMalloc_fn cm = (cudaMalloc_fn)dlsym(rt, "cudaMalloc");
    OK(cm != NULL, "runtime exports cudaMalloc");
    void *buf = NULL;
    size_t len = 1u << 20;
    rc = cm ? cm(&buf, len) : -1;
    OK(rc == 0 && buf != NULL, "cudaMalloc(%zu) -> %p (rc=%d)", len, buf, rc);
    if (!buf) return 1;

    int fd = -1;
    rc = ex(&fd, (unsigned long long)(uintptr_t)buf, len, 0x1 /* DMA_BUF_FD */, 0ull);
    OK(rc == 0 && fd >= 0, "export runtime memory -> fd=%d (rc=%d)", fd, rc);

    /* the fd must name a real file the shim can resolve (fstat works) */
    if (fd >= 0) {
        struct stat st;
        int fr = fstat(fd, &st);
        OK(fr == 0 && st.st_size >= (off_t)len,
           "exported fd %d is a file of %lld bytes (fstat rc=%d)", fd,
           fr == 0 ? (long long)st.st_size : -1, fr);
        close(fd);
    }

    /* -- an unknown symbol is refused, not silently forwarded -- */
    p = NULL; supported = -1;
    rc = gep("cuDefinitelyNotASymbol", &p, 12000u, 0ull, &supported);
    OK(p == NULL && supported == 0,
       "unknown symbol -> ptr=NULL supported=0 (rc=%d)", rc);

    printf("RESULT: %s (%d failure(s))\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
