/*
 * driver_identity_probe.c — S2a control 1: does the forwarder answer as the
 * real driver? (gpu-sim-ntf6)
 *
 * The same binary runs twice, once with the shim's shadow directory on
 * LD_LIBRARY_PATH and once without it, so the only variable is which
 * libcuda.so.1 the loader hands to dlopen -- the way libnccl and libcudart
 * obtain the driver. It prints the RESOLVED PATH of the library that answered
 * (dlinfo), so the log proves which object produced each number instead of
 * asserting it, then asks for the version three ways:
 *   - the exported cuDriverGetVersion symbol (direct dlsym),
 *   - cuGetProcAddress("cuDriverGetVersion") at the driver's own version,
 *   - cuGetProcAddress_v2(...) with the status out-parameter.
 * Inert: no cuInit, no context, no device, no launch.
 *
 * Build: cc -O2 -Wall -Wextra -o driver_identity_probe driver_identity_probe.c -ldl
 */
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <link.h>
#include <stdio.h>

typedef CUresult (*pf_drvver)(int *);
typedef CUresult (*pf_getproc_v1)(const char *, void **, int, cuuint64_t);
typedef CUresult (*pf_getproc_v2)(const char *, void **, int, cuuint64_t,
                                  CUdriverProcAddressQueryResult *);

static void describe(void *h)
{
    struct link_map *lm = NULL;
    if (dlinfo(h, RTLD_DI_LINKMAP, &lm) == 0 && lm)
        printf("library: %s\n", lm->l_name);
    else
        printf("library: (dlinfo failed)\n");
}

int main(void)
{
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    pf_drvver drvver;
    pf_getproc_v1 v1;
    pf_getproc_v2 v2;
    int version = -1;

    if (!h) {
        printf("FAIL: dlopen(libcuda.so.1): %s\n", dlerror());
        return 2;
    }
    describe(h);
    drvver = (pf_drvver)dlsym(h, "cuDriverGetVersion");
    printf("dlsym cuDriverGetVersion: %s\n", drvver ? "found" : "MISSING");
    if (drvver) {
        CUresult r = drvver(&version);
        printf("direct: rc=%d version=%d\n", (int)r, version);
    }
    v1 = (pf_getproc_v1)dlsym(h, "cuGetProcAddress");
    v2 = (pf_getproc_v2)dlsym(h, "cuGetProcAddress_v2");
    printf("dlsym cuGetProcAddress=%s cuGetProcAddress_v2=%s\n",
           v1 ? "found" : "MISSING", v2 ? "found" : "MISSING");
    if (v1 && drvver) {
        void *pfn = NULL;
        CUresult r = v1("cuDriverGetVersion", &pfn, version, 0);
        int got = -1;
        CUresult r2 = pfn ? ((pf_drvver)pfn)(&got) : 99;
        printf("v1: query_rc=%d pfn=%s call_rc=%d version=%d\n", (int)r,
               pfn ? "found" : "NULL", (int)r2, got);
    }
    if (v2 && drvver) {
        void *pfn = NULL;
        CUdriverProcAddressQueryResult st = -1;
        CUresult r = v2("cuDriverGetVersion", &pfn, version, 0, &st);
        int got = -1;
        CUresult r2 = pfn ? ((pf_drvver)pfn)(&got) : 99;
        printf("v2: query_rc=%d status=%d pfn=%s call_rc=%d version=%d\n",
               (int)r, (int)st, pfn ? "found" : "NULL", (int)r2, got);
    }
    dlclose(h);
    return 0;
}
