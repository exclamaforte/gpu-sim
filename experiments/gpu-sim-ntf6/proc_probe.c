/*
 * proc_probe.c — what does the REAL driver answer for cuGetProcAddress?
 * (gpu-sim-ntf6, stage S2a)
 *
 * The forwarder substitutes its wrapper for the pointer cuGetProcAddress
 * returns. That is only safe for versions whose ABI the wrapper implements,
 * so this probe measures the driver's own answers -- which versions it
 * refuses, and which symbols it answers with a non-NULL pointer -- BEFORE
 * any gating table is written. Inert: dlopen + cuGetProcAddress +
 * cuDriverGetVersion only. No cuInit, no context, no device, no launch.
 *
 * Build:  cc -O2 -Wall -Wextra -o proc_probe proc_probe.c -ldl
 * Run:    ./proc_probe
 */
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

typedef CUresult (*pf_getproc_v1)(const char *, void **, int, cuuint64_t);
typedef CUresult (*pf_getproc_v2)(const char *, void **, int, cuuint64_t,
                                  CUdriverProcAddressQueryResult *);
typedef CUresult (*pf_drvver)(int *);

static const char *const g_names[] = {
    "cuModuleGetFunction",
    "cuLaunchKernel",
    "cuLaunchKernelEx",
    "cuLaunchCooperativeKernel",
    "cuLaunchHostFunc",
    "cuMemAlloc",
    "cuGetProcAddress",
};
/* 0 is in the list on purpose: a caller that passes 0 means "whatever the
 * driver thinks is current", and the gate has to say what it does with it. */
static const int g_versions[] = { 0, 3020, 4000, 5000, 11000, 11080,
                                  12000, 13000, 13030, 13040, 13050 };

/* Which entry point did the driver hand out? Compare it with the symbols the
 * header's unversioned name and its _ptsz sibling resolve to. A pointer that is
 * neither is an ABI the forwarder does not implement and must not substitute. */
static const char *ident(void *lib, const char *name, void *pfn, int ptsz)
{
    static char buf[128];
    char other[128];
    void *a, *b;
    if (!pfn) return "-";
    a = dlsym(lib, name);
    snprintf(other, sizeof other, "%s_ptsz", name);
    b = dlsym(lib, other);
    if (pfn == a && pfn == b) return "same";
    if (pfn == a) return "==name";
    if (pfn == b) return "==name_ptsz";
    snprintf(buf, sizeof buf, "other:a=%p b=%p", a, b);
    return buf;
}

int main(void)
{
    void *lib = dlopen("/usr/lib/libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    pf_getproc_v1 v1;
    pf_getproc_v2 v2;
    pf_drvver drvver;
    int version = -1;
    size_t i, j;

    if (!lib) {
        fprintf(stderr, "FAIL: dlopen real driver: %s\n", dlerror());
        return 2;
    }
    v1 = (pf_getproc_v1)dlsym(lib, "cuGetProcAddress");
    v2 = (pf_getproc_v2)dlsym(lib, "cuGetProcAddress_v2");
    drvver = (pf_drvver)dlsym(lib, "cuDriverGetVersion");
    printf("driver: cuGetProcAddress=%p cuGetProcAddress_v2=%p\n",
           (void *)v1, (void *)v2);
    if (drvver) {
        CUresult r = drvver(&version);
        printf("driver: cuDriverGetVersion rc=%d version=%d\n", (int)r, version);
    }

    printf("%-32s %8s %4s %6s %6s %6s %6s\n", "symbol", "version", "api",
           "rc", "pfn", "status", "identity");
    for (i = 0; i < sizeof g_names / sizeof g_names[0]; i++) {
        for (j = 0; j < sizeof g_versions / sizeof g_versions[0]; j++) {
            void *pfn = (void *)0x1;
            if (v1) {
                CUresult r = v1(g_names[i], &pfn, g_versions[j], 0);
                printf("%-32s %8d %4s %6d %6s %6s %s\n", g_names[i],
                       g_versions[j], "v1", (int)r, pfn ? "ptr" : "NULL",
                       "-", ident(lib, g_names[i], pfn, 0));
            }
            if (v2) {
                CUdriverProcAddressQueryResult st = -1;
                CUresult r;
                pfn = (void *)0x1;
                r = v2(g_names[i], &pfn, g_versions[j], 0, &st);
                printf("%-32s %8d %4s %6d %6s %6d %s\n", g_names[i],
                       g_versions[j], "v2", (int)r, pfn ? "ptr" : "NULL",
                       (int)st, ident(lib, g_names[i], pfn, 0));
            }
        }
    }
    dlclose(lib);
    return 0;
}
