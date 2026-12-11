/*
 * proc_substitution_probe.c — S2a control 2: the cuGetProcAddress gate BITES.
 * (gpu-sim-ntf6)
 *
 * Substitute-for-versioned-entry-point is the one line that must not be dropped
 * (without it NCCL never sees the wrappers), and the one line that must not be
 * over-applied (a version's entry point may have a different ABI). A census
 * that only prints "substituted" cannot prove either, so this probe checks the
 * pointer IDENTITIES:
 *
 *   1. a wrapped name the driver answers with the entry point we mirror
 *      (cuLaunchKernel, version = the driver's own) -> the returned pointer is
 *      the shim's wrapper, not the real function;
 *   2. a wrapped name the driver answers with a DIFFERENT entry point
 *      (cuLaunchHostFunc at >= 13000 resolves to the 4-argument
 *      cuLaunchHostFunc_v2) -> the returned pointer is the REAL one, untouched,
 *      and the decline line is printed;
 *   3. a name we do not wrap (cuMemAlloc) -> the real pointer, untouched.
 *
 * Run with the shim's shadow directory on LD_LIBRARY_PATH. Inert: queries only.
 *
 * Build: cc -O2 -Wall -Wextra -o proc_substitution_probe \
 *            proc_substitution_probe.c -ldl
 */
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <stdio.h>

typedef CUresult (*pf_getproc_v2)(const char *, void **, int, cuuint64_t,
                                  CUdriverProcAddressQueryResult *);

int main(void)
{
    void *shim = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    void *real;
    pf_getproc_v2 query;
    int version = 13040;
    int failures = 0;

    if (!shim) { printf("FAIL: dlopen shim: %s\n", dlerror()); return 2; }
    real = dlopen("/usr/lib/libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!real) { printf("FAIL: dlopen real: %s\n", dlerror()); return 2; }
    query = (pf_getproc_v2)dlsym(shim, "cuGetProcAddress_v2");
    if (!query) { printf("FAIL: dlsym shim cuGetProcAddress_v2\n"); return 2; }

    {
        /* 1. wrapped, matching entry point -> shim wrapper */
        void *pfn = NULL, *wrap = dlsym(shim, "cuLaunchKernel");
        CUdriverProcAddressQueryResult st = -1;
        CUresult r = query("cuLaunchKernel", &pfn, version, 0, &st);
        printf("case1 cuLaunchKernel v=%d rc=%d status=%d pfn=%p wrapper=%p %s\n",
               version, (int)r, (int)st, pfn, wrap,
               (r == 0 && pfn == wrap) ? "SUBSTITUTED" : "NOT-SUBSTITUTED");
        if (!(r == 0 && pfn == wrap)) failures++;
    }
    {
        /* 2. wrapped name whose answer is a different ABI -> decline */
        void *pfn = NULL, *wrap = dlsym(shim, "cuLaunchHostFunc");
        void *realv2 = dlsym(real, "cuLaunchHostFunc_v2");
        CUdriverProcAddressQueryResult st = -1;
        CUresult r = query("cuLaunchHostFunc", &pfn, version, 0, &st);
        printf("case2 cuLaunchHostFunc v=%d rc=%d status=%d pfn=%p wrapper=%p "
               "real_v2=%p %s\n", version, (int)r, (int)st, pfn, wrap, realv2,
               (r == 0 && pfn == realv2) ? "DECLINED-REAL-POINTER" : "UNEXPECTED");
        if (!(r == 0 && pfn == realv2)) failures++;
    }
    {
        /* 3. not wrapped -> the REAL library's own answer, bit for bit. Note
         * the driver answers with cuMemAlloc_v2 here (size_t) while dlsym of
         * the base name returns the legacy cuMemAlloc (unsigned int): that is
         * why the forwarding surface is trampolines and not typed wrappers. */
        void *pfn = NULL, *realp = NULL;
        CUdriverProcAddressQueryResult st = -1, rst = -1;
        pf_getproc_v2 real_query = (pf_getproc_v2)dlsym(real, "cuGetProcAddress_v2");
        CUresult rr = real_query("cuMemAlloc", &realp, version, 0, &rst);
        CUresult r = query("cuMemAlloc", &pfn, version, 0, &st);
        printf("case3 cuMemAlloc v=%d shim_rc=%d shim_status=%d real_rc=%d "
               "real_status=%d pfn=%p real=%p %s\n", version, (int)r, (int)st,
               (int)rr, (int)rst, pfn, realp,
               (r == 0 && rr == 0 && pfn == realp) ? "PASS-THROUGH" : "UNEXPECTED");
        if (!(r == 0 && rr == 0 && pfn == realp)) failures++;
    }
    {
        /* 4. wrapped, but the driver has no ABI-compatible entry point at this
         * version (cuLaunchKernelEx appeared in 11.8) -> NULL, no substitution,
         * and the real answer is what the caller gets. */
        void *pfn = NULL;
        CUdriverProcAddressQueryResult st = -1;
        CUresult r = query("cuLaunchKernelEx", &pfn, 11000, 0, &st);
        printf("case4 cuLaunchKernelEx v=11000 rc=%d status=%d pfn=%p %s\n",
               (int)r, (int)st, pfn, (r == 0 && pfn == NULL) ? "NO-ENTRY" : "UNEXPECTED");
        if (!(r == 0 && pfn == NULL)) failures++;
    }
    {
        /* 5. the versioned entry point of a name we wrap ITSELF: at 12000 the
         * driver answers "cuGetProcAddress" with the 5-argument v2 symbol, and
         * the shim must hand out its v2 wrapper (the 2-rank arm measured what
         * happens when it declines: libcudart keeps the real pointer and the
         * whole launch path escapes the census). */
        void *pfn = NULL, *wrap_v2 = dlsym(shim, "cuGetProcAddress_v2");
        CUdriverProcAddressQueryResult st = -1;
        CUresult r = query("cuGetProcAddress", &pfn, 12000, 0, &st);
        printf("case5 cuGetProcAddress v=12000 rc=%d status=%d pfn=%p wrapper_v2=%p %s\n",
               (int)r, (int)st, pfn, wrap_v2,
               (r == 0 && wrap_v2 && pfn == wrap_v2) ? "SUBSTITUTED-V2" : "UNEXPECTED");
        if (!(r == 0 && wrap_v2 && pfn == wrap_v2)) failures++;
    }
    printf("RESULT: %s failures=%d\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
