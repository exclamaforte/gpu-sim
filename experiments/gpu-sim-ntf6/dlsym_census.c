/*
 * dlsym_census.c — S2a measurement: WHAT does a real driver consumer dlsym?
 * (gpu-sim-ntf6)
 *
 * The torch control failed with "undefined symbol: cuDevicePrimaryCtxGetState":
 * libcudart resolves a set of driver symbols with dlsym on its libcuda.so.1
 * handle, and a shadow only answers what it exports. Discovering that set one
 * refusal at a time is the "submission refusals discovered one at a time" shape,
 * so this interposer measures the whole set in ONE run: it logs every dlsym for
 * a cu* name, marks the ones the shadow does not answer, and counts them.
 *
 * Build:  cc -O2 -Wall -Wextra -fPIC -shared -o dlsym_census.so dlsym_census.c -ldl
 * Use:    LD_PRELOAD=$PWD/.lab/tmp/s2a/dlsym_census.so \
 *         LD_LIBRARY_PATH=$PWD/.lab/tmp/s2a/shadow python3 matmul_control.py
 *
 * The real dlsym is reached with dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5")
 * because calling dlsym from inside dlsym is the obvious recursion trap.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

#define FG_DLSYM_MAX 256
static struct { char name[64]; int missing; unsigned long count; } g_seen[FG_DLSYM_MAX];
static int g_used;
static unsigned long g_other, g_total;
/* cudart stops at the first missing symbol, so a run that leaves them missing
 * enumerates the set one refusal at a time. To measure the WHOLE set in one run
 * a name the shadow does not export (but the real driver does) is handed a
 * stub: cudart continues its dlsym table, the census completes, and any later
 * call into the stub returns CUDA_ERROR_INVALID_VALUE and is named. */
__asm__(".globl fg_dummy_stub\n\t.type fg_dummy_stub, @function\n"
        "fg_dummy_stub:\n\tmov $1, %eax\n\tret\n");
extern void fg_dummy_stub(void);
static void *g_real_handle;
static int g_real_tried;

/* file-scope so real_has can call the REAL dlsym without recursion */
static void *(*g_next_dlsym)(void *, const char *);

static void *real_has(const char *symbol)
{
    if (!g_real_tried) {
        g_real_tried = 1;
        g_real_handle = dlopen("/usr/lib/libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    }
    if (!g_real_handle) return NULL;
    return g_next_dlsym(g_real_handle, symbol);   /* not our dlsym: no recursion */
}

void *dlsym(void *handle, const char *symbol)
{
    void *r;
    int dummy = 0;
    int i;

    if (!g_next_dlsym)
        g_next_dlsym = (void *(*)(void *, const char *))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    r = g_next_dlsym(handle, symbol);
    if (r == NULL && symbol && strncmp(symbol, "cu", 2) == 0 && real_has(symbol)) {
        r = (void *)fg_dummy_stub;   /* see the comment above the stub */
        dummy = 1;
    }
    if (!symbol || strncmp(symbol, "cu", 2) != 0) return r;
    g_total++;
    for (i = 0; i < g_used; i++) {
        if (strcmp(g_seen[i].name, symbol) == 0) {
            g_seen[i].count++;
            if (!r && !g_seen[i].missing) {
                g_seen[i].missing = 1;
                fprintf(stderr, "DLSYM-CENSUS: %s MISSING (requested again)\n", symbol);
            }
            return r;
        }
    }
    if (g_used == FG_DLSYM_MAX) { g_other++; return r; }
    snprintf(g_seen[g_used].name, sizeof g_seen[g_used].name, "%s", symbol);
    g_seen[g_used].count = 1;
    g_seen[g_used].missing = r ? 0 : 1;
    g_used++;
    fprintf(stderr, "DLSYM-CENSUS: %s %s\n", symbol,
            dummy ? "DUMMY(shadow must export it)" : r ? "found" : "MISSING");
    return r;
}

__attribute__((destructor)) static void dlsym_census_at_exit(void)
{
    int i, missing = 0;
    unsigned long requests = 0;
    for (i = 0; i < g_used; i++) {
        if (g_seen[i].missing) missing++;
        requests += g_seen[i].count;
    }
    fprintf(stderr, "DLSYM-CENSUS-TOTAL: names=%d missing=%d requests=%lu other=%lu "
                    "cu_dlsyms=%lu\n", g_used, missing, requests, g_other, g_total);
    for (i = 0; i < g_used; i++)
        fprintf(stderr, "DLSYM-CENSUS-NAME: %s missing=%d requests=%lu\n",
                g_seen[i].name, g_seen[i].missing, g_seen[i].count);
}
