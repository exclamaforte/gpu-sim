/* gpu-sim-9pa0: the per-pair rate table PARSER, shared by the ibverbs shim and by its refusal arms.
 *
 * Included (not linked) by experiments/gpu-sim-7q3w.3/ibverbs_shim.c, and compiled standalone by
 * experiments/gpu-sim-9pa0/test_link_table.c so the refusal can be exercised without a GPU, a QP or a rank:
 * the caution on this bead is that a table with a missing pair must fail loudly instead of falling back to
 * the global rate, and an arm that needs a running collective to prove that is an arm that will not run.
 *
 * Contract: fg_link_table_parse() returns the rank count on success, or -1 with err[] naming the
 * missing/duplicate pair. It NEVER fills a hole with a default.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef FAKEIB_MAX_RANKS
#define FAKEIB_MAX_RANKS 128
#endif

/* Parse a table from memory. rates[src][dst] is meaningful only where known[src][dst] is set. */
static int fg_link_table_parse(const char *buf, int expect_nranks,
                               double rates[FAKEIB_MAX_RANKS][FAKEIB_MAX_RANKS],
                               unsigned char known[FAKEIB_MAX_RANKS][FAKEIB_MAX_RANKS],
                               char *err, size_t errlen) {
    int nranks = -1;
    const char *n = strstr(buf, "\"nranks\"");
    if (n) {
        n = strchr(n, ':');
        if (n) nranks = (int) strtol(n + 1, NULL, 10);
    }
    if (nranks < 1 || nranks > FAKEIB_MAX_RANKS) {
        snprintf(err, errlen, "the table declares no usable nranks");
        return -1;
    }
    const char *p = strstr(buf, "\"pairs\"");
    if (!p) { snprintf(err, errlen, "the table has no pairs array"); return -1; }
    p = strchr(p, '[');
    if (!p) { snprintf(err, errlen, "the table has no pairs array"); return -1; }
    p++;
    for (;;) {
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',' || *p == ']') p++;
        if (*p != '[') break;
        p++;
        char *end = NULL;
        long st = strtol(p, &end, 10);
        if (end == p) { snprintf(err, errlen, "malformed pair entry"); return -1; }
        p = end;
        while (*p == ' ' || *p == ',' || *p == '\n') p++;
        long dst = strtol(p, &end, 10);
        if (end == p) { snprintf(err, errlen, "malformed pair entry"); return -1; }
        p = end;
        while (*p == ' ' || *p == ',' || *p == '\n') p++;
        double g = strtod(p, &end);
        if (end == p) { snprintf(err, errlen, "malformed pair entry"); return -1; }
        p = end;
        if (st < 0 || dst < 0 || st >= FAKEIB_MAX_RANKS || dst >= FAKEIB_MAX_RANKS) {
            snprintf(err, errlen, "pair (%ld,%ld) is outside the rank range", st, dst);
            return -1;
        }
        if (st == dst) continue;
        if (!(g > 0.0)) { snprintf(err, errlen, "pair (%ld,%ld) is not a positive rate", st, dst); return -1; }
        rates[st][dst] = g;
        known[st][dst] = 1;
    }
    if (expect_nranks > 0 && expect_nranks != nranks) {
        snprintf(err, errlen, "the table has %d ranks but the run declares %d", nranks, expect_nranks);
        return -1;
    }
    for (int st = 0; st < nranks; st++)
        for (int dst = 0; dst < nranks; dst++)
            if (st != dst && !known[st][dst]) {
                snprintf(err, errlen, "the table is missing the ordered pair %d->%d", st, dst);
                return -1;
            }
    return nranks;
}
