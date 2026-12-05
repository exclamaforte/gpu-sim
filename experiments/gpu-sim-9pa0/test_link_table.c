/* gpu-sim-9pa0: the refusal arms for the per-pair table, runnable WITHOUT a GPU or a rank.
 *
 *   gcc -O1 -Wall -o test_link_table test_link_table.c && ./test_link_table
 *
 * Exit 0 only if every arm holds. The arms are the ones the human named as the dangerous ones:
 *   A1 a complete table parses and reports its rank count
 *   A2 a table with a MISSING ordered pair is refused, and the message NAMES the pair
 *   A3 a table that disagrees with the run's rank count is refused (a filler cannot fix a wrong nranks)
 *   A4 a non-positive rate is refused (a 0 GB/s pair would be an infinite clock, not a fast one)
 *   A5 a table with no nranks is refused (no defaulted rank count -- the port-count lesson)
 *   A6 the parser never leaves a hole filled: after A2 the pair's slot stays unknown
 */
#include <stdio.h>
#include <string.h>

#include "link_table.inc"

static double rates[FAKEIB_MAX_RANKS][FAKEIB_MAX_RANKS];
static unsigned char known[FAKEIB_MAX_RANKS][FAKEIB_MAX_RANKS];
static int failures;

static void arm(int cond, const char *name, const char *detail) {
    printf("%s %s%s%s\n", cond ? "PASS" : "FAIL", name, detail && *detail ? ": " : "",
           detail && *detail ? detail : "");
    if (!cond) failures++;
}

static void reset(void) {
    memset(rates, 0, sizeof rates);
    memset(known, 0, sizeof known);
}

int main(void) {
    char err[256];

    /* A1: a complete 2-rank table */
    const char *full = "{\"nranks\": 2, \"pairs\": [[0, 1, 400.0], [1, 0, 200.0]]}";
    reset(); err[0] = 0;
    int n = fg_link_table_parse(full, 2, rates, known, err, sizeof err);
    arm(n == 2 && known[0][1] && known[1][0] && rates[0][1] == 400.0 && rates[1][0] == 200.0,
        "A1 complete table parses", err);

    /* A2: the SAME table with one ordered pair deleted -- the plant the bead demands */
    const char *missing = "{\"nranks\": 2, \"pairs\": [[0, 1, 400.0]]}";
    reset(); err[0] = 0;
    n = fg_link_table_parse(missing, 2, rates, known, err, sizeof err);
    arm(n < 0 && strstr(err, "missing the ordered pair 1->0") != NULL,
        "A2 missing ordered pair is refused BY NAME", err);

    /* A3: a table whose nranks disagrees with the run */
    reset(); err[0] = 0;
    n = fg_link_table_parse(full, 8, rates, known, err, sizeof err);
    arm(n < 0 && strstr(err, "but the run declares 8") != NULL, "A3 rank-count disagreement is refused", err);

    /* A4: a zero rate */
    const char *zero = "{\"nranks\": 2, \"pairs\": [[0, 1, 0.0], [1, 0, 200.0]]}";
    reset(); err[0] = 0;
    n = fg_link_table_parse(zero, 2, rates, known, err, sizeof err);
    arm(n < 0 && strstr(err, "not a positive rate") != NULL, "A4 non-positive rate is refused", err);

    /* A5: no nranks at all -- never defaulted */
    const char *nonr = "{\"pairs\": [[0, 1, 400.0], [1, 0, 400.0]]}";
    reset(); err[0] = 0;
    n = fg_link_table_parse(nonr, 0, rates, known, err, sizeof err);
    arm(n < 0 && strstr(err, "no usable nranks") != NULL, "A5 absent nranks is refused", err);

    /* A6: no hole was silently filled by any refused parse */
    reset();
    fg_link_table_parse(missing, 2, rates, known, err, sizeof err);
    arm(!known[1][0], "A6 a refused table leaves the hole UNKNOWN (no fallback value)", "");

    printf("%s\n", failures ? "LINK TABLE ARM RUN FAIL" : "LINK TABLE ARM RUN OK");
    return failures ? 1 : 0;
}
