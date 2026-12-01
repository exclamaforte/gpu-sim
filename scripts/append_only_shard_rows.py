#!/usr/bin/env python3
"""The ONE partition expression for the append-only walk's shards (gpu-sim-oui0 review, N1).

The stride slice used to be written out TWICE in run_append_only_stage.sh -- once for the DRY plan and once
for the walk -- and the test bound only the DRY copy. Drift in the walk's copy would walk fewer rows while
the plan still summed right, which is the "a row no shard walks is a row nobody checks" failure the oui0
plant exists to catch. Both call sites now call this program, and tests/test_oui0_shard_verdict.py binds it.

Usage: append_only_shard_rows.py <i> <n> <name>...
Prints the comma-separated subset for shard i of n (1-based).
"""
import sys


def shard_rows(i, n, names):
    return list(names)[i - 1::n]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        print("usage: append_only_shard_rows.py <i> <n> <name>...", file=sys.stderr)
        return 2
    i, n = int(argv[0]), int(argv[1])
    if n < 1 or not 1 <= i <= n:
        print("append_only_shard_rows: shard %d of %d is out of range" % (i, n), file=sys.stderr)
        return 2
    # --rows takes a COMMA-SEPARATED list. A space-separated one is read as a single unknown name and the
    # walker then does NO expensive work -- a vacuous green that looks exactly like a fast gate (measured:
    # 0.9 s vs 11.3 s for one real row).
    print(",".join(shard_rows(i, n, argv[2:])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
