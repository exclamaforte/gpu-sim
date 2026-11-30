# gpu-sim-pt0n: a spawn guard must judge the COMMAND LINE, not a token that looks like a binary

CPU-only. No GPU, no fabric segment, no queue job: `job.json` carries `"jobs": []` and
`"cpu_only": true`, and `run.sh` measures the guard over synthetic trees plus this tree.

## What was measured (main 1c6e05ee, the bead's own report, reproduced)

    $ python3 scripts/check_gpu_spawns.py
    FAIL: experiments/gpu-sim-hqxw/run.sh:31: spawns GPU binary 'allreduce_test_size' ...
    FAIL: experiments/gpu-sim-hqxw/run.sh:32: spawns GPU binary 'allreduce_test_size' ...

The two lines are a POSIX test of a path (`[ -x .../allreduce_test_size ] || {`) and an error message
(`echo "FAILED: ... is missing" >&2`). Neither has an executor. The cost of that false positive is not
cosmetic: the only ways past it are a waiver -- which teaches the guard to ignore a pattern that IS a
defect elsewhere -- or renaming a file so a text heuristic stops noticing it.

## The four defects, each found by measuring rather than by reading

1. **No command position.** The trigger was "any token that looks like a GPU binary". Fixed:
   `_command_position()` returns the token actually executed, or `None` for a test / message / lookup /
   file probe / bare assignment. Executor wrappers (`bash`, `sh`, `exec`, `env`, `nohup`, `setsid`,
   `timeout`, `xargs`, `sudo`, `nice`) pass through to their command, so `timeout 180 "$BIN"` is
   STILL a spawn -- qlac's rule A depends on that and the existing plant (`qlac_gpu_spawn_guard`)
   still bites.
2. **Builders were treated as runners.** `run.sh:42` in the same file is
   `-o .../build/allreduce_test_size`, a `gcc` flag naming the binary it BUILDS. `gcc`/`cc`/`ld`/
   `make`/`install` now sit in the non-executor set: a compiler does not run its output.
3. **A multi-line command was judged by its third word.** Backslash continuations are joined before
   the command position is read. A spawn split across continuations is therefore still caught -- the
   new test's control requires exactly that, and it failed until the control was given the same
   `BIN=` prefix the real file has (measured, not assumed).
4. **A quoted assignment was split at its first space.** `SPAWN_LINE='GPUSIM_RANK=0 "$BIN" 0 2 ...'`
   had its prefix stripped and the REST handed to the guard as a command line, so a composed test
   fixture was reported as a spawn. The strip now stops at the closing quote.

Defects 3 and 4 were found by this artifact measuring ITSELF: the first version wrote a literal spawn
line into a heredoc (the guard reads text, so it flagged its own test material), and the case-2 check
printed `MISSED` while the guard was catching the spawn, because `set -o pipefail` reports the guarded
command's exit status rather than grep's match. Both are recorded because a fix that is not measured
against the thing it fixes is the defect class this bead belongs to.

## What must stay true

    case1 (the false-positive file)         no spawn found   -- and the guard HONOURS qlac's
                                                               anti-vacuity refusal on a tree that
                                                               spawns nothing
    case2 (same file + one real spawn)      caught
    case3 (this tree, allowlist deleted)    ok
    case4 (the guard's own tests)           15 passed

The reasoned allowlist entry for `experiments/gpu-sim-hqxw/run.sh` is DELETED rather than left to rot:
its reason said "this entry goes away when gpu-sim-pt0n is fixed", and the guard now passes on that
file with no exemption.

## The gate citation commits the RULE (PI ruling, carried from gpu-sim-64tp)

`metrics.json` carries the rule, the record's path shape (`.lab/gate-logs/<tip8>-<timestamp>/`) and the
delta command -- declared unverifiable with `handle none` and a delta clause -- because a derived value
committed as a fact goes stale by construction. `python3 make_metrics.py --cite` derives it now.
