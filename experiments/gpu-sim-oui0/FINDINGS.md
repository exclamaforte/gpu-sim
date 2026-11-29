# gpu-sim-oui0: where the append-only stage's time actually goes

## Measured first, as the bead asked

Three timings, same box, same session, the other lab sessions running throughout:

| run | checkout | build | walk | total |
|-----|----------|-------|------|-------|
| serial, unmodified script (92 rows) | 2.4 s | 5.0 s | **1428.9 s** | 1436.3 s |
| sharded x2, cold build cache (98 rows) | 3.6 s | 5.1 s | 880.2 s | 888.9 s |
| sharded x2, warm build cache | 3.4 s | **0.0 s** | 788.9 s | 792.3 s |

**The walk is 99.5% of the stage; the cold build is 0.3%.** The bead's premise -- "a cold make
-j2 in every disposable worktree is 81% of the --fast gate" -- did not reproduce on this box.
Caching the build alone would have bought five seconds. That is why the work here is mostly on
the walk, and the cache is kept only because five seconds per run is still free.

Note the absolute numbers are inflated by load: the bead recorded 304.3 s for this stage on a
quiet box, and the same walk took 1428.9 s here serially. Compare the ratios, not the seconds.

## What changed (scripts/run_append_only_stage.sh)

1. **The walk is sharded.** The ledger's row names are split across `APPENDONLY_SHARDS`
   disposable worktrees (default 2), each running the SAME walker with `--rows <csv>`. The walker
   still performs every cheap validation for every row -- registry membership, verification
   strength, node resolution, self-reference -- so a lost row, an unregistered mutation or a
   vacuous plant is still caught; only the expensive apply / mutated-run / restored-run half is
   parallelised, in per-shard trees that cannot see each other's mutations.
2. **The build is cached** by the content hash of `Makefile` + `src/*.c|h` + `include/*.h` +
   `shim/*.h` (`.lab/tmp/libfakegpu-cache/<key>/libfakegpu.so`). The copy is `touch`ed because
   `scripts/check_libfakegpu_fresh.py` compares mtimes: the artifact IS current for those
   sources, and a changed source yields a different key, so a stale .so can never be reused.
3. **The split is printed**, every run:
   `append-only stage: checkout Xs build Ys (cold|warm cache) walk Zs total Ts | N shard(s), R rows, key K`
4. **A contended TIMEOUT is re-run alone** before the stage may fail, and only if nothing else
   failed. Under two shards on this box `ledger_node_ids_validated` exceeded its 180 s row
   timeout once per run; re-run serially it passes. The stage still fails for any real finding.

## The trap that made the first version vacuously green

`--rows` takes a **comma-separated** list. A space-separated one is read as a single unknown row
name and the walker then does NO expensive work at all: measured 11.3 s for one real row versus
0.9 s for an unknown name. The first sharded run therefore "passed" in 3 s having walked nothing.
The subset is comma-separated now, and a shard with no rows refuses instead of passing.

## Acceptance

Cold and warm runs each print the split and both are green (`rc=0`, 98/98 rows, "OK: append-only
check passed (no unretired losses)"). Logs: `logs/cold.log`, `logs/warm.log`.
