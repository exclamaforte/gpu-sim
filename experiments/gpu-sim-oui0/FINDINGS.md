# gpu-sim-oui0: where the append-only stage's time actually goes

## Measured first, as the bead asked

Three timings, same box, same session, the other lab sessions running throughout:

| run | checkout | build | walk | total |
|-----|----------|-------|------|-------|
| serial, unmodified script (92 rows) | 2.4 s | 5.0 s | **1428.9 s** | 1436.3 s |
| sharded x2, cold build cache (98 rows at measurement; 100 at the tip) | 3.6 s | 5.1 s | 880.2 s | 888.9 s |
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

Cold and warm runs each print the split and both are green (`rc=0`, 98/98 rows at measurement -- 100 rows at the tip, the m3q6 and oui0 rows landed after the numbers were taken -- "OK: append-only
check passed (no unretired losses)"). Logs: `logs/cold.log`, `logs/warm.log`.

## Row count: 98 at measurement, 100 at the tip (review N4)

The cold/warm records above were taken when the ledger held 98 rows. By the review tip it held 100: the
m3q6 row and this bead's own row were added. The RATIOS are unaffected (a row costs the same walk either
way, and the shard split is a stride), but the record says which tree it describes, so a later reader
comparing 98 with a current 100 does not have to guess whether a row was lost.

## The review fixes do not change the cost this bead measures

The cold/warm numbers above were taken BEFORE the review fixes (B1's exit-status verdict, N1's shared
partition helper, N2's key-change test, N3's sysroot note). None of them adds work per row: the verdict is one
helper invocation per STAGE (0.05 s), the partition is one helper call per shard, and the key test runs in the
suite, not in the stage. Measured at this tip after the fixes: `APPENDONLY_SHARDS=2 bash
scripts/run_append_only_stage.sh HEAD` = **206.7 s total (checkout 2.0 s, build 0.0 s warm cache, walk
204.7 s), 2 shards, 100 rows, rc=0** -- against the serial 304.3 s baseline this bead exists to beat, and the
split line still prints every run.

## After the s11n merge: the same stage, plus a job lifetime per shard

`scripts/run_append_only_stage.sh` is the file BOTH beads rewrote: oui0 split it into
`APPENDONLY_SHARDS` trees, s11n (c) made a tree outlive the jobs its walk submits (registry
outside the tree, settle and prove terminal, refuse-and-keep when it cannot). The land
refused on that content conflict. The merge keeps both, per shard: each shard gets its own
registry (`$tmp_base/appendonly.<pid>.<i>.jobs`) exported to its walker as
`GPU_RUN_JOB_REGISTRY`, `scripts/job_lifecycle.py` settles that shard's ids before THAT tree
is removed, an unsettleable shard keeps its tree and its registry and is named in one
`REFUSING` line while the settled shards are still removed, and the serial TIMEOUT re-run
reports into shard 1's registry so it cannot submit a job that outlives the tree.

Measured at this tip, 2 shards, warm cache, real ledger:

    append-only stage: checkout 1.4s build 0.0s (warm cache) walk 213.3s total 214.7s | 2 shard(s), 116 rows, key 697a275729b227bf
    job_lifecycle: 0 job(s)
    job_lifecycle: removed .../appendonly.45367.1 (jobs terminal: True)
    job_lifecycle: 0 job(s)
    job_lifecycle: removed .../appendonly.45367.2 (jobs terminal: True)

Both shards printed the walker's own OK line, and both trees were removed only after their
registries were proved empty of non-terminal ids. 0 jobs is the expected number:
gpu-sim-s11n (a) removed the walk's last submission, so the lifetimes here are the ones
that used to leak.

The committed `output.log` normalizes the stage worktree's absolute path to
`<stage-worktree>`: an artifact must not cite a disposable-checkout path, because the
next prune removes it and the citation rots. Nothing else in the transcript is edited.
