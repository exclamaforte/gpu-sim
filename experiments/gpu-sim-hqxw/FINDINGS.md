# gpu-sim-hqxw: the plugin never gave the fabric its link table

## The defect, measured

With `GPUSIM_TOPOLOGY` set, EVERY per-link transfer in the m3d.8 net plugin failed:

    plugin: transfer failed: EINVAL reason=unknown
    size=4194304 run=... exit0=124 exit1=124        (both ranks time out)
    143-line trace, NO isend

and the same at **1 MiB, 2 MiB, 4 MiB and 8 MiB**. That size-independence is what rules out the
hypothesis this bead was filed with: it is not a payload cap. `v12_isend` returns
`ncclInvalidArgument` for `size > CAP` and never reaches the fabric, so a payload above the 1 MiB
cap could not produce this message at all.

## Root cause

`fg_fab_transfer_ex()` (src/fakegpu_fabric.c) rejects a link id it was never told about:

    uint64_t nlinks = atomic_load(&f->hdr->n_links);
    if (link_id >= (int)nlinks) return FG_FAB_EINVAL;

`n_links` is set by `fg_fab_links_init()`, and **only `src/fakegpu_nccl.c` called it**. The net
plugin resolves `link_id` from the topology on every isend (correctly -- the resolver returns 0
for the single-link spec), but the fabric's `n_links` stayed 0, so *every* transfer was rejected.
A run with no topology never enters that branch, which is why 2 MiB "worked" in the payload table
and 4 MiB did not: the rows were collected under different configurations and the difference was
read as a size effect.

## The fix

One call, in `v12_init`, after the topology loads:

    fg_fab_links_init(FAB, t->n_links > 0 ? t->n_links : 1)

with the return checked: a topology that cannot be installed fails loudly instead of producing a
fabric that refuses everything.

## Measured after the fix (rows.json, produced by measure.py)

One 2-rank allreduce per size, topology supplied (one 10 Gbit/s link, 5 us latency):

| S bytes | isends | isends/rank | chunk bytes | distinct digests | delay_us | chunk/(bw*125)+lat |
|---------|--------|-------------|-------------|------------------|----------|--------------------|
| 1048576 | 32 | 16 | 65536 | 3 | 57.429 | 57.429 |
| 2097152 | 32 | 16 | 131072 | 3 | 109.858 | 109.858 |
| 4194304 | 32 | 16 | 262144 | 3 | 214.715 | 214.715 |
| 8388608 | 32 | 16 | 524288 | 3 | 424.430 | 424.430 |

Three things follow, and each is a bound test:

1. **4 MiB and 8 MiB COLLECT.** The payload table's "segfault (not collected)" rows are replaced
   by these numbers. 16 isends per rank is flat from 1 MiB to 8 MiB while the chunk is S/16.
2. **The per-link delay is exactly the model's**: chunk/(bw_gbps*125) + latency_us, to the
   millisecond-rounded digit the trace prints. That is the first end-to-end check of the pkb
   per-link timing path at these sizes.
3. **Three distinct digests, not two**, at every size measured -- which is what the reviewer
   measured on 2026-11-09 and the table had recorded as 2.

## What was NOT the problem (withdrawn)

The filed premise ("chunk payloads above the 1 MiB FG_FAB_MAX_PAYLOAD cap") is **wrong** and is
withdrawn: the plugin advertises `maxP2pBytes = maxCollBytes = CAP = FG_FAB_MAX_PAYLOAD`, and
NCCL chunks to that advertised size, so a request above 1 MiB never reaches the fabric. The
1 MiB cap stays as the fabric's documented contract; nothing needed to be chunked.

## How the measurement is produced now (queue, job ids, and the device)

Round 1 of this artifact described `measure.py` spawning the ranks itself and called the run
"CPU-only". Both were wrong for the code that ships:

* the collective is **REAL NCCL on the real device**; only the WIRE is modelled (the m3d.8 net
  plugin and its fabric calendar). `job.json` therefore says `gpu_used: true`, lists the four
  gpqueue job ids, and the `cpu_only` claim is gone;
* every size is **one gpqueue submission** through `scripts/gpu_run.sh`, and each row in
  `rows.json` carries the `gpu_job` it came from. Measured on this branch:

  | size | job id | isends/rank | chunk | delay_us | failures |
  |---|---|---|---|---|---|
  | 1 MiB | 20261130t095910-78ddee06 | 16 | 65536  | 57.429  | 0 |
  | 2 MiB | 20261130t095919-67c0df14 | 16 | 131072 | 109.858 | 0 |
  | 4 MiB | 20261130t095927-aaf4b885 | 16 | 262144 | 214.715 | 0 |
  | 8 MiB | 20261130t095936-7783d6a7 | 16 | 524288 | 424.430 | 0 |

* the ranks live in `run_ranks.py`, which starts each in its own session with `PR_SET_PDEATHSIG`
  and kills the **group** on timeout, on any exception and on SIGINT/SIGTERM. This bead's own
  ancestor leak was two ranks that outlived a parent that gave up.

## The gate consequence, stated plainly

The ledger row `hqxw_link_table` binds the end-to-end collective, and that test submits through
`gpu_run.sh`. So the landing gate runs **two queue jobs** (plant and restored) inside its own
stage: a land now needs a visible GPU AND a free queue slot, and the row's budget (600 s) sits
inside the `--fast` cap (900 s). That is a deliberate cost -- the alternative is a row that certifies
a collective nobody ran -- but it is a real one and a reader should know it before scheduling a land
on a busy box. The queue's own `--max-runtime` is the backstop; `run_ranks.py` kills the group at
60 s first, so a hung collective surfaces as a failed assertion rather than as a job timeout.

## Item 4: the suite -- the GATED run is the headline, and one number per fact

    GATED branch run (.lab/runs/gpu-sim-hqxw/unit-suite.log, cited by the paired artifact
    .lab/gates/gpu-sim-hqxw.paired.json, taken at the reviewed head before the rebase onto
    qlac's land; the rebase is content-preserving and this file is byte-identical across it):

        1 failed, 1392 passed, 16 skipped, 4 deselected in 954.91 s
        FAILED tests/test_vuoq_collect_guard.py::test_checker_refuses_syntax_breaking_plant

    BASE run at the same head (.lab/scratch/presubmit-gpu-sim-hqxw/paired-base-unit-suite.log):

        3 failed, 1365 passed, 27 skipped in 892.69 s
        FAILED tests/test_bd_ready_filter.py::TestStatusLookupFailsLoudly::test_the_live_map_is_not_all_closed
        FAILED tests/test_tree_state_supersession.py::TestTheSupersessionRule::test_content_on_master_is_recorded_even_when_the_ref_survives
        FAILED tests/test_vuoq_collect_guard.py::test_checker_refuses_syntax_breaking_plant

**EXIT 0 IS NOT WHAT THE GATED RUN SHOWS.** This branch's failing set is
`{test_vuoq_collect_guard.py::test_checker_refuses_syntax_breaking_plant}`, and that id is the
harness's OWN recorded host-resource candidate for this head (`paired.json`, `host_resource.candidates`).

**NO NEW FAILING IDS.** The branch's failing set is a SUBSET of the base's three at the same head: the
two base-only ids (`test_bd_ready_filter.py::TestStatusLookupFailsLoudly::test_the_live_map_is_not_all_closed`
and `test_tree_state_supersession.py::TestTheSupersessionRule::test_content_on_master_is_recorded_even_when_the_ref_survives`)
are the known clone-location artifacts (gpu-sim-qd02), which is why they fail in the base clone and not
here. Nothing this branch added fails.

**A SECOND RUN EXISTED, and it is not the citation.** An earlier serialized run of the same selection
in this worktree finished `1390 passed, 23 skipped, 0 failed in 875.25 s (exit 0)`; its only capture is
the transient harness log `.lab/runs/rmx3d52x2g/run.log`, not a suite capture under `.lab/gates`, and
it is NOT the run the paired artifact gates. It is recorded here as a second run, with its capture
named, rather than substituted for the gated one: two runs of the same selection (1413) with different
outcomes is the fact, and headlining the prettier one when its capture is a transient log is exactly
the substitution this file exists to avoid.

**THE EARLIER DEFERRAL REASON WAS WRONG AND IS WITHDRAWN.** It read

    suite: NOT RUN (box memory pressure; SIGBUS; serialized re-run pending)

and "box memory pressure" is not what was measured. The SIGBUS was **this repo's own shared-memory
segment exhausting `/dev/shm`** -- a repo-side defect, which belongs in a bead and a fix, not in a
"the host did it" file. The evidence, in the order that settles it:


* the SIGBUS was **not RAM pressure**. `/dev/shm` was 80% full -- 13 GB of 16 GB -- with **170
  segments named `gpusim-3v6d2-<pid>`, 75,505,664 bytes each (12.84 GB = 11.95 GiB) and ZERO live owners**. A
  write into a tmpfs-backed mmap with no space raises SIGBUS, not ENOMEM;
* the crash site was `tests/test_3v6d2_contention.py:41` in `_run`, the test that calls
  `fg_fab_attach('3v6d2-<pid>', ...)` -- the segment's creator, whose path is
  `ftruncate(tsz)` + `mmap(MAP_SHARED)` + `memset(hdr, 0, tsz)`; a write into a tmpfs page with no
  space faults with SIGBUS, not ENOMEM;
* **REPRODUCED IN ISOLATION, host untouched**: in a private mount namespace,
  `unshare -rm bash -c 'mount -t tmpfs -o size=8M tmpfs /dev/shm && pytest tests/test_3v6d2_contention.py'`
  dies with `Fatal Python error: Bus error` at Line 41 in `_run`. Control: with a normal `/dev/shm`
  the same test is 4 passed in 0.56 s and leaves 0 segments;
* **NOT BRANCH-SPECIFIC**: the same namespace reproduction on **main** (`8e43f79c`, clean disposable
  worktree) dies identically at line 41 -- the defect is in landed code, not in this branch;
* the library unlinks only from `atexit` and its SIGTERM/SIGINT/SIGHUP handlers (`fakegpu_fabric.c:121-144`),
  so a run killed by **SIGKILL or SIGBUS** leaves its 75 MB file behind; after clearing the 170
  stale files, one clean suite run leaked **zero**, so the accumulation comes from runs that DIE,
  and each death makes the next more likely;
* filed as gpu-sim-64tp (the detach path should unlink the machine-global name; the /dev/shm
  preflight should refuse above a threshold and name the leaked segments).

The earlier citations remain true and are kept here so the history is not rewritten: the worktree run
that died with `exit.json: {"signal": "SIGBUS"}` after one progress line, and the pre-submit's
`unit suite exit -7 CPU-side` with 114 extension modules listed and unparseable failure ids. Both
were the same exhaustion, not a branch defect -- and neither was ever recorded as a pass.

## Provenance: UNVERIFIABLE (ids predate the store's retention) -- gpu-sim-0bxq, 2026-12-07

The four `jobs[]` ids in `job.json` are from 2026-11-30. The gpqueue job store
(`~/.local/state/gpqueue/jobs`) PRUNES: measured on 2026-12-07 it held 208 records whose
oldest was `20261205t073615-890b0c70`, so there is no record for any of them and none can be
re-derived. **UNVERIFIABLE: ids predate the store's retention.**

What that does and does not mean:

* It is NOT evidence that the ids were fabricated. The store's own retention makes
  "pruned" the only hypothesis distinguishable from inside.
* It is NOT a pass either. This artifact is not relabelled verified, and the ids are not
  deleted: they are the only remaining evidence that a queue record once existed.
* The check that reads them (`scripts/check_gpu_spawns.py`) now has three outcomes --
  resolves / pruned (report the boundary, do not fail) / inside-window-and-absent (fail) --
  so age alone no longer turns the tree red.

**Going forward**, an artifact embeds its job record at submission time:
`scripts/gpu_run.sh ... --job-record <file>` writes `{job_id, job_record, job_record_sha256}`
when the run finishes, and that object goes into `job.json`'s `jobs[]`. The spawn guard then
verifies the artifact from its own bytes, with the store emptied (arm (d) in
`tests/test_qlac_gpu_spawn_guard.py`). This bead's own ids cannot be retrofitted: the record
they would embed no longer exists.
