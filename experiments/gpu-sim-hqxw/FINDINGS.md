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

## Item 4: the suite is DEFERRED, in the PI's words

    suite: NOT RUN (box memory pressure; SIGBUS; serialized re-run pending)

Recorded verbatim under the PI's 2026-11-30 ruling: a paired pre-submit delta is NOT a recorded suite
measurement (it compares against main, it does not pass/fail the suite), and a serialized run is not
to be demanded on a box that is SIGBUS-ing.

The two citations:

* my worktree run, `exit.json: {"code": null, "signal": "SIGBUS"}` after one progress line, no test
  count (`pi-research-lab/bin/python3 -m pytest tests/ -q`);
* the pre-submit harness's own CPU-side run in the same minute: `unit suite exit -7 CPU-side`, 114
  extension modules listed, failure ids unparseable -- recorded by the harness as "the suite did not
  complete", not as a pass.

The filesystem evidence, so the deferral cannot be read as an untested claim: `scripts/check_fs_headroom.py`
reports metadata 76.6% (9.96 GiB of 13.00 GiB, limit 97%) and 11.47 GiB device unallocated at every
attempt, and small suites pass in ~1 s. The box had 18 GiB of 30 GiB in use by other sessions.

The same SIGBUS reached this branch's own ledger row: `20261130t132340-18da1048`, the row's RESTORED
half, reported `run_ranks: ranks exited {1: -7, 0: -7}` -- both NCCL ranks killed by the signal --
while the record's measurement jobs finished exit 0 minutes earlier. Filed as gpu-sim-p3cu (which now
classifies a signal-killed row as `DEFERRED (host memory)` rather than as "the restored target did
not pass"). Re-run the suite serialized when the box is quiet; this deferral is NOT a pass and is
never inferred from `--fast`.
