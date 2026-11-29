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
