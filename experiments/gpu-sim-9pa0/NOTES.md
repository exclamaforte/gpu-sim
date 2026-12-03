# gpu-sim-9pa0 — does REAL NCCL obey the DECLARED spine-leaf?

## The chain under test

    GPUSIM_TOPOLOGY (spec_1to1.json | spec_2to1.json)
        -> rate_table.py            epic_cluster.link_model short/c_path_bw, the code that produces 1.968x
        -> FAKEIB_LINK_TABLE        the interposer's per-pair clock (experiments/gpu-sim-7q3w.3/ibverbs_shim.c)
        -> NCCL ring all-reduce     real libnccl, 8 ranks, one aliased device each
        -> busbw per rank           NCCL's own busbw formula, 2*(N-1)/N * bytes*iters / elapsed

Nothing else reads the spec. That is what makes the BITE arm meaningful: the plant points GPUSIM_TOPOLOGY at
the 1:1 spec while the record labels the arm 2:1, so the table it derives carries the 1:1 rate. If the 2:1
ratio reproduced under that table, the run would be reporting a number the table cannot produce -- i.e. it
would not be reading the spec -- and every number would be worthless.

## The two specs

They differ ONLY in the leaf's uplinks:

| spec | rack layout | leaf ports | uplinks | declared | derived share |
|------|-------------|-----------|---------|----------|---------------|
| 1to1 | 2 racks x 4 devices | 4 | 4 | 1:1 | 400.0 GB/s |
| 2to1 | 2 racks x 4 devices | 4 | 2 | 2:1 | 200.0 GB/s |

The bead's prose names "1:1 with 8 uplinks vs 2:1 with 4", which is vg7i's 8-port leaf (16 ranks). The
experiment's rank count is EIGHT (the bead says so, and the box is cgroup-limited to two CPUs), so the leaf
has four ports and the same two ratios are 4 uplinks and 2 uplinks. Nothing about the comparison changes:
what the 2:1 declaration halves is the cross-rack share, and it does so at 4 ports exactly as at 8.

## The seam, and why a missing pair must REFUSE

Before this bead the shim had ONE global FAKEIB_BW_GBPS, so a four-uplink spec could not change anything the
wire did: two specs would produce the same clock for a reason that has nothing to do with NCCL. The seam is
FAKEIB_LINK_TABLE -- a JSON table of every ORDERED pair, derived from the spec.

A table with a missing pair must refuse loudly (exit 3, message names the pair). A silent fallback to the
global rate would make the table decorative in exactly the way a defaulted port count makes a declared switch
decorative: the run would pass, the numbers would look plausible, and the table would not be under test.
`test_link_table.c` exercises that refusal (and five neighbours) with no GPU, no QP and no rank.

## What NCCL can see

`epic_cluster.nccl_topo.emit()` produces NCCL's own topology XML from the same description. For these two
specs the XML is BYTE-IDENTICAL: NCCL's schema (system/cpu/pci/gpu/nic/net) has no leaf, no uplink and no
oversubscription, so the rack layout survives (one numa domain per rack) and the leaf does not exist at all.
That is the measured gap -- it is why the rate table, not NCCL's detector, is the channel by which the
declaration reaches a collective.

## Outcomes (exactly three, no fourth)

ratio = busbw(1:1) / busbw(2:1) at the multi-MiB size:

* ~2 (1.7-2.3): the model and real NCCL agree -- the spine-leaf declaration is a measured property.
* ~1 (<1.7): NCCL is NOT using the declared uplink share. A FINDING, not a failure: capture the NCCL_DEBUG=INFO
  topology section and report which path it chose.
* >2.3: arbitration costs more than the model admits -- the queueing term vg7i declares UNMODELLED.
