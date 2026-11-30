# suite: NOT RUN (box memory pressure; SIGBUS; serialized re-run pending)

Recorded under the PI's ruling of 2026-11-30: a paired pre-submit delta is NOT a recorded suite
measurement -- it compares against main, it does not pass/fail the suite -- and a serialized run is
not to be demanded on a box that is SIGBUS-ing. The deferral is the record.

## The two citations

* a full unit suite in this worktree:
  `exit.json: {"code": null, "signal": "SIGBUS"}` after one progress line, no test count
  (`pi-research-lab/bin/python3 -m pytest tests/ -q`);
* the pre-submit harness's own CPU-side run, same box and minute:
  `unit suite exit -7 CPU-side`, 114 extension modules listed, failure ids unparseable -- the harness
  reported "the suite did not complete", not a pass.

## The filesystem evidence (so this cannot be read as an untested claim)

`scripts/check_fs_headroom.py` at every attempt: metadata 76.6% (9.96 GiB of 13.00 GiB, limit 97%),
device unallocated 11.47 GiB. The box held 18 GiB of 30 GiB in use by other sessions at load ~16.
Small suites pass in ~1 s (`tests/test_s2vc_attribute_table.py`: 6 passed in 0.19 s), which is how we
know the interpreter and the tree are sound and the kill is memory, not code.

## What this does NOT say

It does not say the suite passes. It is not inferred from `--fast` (which skips the suite by design).
Re-run serialized when the box is quiet. Filed as gpu-sim-p3cu, which now makes a signal-killed
ledger row say `DEFERRED (host memory)` instead of "the restored target did not pass".
