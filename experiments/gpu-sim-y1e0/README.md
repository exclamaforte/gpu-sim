# y1e0: the shared gate scratch root is deleted by a unit test's cleanup

## Conclusion (proof, not hypothesis)

The deleter of `/var/tmp/lab-gate` is
`tests/test_w4odr_tmpdir_preflight.py:204` (harness repo):

```python
self.addCleanup(lambda: __import__("shutil").rmtree(
    str(Path(suite_tmpdir).parent), True))
```

`suite_tmpdir_preflight()`'s fallback destination is `<base>/lab-gate`. With
`base=/var/tmp` that is **the configured default gate scratch root itself**, so
the replacement suite TMPDIR is `/var/tmp/lab-gate/lab-suite-XXXX` and the
cleanup removes its **parent** — every live gate's sandboxes with it.

Reached when the suite's TMPDIR probe FAILS (the test mocks /tmp dead), i.e. in
every full suite that runs that test. That is the 350-422 FileNotFoundError
poisoning in the bead description, and it is why all observed deletions land
mid-suite: the test lives in a late-finishing shard, in-process.

## Instruments

* `lab_trace.c` — LD_PRELOAD libc shim: logs `rmdir`/`unlink`/`unlinkat`/
  `rename` of any path containing `lab-gate`, with pid, cmdline (and rename
  target). Run over the full 5496-test harness suite with TMPDIR inside a
  recreated root. Result: the root was rmdir'd from a unittest shard process;
  the capable janitor (`lab.py ensure`) only reaped a *sandbox* in the same log.
* `audit_hook_sitecustomize.py` — installed via `PYTHONPATH=<dir>`; a
  `sys.addaudithook` that logs the full Python stack for any removal of a path
  named `lab-gate`. Gave the exact file:line above.
* `vz_audit.log` — the audit-hook output (05:22:46Z run).
* `lab_gate_removals.log` — the shim output from the full-suite run.
* `watch_lab_gate.py` — the 0.5s identity watcher used to prove the root's
  inode disappears/reappears (all-process + fd dump at event).

## Fix direction (carried by the HARNESS lab's branch, not this one)

This repo's branch carries only the instruments, the measured diagnosis and the
reproducer. The code fix lives in the harness repo (`pi-research-lab`) on that
lab's own branch:

1. the w4odr cleanup removes only the mkdtemp child it created;
2. the preflight fallback parent is a fresh per-call `lab-gate-*` sandbox, not
   the fixed shared name;
3. regression arms there before its first submit.

## The reproducer (`reproduce_foreign_land.py`)

    python3 experiments/gpu-sim-y1e0/reproduce_foreign_land.py [--root DIR]

Builds a throwaway stand-in for the shared root plus a bystander "live gate"
sandbox with a sentinel, arms `watch_lab_gate.py` on the throwaway root, then
executes the measured deleter's shape (`rmtree(Path(mkdtemp(dir=root)).parent)`,
test_w4odr_tmpdir_preflight.py:204). Exit 0 only when the watcher saw the root's
identity change, the bystander's sentinel is GONE and the root is gone -- the
exact poisoning the bead describes, reproduced in seconds on a root that is not
the real `/var/tmp/lab-gate`.

`tests/test_y1e0_gate_root_cleanup.py` runs it; the plant
`scripts/fs2y_mutations.d/y1e0_safe_cleanup.py` changes the reproducer to the
SAFE shape (remove the mkdtemp child), which makes the reproduction fail -- a
reproducer that no longer reproduces is not evidence.

## Artifacts (the record the pre-submit requires)

`bash run.sh` (CPU-only, ~40 s) runs the reproducer three times on throwaway
roots and once with the SAFE cleanup shape; the transcript is `output.log`, and
`metrics.json` is derived from it by `gen_metrics.py` (never hand-edited). The
record asserts 3/3 exact reproductions (identity change seen, bystander sentinel
gone, shared root gone, both directories real before) and 1/1 mutant killed (the
safe shape does not reproduce, so the record can fail). `run.sh --check` replays
the record and compares the transcript and metrics byte for byte; `run.sh
--measure` is the staleness mode and re-derives `metrics.json` from the
committed transcript. `job.json` carries the CPU provenance; no GPU was used.
