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

## Fix (harness branch `lab/gpu-sim-y1e0`)

1. the w4odr cleanup removes only the mkdtemp child it created;
2. the preflight fallback parent is a fresh per-call `lab-gate-*` sandbox, not
   the fixed shared name;
3. regression arms + fs2y row/shard/evidence before the first submit.
