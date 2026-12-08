# gpu-sim-eedx — the append-only worktree registry loses a concurrent record

## Mechanism (reproduced, deterministic)

`scripts/appendonly_worktrees.py` was read-modify-write at file level:

```
read_records()  -> parse every line
write_records() -> open(rp, "w")      # TRUNCATES, rewrites only what it knows
cmd_unrecord / cmd_reap: read -> filter -> write
```

The registry is the SHARED file (main checkout's `.lab/tmp/appendonly-worktrees.jsonl`), so
two agents' suites can interleave:

```
registry = ['/a'];  A: read -> ['/a'];  B: append('/b');  A: write(['/a'])
after    -> ['/a']            # '/b' is GONE
```

A **live** record is erased, so a leaked tree becomes invisible to the next reap — the exact
failure the registry exists to prevent (k3gb).

## Fix

* one exclusive `registry_lock()` (`fcntl.flock` on `appendonly-worktrees.jsonl.lock`)
  around **every** read-modify-write — `unrecord`, `reap` **and** `record`'s append, so an
  append cannot land between another writer's read and its truncating write;
* `write_records()` writes a temp file, `fsync`s and `os.replace`s it, so no reader or
  crash can observe a half-truncated registry (and no `.tmp.*` file is left behind);
* `cmd_reap`'s body moved to `_reap_locked()` so the lock covers the whole critical section
  (including the `git worktree remove` decisions) and is released on every exit path.

## Arms (`tests/test_eedx_registry_lost_update.py`, 5)

1. `test_the_defect_...` — the bead's measurement reproduced at the level that caused it
   (read, concurrent append, whole-file write → the append is gone).
2. `test_a_record_waits_for_the_lock_too` — deterministic, not racy: while this process
   holds the lock, a recording child must **not** land its line; after release it must.
3. `test_many_concurrent_records_all_survive` — 12 concurrent `record`s against repeated
   `unrecord` of an unrelated path → all 12 present.
4. `test_unrecord_waits_for_a_writer_that_holds_the_lock` — a child holds the lock for 0.6 s;
   `unrecord` blocks (measured ≥ 0.3 s) and the record set is correct afterwards.
5. `test_the_rewrite_is_atomic_and_leaves_no_temp_files`.

Fixtures are scratch roots **outside every repository** (asserted: `rev-parse --show-toplevel`
must fail) and are handed to the script via `APPENDONLY_MAIN_ROOT`.

## Measured

* **Plant** (make `registry_lock()` a no-op) → arms 2, 3, 4 **RED**; with the lock
  **5 passed**.
* Production consumers: `tests/test_append_only.py -k "unretired_deletion_fails or
  retired_deletion_passes"` → **4 passed**, and no leaked `appendonly-wt` worktrees remain
  in `git worktree list`.

## Deletion audit of `scripts/appendonly_worktrees.py` (gate attempt 1 refusal)

Attempt 1 refused the branch with `deletions in tests/ or scripts/ (13): DELETION
scripts/appendonly_worktrees.py:...`. Measured against the trunk (`git diff --numstat
main -- scripts/appendonly_worktrees.py`, re-measured at whatever the branch tip is, since a
rebase rewrites shas): **13 removed / 52 added**, and
**11 of the 13 are re-added verbatim** (stripped-text compare of every `-` line against
every `+` line) — they moved *inside* `registry_lock()`/the atomic writer, they did not
disappear:

    with open(rp, "a") as f:            f.write(json.dumps(rec) + "\n")   f.flush()
    os.fsync(f.fileno())                try: / except Exception as e:
    print(f"appendonly: corrupt registry {rp}: {e}", file=sys.stderr)   return 1
    records = [r for r in records if r.get("path") != args.path]         write_records(records)

The two that changed are both strictly stronger:

* `import argparse, json, os, subprocess, sys, time` -> `+ contextlib, fcntl` (superset).
* `with open(rp, "w") as f:` -> `with open(tmp, "w") as f: ... os.replace(tmp, rp)`:
  the in-place truncating writer is replaced by temp-file + `os.replace`, so no reader and
  no crash can ever observe a half-written registry. The `write/flush/fsync` trio above is
  kept, now on the temp file, and the fsync is what makes the rename durable.

No assertion was removed: the file has no assertions, and `tests/` is untouched by this
branch's fix commit (the row/plant rework commit only adds files under `tests/fs2y_ledger.d/`
and `scripts/fs2y_mutations.d/`).
