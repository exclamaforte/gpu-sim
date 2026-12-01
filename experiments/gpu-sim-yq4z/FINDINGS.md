# gpu-sim-yq4z: the mutation registry loaded EMPTY wherever the pre-submit exec'd it

## The defect, as it appeared in four independent pre-submit logs

    [labd] fs2y mutation shard skipped: <tree>/.lab/tmp/implementer/tmpXXXX/scripts/fs2y_mutations.py:
           NameError: name '__file__' is not defined

The harness's shard loader falls back to `exec(compile(path.read_text(), path, 'exec'), ns)` -- a **bare
namespace**. This repo's `scripts/fs2y_mutations.py` computed its shard directory from `__file__` on its
first line, so the fallback raised, the loader caught it ("report, never raise" is right for a daemon
tick), and the registry came back `{}`. One log line, and every ledger row's mutation check is vacuous in
exactly the path a gate uses.

## What changed (repo side)

* `_here()` resolves in three **named** steps: `__file__` (every normal caller), then
  `GPUSIM_FS2Y_MUTATIONS_DIR` (a caller that knows the tree says so), then the working directory upward
  (an exec whose cwd is the tree). The step that answered is recorded, so a log can say how the registry
  was found instead of leaving it to be guessed.
* **Nothing found is a RuntimeError** that lists every place searched. Never an empty registry.
* **Zero shards in a directory that exists is also a RuntimeError.** A directory that exists and holds
  nothing used to read as "clean" -- the same vacuity one level in.

The harness's "report, never raise" policy for a gate-stage caller is a separate question in a separate
tree; this branch removes the reason the fallback failed and makes emptiness impossible to mistake for
success on this side.

## Measurement (`output.log`, derived into `metrics.json`)

    A  bare exec, cwd = repo root (the pre-submit's path)          110 mutations   (110 shards on disk)
    B  bare exec, cwd = tests/                                     110             (walk up, not guess)
    C  bare exec, cwd = /   (no tree above it)                     REFUSES, names what it searched
    D  a tree whose shard dir exists and is empty                   REFUSES: "ZERO mutations"
    E  tests/test_yq4z_mutation_registry_loading.py                5 passed
    F  normal import                                               110

## Two traps this bead walked into, recorded because both are general

1. **The plant failed by EXCEPTION first.** Restoring `__file__`-only resolution made my test print the
   child's traceback, so the append-only stage recorded a NameError rather than a bite -- and it was right
   to refuse (gpu-sim-d2jc). The child now reports a COUNT or the sentinel `EXEC-FAILED`, and the test
   asserts on the **value**.
2. **pytest's tmp dir lives INSIDE this repo** (the `/tmp` quota rule). A test that wants a cwd with no
   repo above it cannot use `tmp_path` -- it silently finds the real shards by walking up and passes for
   the wrong reason. That test uses `/`.

A third, smaller one: the artifact's own error text carried an absolute machine path (`.../yq4z_empty/...`)
into `output.log`, which the lint refuses -- a message *explaining* a rule is still text in the artifact.
`bare_exec.py` now prints the tree as `<tree>`.

## Why the pre-submit still logs "fs2y mutation shard skipped"

The skip line is about the BASE side, not this branch. The pre-submit measures main and the branch in the
same window; the base side runs main's `scripts/fs2y_mutations.py`, which still computes its shard
directory from `__file__`, and the harness execs it in a temp copy without the shard directory. That is the
defect this branch fixes, so main keeps logging the skip until this lands; a base copy cannot be patched by
the branch that fixes it. After the land, the same line read from a pre-submit log is a regression signal
rather than the known shape.

## Determinism of the record

`output.log` is a function of the tree: the only run-variable token pytest produced was the duration
(`5 passed in 0.21s`), which is stripped before the count is printed, and the count itself is asserted --
a collection failure now fails the artifact instead of being recorded as `0`.
