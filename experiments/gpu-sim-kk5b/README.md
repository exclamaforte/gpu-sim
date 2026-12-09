# gpu-sim-kk5b — a disposable worktree must carry ROOT's uncommitted changes

## The defect (measured 2026-11-18 on gpu-sim-kte9)

`tests/test_append_only.py::_disposable_worktree()` checks out **HEAD** into a temp tree:

    git worktree add --detach <tmp>/wt HEAD

A `mutation_plant` row applies its mutation to ROOT **uncommitted**. The bound test then
inspects the disposable tree, which holds HEAD — so the mutation is not there, the plant
"ran", and the arm stayed **green**. kte9's row was unplantable this way ("invisible to
run_script (worktree from HEAD)"), and 7xo5 hit the same wall from the other side: five
plant tests had to be rewritten as `plant=` callbacks that write INSIDE `wt`.

The class is backwards: the better a test isolates itself, the less plantable its row
becomes. And the escapes are all refused (`n/a`/`positive_only` rows, `EXEMPT_ROWS`
self-exemption, `--no-verify`), so a row bound to a correctly isolated test could not be
written at all.

## Fix (option (b) of the bead)

`sync_dirty_into(root, wt)` in `tests/test_append_only.py`, called by
`_disposable_worktree()` before it yields:

* manifest = `git -C root status --porcelain -z --untracked-files=all -- . :(exclude).lab`
  (`-z` so a path with a space or newline cannot be split; `-uall` so a new directory
  arrives file by file);
* **modified/untracked** paths are copied (symlinks recreated as symlinks);
* **deleted** paths are deleted in `wt` — a removal must travel as a removal, otherwise
  HEAD's copy stays and a removal plant silently tests nothing;
* `.lab/` and `.git/` are excluded (scratch/daemon state must not leak into every tree);
* **read-only with respect to ROOT**: `git status` plus reads, no writes — so it cannot
  reintroduce the dirty-tree class the isolation exists to prevent.

## Arms (`tests/test_kk5b_dirty_sync.py`, 5)

Fixtures are built **outside every enclosing repository** and assert
`realpath(rev-parse --show-toplevel) == the fixture dir` before any ref operation
(gpu-sim-qnz9/89mu), because the daemon exports a TMPDIR that lives inside a repo.

1. `test_the_defect_a_worktree_is_HEAD_so_the_mutation_is_invisible` — reproduces kk5b
   (HEAD bytes present, mutant absent), then shows the sync makes the mutant the bytes
   the test reads.
2. `test_modified_untracked_and_deleted_all_travel`
3. `test_root_is_untouched` — status and bytes identical after the sync.
4. `test_lab_state_is_not_copied` — `.lab/state.json` is TRACKED and dirty in the fixture,
   with a premise assertion that `git status` sees it, so the arm fails if the exclusion
   is dropped rather than passing because git never mentioned the path.
5. `test_a_clean_root_syncs_nothing`

**Plant (measured):** with `sync_dirty_into` returning `[]` (sync disabled), arms 1 and 2
go RED; with it, 5 passed. Production wiring re-checked at the same tip:
`test_append_only.py -k "unretired_deletion_fails or retired_deletion_passes"` → 4 passed.
