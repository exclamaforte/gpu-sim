# gpu-sim-vxle: the gate stops reading the developer's tree as branch evidence

## The defect (measured 2026-12-05T09:33Z, implementer + PI)

`tests/test_94pp_read_only_integration.py` hardcodes
`INTEGRATION = /home/gabe/Documents/gpu-sim` and asserts the read-only dirty
backstop does NOT refuse there. The backstop (`scripts/check_append_only.py:1328`)
legitimately exits 2 on any TRACKED modification. So the test's result was a
property of whoever's checkout sat at that path: with ` M lab.config.json` in
main (a key no code reads) it failed on every gate, branch AND base. Because
`tests/baseline_failures.txt` is empty and `tests/environment_sensitive_ids.txt`
did not exist, the test was a CANDIDATE, forcing the paired base-side suite:
base side 1413s against `presubmit.timeout` 3000 -> GATE-DEFERRED with nothing
latched, branch suite 1491.75s.

## The fix (the bead's option 1)

Create `tests/environment_sensitive_ids.txt` with the reviewed entry:

    test_94pp_read_only_integration.test_read_only_mode_is_not_refused_in_the_integration_tree  location-dependent  -- <measured reason>  (2026-12-12)

The gate reads MAIN's copy (`lab.py reviewed_environment_sensitive_map`,
`git show main:tests/environment_sensitive_ids.txt`), so the declaration takes
effect for the gates that run after it lands; the file did not exist before, and
an absent allowlist is indistinguishable from an empty one. The test itself is
NOT rewritten and no local edit is committed: `lab.config.json` is workspace
state, and the honest fix is that the gate stops treating the workspace as a
verdict about the branch.

## Bound

`tests/test_vxle_env_sensitive_ids.py` (3 tests): every non-comment line parses
(id + kind + `--` reason + a dated window) and RESOLVES to a real test file (an
id the gate can never match excludes nothing); the workspace test is declared,
location-dependent, windowed and its reason names the mechanism; and the
declaration goes STALE the other way -- if the hardcoded `INTEGRATION` line ever
disappears, the entry must be removed with it.

The mutation `scripts/fs2y_mutations.d/vxle_undeclared_workspace_test.py`
removes the entry (the pre-vxle state): the guard tests FAIL by assertion.
Ledger row: `vxle_workspace_test_declared`.

## Verification (`bash run.sh`)

A/B on the list with the gate's own parse: 0 entries name the workspace test
without the entry, 1 with it, window `2026-12-12`; guard suite green; the
workspace test still green on this clean tree (the entry does not hide a real
branch failure). `output.log` is the transcript, `metrics.json` is derived from
it and refuses to be written on any miss.
