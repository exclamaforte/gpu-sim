# Retired ledger rows -- evidence, NOT ledger entries

Nothing in this directory is walked, validated or counted. The two walkers that
own this area both list their directory WITHOUT recursion, so a subdirectory is
invisible to them:

- `scripts/check_append_only.py:load_ledger_entries()` iterates
  `tests/fs2y_ledger.d/*.json` with `os.listdir` (non-recursive);
- `scripts/check_shard_format.py` globs `*.json` in the same flattened directory.

A row belongs here when the ledger's own rules make it un-walkable rather than
when someone would like it to be quiet. The current class is a bead whose fix is
TO the verifier or its fixtures: every test that can observe such a change
imports or execs `check_append_only.py`, and the guard at
`scripts/check_append_only.py:632-635` refuses a row whose target is
self-referential ("a ledger row must name a PRODUCT test"). The guard runs
BEFORE the `EXEMPT_ROWS` check, so an exemption cannot admit one either. The set
of bindable targets for this class is therefore empty by construction, not by
policy -- measured on gpu-sim-sxtg (three distinct attempts, three refusals) and
stated for the fixture-repair face on gpu-sim-4lhu.

## als2_fixture_shape

gpu-sim-als2 is CLOSED; its repair is on main (aeddf64b), and its coverage is
the checker's own self-tests, not a product test. The three files here are the
row + mutation that would bind it:

    als2_fixture_shape.json   the ledger row (state passing, target
                              tests/test_nfxi_row_timeout.py::test_row_timeout_is_not_a_bitten_plant)
    mutation.json/.py         the registered mutation it names

They were committed by PI ruling on gpu-sim-cvr5 (2026-11-29) so that a closed
bead's ledger evidence cannot be lost the way seven gate-citation tips were
pruned that day. Committing the row as an ACTIVE entry was tried first and made
main red with the self-reference refusal quoted above; this directory is the
arrangement that preserves the evidence and keeps the walk green. When sxtg or
4lhu is fixed (a verifier-self-test row class, or accepting a row whose bound
test execs the checker when the MUTATION does not target it), this row should be
promoted back into the live ledger with the fix's own gate.
