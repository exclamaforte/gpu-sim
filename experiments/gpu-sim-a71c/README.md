# a71c — the staleness stage scopes to a branch's RECORD, and historical records declare themselves

Split out of `gpu-sim-qfgy` by PI ruling (2026-12-06), raised to P1 with a second
contract on 2026-12-11. Two properties, both enforced by
`scripts/check_metrics_staleness.py` and both driven through its CLI in
`tests/test_a71c_staleness_scope.py` (19 arms):

## (i) RECORDS, not every touched file

A record is a file that carries a run's numbers: `metrics.json`, `measure.json` (it
governs them), `job.json` / `RUN.json` / `manifest.json` (what the numbers are evidence
for and what they were measured on), any `*.jsonl` / `*.csv` row file, and anything an
artifact's own `measure.json` declares as an output. Each name states **why** it is a
record (`record_reason()`); a name that cannot say why is not one.

Code — `run.sh`, `gen_metrics.py`, a checker, a shared measurer under another
artifact's directory — is **not** a record. A branch that only edits code claims no
numbers, so there is nothing to re-measure, and the checker says so by name
(`code-only: experiments/<id> changes no record (...)`), not by silence.

Before this, a branch that edited a single file inside an artifact directory was
demanded a measuring mode for the artifact, and for an artifact whose record cites
external queue state (gpqueue ids/states/timestamps) a generator could only satisfy
that by **inventing** the state (PI ruling 2026-12-02, option (a)).

## (ii) A historical record is VERIFIED, never re-derived

An artifact may declare `experiments/<id>/historical_record.json`:

```json
{
  "measured_at": "<commit>",
  "record_sha256": {"metrics.json": "<sha256>"},
  "why": "<why this record is history and must not be regenerated>"
}
```

The stage then requires, and reports, all three:

1. `measured_at` is a commit in this repository (`git cat-file -e <sha>^{commit}`);
2. every named record exists and hashes to its pinned value;
3. **the artifact's RECORD SET is the measured one** — every record-class path under
   `experiments/<id>` has the same status and bytes as at `measured_at`, and no recorded
   file was added, renamed or deleted (the declaration file itself excluded); a historical
   record may not be rewritten, and a re-derivation on a moved record is a NEW record
   (`gpu-sim-bbx5`). Code under the artifact may move and is reported.

### Rework (reviewer NEEDS-REWORK at ef9650a0; PI ruling and revision 2026-12-11)

Pinning `record_sha256` alone was a hole: the check intersected the branch's changed
files with the pinned set, so a changed `job.json`, a new `.jsonl`, or a new
`measure.json` could sit under a "HISTORICAL record verified" banner. The pin is now
the artifact's **RECORD SET**: `git diff --name-status <measured_at> -- experiments/<id>`
(the declaration file itself excluded) plus `git ls-files --others` under the same path,
with each changed path classified by the same `is_record()` vocabulary the stage uses for
scope (`RECORD_NAMES`, `RECORD_SUFFIXES`, and every output `measure.json` declares).
A record-class path that was modified, added (tracked or untracked), renamed or deleted
fails **by name**; code-class paths are allowed and named in the pass sentence. The
`record_sha256` map stays as the readable receipt, never as the only check.

The directory pin (one revision earlier) was rejected by the PI for a concrete reason:
it forbids a code edit under a declared artifact, and `gpu-sim-yc8k`'s whole change is
`experiments/gpu-sim-ae2v/check.py` -- the fix would have created the wall it exists to
remove. A historical record is a claim about the NUMBERS, not a freeze on the checker.

Both byte/path cases stay named in the code and in tests:

* **whitespace counts** -- a reformat is a rewrite; the message says the record differs
  (`test_a_whitespace_only_edit_fails`);
* **a rename counts** -- the pin is path-level, so `R old -> new` is reported naming
  both paths (`test_a_rename_fails_naming_both_paths`).

The acceptance arms, run on the real `gpu-sim-ae2v` tree by the committed driver
`rework/run_arms.sh` (each arm asserts its exit status AND its sentence; the tree is
restored and the restore is asserted after every arm -- see `rework/arms.log`):

| arm | result |
|---|---|
| untouched | PASS, "record set identical" |
| `metrics.json` rewritten (one appended newline) | FAIL naming `metrics.json`, "RECORD set" |
| `job.json` changed | FAIL naming `job.json` |
| new untracked `extra.jsonl` | FAIL naming `extra.jsonl` (untracked RECORD) |
| **`check.py` edited (the yc8k shape)** | **PASS**, naming "code changed under the artifact (allowed, not a record)" |
| `job.json` deleted | FAIL naming `job.json` (D) |
| after restore | PASS; `metrics.json` sha256 still `562b449e…` |

A new code file under the artifact is allowed and named too
(`test_a_new_code_file_is_allowed_and_is_named`), while a new untracked RECORD still
fails (`test_a_new_untracked_record_still_fails`): "code allowed" must never become
"anything not committed is allowed".

The `no artifact is changed by this branch` sentence keeps the landed f2wn pin's
words in front and states the new RECORD scope after them.

## The artifact quartet: the record is re-derived, never typed

`experiments/gpu-sim-a71c/` is itself a checked artifact, with the four files the
stage expects and a measuring mode that reproduces its number:

| file | role |
|---|---|
| `run.sh` | re-derives the record and WRITES it: 6 real-tree arms (`rework/run_arms.sh`, the real checker against the real `experiments/gpu-sim-ae2v` tree) + the 19 in-process arms, then `derive_metrics.py`. No args = measure; CPU only. |
| `measure.json` | declares that measuring mode (`bash run.sh`, `outputs: [metrics.json, output.log]`), so the staleness stage can re-run it and compare `metrics.json` byte-for-byte. |
| `metrics.json` | the ARM TABLE: every real-tree arm's `rc`/expected `rc`/status, the unit-arm count, the artifact it judges (`experiments/gpu-sim-ae2v`, `measured_at 3169b308`) and the record sha256 `562b449e…` **checked against ae2v's declaration, not copied from it**. |
| `output.log` | the transcript `run.sh` derives on every run. |
| `job.json` | the CPU run record (`bash run.sh`, exit 0, the log above); no GPU was used, so no queue id. |

`run.sh` writes its record and then compares it with the committed bytes. Equal ->
exit 0; different -> exit 1 with the remedy (commit the regenerated file). That is
deliberate: a script that writes nothing passes the gate's before/after byte-diff by
construction (`gpu-sim-yq4z`: 110 shards committed while the tree had 112).

Nothing in `metrics.json` or `output.log` names a commit sha or a clock reading: a
record that contains the commit that carries it can never be committed. `rework/arms.log`
names the code it ran the same way: by the **tree** it ran on and the digests of the two
files under test. Not by a branch commit sha -- the submit-time rebase rewrites those, and
the pre-submit artifact scan then refuses a citation nothing reaches any more. That is
how gpu-sim-a71c's attempt 3 was refused on 2026-12-11 (arms.log cited the pre-rebase
tip), so the driver now prints `tree <sha>` and two file digests instead.

### Why `run_arms.sh` names the artifact explicitly

Each arm now calls the checker with `experiments/gpu-sim-ae2v` as its positional
path. Once this directory carries records, an ambient (diff-scoped) invocation puts
`gpu-sim-a71c` itself in scope, asks it to re-measure through its own `run.sh`, and
recurses; it would also make each arm's output depend on the branch's own artifact
state instead of on the checker under test. Naming the artifact is the scope the arms
mean, and the arms are about HOW the stage treats a pinned historical record.

An artifact that declares one stays in scope even when the branch only edits its code,
so the declaration is a positive claim that is audited, never a way to be skipped.

Demonstrated on this branch: `experiments/gpu-sim-ae2v/historical_record.json` pins
`measured_at 3169b308` and `metrics.json` `562b449e…`; the checker prints

```
PASS: gpu-sim-ae2v: HISTORICAL record verified (metrics.json): measured_at 3169b308
exists, record set identical, bytes unchanged; ...
OK: 1 artifact(s) checked, 0 stale (1 historical record(s) verified as unchanged, 0 re-measured)
```

That is what lets `gpu-sim-yc8k` change ae2v's `check.py` without the stage demanding
that a historical negative reproduce on a later tree.

## What this does not do

It does not exempt a branch that changes a **record**: such a branch still has to
declare how to reproduce it, or its artifact must declare itself historical and not
touch the record. It also does not change what the gate does with a red suite.
