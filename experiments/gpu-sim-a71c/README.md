# a71c — the staleness stage scopes to a branch's RECORD, and historical records declare themselves

Split out of `gpu-sim-qfgy` by PI ruling (2026-12-06), raised to P1 with a second
contract on 2026-12-11. Two properties, both enforced by
`scripts/check_metrics_staleness.py` and both driven through its CLI in
`tests/test_a71c_staleness_scope.py` (16 arms):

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
3. **the artifact TREE is the measured one** — `git diff <measured_at> -- experiments/<id>`
   is empty (the declaration file itself excluded) and no untracked file sits under it; a
   historical record may not be rewritten, and a re-derivation on a moved tree is a NEW
   record (`gpu-sim-bbx5`).

### Rework (reviewer NEEDS-REWORK at ef9650a0; PI ruling 2026-12-11)

Pinning `record_sha256` alone was a hole: the check intersected the branch's changed
files with the pinned set, so a changed `job.json`, a new `.jsonl`, or a new
`measure.json` could sit under a "HISTORICAL record verified" banner. The pin is now
the artifact **TREE**: `git diff <measured_at> -- experiments/<id>` (the declaration
file itself excluded) plus `git ls-files --others` under the same path. The
`record_sha256` map stays as the readable receipt, never as the only check.

The pin is bytes and paths, and both cases are named in the code and in tests:

* **whitespace counts** — a reformat is a rewrite; the message says the tree differs
  (`test_a_whitespace_only_edit_fails`);
* **a rename counts** — the pin is path-level, so `R old -> new` is reported naming
  both paths (`test_a_rename_fails_naming_both_paths`).

The four acceptance arms, run on the real `gpu-sim-ae2v` tree (`rework/arms.log`):

| arm | result |
|---|---|
| untouched | PASS, "record tree identical" |
| `metrics.json` rewritten (one appended byte) | FAIL naming `metrics.json` |
| `job.json` changed | FAIL naming `job.json` |
| new untracked `extra.jsonl` | FAIL naming `extra.jsonl` (untracked) |
| after restore | PASS; `metrics.json` sha256 still `562b449e…` |

Consequence named rather than hidden: a code edit **under** a declared artifact (e.g.
`check.py`) is also a tree change and now fails by design
(`test_a_code_edit_under_the_artifact_fails`); the declaration is a claim that the
whole tree is the measured one, and `gpu-sim-bbx5` is where a new record gets filed.
The `no artifact is changed by this branch` sentence keeps the landed f2wn pin's
words in front and states the new RECORD scope after them.

An artifact that declares one stays in scope even when the branch only edits its code,
so the declaration is a positive claim that is audited, never a way to be skipped.

Demonstrated on this branch: `experiments/gpu-sim-ae2v/historical_record.json` pins
`measured_at 3169b308` and `metrics.json` `562b449e…`; the checker prints

```
PASS: gpu-sim-ae2v: HISTORICAL record verified (metrics.json): measured_at 3169b308
exists, bytes unchanged, untouched by this branch; ...
OK: 1 artifact(s) checked, 0 stale (1 historical record(s) verified as unchanged, 0 re-measured)
```

That is what lets `gpu-sim-yc8k` change ae2v's `check.py` without the stage demanding
that a historical negative reproduce on a later tree.

## What this does not do

It does not exempt a branch that changes a **record**: such a branch still has to
declare how to reproduce it, or its artifact must declare itself historical and not
touch the record. It also does not change what the gate does with a red suite.
