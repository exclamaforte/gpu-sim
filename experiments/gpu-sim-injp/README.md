# gpu-sim-injp: a measuring mode must survive being run in a COPY

## The defect

The staleness stage (gpu-sim-yesa, made copy-based by gpu-sim-c55k) does not run
`--measure` in the tree. It copies the artifact to
`<root>/experiments/.c55k-<id>-<pid>/`, deletes every DECLARED output there, and
runs the declared command with `cwd` = the copy. A run script that opened with

```bash
cd "$(git rev-parse --show-toplevel)"
EXP="$PWD/experiments/<id>"
```

therefore wrote the REAL record while the copy's declared output never appeared,
and the stage refused:

```
measure.json declares metrics.json as generated, but the declared command does
not produce metrics.json
```

It is latent, not loud: the stage is scoped to artifacts whose RECORD changes on
the branch, so a landed artifact with this shape fails only when some future
branch touches its record. The bead knew five (so38, yc8k, vxle, ox7m, 1fl2);
this audit checks every artifact that declares a `measure.json` (running the
copy checker where the device is not required; ntf6 is a static-guard-verified
SKIP, not measured) and finds the class is wider.

## Measured before/after

The same artifact, the same checker, two trees:

| tree | `check_metrics_staleness.py --root . experiments/gpu-sim-so38` |
|---|---|
| base main `0a235add` (before) | `FAIL: gpu-sim-so38: measure.json declares metrics.json as generated, but the declared command does not produce metrics.json.` (rc 1) |
| this branch (after) | `PASS: metrics.json matches a fresh measurement of this tree (measured in a copy; the tree was not modified)` |

The "before" run was taken in a `scripts/disposable_worktree.sh` tree at the
branch's merge-base with main (`0a235add`), so it is the checker's own verdict
on the pre-fix bytes, not a description of them.

Reconciliation (2026-12-16, rebased onto main `0a235add`): main already carried
copy-safe fixes for `hc4w`, `hkkh`, `hyhk` and `narz`, so those conflicts were
resolved to main; the newly landed artifacts `1fl2`, `a225`, `lx7h`'s
`verify_preflight.sh`, `ox7m`, `vxle`, `y1e0` and `yc8k` still derived the tree
or `EXP` via git and are fixed in the reconciliation commit. The obsolete edit to
`experiments/gpu-sim-c55k/verify_copy_checker.sh` was dropped (main's landed
version is authoritative).

## The fix (uniform, no artifact's numbers touched)

```bash
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # the COPY when copied
ROOT="$(cd "$EXP/../.." && pwd)"                      # the tree, same depth
```

`git rev-parse --show-toplevel` is gone from every measure-reachable file and
declared inline command under `experiments/` (**0 code hits** in the
measure-reachable corpus; the c55k verifier is not on the measure path and keeps
the old shape on purpose, `qseq/plants.py`'s probe now uses `--show-cdup` to
resolve the enclosing worktree without the banned shape, and ntf6's declared
`bash -lc` body derives its root from `$PWD` instead of git). The copy sits at
`<root>/experiments/.c55k-<id>-<pid>/`, so `../..` still reaches `src/`,
`include/` and `shim/` (tree reads keep working) while every RECORD path is the
copy's.

48 copy-safety-fix artifacts changed, 66 files (plus this artifact's own scripts,
the guard test, ledger rows and plants, `qseq/plants.py`'s probe shape, and the
rework's `fwc6` fail-closed fix / `ntf6` declaration fix):

The `gpu-sim-6ofy` CONSUMERS inventory classifies
`experiments/gpu-sim-injp/audit_copy_safe.py` as `not_a_consumer` (`moves_now:
False`), added by 17f156d4 (4 files: `scan_consumers.py`, `consumers.json`,
`metrics.json`, `output.log`): the scanner matched only the literal path string
inside the audit's EXCLUSIONS observed-value signature for `gpu-sim-21no`; the
file never imports `measure.py`, calls `nearest_residual`, or reads/writes
`residual_us`.

* **run scripts** derived the TREE through `git rev-parse --show-toplevel`
  (or `git -C "$here" rev-parse`); all now derive it from the script. Some of
  them built their OWN artifact dir from that root (`EXP="$ROOT/experiments/<id>"`,
  `EXP="$PWD/experiments/<id>"`, `art="experiments/<id>"`).
* **generators / record installers** wrote the real record from a copy: `qf7c`,
  `t108`, `hkro`, `yesa` (`ART = ROOT/"experiments"/<id>`), `kk5b` (transcript
  install + a repair helper), `smhb` (`NEW = ROOT/"experiments"/<id>`), `8kjd`
  (`drift_keys.txt`), `fwc6` (compared against a file the stage had deleted).
  (`hyhk` and `narz` were fixed the same way on main by uei5/nhsm; this branch
  carries no change for them.)
* **one ordering bug the copy exposed**: `BASH_SOURCE[0]` is RELATIVE when the
  declared command is `bash run.sh` with `cwd` = the copy, so computing `ART`
  after `cd "$(dirname "$0")/../.."` resolved it against the tree
  (measured: `can't open file <tree>/gen_metrics.py`). `yesa` now computes the
  artifact dir BEFORE any `cd`; the new `1fl2`, `a225`, `vxle` and `yc8k`
  headers do the same.

## The guard: `tests/test_injp_copy_safe_measure.py` (4 arms)

1. **static, whole corpus**: no measure-reachable file or declared inline command
   asks git for the tree, and none builds its own artifact dir from the root.
   Comment-stripped, call-graph scoped from `measure.json`'s declared command
   (c55k's verifier reproduces the OLD shape on purpose and is not on the measure
   path), and extended to inspect the declared command strings themselves --
   including `bash -lc`/`bash -c` inline bodies -- while following both `.sh` and
   `.py`/script files reachable from the declaration. The test asserts ntf6's
   inline declaration and its `run.sh` are scanned, that a `bash -lc` git-root
   command is caught (synthetic plant, and the `injp_inline_git_root` mutation
   restores ntf6's pre-fix declaration), and that Python-direct commands
   (`qseq/plants.py`, `n7tp/gen_metrics.py`) are followed.
2. **dynamic, the stage's own procedure** on `gpu-sim-so38`: copy at the stage's
   depth, delete the declared outputs, run the declared command with `cwd` = the
   copy; the record must appear IN THE COPY and a DIRECT byte comparison shows
   the real artifact's files unchanged. Its old-shape negative control also
   restores the real `metrics.json` snapshot and asserts the restore.
3. **negative control**: the same harness is fed the pre-fix header and must
   FAIL. (Measured: with the plant `injp_root_derived_exp`, all four arms fail;
   restored, four pass.) `fwc6`'s fail-closed restoration path has its own
   focused test `tests/test_injp_fwc6_fail_closed.py` (plant
   `injp_fwc6_fail_closed`): a git-read failure or empty committed HEAD blob
   exits non-zero before comparing/restoring and leaves `metrics.json`
   byte-identical.

## The audit: `experiments/gpu-sim-injp/audit_copy_safe.py`

Runs the gate's OWN copy-based checker once per artifact -- nothing is
re-implemented, no bound is re-guessed -- and records `git status --porcelain` of
the REAL tree before/after each run. That diff catches VISIBLE tracked/untracked
STATUS changes only: it cannot see an identical-byte rewrite of a tracked file,
and the checker restores tracked outside side effects before the after-snapshot.
The table therefore does not claim to detect equal-byte rewrites or prove
`writes none of the real record` from a status diff. Direct byte comparison of
the real example is done by the guard's dynamic arm (`gpu-sim-so38`), and the
checker's own messages are preserved in the rows: PASS rows keep the checker's
PASS message(s), including any restored-side-effect warning; failure/excluded
rows preserve `[observed: <sanitized checker failure line>]` (random copy-path
suffix and amend-dependent `git_head`/`srcs_sha`/`code_sha` values normalized so
the transcript stays deterministic; field names and diff text stay).

`--measure` does not re-run the audit: it re-derives `metrics.json` from the
committed transcript, which is exactly what the stage deletes and requires back
in its copy.

## Result of the 68-artifact audit (this branch tip, clean tree)

```
AUDITED 68 artifact(s) with a measure.json: 58 PASS, 0 FAIL, 1 SKIP, 0 STALE,
0 COPY-UNSAFE, 9 EXCLUDED
```

* **58 PASS measured** -- artifacts whose declared command produces a matching
  record inside the copy, including the 11 artifacts that were excluded on the
  old base but now reproduce on main: `8kjd`, `96l8`, `gj6k`, `hc4w`, `hkkh`,
  `hyhk`, `kme7`, `oui0`, `tbc7`, `ugo9`, `vqjw` (most were fixed by landed
  c55k/r4pp/uei5, and `hyhk` now carries the committed test floor). Each PASS
  row preserves the checker's own `PASS` message. Note the branch's copy-safety
  fixes also cover record-state artifacts that land in EXCLUDED below (they now
  reach the record comparison from the copy, but their committed record is stale)
  and the `gpu:true` ntf6 SKIP, so 58 PASS is not "every artifact the branch
  changes".
* **1 SKIP gpu:true static-guard-verified** -- `gpu-sim-ntf6`, declared
  `gpu:true`; the CPU-only audit cannot dispatch the GPU queue, so the copy run
  is NOT executed and this SKIP is NOT a measured pass. The static guard verified
  its declaration and invoked scripts are copy-safe.
* **9 EXCLUDED** -- listed with sanitized observed checker failure detail, an
  artifact-specific accepted signature and a follow-up bead, never exempted
  silently: an exclusion whose accepted signature does not match the observed
  failure becomes a FAIL, so a new failure shape is still caught. The former
  generic six are tightened to observed substrings naming the fresh field/diff
  they actually report (see below), not merely `not what this tree measures`.

None of the excluded rows is the copy-safety defect this branch removes; all of
them reached the copy and failed for a reason of their own:

* `gpu-sim-uei5` (9) -- the record embeds the TREE's own state, so it cannot
  reproduce on a branch that lands: `git_head`/`srcs_sha` (`9hvm`, `o4ke`,
  `y9or`), a count over the whole tree (`qf7c` `guard_tests_passed`; `yesa`
  `tests_guard_passed`; `kk5b` `registry_total_mutations`/`row_files_scanned`;
  `yq4z` `shards_on_disk`), and a value called from another artifact
  (`21no`'s `source` naming `experiments/gpu-sim-8zqr/measure.py`) or the
  checker's per-arm `rc` (`a71c`). The observed detail in each row is the
  checker's sanitized failure line; the accepted signature matches that
  artifact-specific field/diff text (not just the generic mismatch phrase), and
  a different shape is a FAIL.
* **a finding for the stage itself**: `o4ke` and `9hvm` REFUSE a dirty tree; on a
  clean tree `9hvm` reports a stale `git_head`/`srcs_sha` record, while `o4ke`'s
  fixed-wrapper call-site arm is refused by the host preflight when the btrfs
  metadata headroom is in the refusal band (`no headroom in ..`) and otherwise
  reports a stale `git_head`; `kk5b`'s clean-tree record is stale too (the
  observed fresh registry counts move with other lands). The exclusion rows
  accept the observed clean-tree field/refusal shapes (and a dirty-tree refusal
  line where present).

## Reproduce

```bash
bash experiments/gpu-sim-injp/run.sh                 # guard arms + the full 68-artifact audit (~11 min; kme7 alone walks ~484s)
bash experiments/gpu-sim-injp/run.sh --measure       # re-derive metrics.json from output.log (declared measure mode)
bash experiments/gpu-sim-injp/run.sh --check         # bounded replay (gate 180s cap): record derivation + guard arms + 11-artifact sample
python3 experiments/gpu-sim-injp/audit_copy_safe.py --only gpu-sim-so38
```

`run.sh --check` is deliberately bounded: the pre-submit gate invokes it with a
180 s timeout and the full audit includes `kme7`'s ~484 s append-only walk.
`--check` verifies that the committed `metrics.json` derives from the committed
`output.log`, re-runs the guard arms, re-runs the gate's copy checker on the
11-artifact sample (the five bead-known artifacts, this artifact, and landed
fixes), and requires those sampled verdicts to equal the committed rows. The
full table is re-measured by `bash run.sh` (mode `run`), which wrote
`output.log` and `metrics.json`.

The transcript carries no wall-clock timings and sanitizes the random copy-path
suffix plus amend-dependent hashes in the observed field diff (`<sha>`), so
`run.sh` is deterministic on an unchanged clean tree: the gate's own pre-submit
`bash run.sh` leaves the committed `output.log` and `metrics.json` byte-identical
instead of dirtying the tree before its suite.

The audit chooses its scratch with `scripts/gate_tmpdir.py` (outside every work
tree, so an inherited in-repo gate `TMPDIR` cannot leak into the guard's pytest
arm) and writes under `$TMPDIR/injp`, removing it on every exit path; the
guard's copy arm places its copy under `experiments/` with a dot prefix,
removing it on every exit path.

Cross-bead citations: gpu-sim-c55k (`scripts/check_metrics_staleness.py`, the
copy-based checker this audit runs), gpu-sim-yesa (the declared-outputs rule),
gpu-sim-89mu (`TMPDIR`-inside-the-tree refusal), gpu-sim-bbx5 (the price collapse
that moved the fabric numbers under `hkkh`/`gj6k`), gpu-sim-uei5 and
gpu-sim-r4pp (the follow-ups for the remaining 9 exclusions; r4pp's `vqjw` now
reproduces on a clean tree).
