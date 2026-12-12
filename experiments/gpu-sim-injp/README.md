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
this audit measures every artifact that declares a `measure.json` and finds the
class is wider.

## Measured before/after

The same artifact, the same checker, two trees:

| tree | `check_metrics_staleness.py --root . experiments/gpu-sim-so38` |
|---|---|
| c55k tip `e5c66bcc` (before) | `FAIL: ... the declared command does not produce metrics.json` (rc 1) |
| this branch (after) | `PASS: metrics.json matches a fresh measurement of this tree (measured in a copy; the tree was not modified)` |

The "before" run was taken in a `scripts/disposable_worktree.sh` tree at that
commit, so it is the checker's own verdict on the pre-fix bytes, not a
description of them.

## The fix (uniform, no artifact's numbers touched)

```bash
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # the COPY when copied
ROOT="$(cd "$EXP/../.." && pwd)"                      # the tree, same depth
```

`git rev-parse --show-toplevel` is gone from `experiments/` (**0 hits**). The
copy sits at `<root>/experiments/.c55k-<id>-<pid>/`, so `../..` still reaches
`src/`, `include/` and `shim/` (tree reads keep working) while every RECORD path
is the copy's.

47 artifacts changed, 67 files:

* **20 run scripts** derived the TREE through `git rev-parse --show-toplevel`
  (or `git -C "$here" rev-parse`); all now derive it from the script. Ten of
  them built their OWN artifact dir from that root (`EXP="$ROOT/experiments/<id>"`,
  `EXP="$PWD/experiments/<id>"`, `art="experiments/<id>"`).
* **8 generators / record installers** wrote the real record from a copy:
  `hyhk`, `qf7c`, `t108`, `hkro`, `yesa` (`ART = ROOT/"experiments"/<id>`), `kk5b`
  (transcript install + a repair helper), `smhb` (`NEW = ROOT/"experiments"/<id>`),
  `8kjd` (`drift_keys.txt`), `fwc6` (compared against a file the stage had
  deleted), `narz` (declared `output.log`, which its command never wrote).
* **one ordering bug the copy exposed**: `BASH_SOURCE[0]` is RELATIVE when the
  declared command is `bash run.sh` with `cwd` = the copy, so computing `ART`
  after `cd "$(dirname "$0")/../.."` resolved it against the tree
  (measured: `can't open file <tree>/gen_metrics.py`). `yesa`/`hc4w` now compute
  the artifact dir BEFORE any `cd`.

## The guard: `tests/test_injp_copy_safe_measure.py` (4 arms)

1. **static, whole corpus**: no measure-reachable script asks git for the tree,
   and none builds its own artifact dir from the root. Comment-stripped (c55k's
   run.sh *documents* the defect) and call-graph scoped from `measure.json`'s
   declared command (c55k's verifier reproduces the OLD shape on purpose and is
   not on the measure path).
2. **dynamic, the stage's own procedure** on `gpu-sim-so38`: copy at the stage's
   depth, delete the declared outputs, run the declared command with `cwd` = the
   copy; the record must appear IN THE COPY and the real artifact's bytes must
   stay identical.
3. **negative control**: the same harness is fed the pre-fix header and must
   FAIL. (Measured: with the plant `injp_root_derived_exp`, all four arms fail;
   restored, four pass.)

## The audit: `experiments/gpu-sim-injp/audit_copy_safe.py`

Runs the gate's OWN copy-based checker once per artifact -- nothing is
re-implemented, no bound is re-guessed -- and adds the one signal the checker
cannot print: it diffs `git status` of the REAL tree before/after each run. A
measuring mode that resolves the real root from inside the copy is reported as
COPY-UNSAFE **even when the checker's verdict is green**, because a deterministic
re-derivation rewrites identical bytes (measured: `kk5b`, `hyhk`, `qf7c`).

`--measure` does not re-run the audit: it re-derives `metrics.json` from the
committed transcript, which is exactly what the stage deletes and requires back
in its copy.

## Result of the 56-artifact audit

```
AUDITED 56 artifact(s) with a measure.json: 35 PASS, 0 FAIL, 1 SKIP, 0 STALE,
0 COPY-UNSAFE, 20 EXCLUDED
```

* **35 PASS** -- including every artifact this bead changed.
* **1 SKIP** -- `gpu-sim-ntf6`, declared `gpu:true`; the device is reached only
  through the GPU queue, so the copy run is not dispatched.
* **20 EXCLUDED** -- listed with a measured signature and a follow-up bead, never
  exempted silently: an exclusion whose signature does not match the observed
  failure becomes a FAIL, so a new failure shape is still caught.

None of the excluded rows is the copy-safety defect this bead removes; all of
them reached the copy and failed for a reason of their own:

* `gpu-sim-uei5` -- the record embeds the TREE's own state, so it cannot
  reproduce on a branch that lands: `git_head`/`srcs_sha` (`9hvm`, `o4ke`,
  `y9or`), a count over the whole tree (`hyhk`, `qf7c`, `yesa` tests; `kk5b`
  registry rows; `yq4z` shards), a value called from another artifact or the
  checker's per-arm rc (`21no`, `a71c`), and the fabric ratios priced before
  bbx5 collapsed the `nccl_cost` model (`hkkh`).
* `gpu-sim-r4pp` -- the declaration is not a generator: `96l8` is a deliberately
  STALE fixture (its measuring mode must fail), `tbc7` is legacy schema,
  `8kjd` is a drift verifier, `hc4w` sets `TMPDIR` inside the tree (the 89mu
  guard refuses it by name), `gj6k` asserts the retired 0.503 ratio, plus
  `ugo9`, `kme7`, `oui0`, `vqjw`.
* **a finding for the stage itself**: `o4ke` and `9hvm` REFUSE a dirty tree, and
  the stage's own untracked `.c55k-*` scratch makes the tree dirty, so the stage
  hands them a state in which they cannot run (recorded in both rows; on a clean
  tree both proceed and then report a stale `git_head`). That conversation
  belongs to the checker/artifact pair, not to a path fix.

## Reproduce

```bash
bash experiments/gpu-sim-injp/run.sh                 # guard arms + the 56-artifact audit
bash experiments/gpu-sim-injp/run.sh --measure       # re-derive metrics.json from output.log
bash experiments/gpu-sim-injp/run.sh --check         # replay into scratch, compare the record
python3 experiments/gpu-sim-injp/audit_copy_safe.py --only gpu-sim-so38
```

The audit writes its scratch under `${TMPDIR:-/var/tmp}/injp` (never `/tmp`,
never the tree) and the guard's copy arm places its copy under `experiments/`
with a dot prefix, removing it on every exit path.

Cross-bead citations: gpu-sim-c55k (`scripts/check_metrics_staleness.py`, the
copy-based checker this audit runs), gpu-sim-yesa (the declared-outputs rule),
gpu-sim-89mu (`TMPDIR`-inside-the-tree refusal), gpu-sim-bbx5 (the price collapse
that moved the fabric numbers under `hkkh`/`gj6k`).
