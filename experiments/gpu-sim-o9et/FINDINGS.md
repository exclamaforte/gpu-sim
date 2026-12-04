# gpu-sim-o9et: a shell-mediated build failure was counted as a plant biting

## The hole

`plant_verify.non_assertion_failure()` is a **negative** classifier: anything it does not name, the
append-only walk counts as "the plant bit". `s2vc`'s fix named a build failure when the failing command's
argv carried a compiler token, or the output carried a source diagnostic, or make said `BUILD FAILED`.
This repo builds through **helpers** (`bash experiments/gpu-sim-m3d.8/build.sh`), so a mutation that breaks
the compiler arrives as

    E   subprocess.CalledProcessError: Command '['bash', 'experiments/gpu-sim-m3d.8/build.sh']'

with no compiler token in argv — and when the script's stderr does not reach pytest's captured output,
no source diagnostic either. The row was recorded as covering its criterion with **no assertion anywhere**.

Latent, not live, when filed: the one bound test that builds through a helper asserts on `r.stderr`, so the
diagnostic does reach the output and the second regex catches it. That is why it was a bead and not a block.

## What changed (direction (a), with the mirror-image hazard in view)

The command must name a **build script**: `argv[0]` a shell, and a later non-flag token whose basename
contains "build" (or is `configure`/`make`/`Makefile`).

| shape | verdict |
|---|---|
| `bash experiments/gpu-sim-m3d.8/build.sh` | **BUILD error** (was: unnamed) |
| `bash -lc ./build.sh` | **BUILD error** (was: unnamed) |
| `gcc -shared vdev.c` | BUILD error (unchanged) |
| `vdev.c:12:1: error:` in the output | BUILD error (unchanged, no argv evidence needed) |
| `git checkout master` | **unnamed** — a fixture failure is not a build |
| `bash run_tests.sh` | **unnamed** — a shell-mediated TEST RUNNER is a different question |

That last row is deliberate: the s2vc round measured what happens when the classifier is scoped too
broadly (it condemned `rb66_ambient_init`'s git fixture). Naming every shell-mediated failure a build error
would trade this hole for its mirror image, so the rule looks for a build script, not for a shell.

Direction (b) from the bead — requiring a positive `AssertionError` marker for every bite, which closes the
class for all future shapes — stays open. It changes every row's replay and belongs in its own change, not
inside a classifier alternation.

## Measurement (`output.log`, derived into `metrics.json`)

    A  a REAL pytest run, build helper `bash build.sh`, compiler stderr discarded
         classifier verdict        "a BUILD error raised inside the bound test ..."
         pytest failed             1
         compiler diagnostic in the captured output   0   <- so only the COMMAND was available
    B  the SAME captured output, PRE-FIX classifier (plant applied)      unnamed
                                                                        <- i.e. counted as a bite
       (tree restored afterwards: the plant is applied and reverted inside one run)
    C  the negative shapes: `git checkout master` unnamed, `bash run_tests.sh` unnamed
    D  tests/test_o9et_shell_mediated_build.py + tests/test_s2vc_plant_build_errors.py   12 passed

## Instrument defects caught by building this artifact

* The first version of the scratch fixture ran pytest **inside the repo** without `--rootdir/--confcutdir`,
  so pytest collected the repo's own conftest and gate fixtures instead of the classifier's subject.
* The fixture's first bound test asserted on `r.returncode`, so the shape reaching the classifier was an
  `AssertionError`, not the `CalledProcessError` the bead measured. With `check=True` the captured output
  is the shape the bead names, and the contrast in B is visible at all.
* The plant's first version put a comment after a line continuation — `SyntaxError`, which the append-only
  walk refused immediately ("mutation left the test module unparseable"). An unparseable tree is not a
  plant, and the walk was right to say so.

## Review round 1 (2026-12-01T04:49Z) -- NOT REVIEWABLE, resolved by naming the tip

The reviewer's verdict was not a finding about the classifier: the worktree HEAD had moved one commit past
the submission comment's tip, and no gate had run at the newer tip. The only change between the two was
the artifact's own honesty: output.log is regenerated from the tree and case D is gated in run.sh. (The two
shas quoted here originally are deliberately not repeated: the rebase described below rewrote them, and an
artifact that cites an unreachable commit is refused by the presubmit's artifact scan.)

Measured at that tip, for the reviewer: tests/test_o9et_shell_mediated_build.py +
tests/test_s2vc_plant_build_errors.py = 12 passed, and the plant o9et_shell_build bites.

## Review round 3 (2026-12-04T18:5xZ) -- REBASED onto main, and the gate names the new tip

The branch was based before main's tbc7 land, so `main` was not an ancestor and the pre-rebase diff showed
tbc7's artifacts as deleted (the old base, not the branch). Rebased onto main's tip -- clean, five commits
replayed. The tip this file describes is the branch tip named in the bead's submission comment (this file
cites no branch sha, because every rebase rewrites them and the presubmit rightly refuses an
unreachable commit): the fast gate there reports
`hard: 18 passed, 0 failed, 1 skipped (suite) | advisory findings: 0` and `GATE OK`
(logs .lab/gate-logs/that tip-20261204T182610Z). Post-rebase the pinned suites give 12 passed, so main's
hc4w syntax guard coexists with the build-script rule.
