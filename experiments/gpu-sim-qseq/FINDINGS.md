# gpu-sim-qseq: the delta claim is compared with git

## The offence, in its own words

`experiments/gpu-sim-7q3w.4/metrics.json` carried a gate citation that read

    PASS at tip 3bbae3d0 ... delta metrics.json only (gate citation and A1 map
    are the only changes after the gate)

and `git diff --stat 3bbae3d0..d756da92` was SEVEN files / 1146 insertions / 906
deletions: `specs/b300_8x8.json`, `shim/gen_spec.py`, `fabric_spec.py`,
`nccl_cost.py`, `make_b300_spec.py`, `findings.md`, `metrics.json`. The sentence
was true when written and became false with the next commit (the D1
bandwidth-rename landed after the gate).

The checker verified the TOKEN and not the CLAIM. The declared form of a
citation required three parts -- the `UNVERIFIABLE FOR THIS TIP` marker, a
handle token, and a delta listing -- and once they were present the delta prose
was never read again. Worse, the declared form returned before the
ancestor/diff rule, so the one citation form that could not be tied to a tip was
also the one whose delta text was exempt from git. A citation could be
simultaneously declared and false, and only a human reader noticed.

## The plant: same claim, two checkers

`plants.py` builds a fixture repo holding exactly that shape -- the record says
`delta metrics.json only`, then four code files change after the cited tip, the
way the D1 rename did -- and judges it twice with the SAME claim:

| checker | ref | rc |
|---|---|---|
| OLD | `main:scripts/check_gate_citations.py` | **0** (the sentence passes) |
| NEW | this branch | **1** (`delta claims only experiments/x/metrics.json but the diff also changed: fabric_spec.py, nccl_cost.py, shim/gen_spec.py, specs/b300_8x8.json`) |

`plants.json` records both runs. The defect is the first row; the fix is the
second. `run.sh` reproduces both and then runs every arm.

## The rule

Applied to a citation whose record THIS BRANCH modifies and whose cited tip is
`HEAD` or an ancestor of it -- i.e. exactly when `git diff --name-only
tip..HEAD` is the branch's own post-gate delta:

1. **every path named in the delta must appear in that diff.** A delta that
   names `scripts/gate.sh` when the branch never touched it is a false claim.
2. **`only` / `none` claim the WHOLE delta.** After allowing the artifact's own
   `metrics.json` and `job.json` -- the bead's explicit allowlist, because the
   record is always in its own diff -- the remaining changed paths must be
   exactly the ones named. This is the clause that catches 7q3w.4: four code
   files changed and none was announced.
3. **a stated count must equal what it counts.** `delta 2 files (a, b, c)` is a
   self-contradiction (three paths, count two); `delta 49 files` must equal the
   number of files after the tip.
4. **a rebased tip is reported, not judged.** When the cited tip is not an
   ancestor, "the delta after that tip" is genuinely uncomputable from this tree,
   so the claim is reported `not machine-checkable` rather than passed silently or
   failed for the crime of having been rebased.
5. **landed records are not re-judged,** and the OK line says so in numbers:
   `delta claims: 0 checked and true in this branch, 0 contradicted, 0 not
   checkable on this tree, <n> in landed records not re-judged`. A landed
   record's tip is far behind HEAD by construction; re-judging it would fail every
   old citation for the crime of having landed and would turn main red forever.
   The gate asks about the branch it is gating.

Only tokens that resolve to a tracked file are read as paths, so "run.log",
"gate.sh" in prose, a short hash and the word "files" stay prose instead of
becoming invented path claims. The clause parser also skips the
`delta unavailable: predates gate tip output` form, which has its own dedicated
check (the named run.log must really lack a `GATE TIP` line).

## The arms, and where they drive the production entry

`tests/test_qseq_delta_claim.py` has 10 arms. Seven run `main()` against a
throwaway repo whose trunk is a real `main` ref, so a committed branch change is
in scope exactly as in the lab: the 7q3w.4 sentence fails and names the
unannounced files; a truthful `delta metrics.json only` passes with "1 claim
machine-checked and true"; a count contradicted by its own list fails; a named
path that did not change fails; `delta none` with a code change outside the
record fails; a landed record is not re-judged; a rebased tip is reported not
checkable with rc 0.

Three arms drive the REAL entry point -- the script executed as a subprocess
from inside the fixture repo, with the checker's own files committed at the
branch point so they are not part of the delta -- because an arm that calls an
internal function can agree with a bug about which tree it is looking at
(gpu-sim-hkro's lesson, applied again). The offender fails through the
subprocess, the truth passes through it, and the OK line prints its counts.

Existing suites are unchanged: the 28 arms in `tests/test_check_gate_citations.py`
and `tests/test_dliz_gate_citations.py` still pass, 38 in total with the new file.

## What this does NOT claim

The rule cannot check prose that names no path, no count and no "only"/"none" --
a delta clause made only of narrative is still narrative, and it is counted as
not machine-checked rather than counted as verified. Nothing here re-judges a
landed record: `experiments/gpu-sim-i5ze/metrics.json` carries the
self-contradicting shape (`delta 2 files` followed by a three-path list) and it
is left as the evidence it is; the rule would name it the moment that file is
touched again. No gate run is claimed; the host's fs-metadata headroom guard is
red, and `metrics.json` says `gate: none` with the reason.

## Reproducing it

`bash experiments/gpu-sim-qseq/run.sh` re-derives the plant, writes
`plants.json`/`metrics.json` byte-identically (`plants.py --record` is the
artifact's declared measuring mode in `measure.json`), runs the 38 arms, and
prints the stage's own line. Everything it writes goes under `.lab/tmp` (or
`$QSEQ_OUT`), never `/tmp`.
