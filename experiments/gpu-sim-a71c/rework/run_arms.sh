#!/bin/bash
# Regenerate experiments/gpu-sim-a71c/rework/arms.log, and emit one machine-readable
# ARM-JSON row per arm (read by experiments/gpu-sim-a71c/derive_metrics.py).
#
# Every arm runs the REAL checker (scripts/check_metrics_staleness.py) against the REAL
# gpu-sim-ae2v tree, whose metrics.json declares itself historical (measured_at 3169b308).
# The tree is restored after every arm and the restore is ASSERTED (git status empty, sha256
# of metrics.json unchanged) -- an arm that leaves dirt behind would poison the next one.
#
# The checker is given the artifact EXPLICITLY (the positional path). gpu-sim-a71c's own
# directory is now a checked artifact too (it carries metrics.json + measure.json), so an
# ambient diff-scoped invocation would put this driver's artifact in scope, re-measure it
# through its own run.sh, and recurse -- and it would make every arm's output depend on the
# branch's own artifact state instead of on the checker. Naming the artifact is the scope
# each arm MEANS; the arms are about HOW the stage treats a pinned historical record.
#
# A record that cannot fail is not a record: every arm asserts BOTH the exit status and the
# sentence the checker prints, and the script exits non-zero on the first mismatch.
#
# Usage (from a clean tree): bash experiments/gpu-sim-a71c/rework/run_arms.sh > arms.log
set -uo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
cd "$root" || exit 2

# injp: name the tree, not the cwd: the arms walk the REAL ae2v by design
# (reads + byte restores), and a cwd-relative path silently followed the copy
# when the measuring mode ran there.
art="$root/experiments/gpu-sim-ae2v"
want_sha="562b449e3072ced5374848cc756353040feabc77a150a07c8bc35a51ff0121e7"
# The code this run is judged on, by CONTENT identity, never by a branch commit sha:
# a branch commit written into a committed file is orphaned by the submit-time rebase,
# and the pre-submit artifact scan then refuses the unreachable citation (measured:
# gpu-sim-a71c attempt 3, 2026-12-11, on the sha this line used to print). A TREE sha
# is a content identity a rewrite does not change; the two digests pin the files
# under test (the checker and this driver).
tree="$(git rev-parse 'HEAD^{tree}')"
checker_digest="$(sha256sum scripts/check_metrics_staleness.py | cut -d' ' -f1)"
driver_digest="$(sha256sum experiments/gpu-sim-a71c/rework/run_arms.sh | cut -d' ' -f1)"
checker=(python3 scripts/check_metrics_staleness.py --root "$root")

fail=0
say() { printf '%s\n' "$*"; }
assert_contains() {  # assert_contains <haystack-file> <needle> <what>
  if grep -qF -- "$2" "$1"; then say "ASSERT ok: $3 contains '$2'"; else
    say "ASSERT FAILED: $3 does NOT contain '$2'"; fail=1; fi
}
assert_absent() {    # assert_absent <haystack-file> <needle> <what>
  if grep -qF -- "$2" "$1"; then say "ASSERT FAILED: $3 contains '$2'"; fail=1; else
    say "ASSERT ok: $3 omits '$2'"; fi
}

restore() {
  git checkout -- "$art" 2>/dev/null
  git clean -qfd -- "$art" 2>/dev/null
}
assert_restored() {  # assert_restored <when>
  local dirt sha
  dirt="$(git status --porcelain -- "$art")"
  sha="$(sha256sum "$art/metrics.json" | cut -d' ' -f1)"
  if [ -n "$dirt" ]; then say "RESTORE FAILED ($1):"; say "$dirt"; fail=1; else
    say "RESTORE ok ($1): $art has no modified/untracked path"; fi
  if [ "$sha" != "$want_sha" ]; then
    say "RESTORE FAILED ($1): metrics.json sha256 $sha != $want_sha"; fail=1
  else say "RESTORE ok ($1): metrics.json sha256 $want_sha"; fi
}

arm() {  # arm <n> <description> <expected rc> [needle...|-needle-to-be-absent]
  local n="$1" desc="$2" want_rc="$3" rc status fail_before needle out
  shift 3
  out="$root/.lab/tmp/a71c-arm-$n.out"
  mkdir -p "$root/.lab/tmp"
  fail_before="$fail"
  say "=== ARM $n: $desc"
  "${checker[@]}" "$art" >"$out" 2>&1
  rc=$?
  cat "$out"
  say "rc=$rc (want $want_rc)"
  if [ "$rc" -ne "$want_rc" ]; then say "ASSERT FAILED: ARM $n rc=$rc"; fail=1; else
    say "ASSERT ok: ARM $n rc=$rc"; fi
  for needle in "$@"; do
    case "$needle" in
      -*) assert_absent "$out" "${needle#-}" "ARM $n output" ;;
      *)  assert_contains "$out" "$needle" "ARM $n output" ;;
    esac
  done
  if [ "$fail" -eq "$fail_before" ]; then status=pass; else status=fail; fi
  # One row per arm, from the run that just happened: derive_metrics.py builds the
  # artifact's record out of these, so no arm outcome is ever hand-copied.
  say "ARM-JSON {\"n\": \"$n\", \"arm\": \"$desc\", \"rc\": $rc, \"want_rc\": $want_rc, \"status\": \"$status\"}"
}

mkdir -p "$root/.lab/tmp"
say "# gpu-sim-a71c historical-record arms, RECORD-SET revision"
say "# code under test: tree $tree (a content identity; not a branch commit sha)"
say "# files under test, by digest: scripts/check_metrics_staleness.py $checker_digest"
say "#                             experiments/gpu-sim-a71c/rework/run_arms.sh $driver_digest"
say "# artifact named explicitly on every arm: $art (the branch's own diff is not the scope)"
say "# artifact: $art, measured_at 3169b308, metrics.json sha256 $want_sha"
say
restore
assert_restored "start"

arm 0 "untouched" 0 "HISTORICAL record verified"
restore; assert_restored "after arm 0"

say "=== ARM 1: rewrite metrics.json (one appended newline: formatting only, same JSON)"
printf '\n' >>"$art/metrics.json"
arm 1a "rewritten metrics.json" 1 "metrics.json differs from measured_at" "RECORD set"
restore; assert_restored "after arm 1"

say "=== ARM 2: change job.json (not in record_sha256; a queue record still)"
printf ' ' >>"$art/job.json"
arm 2 "changed job.json" 1 "job.json differs from measured_at"
restore; assert_restored "after arm 2"

say "=== ARM 3: add an untracked extra.jsonl"
printf '{"row": 1}\n' >"$art/extra.jsonl"
arm 3 "untracked extra.jsonl" 1 "extra.jsonl is new under the artifact"
rm -f "$art/extra.jsonl"
restore; assert_restored "after arm 3"

say "=== ARM 4: edit CODE under the artifact (check.py) -- the yc8k shape; MUST PASS and be named"
printf '\n# arm 4: code-only edit under the declared artifact\n' >>"$art/check.py"
arm 4 "code edit under the artifact" 0 "HISTORICAL record verified" \
  "code changed under the artifact (allowed, not a record): $art/check.py" "-RECORD set"
restore; assert_restored "after arm 4"

say "=== ARM 5: DELETE job.json -- deleting a record is a record-set change"
rm -f "$art/job.json"
arm 5 "deleted job.json" 1 "job.json differs from measured_at" "RECORD set"
restore; assert_restored "after arm 5"

say "=== FINAL: untouched again"
"${checker[@]}" "$art" | tee "$root/.lab/tmp/a71c-arm-final.out"
rc=${PIPESTATUS[0]}
say "rc=$rc (want 0)"
[ "$rc" -eq 0 ] || fail=1
assert_contains "$root/.lab/tmp/a71c-arm-final.out" "HISTORICAL record verified" "final output"
assert_restored "end"

say
if [ "$fail" -ne 0 ]; then say "RESULT: FAILED (an arm or a restore assertion above)"; exit 1; fi
say "RESULT: all arms and restores asserted"
