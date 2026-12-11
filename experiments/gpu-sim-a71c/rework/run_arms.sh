#!/bin/bash
# Regenerate experiments/gpu-sim-a71c/rework/arms.log.
#
# Every arm runs the REAL checker (scripts/check_metrics_staleness.py) against the REAL
# gpu-sim-ae2v tree, whose metrics.json declares itself historical (measured_at 3169b308).
# The tree is restored after every arm and the restore is ASSERTED (git status empty, sha256
# of metrics.json unchanged) -- an arm that leaves dirt behind would poison the next one.
#
# A record that cannot fail is not a record: every arm asserts BOTH the exit status and the
# sentence the checker prints, and the script exits non-zero on the first mismatch.
#
# Usage (from a clean tree): bash experiments/gpu-sim-a71c/rework/run_arms.sh > arms.log
set -uo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
root="$(git -C "$here" rev-parse --show-toplevel)"
cd "$root" || exit 2

art="experiments/gpu-sim-ae2v"
want_sha="562b449e3072ced5374848cc756353040feabc77a150a07c8bc35a51ff0121e7"
tip="$(git rev-parse HEAD)"
base="$(git rev-parse main)"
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

arm() {  # arm <n> <description> <expected rc> <expected presence>
  local n="$1" desc="$2" want_rc="$3" needle="$4" rc out
  out="$root/.lab/tmp/a71c-arm-$n.out"
  mkdir -p "$root/.lab/tmp"
  say "=== ARM $n: $desc"
  "${checker[@]}" >"$out" 2>&1
  rc=$?
  cat "$out"
  say "rc=$rc (want $want_rc)"
  if [ "$rc" -ne "$want_rc" ]; then say "ASSERT FAILED: ARM $n rc=$rc"; fail=1; else
    say "ASSERT ok: ARM $n rc=$rc"; fi
  assert_contains "$out" "$needle" "ARM $n output"
}

mkdir -p "$root/.lab/tmp"
say "# gpu-sim-a71c historical-record arms, RECORD-SET revision"
say "# code under test: $tip"
say "# diff base main at run time: $base (the artifact is in scope by its DECLARATION, not by this diff)"
say "# artifact: $art, measured_at 3169b308, metrics.json sha256 $want_sha"
say
restore
assert_restored "start"

arm 0 "untouched" 0 "HISTORICAL record verified"
restore; assert_restored "after arm 0"

say "=== ARM 1: rewrite metrics.json (one appended newline: formatting only, same JSON)"
printf '\n' >>"$art/metrics.json"
arm 1a "rewritten metrics.json" 1 "metrics.json differs from measured_at"
assert_contains "$root/.lab/tmp/a71c-arm-1a.out" "RECORD set" "ARM 1 output"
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
arm 4 "code edit under the artifact" 0 "HISTORICAL record verified"
assert_contains "$root/.lab/tmp/a71c-arm-4.out" \
  "code changed under the artifact (allowed, not a record): $art/check.py" "ARM 4 output"
assert_absent "$root/.lab/tmp/a71c-arm-4.out" "RECORD set" "ARM 4 output"
restore; assert_restored "after arm 4"

say "=== ARM 5: DELETE job.json -- deleting a record is a record-set change"
rm -f "$art/job.json"
arm 5 "deleted job.json" 1 "job.json differs from measured_at"
assert_contains "$root/.lab/tmp/a71c-arm-5.out" "RECORD set" "ARM 5 output"
restore; assert_restored "after arm 5"

say "=== FINAL: untouched again"
"${checker[@]}" | tee "$root/.lab/tmp/a71c-arm-final.out"
rc=${PIPESTATUS[0]}
say "rc=$rc (want 0)"
[ "$rc" -eq 0 ] || fail=1
assert_contains "$root/.lab/tmp/a71c-arm-final.out" "HISTORICAL record verified" "final output"
assert_restored "end"

say
if [ "$fail" -ne 0 ]; then say "RESULT: FAILED (an arm or a restore assertion above)"; exit 1; fi
say "RESULT: all arms and restores asserted"
