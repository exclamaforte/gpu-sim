#!/usr/bin/env bash
# One entry point for this repository's quality gates (gpu-sim-a8x follow-up).
#
# Usage:
#   scripts/gate.sh            # full: pytest (~2 min) + every check
#   scripts/gate.sh --fast     # skip the test suite (docs/model/audit checks only)
#
# Budget: full run ~10-13 min (11 hard checks + pytest ~982 tests); --fast ~seconds (docs check reads committed artifact, no recompute).
# The harness caps ci_gates.py at 300 s; full runs exceed it, so ci_gates.py
# streams output and reports 'GATES NOT EVALUATED' on timeout.
set -uo pipefail

FAST=0
[ "${1:-}" = "--fast" ] && FAST=1

cd "$(dirname "$0")/.."

# gpu-sim-gtree: say WHICH tree this gate is evaluating.
gate_root="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
# Resolve the MAIN repository root even when running inside a linked worktree,
# so per-run logs survive removal of the disposable worktree that was gated.
git_common_dir="$(git -C "$gate_root" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || echo "$gate_root/.git")"
repo_root="$(cd "$git_common_dir/.." && pwd)"
gate_head="$(git -C "$gate_root" log -1 --format='%h %s' 2>/dev/null | cut -c1-60)"
gate_tip="$(git -C "$gate_root" rev-parse HEAD 2>/dev/null || echo unknown)"
gate_ts="$(date -u +%Y%m%dT%H%M%SZ)"
GATE_RUN_LOG_DIR="$repo_root/.lab/gate-logs/${gate_tip:0:8}-${gate_ts}"
mkdir -p "$GATE_RUN_LOG_DIR" 2>/dev/null || true

GATE_TMP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.lab/tmp"
mkdir -p "$GATE_TMP" || { echo "gate: cannot create $GATE_TMP" >&2; exit 1; }

# gpu-sim-pdvc: an abort BEFORE the stage loop still owes the reader a status line -- otherwise the
# absence of the summary is indistinguishable from a killed or truncated run.
# gpu-sim-hkro (PI 2026-12-06): it also owes the reader the REASON and WHERE. The 18:48 records
# carried stages_passed 0 / stages_failed 0 / suite_ran false and no reason, so a reader (or a land
# predicate) could not tell "stopped because a guard refused" from "ran and had nothing to do".
# ABORT_REASON is set here, with the CALLER's line, and end_report writes it to RUN.json.
ABORT_REASON=""
abort_early() {
  ABORT_REASON="$* [scripts/gate.sh:${BASH_LINENO[0]}]"
  echo "GATE ABORTED: $*" >&2
  echo "hard: 0 passed, 0 failed, 0 skipped (no stage ran: the gate aborted before the stage loop)"
  # the EXIT trap's summary would print this exact line again; one copy is the line a human quotes
  summary_printed=1
  exit 1
}

snapshot_raw() {
  local raw="$1"
  {
    # Digest covers tracked paths plus untracked paths OUTSIDE .lab only;
    # .lab runtime state is rewritten by the daemon/agent and is not part of
    # what the dirty-digest assertion is meant to catch (gpu-sim-4l2s).
    git -C "$gate_root" status --porcelain=v1 -- . ':!.lab' 2>/dev/null
    git -C "$gate_root" diff HEAD -- . ':!.lab' 2>/dev/null
  } | sort > "$raw"
}

snapshot_paths() {
  # gpu-sim-hkro (reviewer ruling 2026-12-06, the false-positive half of the dirty guard): .lab is NOT
  # what a gate grades -- snapshot_raw has known that since gpu-sim-4l2s, and a second notion of dirt
  # here made the guard refuse every gate run with untracked .lab state (the repo root is full of it).
  # The pathspec is the fix; the negative-control arm creates a non-ignored .lab file and asserts the
  # gate does not abort and still records a real stage count.
  {
    git -C "$gate_root" status --porcelain=v1 -- . ':!.lab' 2>/dev/null | sed 's/^...//' | sed 's/.* -> //'
    git -C "$gate_root" diff --name-only HEAD -- . ':!.lab' 2>/dev/null
  } | sort -u | tr '\n' ' ' | sed 's/ $//'
}

confirmed_dirty_paths() {
  # gpu-sim-hkro (PI 2026-12-07): the CLASSIFIER lives in scripts/gate_dirty.py, because the
  # question has three answers and a shell one-liner can only express two. Measured here: five
  # gate runs aborted at 12:26-12:40Z naming three files whose bytes were identical to HEAD --
  # `! git diff --quiet` folds "git could not answer" (rc>=2: stale/corrupt index, a concurrent
  # writer) into "the bytes differ" (rc=1). The module refreshes the stat cache first, keeps the
  # two answers apart, and prints only the paths; the caller decides.
  python3 scripts/gate_dirty.py --root "$gate_root"
}

start_raw="$GATE_TMP/dirty_start_raw.$$"
snapshot_raw "$start_raw"
start_digest="$(sha256sum "$start_raw" | cut -d' ' -f1)"
start_paths="$(snapshot_paths)"

echo "GATE TREE: ${gate_root}"
echo "GATE TIP: ${gate_tip}"
echo "GATE HEAD: ${gate_head:-<no commit>}"
echo "GATE PID: $$"
echo "GATE START: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "GATE DIRTY-AT-START: ${start_digest}"
echo "GATE DIRTY-AT-START PATHS: ${start_paths:-none}"
echo "GATE DIFFSTAT-AT-START:"
git -C "$gate_root" diff --stat HEAD 2>/dev/null | sed 's/^/  /' || true
if [ "$gate_root" != "$(cd "$(dirname "$0")/.." && pwd)" ]; then
    echo "GATE WARNING: evaluating a DIFFERENT tree than this script lives in -- a red result"
    echo "              here does not describe the main working copy."
fi

end_report() {
  local rc=$?
  if [ "$summary_printed" -eq 0 ]; then
    # gpu-sim-pdvc: a path that never reached the tail -- a signal, an abort -- still gets the summary.
    # The absence of this line used to be indistinguishable from a killed or truncated run.  (The
    # manifest path prints it itself, earlier, so the line lands where a reader looks for it.)
    echo
    print_summary
    summary_printed=1
  fi
  # gpu-sim-hkro: write down WHAT THIS RUN WAS on EVERY exit path. This trap is
  # installed BEFORE any preflight can abort (the trap sits after the record
  # functions below), so an abort before the stage loop is recorded too. The
  # first measured defect (verdict on dbb04ed2) was that gate.sh never called the
  # writer at all; the second (verdict on 7cb0578c) was that the trap was
  # installed AFTER the two abort_early exits, so the early aborts wrote nothing
  # -- an arm exercising only the stage-loop exit is the same defect as a
  # headroom guard after the suite. Without the record, every new gate dir stayed
  # 'legacy', the citation checker called that UNVERIFIABLE, and a --fast dir with
  # a red stage could still be cited as if it said nothing had gone wrong.
  local _suite_ran=false _exec="${EXECUTED[*]:-}"
  if [ "${FAST:-0}" -eq 0 ] && [[ " $_exec " == *" pytest tests/ "* ]]; then
    _suite_ran=true
  fi
  local _abort_args=() _stage_args=() _expected
  [ -n "${ABORT_REASON:-}" ] && _abort_args=(--aborted-early "$ABORT_REASON")
  # how many DECLARED stages this mode runs: the whole list, minus the suite in --fast. Computed at
  # exit time (the list is assigned later in the file) and 0 when the trap fires before it exists.
  _expected=${#_DECLARED_ALL[@]}
  [ "${FAST:-0}" -eq 1 ] && [ "$_expected" -gt 0 ] && _expected=$((_expected-1))
  if [ ${#STAGE_OUT[@]} -gt 0 ]; then
    local _one
    for _one in "${STAGE_OUT[@]}"; do _stage_args+=(--stage "$_one"); done
  fi
  [ "$_expected" -gt 0 ] && _stage_args+=(--expected-stages "$_expected")
  python3 scripts/gate_record.py --dir "$GATE_RUN_LOG_DIR" \
    --mode "$([ "${FAST:-0}" -eq 1 ] && echo fast || echo full)" \
    --suite-ran "$_suite_ran" \
    --passed "${pass:-0}" --failed "${fail:-0}" --advisory "${advisory:-0}" \
    --tip "$gate_tip" --started "${gate_ts:-}" "${_abort_args[@]}" "${_stage_args[@]}" || \
    echo "GATE RECORD: could not write RUN.json into $GATE_RUN_LOG_DIR (the gate continues)" >&2
  local end_raw="$GATE_TMP/dirty_end_raw.$$"
  snapshot_raw "$end_raw"
  local end_digest end_paths
  end_digest="$(sha256sum "$end_raw" | cut -d' ' -f1)"
  end_paths="$(snapshot_paths)"
  echo "GATE END: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "GATE DIRTY-AT-END: ${end_digest}"
  echo "GATE DIRTY-AT-END PATHS: ${end_paths:-none}"
  echo "GATE DIFFSTAT-AT-END:"
  git -C "$gate_root" diff --stat HEAD 2>/dev/null | sed 's/^/  /' || true
  if [ -n "${start_digest:-}" ] && [ "$end_digest" != "$start_digest" ]; then
    echo "FAIL: dirty digest changed during the run (start=${start_digest} end=${end_digest})"
    rc=1
  fi
  echo "gate logs: $GATE_RUN_LOG_DIR"
  # gpu-sim-hkro: the EXIT trap can fire BEFORE GATE_LOG is assigned (an abort in the
  # dirty-at-start guard does exactly that), and set -u turns the cleanup into an
  # "unbound variable" traceback on the refusal path. Measured in the arm that drives
  # that refusal: the record was right and the console said the guard had crashed.
  rm -f "${GATE_LOG:-}" "$start_raw" "$end_raw"
  # gpu-sim-89mu: the scratch dir the gate chose is reaped HERE, not in a second EXIT trap.
  # bash REPLACES a trap rather than chaining it, so a separate "trap ... EXIT" for the cleanup
  # silently displaced this one and every abort path lost its RUN.json (measured: three of
  # hkro's gate-scope tests failed with FileNotFoundError on RUN.json). One exit site: this one.
  if [ -n "${GATE_TMPDIR:-}" ] && [ -d "${GATE_TMPDIR:-}" ]; then rm -rf "$GATE_TMPDIR"; fi
  exit $rc
}

pass=0; fail=0; advisory=0
declare -a FAILED=() ADVISED=() DEFERRED_STAGES=()
# NOTE: _DECLARED_ALL must exist BEFORE the EXIT trap is installed -- an abort before the stage loop
# still records expected_stages, so a 0-stage record says "0 of 19", not "0 of 0".
# DECLARED: independent, human-maintained list of hard stage names (order irrelevant).
#
# gpu-sim-nfxi: this list is written ONCE. It used to be written three times (a base copy
# plus a per-mode copy for --fast and for the full gate), and gpu-sim-0fr1's new "shard
# format" stage was added to two of the three -- so --fast was green (13 ran, 13 declared)
# while the FULL gate went red (14 ran, 13 declared) on main. Adding a stage is now a
# ONE-place edit, and the mode only decides whether "pytest tests/" is excluded.
_DECLARED_ALL=("pytest tests/" "docs section 0 vs model" "append-only records"
  "close_audit unchanged" "close audit (concrete artifacts)"
  "interposer guard uniqueness" "all shim freshness" "prose-number provenance"
  "claims register" "radius prose" "no vacuous assertions" "gate citations"
  "trunk refs agree" "shard format" "fs metadata headroom" "blob size"
  "metrics staleness (re-measured)"
    "nccl demo control"
  "gate citation scope"
  "deletes landed")

deferred=0
summary_printed=0

RAN=()
EXECUTED=()
# gpu-sim-hkro (reviewer re-measure, 2026-12-06): the record carries the stage LIST, not only the
# counts -- "3 stages" without names can be a truncated gate or a scoped one, and only the names let
# a reader (or is_landable) see the subset. STAGE_OUT entries are "name|outcome".
STAGE_OUT=()

print_summary() {  # gpu-sim-pdvc: the line a human quotes; it MUST appear on every exit path
  if [ "${#RAN[@]}" -eq 0 ]; then
    echo "hard: 0 passed, 0 failed, 0 skipped (no stage ran: the gate aborted before the stage loop)"
    return 0
  fi
  if [ $FAST -eq 1 ]; then
    python3 scripts/gate_coverage.py --fast --pass $pass --fail $fail --advisory $advisory || true
  else
    python3 scripts/gate_coverage.py --pass $pass --fail $fail --advisory $advisory || true
  fi
  if [ $fail -ne 0 ]; then
    printf 'FAILED: %s\n' "${FAILED[*]}"
  fi
  if [ $advisory -ne 0 ]; then
    printf 'advisory (pre-existing, tracked elsewhere): %s\n' "${ADVISED[*]}"
  fi
}

# gpu-sim-hkro: the EXIT trap is installed HERE -- after end_report/print_summary and the counters
# are defined, and BEFORE any preflight can call abort_early. Measured defect (reviewer verdict on
# 7cb0578c): the trap was installed after the shm preflight and the log-creation abort, so an early
# abort wrote no RUN.json; the arms below force both aborts and assert the record exists.
trap end_report EXIT

# gpu-sim-hkro (PI 2026-12-06): the cheapest guard that can stop a gate, and the one the 18:48
# hypothesis named -- refuse a DIRTY worktree, and say so in the record. A gate on a dirty tree is
# grading a tip the tree does not describe; the digest check at the end catches a tree that changes
# DURING the run, this catches one that was already changed before it started.
start_dirty="$(confirmed_dirty_paths)"
dirty_rc=$?
if [ "$dirty_rc" -eq 1 ] && [ -n "$start_dirty" ]; then
  abort_early "worktree is dirty at start (${start_dirty})"
fi
if [ "$dirty_rc" -eq 2 ]; then
  # reviewer item: rc=2 can coexist with REAL dirt (a dirty path plus a path git could
  # not answer for). Name both, so the record never hides the dirty half.
  abort_early "cannot tell whether the worktree is dirty at start: git could not answer (the path, the rc and git's message are printed above; classifier scripts/gate_dirty.py). A git FAILURE is not evidence that the tree changed, so the UNKNOWN half is refused as UNKNOWN, not as dirty -- dirty paths in the same run: ${start_dirty:-none}"
fi
if [ "$dirty_rc" -ne 0 ]; then
  abort_early "the dirty-at-start guard itself failed (scripts/gate_dirty.py exit ${dirty_rc})"
fi
if [ -n "${start_paths:-}" ] && [ -z "$start_dirty" ]; then
  echo "GATE DIRTY-AT-START: git named '${start_paths}' but the CONTENT matches HEAD (stale stat); not gating on it"
fi
echo "GATE DIRTY-AT-START CONFIRMED: ${start_dirty:-none}"

# gpu-sim-89mu: TMPDIR MUST BE OUTSIDE EVERY WORK TREE, and the gate says which one it used.
# A temp dir inside the repository is not isolated: `git -C <subdir>` resolves to the repo that
# CONTAINS it, so every tempfile-based "clean copy" the suite builds is a window onto the real
# repo's refs -- measured: the same arm FAILED with TMPDIR=/tmp and PASSED with an in-repo
# TMPDIR, i.e. it was BORROWING the repository it claims to be independent of. The value is
# chosen and PROVEN by scripts/gate_tmpdir.py (it refuses any path that resolves to a repo)
# and printed here, so a reader can tell which isolation a measurement was taken under.
GATE_TMPDIR="$(python3 scripts/gate_tmpdir.py 2>&1)" || abort_early "no scratch directory outside a work tree: $GATE_TMPDIR"
export TMPDIR="$GATE_TMPDIR" TEMP="$GATE_TMPDIR" TMP="$GATE_TMPDIR"
# (the cleanup runs from end_report, the SINGLE EXIT trap -- see the comment there; a second
#  trap would displace it, which is the bug this line pairs with)
echo "gate: $(python3 scripts/gate_tmpdir.py --describe "$TMPDIR") -- replacing the inherited TMPDIR for the whole gate"
# ... and written into the RUN RECORD, so a reader of the gate logs can tell which isolation
# the measurement was taken under without re-reading a console transcript (gpu-sim-89mu).
python3 scripts/gate_tmpdir.py --describe "$TMPDIR" > "$GATE_RUN_LOG_DIR/isolation.txt" 2>/dev/null || true

# Preflight: /dev/shm utilisation (gpu-sim-e5w2). Reclaim is in shm_preflight.py
# so it can be exercised directly by tests (behavioural, not a source scan).
if [ -d /dev/shm ]; then
  python3 scripts/shm_preflight.py --dir /dev/shm --threshold "${SHM_THRESHOLD_PCT:-80}"
  rc=$?
  if [ "$rc" -ne 0 ]; then
    abort_early "shared-memory preflight refused (see the message above)"
  fi
fi
# Preflight: reap leaked append-only worktrees (gpu-sim-k3gb).
python3 scripts/reap_appendonly_worktrees.py || \
  echo "PREFLIGHT: append-only worktree reaper failed (see message above); gate continues with un-reaped worktrees" >&2
# gpu-sim-c3hd: reclaim leaked scratch under .lab/tmp (pytest basetemp trees, gate
# scratch, lab-suite-* dirs). The classifier never touches a directory a live
# process owns -- cwd OR cmdline -- never follows a symlink, and prunes anything
# inside a checked-out tree; the age floor is 48h. Without this the box refills
# btrfs METADATA and rename() starts failing with ENOSPC while df reports tens of
# GiB free (gpu-sim-cywp), which is how a whole session gets lost.
python3 scripts/reap_scratch_labs.py --apply --older-than-hours 48 || \
  echo "PREFLIGHT: scratch reaper failed (see message above); gate continues with un-reaped scratch" >&2
# gpu-sim-z8ux: AND the gate scratch OUTSIDE the tree, which the .lab/tmp walk above cannot
# see.  MEASURED 2026-12-13: five trees in ~/.cache (<bead>-gate-tmp, <bead>-gate) held 79 GB
# / ~293k files, last touched 2-6 days earlier, while the headroom stage refused every gate at
# 839 MiB free; deleting them moved free metadata 839 MiB -> 1.34 GiB.  The same classifier
# runs here, so a tree a LIVE process owns (a gate that is running right now) is never
# touched; 12h is longer than any gate run, so age alone is evidence of a leak.
GATE_CACHE="${XDG_CACHE_HOME:-$HOME/.cache}"
if [ -d "$GATE_CACHE" ]; then
  python3 scripts/reap_scratch_labs.py --root "$GATE_CACHE" --apply --older-than-hours 12 \
    --pattern '*-gate-tmp' --pattern '*-gate' || \
    echo "PREFLIGHT: gate-cache reaper failed under $GATE_CACHE; gate continues with un-reaped gate scratch" >&2
fi

GATE_LOG="$GATE_TMP/gate.$$.out"
if ! : > "$GATE_LOG" 2>/dev/null; then
  abort_early "cannot write $GATE_LOG (filesystem full or read-only)"

fi

# gpu-sim-18dj: REFUSE before the suite when this box cannot survive it. The suite's peak is
# ~0.542 GiB of metadata and rename() died at 0.512 GiB free, so a gate started inside that band
# cannot finish: it spends the suite and only then fails the "fs metadata headroom" stage, which is
# declared near the END of the stage list. Merely MOVING that stage up is not enough, and that is
# measured rather than assumed: run_hard COUNTS a failure and returns 0 (see run_hard below), so
# the suite would run anyway. This preflight is the refusal; it costs ~0.2 s on a healthy box.
# The declared stage stays where it is -- that one is the post-gate reading, and the declared-run
# manifest counts it (gpu-sim-nfxi).
if ! python3 scripts/check_fs_headroom.py; then
  abort_early "fs metadata headroom is below the floor: the stage loop is NOT started, so the suite is not run (the suite peaks at ~0.54 GiB of metadata and would die mid-run). Apply the remedy list above, then re-run the gate. gpu-sim-18dj"
fi
run_hard() {  # name, command...
  local name="$1"; shift
  RAN+=("$name")
  EXECUTED+=("$name")
  printf '%-42s ' "$name"
  # persist per-check log so the audit trail survives a passing run
  local slug
  slug=$(printf '%s' "$name" | tr ' /' '__' | tr -cd 'A-Za-z0-9_-')
  mkdir -p "$gate_root/.lab/gate-logs" 2>/dev/null || true
  local check_log="$gate_root/.lab/gate-logs/${slug}.log"
  local run_log="$GATE_RUN_LOG_DIR/${slug}.log"
  # gpu-sim-p3cu: a stage may report DEFERRED as its OWN outcome -- a check that could not be
  # judged because the machine took its subprocesses away (SIGBUS under memory pressure) is neither
  # a pass nor a branch defect. Its checker exits 3 and prints a "DEFERRED (host memory)" headline;
  # reported here as DEFERRED, counted apart from pass and fail, and the gate ends with
  # "GATE DEFERRED: <stages>" and exit 3 so a reader can tell the three apart, and so scripts/
  # ci_gates.py can name it instead of printing a generic GATE FAIL. Before this, the stage's careful
  # message was buried inside "MANIFEST FAILED: 14 passed, expected 15", which reads as a branch red.
  # (gpu-sim-p3cu B4: an earlier version of this comment claimed the pre-submit's environmental
  # classifier keys on the marker. It does not -- the pre-submit does not run the gate at all -- and
  # a comment that asserts a mechanism nobody measured is the same defect this bead is about.)
  "$@" >"$GATE_LOG" 2>&1
  local stage_rc=$?
  if [ "$stage_rc" -eq 3 ]; then
    cp "$GATE_LOG" "$check_log" 2>/dev/null || true
    cp "$GATE_LOG" "$run_log" 2>/dev/null || true
    echo "DEFERRED"
    STAGE_OUT+=("$name|deferred")
    deferred=$((deferred+1)); DEFERRED_STAGES+=("$name")
    grep -m1 -E 'DEFERRED \(host memory\)|DEFERRED:' "$GATE_LOG" 2>/dev/null | sed 's/^/    /' || true
    return 0
  fi
  if [ "$stage_rc" -eq 0 ]; then
    cp "$GATE_LOG" "$check_log" 2>/dev/null || true
    cp "$GATE_LOG" "$run_log" 2>/dev/null || true
    echo "PASS"; pass=$((pass+1))
    STAGE_OUT+=("$name|pass")
    # re-print audit lines (BYPASSED, retroactive, exempt, skipped (exempt), grandfather)
    local audit_lines
    audit_lines=$(grep -iE 'BYPASSED|retroactive|exempt|skipped \(exempt\)|grandfather' "$GATE_LOG" 2>/dev/null || true)
    if [ -n "$audit_lines" ]; then
      local total
      total=$(printf '%s\n' "$audit_lines" | wc -l)
      printf '%s\n' "$audit_lines" | head -n 10 | sed 's/^/    /'
      if [ "$total" -gt 10 ]; then
        echo "    ... $((total - 10)) more (see $check_log)"
      fi
    fi
  else
    cp "$GATE_LOG" "$check_log" 2>/dev/null || true
    echo "FAIL"; fail=$((fail+1)); FAILED+=("$name")
    STAGE_OUT+=("$name|fail")
    if [ -s "$GATE_LOG" ]; then
      python3 scripts/gate_stage_report.py --stage "$name" --log "$GATE_LOG" --copy-to "$GATE_RUN_LOG_DIR" --slug "$slug"
    else
      echo "    (no output: check produced no log -- did it fail to start?)"
    fi
  fi
}

run_advisory() {  # name, command...
  local name="$1"; shift
  RAN+=("$name")
  printf '%-42s ' "$name (advisory)"
  if "$@" >"$GATE_LOG" 2>&1; then
    echo "PASS"
    STAGE_OUT+=("$name|advisory")
  else
    echo "FINDINGS: $(tail -1 "$GATE_LOG")"
    advisory=$((advisory+1)); ADVISED+=("$name")
    STAGE_OUT+=("$name|advisory")
  fi
}

echo "=== gpu-sim gates $(date -u +%Y-%m-%dT%H:%MZ) ==="
[ $FAST -eq 1 ] && echo "(fast mode: test suite skipped)"

# Declared hard stages, DERIVED from the single list above (nfxi).
# --fast runs everything except the suite, and the suite is REPORTED as skipped by
# scripts/gate_coverage.py rather than silently dropped from the declaration.
DECLARED=()
for _stage in "${_DECLARED_ALL[@]}"; do
  if [ $FAST -eq 1 ] && [ "$_stage" = "pytest tests/" ]; then
    continue
  fi
  DECLARED+=("$_stage")
done
unset _stage

if [ $FAST -eq 0 ]; then
  run_hard "pytest tests/" python3 -m pytest tests/ -q
fi
run_hard "docs section 0 vs model" python3 scripts/check_docs_model_numbers.py
# gpu-sim-e2lf: the append-only walk runs in a DISPOSABLE worktree of HEAD, not
# in the integration tree (yy6o's guard refuses there). EXPECTED_HARD is
# unchanged: a skipped stage is not a passing stage. See
# scripts/run_append_only_stage.sh for why --force is load-bearing there.
run_hard "append-only records" bash scripts/run_append_only_stage.sh
run_hard "close_audit unchanged" python3 scripts/check_close_audit_unchanged.py
run_hard "close audit (concrete artifacts)" python3 scripts/close_requires_artifact.py
run_hard "interposer guard uniqueness" python3 scripts/check_guard_uniqueness.py
# gpu-sim-en2g: SATISFY the check at the stage rather than weakening it. A land merges the branch into
# main and then runs this stage in that just-merged tree; the merge writes the sources, so the library
# is out of date through no fault of the branch, and the stage's own message told the operator to run
# `make` -- something a human could not do for the NEXT land. The stage builds its own subject first.
run_hard "all shim freshness" bash -c 'make -q all || make all; python3 scripts/check_libfakegpu_fresh.py'
run_hard "prose-number provenance" python3 scripts/check_prose_numbers.py
run_hard "claims register" python3 scripts/gen_claims_register.py --check
run_hard "radius prose" python3 scripts/render_radius_prose.py --check
run_hard "no vacuous assertions" python3 scripts/check_no_vacuous_asserts.py
# gpu-sim-96l8: the jeb.2 byte-diff compares metrics.json to itself when the artifact's default mode
# writes nothing (--measure/--verify convention). This stage re-executes the artifact's OWN measuring
# mode, declared in experiments/<id>/measure.json, and fails when the committed record differs.
run_hard "metrics staleness (re-measured)" python3 scripts/check_metrics_staleness.py
# gpu-sim-tbc7 (hkro's shape): the python suite cannot see a GPU-path break -- it stayed green while the
# validated 7q3w.5 NCCL demo segfaulted on main from 7c1f3af2 (s2vc) onward. The gate cannot RUN the demo
# (it needs the queue), so it refuses to let the shim layer change without a recorded demo run after it.
run_hard "nccl demo control" python3 scripts/check_nccl_demo_control.py
run_hard "gate citations" python3 scripts/check_gate_citations.py
run_hard "gate citation scope" python3 scripts/check_gate_citation_scope.py
run_hard "trunk refs agree" python3 scripts/check_trunk_refs.py
run_hard "shard format" python3 scripts/check_shard_format.py
# gpu-sim-cywp: on btrfs, 'df' reports the DATA profile.  A full METADATA block
# group makes rename() fail ENOSPC with tens of GiB 'free' -- which is every
# editor write, git checkout and gate write on this box.  Fail with the numbers
# and the remedy instead of letting the next agent debug a lying error message.
run_hard "fs metadata headroom" python3 scripts/check_fs_headroom.py
run_hard "blob size" python3 scripts/check_blob_size.py
# gpu-sim-qf7c: a branch must not silently delete lines a RECENT land added -- the
# ASSERT-LOSS-OK token only covers assertions in tests/, and a wholesale "resolve ours" on
# a file another bead just changed passed every other guard (measured on gpu-sim-wknt).
run_hard "deletes landed" python3 scripts/check_deletes_landed.py --strict
# gpu-sim-hkro: the record of the last post-land suite, so "main was red at tip X"
# is readable before more work stacks on it. ADVISORY on purpose: an unrecorded
# suite is a gap, not a branch defect, and the stage prints the remedy on every run.
# THE READER IS THIS GATE AND A HUMAN, not the land: the LAND does not run gate.sh
# and lab.py (the harness repo) has no suite_record reference, so no land can
# refuse on this record (reviewer verdict on 7cb0578c, item 2: "the next land can
# read it" is an assertion the evidence does not support). The harness-side reader
# is filed as gpu-sim-viic; until it lands, this comment must not claim a land
# reader. This stage was in the branch's earlier commits and was dropped by a
# rebase conflict resolution; its absence is what the reviewer measured as 'no reader'.
run_advisory "suite record" python3 scripts/record_suite.py --check
run_advisory "worktree hygiene" python3 scripts/check_worktree_hygiene.py
run_advisory "byte reconciliation" python3 scripts/reconcile_bytes.py --trace experiments/gpu-sim-wrvw/trace_fixture.jsonl --tp 2 --pp 1 --cp 1 --dp 2 --zero 3 --steps 2 --batch 8
run_advisory "byte reconciliation cp" python3 scripts/reconcile_bytes.py --trace experiments/gpu-sim-juzb/trace_fixture.jsonl --tp 1 --pp 1 --cp 2 --dp 1 --zero 0 --steps 2 --batch 8 --cp-grad-mode production

# gpu-sim-gman: manifest comparison via unit.
manifest_fail=0
declared_csv=$(IFS=,; echo "${DECLARED[*]}")
executed_csv=$(IFS=,; echo "${EXECUTED[*]}")
if ! python3 scripts/gate_manifest.py --declared "$declared_csv" --executed "$executed_csv"; then
  manifest_fail=1
fi
if [ "$pass" -ne "${#DECLARED[@]}" ]; then
  if [ $((pass + deferred)) -eq "${#DECLARED[@]}" ] && [ "$deferred" -gt 0 ]; then
    echo "GATE DEFERRED: $deferred stage(s) could not be judged -- ${DEFERRED_STAGES[*]}"
    echo "               (pass $pass + deferred $deferred = ${#DECLARED[@]} declared; a deferred"
    echo "                stage is NOT a pass: it is a check the machine prevented. See gpu-sim-p3cu.)"
  else
    echo "MANIFEST FAILED: $pass passed, expected ${#DECLARED[@]}"
    manifest_fail=1
  fi
fi
if [ $manifest_fail -ne 0 ]; then
  echo
  print_summary          # gpu-sim-pdvc: the summary and the FAILED names, on THIS path too
  summary_printed=1
  printf 'ran: %s\n' "${RAN[*]}"
  exit 1
fi



echo
print_summary
summary_printed=1
if [ $fail -ne 0 ]; then
  exit 1
fi
echo "gate logs: $GATE_RUN_LOG_DIR"
if [ "$deferred" -gt 0 ]; then
  # Exit 3, not 0: the gate reached its end with stages it could NOT judge. Saying GATE OK here
  # would report an unjudged check as a pass, which is the one thing the deferral rule forbids.
  echo "GATE DEFERRED (not a pass): ${DEFERRED_STAGES[*]}"
  exit 3
fi
echo "GATE OK"
# gpu-sim-hkro: this line is what gets quoted in verdicts. A --fast run is a statement about the STATIC stages
# ONLY, so it says so on its own line -- 15/15 once meant "suite never ran" and was read as "green". Kept as a
# suffix rather than a rewritten line so a reader matching the literal still finds it.
if [ "${FAST:-0}" -eq 1 ]; then
  echo "  (fast mode: hard stages only, the pytest suite did NOT run -- cite accordingly)"
else
  echo "  (full: hard stages + the pytest suite)"
fi
