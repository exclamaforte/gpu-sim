#!/usr/bin/env bash
# gpu-sim-e2lf: run the append-only walk in a DISPOSABLE worktree.
#
# Why: the landing gate runs in the integration tree, where HEAD == main by
# construction, and scripts/check_append_only.py refuses to run there (yy6o's
# guard) because a walk in the integration tree mutates the very tree being
# landed.  Running the walk in a throwaway worktree of the same commit keeps the
# check real -- it still runs, and still catches a violation -- while leaving the
# integration tree untouched.  --force is load-bearing and only safe here: in the
# throwaway worktree `git rev-parse main` also resolves to the merge commit, so
# without --force the guard would refuse there too.
#
# Usage: run_append_only_stage.sh [<ref>]     (default: HEAD)
#
# Exit status: the walker's own (0 = pass, non-zero = violation/error).  A
# failure to create the worktree is exit 2, never 0: a stage that cannot run is
# not a stage that passed.
set -u

ref="${1:-HEAD}"

repo_root="$(git rev-parse --show-toplevel 2>/dev/null)" || {
  echo "append-only stage: not inside a git repository" >&2
  exit 2
}
# Registry must live in the MAIN checkout, not the (possibly disposable) tree,
# so a leaked tree cannot take its own record with it (gpu-sim-k3gb).
main_root="$(git rev-parse --git-common-dir 2>/dev/null)" || main_root="$repo_root/.git"
main_root="$(cd "$main_root/.." && pwd)"

tmp_base="${GATE_TMP:-$repo_root/.lab/tmp}"
mkdir -p "$tmp_base" 2>/dev/null || {
  echo "append-only stage: cannot create $tmp_base" >&2
  exit 2
}

tmpwt="$tmp_base/appendonly.$$"

# gpu-sim-s11n (c): a tree's lifetime must be a SUPERSET of the jobs its walk submits.
# The registry lives OUTSIDE tmpwt (a tree must not hold the record of the jobs that
# keep it alive): gpu_run.sh appends every id it submits here, and cleanup() settles
# them -- waits, then cancels, then PROVES terminal from the job records -- before any
# removal.  Measured failure this prevents: five jobs exited 127 'gpqueue: working
# directory no longer exists' because a walk's scratch tree was removed under them.
jobreg="$tmp_base/appendonly.$$.jobs"
: > "$jobreg" 2>/dev/null || jobreg=""
[ -n "$jobreg" ] && export GPU_RUN_JOB_REGISTRY="$jobreg"
# No WAITING at teardown: every submission that the walk still cares about was waited
# for by its own gpu_run.sh (`ts -w`), so an id still non-terminal here is an ORPHAN --
# the wrapper died or gave up -- and the only useful thing to do is cancel it.  The
# grace is how long a cancellation may take to show up in the record (a running job is
# signalled, and gpqueue's kill grace is 30 s).
SETTLE_BOUND_S="${SETTLE_BOUND_S:-0}"
CANCEL_GRACE_S="${CANCEL_GRACE_S:-60}"

cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  # An INTERRUPTED stage is not a passing stage: $? at trap time is the status of the
  # last COMPLETED command (measured: 0 while the walk was still running), so the
  # signal's own status is carried explicitly (gpu-sim-s11n).
  [ -n "${INTERRUPTED:-}" ] && rc="$INTERRUPTED"
  if [ -n "$jobreg" ] && [ -f "$jobreg" ]; then
    if ! python3 "$repo_root/scripts/job_lifecycle.py" teardown --tree "$tmpwt" \
           --registry "$jobreg" --git-root "$repo_root" \
           --bound "$SETTLE_BOUND_S" --grace "$CANCEL_GRACE_S"; then
      # The removal is refused, not skipped silently: the tree STAYS (its jobs may
      # still be queued) and the registry stays with it as the named evidence.
      [ "$rc" -eq 0 ] && rc=3
      echo "append-only stage: REFUSING to remove $tmpwt while a job it submitted is" \
           "not terminal; registry kept at $jobreg" >&2
      exit "$rc"
    fi
    rm -f "$jobreg"
  else
    git -C "$repo_root" worktree remove --force "$tmpwt" >/dev/null 2>&1 || true
    rm -rf "$tmpwt"
    git -C "$repo_root" worktree prune >/dev/null 2>&1 || true
  fi
  python3 "$repo_root/scripts/appendonly_worktrees.py" unrecord "$tmpwt" >/dev/null 2>&1 || true
  exit "$rc"
}
# Cleanup on normal exit AND on interruption: a killed gate must not leave a
# registered worktree behind (that is the residue class this bead is about), and it
# must not leave a QUEUED job pointing at a directory it removed.
trap cleanup EXIT
trap 'INTERRUPTED=143; cleanup' TERM
trap 'INTERRUPTED=130; cleanup' INT
trap 'INTERRUPTED=129; cleanup' HUP

python3 "$repo_root/scripts/appendonly_worktrees.py" record "$tmpwt" --pid "$$" >/dev/null 2>&1 || true

if ! git -C "$repo_root" worktree add --detach "$tmpwt" "$ref" >/dev/null 2>&1; then
  echo "append-only stage: git worktree add --detach $tmpwt $ref failed" >&2
  exit 2
fi

# Build libfakegpu.so in the disposable worktree (not committed).
( cd "$tmpwt" && make -j2 >/dev/null 2>&1 ) || true

rc=0
( cd "$tmpwt" && python3 scripts/check_append_only.py --force ) || rc=$?
exit "$rc"
