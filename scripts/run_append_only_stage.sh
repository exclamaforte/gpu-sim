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
# gpu-sim-oui0: the stage is SHARDED, its build is CACHED, and it reports the
# split it used to hide.  Measured before the change on this box: checkout 2.4 s,
# cold make 5.0 s, walk 1428.9 s -- so the walk was 99.5% of the stage and the
# bead's premise ("a cold make -j2 is 81%") was wrong HERE.  The walk is one
# pytest process per row (three, in fact: collect-only on the mutated target, the
# mutated run, the restored run) over 92 rows, so it is sharded across
# APPENDONLY_SHARDS disposable worktrees.  Every shard runs the SAME walker with
# --rows <subset>: the walker still performs every cheap validation for every row
# (registry membership, verification strength, node resolution, self-reference),
# and only the expensive apply/run/restore half is parallelised -- so a lost row,
# a vacuous plant or an unregistered mutation is still caught, just once per
# shard rather than once per gate.
#
# gpu-sim-s11n (c): a tree's lifetime must be a SUPERSET of the jobs its walk
# submits, and that holds per SHARD.  Each shard gets its own job registry OUTSIDE
# its tree (a tree must not hold the record of the jobs that keep it alive):
# gpu_run.sh appends every id it submits to $GPU_RUN_JOB_REGISTRY, and cleanup()
# settles that shard's ids -- waits, then cancels, then PROVES terminal from the
# job records -- before removing THAT tree.  A tree whose jobs cannot be settled is
# KEPT and named, never removed quietly.  Measured failure this prevents: five jobs
# exited 127 'gpqueue: working directory no longer exists' because a walk's scratch
# tree was removed under them.
#
# Usage: run_append_only_stage.sh [<ref>]     (default: HEAD)
# Env:   APPENDONLY_SHARDS=<n>                (default 4; 1 disables sharding)
#        APPENDONLY_NO_BUILD_CACHE=1          (disable the libfakegpu cache)
#        SETTLE_BOUND_S=<s>                   (wait this long for a job to settle
#                                              before cancelling; default 0 -- every
#                                              submission the walk still cares about
#                                              was waited for by its own gpu_run.sh,
#                                              so a non-terminal id here is an orphan)
#        CANCEL_GRACE_S=<s>                   (how long a cancellation may take to
#                                              show up in the job record; default 60)
#
# Exit status: the walkers' own (0 = pass, non-zero = violation/error).  A
# failure to create a worktree is exit 2, never 0: a stage that cannot run is
# not a stage that passed.  A refusal to remove a tree under a live job is exit 3
# (or the walk's own status), and the kept registry is printed.
set -u

ref="${1:-HEAD}"
shards="${APPENDONLY_SHARDS:-2}"
case "$shards" in ''|*[!0-9]*) shards=2 ;; esac
[ "$shards" -lt 1 ] && shards=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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

now() { date +%s.%N; }
elapsed() { python3 -c 'import sys; print("%.1f" % (float(sys.argv[2]) - float(sys.argv[1])))' "$1" "$2"; }
sumf() { python3 -c 'import sys; print("%.1f" % sum(float(a) for a in sys.argv[1:]))' "$@"; }

# No WAITING at teardown by default: every submission that the walk still cares about
# was waited for by its own gpu_run.sh (`ts -w`), so an id still non-terminal here is an
# ORPHAN -- the wrapper died or gave up -- and the only useful thing to do is cancel it.
# The grace is how long a cancellation may take to show up in the record (a running job
# is signalled, and gpqueue's kill grace is 30 s).
SETTLE_BOUND_S="${SETTLE_BOUND_S:-0}"
CANCEL_GRACE_S="${CANCEL_GRACE_S:-60}"

# --- the build cache ---------------------------------------------------------
# The interposer is a function of the sources that go into it, so key it on their
# CONTENTS, not their mtimes: an unchanged shim is never rebuilt, a changed one
# is never reused.  The copy is touched afterwards because
# scripts/check_libfakegpu_fresh.py compares mtimes -- the artifact IS current
# for these sources, and its mtime should say so.
# N3 (review): the key covers the tree's Makefile/src/include/shim, but the build ALSO compiles against
# -I<sysroot> (Makefile:29, e.g. /home/gabe/.local/cuda-sysroot/...). A sysroot change would therefore reuse
# a stale interposer, and the touch below would satisfy check_libfakegpu_fresh for it. The assumption is
# recorded here rather than keyed on the sysroot's mtime because the sysroot is machine state outside the
# ref: keying it would make the cache key differ between two boxes with identical sources, which is exactly
# the portability the cache must not lose. If a sysroot ever moves, the cache dir must be cleared by hand.
build_inputs() {
  git -C "$repo_root" ls-tree -r --name-only "$ref" 2>/dev/null |
    grep -E '^(Makefile|src/[^/]+\.(c|h)|include/[^/]+\.h|shim/[^/]+\.h)$' | sort
}
cache_key() {
  build_inputs | while read -r f; do git -C "$repo_root" show "$ref:$f" 2>/dev/null; done |
    sha256sum | cut -c1-16
}
key="$(cache_key)"
cache_dir="$tmp_base/libfakegpu-cache/$key"
cache_so="$cache_dir/libfakegpu.so"
if [ "${APPENDONLY_NO_BUILD_CACHE:-0}" = "1" ]; then
  cache_so="$cache_dir/disabled"
fi

# --- row sharding ------------------------------------------------------------
# Names come from where the walker reads them: the TOP LEVEL of
# tests/fs2y_ledger.d.  A retired row lives one directory down and is not walked.
row_names() {
  python3 - "$repo_root" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1]) / "tests" / "fs2y_ledger.d"
names = []
for p in sorted(d.glob("*.json")):
    try:
        names.append(json.loads(p.read_text())["name"])
    except Exception:
        pass
print(" ".join(names))
PY
}

tmpwts=()
outfiles=()
jobregs=()
shard_rc=()
cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  # An INTERRUPTED stage is not a passing stage: $? at trap time is the status of the
  # last COMPLETED command (measured: 0 while the walk was still running), so the
  # signal's own status is carried explicitly (gpu-sim-s11n).
  [ -n "${INTERRUPTED:-}" ] && rc="$INTERRUPTED"
  kept=()
  for idx in "${!tmpwts[@]}"; do
    w="${tmpwts[$idx]:-}"
    [ -n "$w" ] || continue
    reg="${jobregs[$idx]:-}"
    if [ -n "$reg" ] && [ -f "$reg" ]; then
      if python3 "$repo_root/scripts/job_lifecycle.py" teardown --tree "$w" \
             --registry "$reg" --git-root "$repo_root" \
             --bound "$SETTLE_BOUND_S" --grace "$CANCEL_GRACE_S"; then
        rm -f "$reg"
        git -C "$repo_root" worktree remove --force "$w" >/dev/null 2>&1 || true
        rm -rf "$w"
      else
        # The removal is refused, not skipped silently: the tree STAYS (its jobs may
        # still be queued) and its registry stays with it as the named evidence.
        kept+=("$w (registry $reg)")
      fi
    else
      git -C "$repo_root" worktree remove --force "$w" >/dev/null 2>&1 || true
      rm -rf "$w"
    fi
    python3 "$repo_root/scripts/appendonly_worktrees.py" unrecord "$w" >/dev/null 2>&1 || true
  done
  for f in "${outfiles[@]:-}"; do
    [ -n "$f" ] && rm -f "$f"
  done
  git -C "$repo_root" worktree prune >/dev/null 2>&1 || true
  if [ "${#kept[@]}" -gt 0 ]; then
    [ "$rc" -eq 0 ] && rc=3
    echo "append-only stage: REFUSING to remove ${#kept[@]} tree(s) while a job they" \
         "submitted is not terminal: ${kept[*]}" >&2
  fi
  exit "$rc"
}
# Cleanup on normal exit AND on interruption: a killed gate must not leave a
# registered worktree behind (that is the residue class this bead is about), and it
# must not leave a QUEUED job pointing at a directory it removed.
trap cleanup EXIT
trap 'INTERRUPTED=143; cleanup' TERM
trap 'INTERRUPTED=130; cleanup' INT
trap 'INTERRUPTED=129; cleanup' HUP

if [ "${APPENDONLY_DRY:-0}" = "1" ]; then
  # Plan only: no trees, no walk.  tests/test_oui0_appendonly_stage.py uses this to
  # bind the sharding arithmetic (every row covered exactly once) and the cache key
  # without paying for a walk.
  all_names="$(row_names)"
  n_rows=$(printf '%s\n' "$all_names" | wc -w | tr -d ' ')
  echo "APPENDONLY_DRY rows=${n_rows} shards=${shards} key=${key}"
  i=0
  for _ in $(seq 1 "$shards"); do
    i=$((i + 1))
    subset=$(python3 "$SCRIPT_DIR/append_only_shard_rows.py" "$i" "$shards" $all_names)
    echo "APPENDONLY_DRY shard ${i} rows=$(printf '%s' "$subset" | tr ',' '\n' | grep -c .)"
  done
  exit 0
fi

t_checkout_parts=()
for i in $(seq 1 "$shards"); do
  tmpwt="$tmp_base/appendonly.$$.$i"
  python3 "$repo_root/scripts/appendonly_worktrees.py" record "$tmpwt" --pid "$$" >/dev/null 2>&1 || true
  t0=$(now)
  if ! git -C "$repo_root" worktree add --detach "$tmpwt" "$ref" >/dev/null 2>&1; then
    echo "append-only stage: git worktree add --detach $tmpwt $ref failed" >&2
    exit 2
  fi
  t1=$(now)
  t_checkout_parts+=("$(elapsed "$t0" "$t1")")
  tmpwts+=("$tmpwt")
  outfiles+=("$tmp_base/appendonly.$$.$i.out")
  jobreg="$tmp_base/appendonly.$$.$i.jobs"
  : > "$jobreg" 2>/dev/null || jobreg=""
  jobregs+=("$jobreg")
done

# --- build once, copy everywhere ---------------------------------------------
t0=$(now)
build_mode="warm"
if [ ! -f "$cache_so" ]; then
  build_mode="cold"
  ( cd "${tmpwts[0]}" && make -j2 >/dev/null 2>&1 ) || true
  if [ -f "${tmpwts[0]}/libfakegpu.so" ] && [ "${APPENDONLY_NO_BUILD_CACHE:-0}" != "1" ]; then
    mkdir -p "$cache_dir"
    cp -f "${tmpwts[0]}/libfakegpu.so" "$cache_so.tmp.$$" && mv -f "$cache_so.tmp.$$" "$cache_so"
  fi
fi
for w in "${tmpwts[@]}"; do
  [ -f "$w/libfakegpu.so" ] && continue
  if [ -f "$cache_so" ]; then
    cp -f "$cache_so" "$w/libfakegpu.so"
    touch "$w/libfakegpu.so"
  else
    ( cd "$w" && make -j2 >/dev/null 2>&1 ) || true
  fi
done
t1=$(now)
t_build="$(elapsed "$t0" "$t1")"

# --- the walk, in parallel ---------------------------------------------------
all_names="$(row_names)"
n_rows=$(printf '%s\n' "$all_names" | wc -w | tr -d ' ')
t0=$(now)
pids=()
i=0
for w in "${tmpwts[@]}"; do
  i=$((i + 1))
  subset=$(python3 "$SCRIPT_DIR/append_only_shard_rows.py" "$i" "$shards" $all_names)
  if [ -z "$subset" ]; then
    echo "append-only stage: shard $i got no rows to walk; refusing a vacuous pass" >&2
    exit 2
  fi
  # Per-shard registry (gpu-sim-s11n): the shard's tree may only be removed once the
  # jobs THIS shard submitted are proved terminal.
  reg="${jobregs[$((i - 1))]:-}"
  ( cd "$w" && GPU_RUN_JOB_REGISTRY="$reg" \
      APPENDONLY_SHARD="$i/$shards" \
      python3 scripts/check_append_only.py --force --rows "$subset" ) \
      >"${outfiles[$((i - 1))]}" 2>&1 &
  pids+=($!)
done
rc=0
# B1 (gpu-sim-oui0 review): the stage's verdict is a function of EXIT STATUS, not of a regex over stdout.
# The retry used to fire whenever a shard's text contained a TIMEOUT line, and it re-ran only those rows --
# so a shard that ALSO crashed (traceback, rc=1, no matching text) was discharged by somebody else's OK and
# the stage printed OK with a whole shard's share of the ledger never walked. Measured by the reviewer with a
# stand-in walker: shard A one TIMEOUT (rc=1) + shard B traceback (rc=1) + re-run OK => STAGE RC=0.
saw_ok_shard=0
for idx in "${!pids[@]}"; do
  s_rc=0
  wait "${pids[$idx]}" || s_rc=$?
  if [ "$s_rc" -ne 0 ]; then
    rc=$s_rc
  else
    saw_ok_shard=1
  fi
  shard_rc[$idx]=$s_rc
done
t1=$(now)
t_walk="$(elapsed "$t0" "$t1")"

for f in "${outfiles[@]}"; do
  [ -f "$f" ] && cat "$f"
done

# The retry exists for ONE reason: a row that TIMED OUT under shard contention says nothing about the ledger.
# A shard may be discharged through it only when its failure is EXPLAINED EXCLUSIVELY by its own TIMEOUT
# lines -- the shard must have failed (rc != 0), every FAIL line it printed must be one of those TIMEOUTs,
# and its timeout list must be non-empty. An rc==0 shard must have printed the walker's own OK line. Anything
# else joins `other` and fails the stage: an unexplained rc, a crash with no FAIL text, a lost row, a
# vacuous plant, an unregistered mutation.
# The verdict itself lives in scripts/append_only_shard_verdict.py so it can be tested as a program: the
# stage passes each shard's EXIT STATUS and output file, and the helper names what may be retried and what
# fails the stage. Exit status is the input; stdout text alone never discharges a shard.
specs=()
for idx in "${!outfiles[@]}"; do
  specs+=(--shard "${shard_rc[$idx]:-1}:${outfiles[$idx]}")
done
verdict_out=""
verdict_rc=0
verdict_out="$(python3 "$SCRIPT_DIR/append_only_shard_verdict.py" "${specs[@]}")" || verdict_rc=$?
timeouts="$verdict_out"
if [ "$verdict_rc" -ne 0 ]; then
  rc=1
fi
if [ -n "$timeouts" ]; then
  echo "append-only stage: re-running timed-out row(s) serially: $timeouts"
  rrc=0
  # The re-run happens in shard 1's tree, so it reports into shard 1's registry: a job it
  # submits is then settled by that tree's teardown like any other (gpu-sim-s11n).
  ( cd "${tmpwts[0]}" && GPU_RUN_JOB_REGISTRY="${jobregs[0]:-}" \
      APPENDONLY_SHARD="retry/$shards" \
      python3 scripts/check_append_only.py --force --rows "$timeouts" ) || rrc=$?
  if [ "$rrc" -ne 0 ]; then
    rc=1
    echo "append-only stage: the serial re-run of the timed-out rows FAILED (rc=$rrc)"
  elif [ "$verdict_rc" -eq 0 ]; then
    rc=0
  fi
fi
t_checkout="$(sumf "${t_checkout_parts[@]}")"
t_total="$(sumf "$t_checkout" "$t_build" "$t_walk")"
echo "append-only stage: checkout ${t_checkout}s build ${t_build}s (${build_mode} cache) walk ${t_walk}s total ${t_total}s | ${shards} shard(s), ${n_rows} rows, key ${key}"
exit "$rc"
