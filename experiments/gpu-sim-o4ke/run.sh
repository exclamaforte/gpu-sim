#!/usr/bin/env bash
# gpu-sim-o4ke: the /dev/shm preflight in scripts/gpu_run.sh was resolved from
# the CALLER's working directory, and one `rc != 0` branch called every failure
# "/dev/shm exhausted".
#
# Measured need (2026-12-11, gpu-sim-ntf6): the declared measuring mode runs
# `bash ../../scripts/gpu_run.sh ...` from the bead's artifact directory.  There
# is no scripts/ in that directory, so python exited 2 for a missing file, the
# wrapper said "/dev/shm exhausted" -- twice -- on a tmpfs at 0% (656K/15G), and
# the real cause was invisible until the preflight was run by hand.
#
# This record replays the defect and the repair with the SAME wrapper bytes:
#   A. OLD wrapper (pinned at its pre-fix tip) copied alone, invoked from an
#      experiments/<bead>/ directory => says "exhausted" for a missing file.
#   B. FIXED wrapper, same layout => says the preflight "could not run", names
#      the path and the caller's cwd, and never claims exhaustion.
#   C. FIXED wrapper at a real call site (this directory) => no refusal at all.
#   D. a genuinely-full tmpfs still refuses: shm_preflight.py --threshold 0
#      exits 1, and the wrapper's exhausted branch is the one that fires.
#   E. the bound pytest arm (the ledger row) passes.
#
# No GPU is used or needed: this is a CPU-only record, declared in measure.json.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(git -C "$here" rev-parse --show-toplevel)"
EXP="$here"
B="$root/.lab/tmp/o4ke"
OLD_TIP="33d372b2"   # the pre-fix tip the old wrapper bytes are read from

# Thread pins (tests/test_pin_coverage.py): CPU-only, but the rule is the same.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

mkdir -p "$B"
log() { echo "$*"; }
fail() { log "O4KE FAIL: $*"; exit 1; }

# Deterministic log: no tree path, no scratch path, no wall-clock time.  Every
# number this record asserts is parsed into metrics.json below.
scrub() {
    sed -E \
        -e "s|$root|<tree>|g" \
        -e "s|$B/<scratch>|<scratch>|g" \
        -e "s|$B|[<scratch>]|g" \
        -e 's/[0-9]+\.[0-9]+s/<t>/g' \
        -e 's/ in [0-9]+ms/ in <t>/g'
}

if [[ -z "${O4KE_TEE:-}" ]]; then
    : > "$EXP/output.log"
    O4KE_TEE=1 bash "$0" "$@" 2>&1 | scrub | tee -a "$EXP/output.log"
    exit "${PIPESTATUS[0]}"
fi

# ------------------------------------------------------- 0. provenance gate ----
# Name the last commit that touched anything outside this experiment's two
# generated files: stable across the artifact-only commit, so the pre-submit's
# re-execution produces the same bytes.
code_sha="$(git -C "$root" rev-list -1 HEAD -- \
    ':(exclude)experiments/gpu-sim-o4ke/output.log' \
    ':(exclude)experiments/gpu-sim-o4ke/metrics.json')"
head_sha="$(git -C "$root" rev-parse HEAD)"
dirty="$(git -C "$root" status --porcelain --untracked-files=no -- \
    ':(exclude)experiments/gpu-sim-o4ke/output.log' \
    ':(exclude)experiments/gpu-sim-o4ke/metrics.json')"
if [[ -n "$dirty" ]]; then
    log "O4KE REFUSED: the tree is dirty (HEAD=$head_sha), so any record now would name content that is not in it:"
    printf '%s\n' "$dirty" | sed 's/^/    /'
    exit 1
fi
log "provenance: code_sha=$code_sha tree=clean (the log names the CODE commit, never HEAD: an artifact-only commit moves HEAD and would change these bytes)"

# ------------------------------------------------------------------ 1. build ----
log ""
log "--- 1. the wrapper and its preflight are what the repo says they are"
bash -n "$root/scripts/gpu_run.sh" || fail "gpu_run.sh does not parse"
test -f "$root/scripts/shm_preflight.py" || fail "shm_preflight.py is missing"
log "ASSERT ok: scripts/gpu_run.sh parses and scripts/shm_preflight.py exists"

# ------------------------------------------------- 2. the defect, reproduced ----
log ""
log "--- 2. OLD wrapper ($OLD_TIP) invoked from an experiments/<bead>/ directory"
rm -rf "$B/old"
mkdir -p "$B/old/bin" "$B/old/experiments/gpu-sim-example"
git -C "$root" show "$OLD_TIP:scripts/gpu_run.sh" > "$B/old/bin/gpu_run.sh" \
    || fail "cannot read the old wrapper at $OLD_TIP"
old_rc=0
(cd "$B/old/experiments/gpu-sim-example" && bash ../../bin/gpu_run.sh 1m) \
    > "$B/old/out.txt" 2>&1 || old_rc=$?
old_msg="$(cat "$B/old/out.txt")"
log "old wrapper rc=$old_rc"
log "old wrapper said: $old_msg"
old_says_exhausted=0
case "$old_msg" in *"exhausted"*) old_says_exhausted=1 ;; esac
[[ "$old_rc" -eq 2 ]] || fail "the old wrapper did not refuse with exit 2 (measured $old_rc)"
[[ "$old_says_exhausted" -eq 1 ]] \
    || fail "the old wrapper did not claim exhaustion -- the defect did not reproduce"
log "ASSERT ok: the old wrapper calls a MISSING preflight 'exhausted' on a healthy tmpfs (the measured defect)"

# ----------------------------------------------------- 3. the repair, same layout ----
log ""
log "--- 3. FIXED wrapper, same layout: a preflight that cannot run says so"
rm -rf "$B/new"
mkdir -p "$B/new/bin" "$B/new/experiments/gpu-sim-example"
cp "$root/scripts/gpu_run.sh" "$B/new/bin/gpu_run.sh"
new_rc=0
(cd "$B/new/experiments/gpu-sim-example" && bash ../../bin/gpu_run.sh 1m) \
    > "$B/new/out.txt" 2>&1 || new_rc=$?
new_msg="$(cat "$B/new/out.txt")"
log "fixed wrapper rc=$new_rc"
log "fixed wrapper said: $new_msg"
[[ "$new_rc" -eq 2 ]] || fail "the fixed wrapper did not refuse with exit 2 (measured $new_rc)"
case "$new_msg" in
    *"could not run"*) : ;;
    *) fail "the fixed wrapper does not name the 'cannot run' case" ;;
esac
case "$new_msg" in
    *"exhausted"*) fail "the fixed wrapper still claims exhaustion for a missing preflight" ;;
esac
case "$new_msg" in
    *"$B/new/bin/shm_preflight.py"*) : ;;
    *) fail "the fixed wrapper does not name the preflight path it tried" ;;
esac
case "$new_msg" in
    *"$B/new/experiments/gpu-sim-example"*) : ;;
    *) fail "the fixed wrapper does not name the caller's cwd" ;;
esac
log "ASSERT ok: missing preflight -> 'could not run', names the path and the caller cwd, never 'exhausted'"

# --------------------------------------------------- 4. the repair at a real call site ----
log ""
log "--- 4. FIXED wrapper invoked from THIS experiment directory (the measured call site)"
site_rc=0
(cd "$EXP" && bash ../../scripts/gpu_run.sh 1m) > "$B/site.txt" 2>&1 || site_rc=$?
site_msg="$(cat "$B/site.txt")"
log "call-site rc=$site_rc"
[[ "$site_rc" -eq 2 ]] || fail "the call site did not stop at the usage line (measured $site_rc)"
case "$site_msg" in
    *"refusing to start"*) fail "a healthy /dev/shm refused the run from an experiment directory" ;;
esac
case "$site_msg" in
    *"usage:"*) : ;;
    *) fail "the wrapper did not reach its usage line, so a preflight refused" ;;
esac
log "ASSERT ok: from an experiment directory the preflight passes and the wrapper reaches its usage line"

# ------------------------------------------------- 5. a genuinely-full tmpfs still refuses ----
log ""
log "--- 5. the exhaustion case still refuses (threshold 0 on the real /dev/shm)"
full_rc=0
python3 "$root/scripts/shm_preflight.py" --dir /dev/shm --threshold 0 > "$B/full.txt" 2>&1 || full_rc=$?
full_msg="$(cat "$B/full.txt")"
log "preflight rc=$full_rc (threshold 0 on the real /dev/shm; the utilisation figure is a host observation and is not committed)"
[[ "$full_rc" -eq 1 ]] || fail "preflight did not exit 1 above threshold (measured $full_rc)"
case "$full_msg" in
    *"PREFLIGHT FAIL"*) : ;;
    *) fail "above-threshold preflight did not say PREFLIGHT FAIL" ;;
esac
log "ASSERT ok: exit 1 is the exhausted case, and it still fails loudly"

# ------------------------------------------------------------- 6. the bound arm ----
log ""
log "--- 6. the ledger row's bound test"
# Absolute path + a temp dir OUTSIDE every work tree: the pre-submit re-executes
# this declaration with cwd=experiments/gpu-sim-o4ke, so a relative tests/ path
# would not resolve, and gpu-sim-89mu refuses a TMPDIR inside the repository.
pytest_tmp="$(python3 "$root/scripts/gate_tmpdir.py")"
pytest_out="$(TMPDIR="$pytest_tmp" python3 -m pytest "$root/tests/test_o4ke_shm_preflight_path.py" \
    -q -p no:cacheprovider 2>&1)" || fail "the bound pytest arm failed"
log "$pytest_out"
pytest_passed="$(printf '%s\n' "$pytest_out" | sed -n 's/^\([0-9]\+\) passed.*/\1/p' | tail -1)"
[[ "$pytest_passed" == 3 ]] || fail "expected 3 passing arms, parsed '$pytest_passed'"
log "ASSERT ok: 3 arms pass (present-from-experiments-dir, missing-names-itself, root-still-works)"

# ------------------------------------------------------------- 7. metrics ----
cat > "$EXP/metrics.json" <<JSON
{
  "stage": "gpu_run.sh /dev/shm preflight: caller-cwd resolution -> script-relative, two named cases",
  "git_head": "$code_sha",
  "git_tree_clean_at_start": true,
  "gate": "none -- the pre-submit gate is requested for this record; no gate run is claimed by it",
  "old_wrapper_tip": "$OLD_TIP",
  "old_wrapper_exit_code": $old_rc,
  "old_wrapper_says_exhausted": $old_says_exhausted,
  "fixed_wrapper_exit_code": $new_rc,
  "fixed_wrapper_names_missing_case": 1,
  "fixed_wrapper_says_exhausted": 0,
  "fixed_wrapper_names_preflight_path": 1,
  "fixed_wrapper_names_caller_cwd": 1,
  "call_site_from_experiment_dir_exit_code": $site_rc,
  "call_site_refused": 0,
  "truly_full_tmpfs_exit_code": $full_rc,
  "truly_full_tmpfs_says_preflight_fail": 1,
  "bound_pytest_arms_passed": $pytest_passed,
  "bound_pytest_exit_code": 0,
  "metric_derivation": "every value above is parsed from this run's own captured output or asserted by this script; none is typed by hand"
}
JSON
log ""
log "metrics written to <tree>/experiments/gpu-sim-o4ke/metrics.json"
log "O4KE RESULT: PASS -- old wrapper reproduces 'exhausted' for a missing preflight; the fixed wrapper names"
log "the real case (path + cwd) and never claims exhaustion; a genuinely-full tmpfs still exits 1; 3/3 arms pass."
