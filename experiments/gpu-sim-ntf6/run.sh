#!/usr/bin/env bash
# gpu-sim-ntf6: the interposer's kernel-visibility work (S1/S2a) AND the vdev
# arm that met the epic's numerics clause, plus the three controls the PI asked
# for before S4 (2026-12-11T12:09Z):
#   (a) bytes_written is DERIVED from the run's own WR census and split counters
#       (sent vs received), not explained from memory;
#   (b) a control that BITES: flip one byte in the ring staging and show the
#       numerics move -- in each wire direction, with the flip counted;
#   (c) the epic's LITERAL clause: a real torch.distributed NCCL all-reduce,
#       2 ranks, exact (bad=0), with non-zero wire counters.
#
# The vdev and torch sections DO execute NCCL kernels on the one real GPU (two
# aliased B300s) and take ~5 s each.  The RECORD path submits the whole run to
# gpqueue through scripts/gpu_run.sh, declared in measure.json (gpu:true): the
# pre-submit re-executes that declaration, so a record run is a queued job with a
# job id and the arms above run INSIDE it.  Running this script directly is a
# development convenience; its log is not the artifact.
#
#   bash experiments/gpu-sim-ntf6/run.sh
#
# What it proves, in order, and every number is PARSED FROM THE OUTPUT AND
# ASSERTED here (a run whose numbers do not appear fails, rather than writing a
# record from memory):
#
#   1. The shim builds, and its forwarding surface covers every cu* symbol the
#      driver exports (present=, missing= from the shim's own load-time census).
#   2. cuDriverGetVersion is IDENTICAL through the shim and through the real
#      driver, and each run's log names which library answered.
#   3. The cuGetProcAddress gate substitutes where the driver's answer is the
#      entry point the wrapper implements, declines where it is a different ABI,
#      and passes every other name through bit-identically.
#   4. A real torch CUDA matmul produces the SAME numbers with and without the
#      shim on LD_LIBRARY_PATH (a forwarder that drops launches cannot).
#   5. The 2-rank NCCL arm, with the shim installed as libcuda.so.1, now SEES
#      the launch: FG-KERNEL-LAUNCH names NCCL's collective kernel -- and the
#      arm's failure is otherwise UNCHANGED (bad=1048576, post_send=0,
#      bytes_written=0), which is the control that S2a changed no behaviour.
#   5b. The same arm on vdev: bad=0/0, both channels NET/IB, bytes on our wire.
#   5c. The two-heap negative (runtime copy into real device memory faults).
#   5d. The wire is LOAD-BEARING: one flipped byte per data record moves the
#       numerics in each direction; the flipped-byte counter proves it ran.
#   5e. torch.distributed (NCCL backend) all-reduce, exact on both ranks.
#   5f. S4: the same clause at 8 ranks: exact 36.0 on all eight, 7 MiB/rank of
#       ring traffic derived from 2(n-1)/n x payload and asserted.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(git -C "$here" rev-parse --show-toplevel)"
# Pin BLAS/OMP thread pools: this run drives torch and NCCL at up to 8 ranks on
# one host, and an unpinned pool oversubscribes the CPU budget (tests/test_pin_coverage.py).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
EXP="$here"
B="$root/.lab/tmp/s2a"
SHADOW="$B/shadow"
mkdir -p "$B" "$SHADOW"

log() { echo "$*"; }
# Paths in the COMMITTED log must not name a prunable worktree: the lab harness
# (and the 9hvm pre-submit) refuses an artifact that cites it.  Emit <tree>, never
# its path.
tree_tok() { printf '<tree>%s' "${1#"$root"}"; }
scrub() { sed "s|$root|<tree>|g"; }
fail() { log "S2A FAIL: $*"; exit 1; }

# CPU MODE (the pre-submit's replay). The harness re-runs this script CPU-side in
# the same worktree and THEN runs the unit suite; gpu-sim-hkro's gate-scope tests
# refuse a DIRTY worktree, and this record cannot be reproduced without a device.
# CUDA_VISIBLE_DEVICES set-but-empty is the harness's own marker (gpu-sim-9hvm's
# convention), so: the log and any metrics go under .lab/tmp and never touch the
# committed artifacts, arms that need a real context are SKIPPED with their
# reason printed, and the CPU-provable arms still assert (build, driver identity,
# substitution gate, the S1 recogniser arms).  A GPU host takes the full path and
# asserts every skipped arm in the record; the skip can only be declared here
# because the environment says so, and it names what it skipped.
if [[ -n "${CUDA_VISIBLE_DEVICES+x}" && -z "${CUDA_VISIBLE_DEVICES}" ]]; then
    cpu_mode=1
else
    cpu_mode=0
fi

# The committed log must be a function of the CODE. Measured 2026-12-11, the first
# re-execution at a fixed code_sha differed on 24 lines, every one a host
# observation: ASLR pointers, the epoch stamp in a run-directory name, per-rank
# RSS, and the exact milliseconds a deliberate 7 s wait took.  None of them is a
# record number (metrics.json carries every number the run asserts), so the log
# emits placeholders and the raw transcript stays in .lab/tmp.  Determinism then
# becomes testable: re-run and diff.
lab_scrub() {
    sed -E \
        -e 's/0x[0-9a-fA-F]{6,}/0x<addr>/g' \
        -e 's/(torch-run-w[0-9]+|run)-[0-9]{6,}/\1-<epoch>/g' \
        -e 's/maxrss_kb=[0-9]+/maxrss_kb=<host>/g' \
        -e 's/after [0-9]+ ms/after <n> ms/g' \
        -e 's/in [0-9]+ ms/in <n> ms/g'
}
# Re-exec once with stdout+stderr tee'd into output.log, so the committed log is
# this script's own output and cannot be assembled by hand afterwards.
if [[ -z "${S2A_TEE:-}" ]]; then
    if [[ "$cpu_mode" == 1 ]]; then
        tee_log="$B/output-cpu.log"
        log "NOTE: CUDA_VISIBLE_DEVICES is empty: this CPU-side replay logs to .lab/tmp and"
        log "      does NOT rewrite the committed GPU-host output.log or metrics.json."
    else
        tee_log="$EXP/output.log"
    fi
    : > "$tee_log"
    S2A_TEE=1 bash "$0" "$@" 2>&1 | lab_scrub | tee -a "$tee_log"
    rc=${PIPESTATUS[0]}
    exit "$rc"
fi

# ------------------------------------------------------- 0. provenance gate ----
# This record must name the tree that PRODUCED it. The first version printed
# `git rev-parse --short HEAD` from a dirty tree and was committed afterwards, so
# the committed log named the PARENT commit -- an artifact citing a tree that did
# not produce it, the same defect that has bitten this lab twice.
#
# The fix is structural: refuse to run from a dirty tree (anything but this
# script's own two outputs), record HEAD and the porcelain snapshot, and commit
# the regenerated artifacts in an ARTIFACT-ONLY commit. That makes the provenance
# checkable after the fact:
#     git diff <recorded HEAD>..<artifact commit> -- src include Makefile scripts
# must be empty. If it is not, the record and the code disagree and the record is
# the one that is wrong.
#
# output.log/metrics.json are excluded from the gate because the run rewrites
# them; every other tracked change (a modified .c, an uncommitted Makefile edit)
# makes the artifact a description of a tree that does not exist anywhere.
head_sha=$(git -C "$root" rev-parse HEAD)
# The record must not NAME HEAD: this tree commits its artifacts in an
# artifact-only commit AFTER the run (see above), so a field carrying HEAD would
# change on every re-execution and the pre-submit's byte comparison could never
# pass (the gpu-sim-9hvm jeb.2 finding).  Name the last commit that touched
# anything outside this experiment's GENERATED files: stable across the artifact
# commit, still a real tip, and a genuine code change still moves it.
code_sha=$(git -C "$root" rev-list -1 HEAD -- \
    ':(exclude)experiments/gpu-sim-ntf6/output.log' \
    ':(exclude)experiments/gpu-sim-ntf6/metrics.json' \
    ':(exclude)experiments/gpu-sim-ntf6/job.json')
dirty=$(git -C "$root" status --porcelain --untracked-files=no \
        | grep -v -E '^(..) experiments/gpu-sim-ntf6/(output\.log|metrics\.json)$' || true)
if [[ -n "$dirty" ]]; then
    echo "S2A REFUSED: the tree is dirty, so any artifact written now would name" >&2
    echo "              HEAD=$head_sha and describe content that is not in it:" >&2
    echo "$dirty" | sed 's/^/    /' >&2
    echo "              Commit (or revert) the above, then re-run. Artifacts are" >&2
    echo "              committed in an artifact-only commit after this run." >&2
    exit 1
fi

log "=== gpu-sim-ntf6 S2a: libcuda forwarder controls ==="
log "branch: $(git -C "$root" rev-parse --abbrev-ref HEAD) @ $code_sha (code_sha: the last commit touching anything outside this experiment's generated files; stable across the artifact-only commit)"
log "tree: CLEAN at start (only this script's own outputs may differ; see the"
log "      provenance gate in run.sh and the artifact-only commit that follows)"
log ""

# ---------------------------------------------------------------- 1. build ----
log "--- 1. build"
( cd "$root" && CUDA_VISIBLE_DEVICES= make -s libfgcudaforward.so libfakegpu.so \
      libfakecuda.so libfakenccl.so ) \
    || fail "make (the shim and the fake runtime it resolves fg_kernel_exec from)"
[[ -f "$root/libfgcudaforward.so" ]] || fail "libfgcudaforward.so missing after make"
log "shim: $(tree_tok "$root/libfgcudaforward.so") sha256=$(sha256sum "$root/libfgcudaforward.so" | cut -d' ' -f1)"
ln -sfn "$root/libfgcudaforward.so" "$SHADOW/libcuda.so.1"

INC=/home/gabe/.local/cuda-sysroot/opt/cuda/targets/x86_64-linux/include
cc -O2 -Wall -Wextra -I"$INC" -o "$B/driver_identity_probe" "$EXP/driver_identity_probe.c" -ldl \
    || fail "build identity probe"
cc -O2 -Wall -Wextra -I"$INC" -o "$B/proc_substitution_probe" "$EXP/proc_substitution_probe.c" -ldl \
    || fail "build substitution probe"

# ------------------------------------------------- 2. driver identity control ----
log ""
log "--- 2. cuDriverGetVersion through the shim vs the real driver"
CUDA_VISIBLE_DEVICES= LD_LIBRARY_PATH= "$B/driver_identity_probe" > "$B/id_real.log" 2>&1 \
    || fail "identity probe (real driver) exited non-zero"
CUDA_VISIBLE_DEVICES= LD_LIBRARY_PATH="$SHADOW" "$B/driver_identity_probe" > "$B/id_shim.log" 2>&1 \
    || fail "identity probe (shim) exited non-zero"
real_lib=$(sed -n 's/^library: //p' "$B/id_real.log" | head -1)
shim_lib=$(sed -n 's/^library: //p' "$B/id_shim.log" | head -1)
real_ver=$(sed -n 's/^direct: rc=0 version=\([0-9]*\)$/\1/p' "$B/id_real.log" | head -1)
shim_ver=$(sed -n 's/^direct: rc=0 version=\([0-9]*\)$/\1/p' "$B/id_shim.log" | head -1)
shim_v1=$(sed -n 's/^v1: query_rc=0 pfn=found call_rc=0 version=\([0-9]*\)$/\1/p' "$B/id_shim.log" | head -1)
shim_v2=$(sed -n 's/^v2: query_rc=0 status=0 pfn=found call_rc=0 version=\([0-9]*\)$/\1/p' "$B/id_shim.log" | head -1)
present=$(sed -n 's/.*FG-CUDA-FORWARD-SYMBOL-CENSUS: present=\([0-9]*\) .*/\1/p' "$B/id_shim.log" | head -1)
missing=$(sed -n 's/.*FG-CUDA-FORWARD-SYMBOL-CENSUS: .* missing=\([0-9]*\) .*/\1/p' "$B/id_shim.log" | head -1)
forwarded=$(sed -n 's/.*FG-CUDA-FORWARD-SYMBOL-CENSUS: .* forwarded=\([0-9]*\) .*/\1/p' "$B/id_shim.log" | head -1)
grep '^library:\|^dlsym\|^direct:\|^v[12]:' "$B/id_real.log" | scrub | sed 's/^/real | /'
grep '^library:\|^dlsym\|^direct:\|^v[12]:' "$B/id_shim.log" | scrub | sed 's/^/shim | /'
grep 'FG-CUDA-FORWARD-SYMBOL-CENSUS' "$B/id_shim.log" | sed 's/^/shim | /'
[[ -n "$real_ver" && -n "$shim_ver" ]] || fail "could not parse a version from the identity logs"
[[ "$real_ver" == "$shim_ver" && "$shim_v1" == "$real_ver" && "$shim_v2" == "$real_ver" ]] \
    || fail "cuDriverGetVersion differs through the shim (real=$real_ver shim=$shim_ver v1=$shim_v1 v2=$shim_v2)"
[[ "$shim_lib" == "$SHADOW/"* ]] || fail "the shim run did not load the shim ($shim_lib)"
[[ "$real_lib" == "/usr/"* ]] || fail "the control run did not load the system driver ($real_lib)"
[[ -n "$present" && "$missing" == "0" && "$present" -gt 0 ]] \
    || fail "forwarding surface incomplete: present=$present missing=$missing"
log "ASSERT ok: same version through both libraries; shim resolved $present/$present driver symbols"

# ------------------------------------------------- 3. substitution gate control ----
log ""
log "--- 3. cuGetProcAddress substitution gate"
CUDA_VISIBLE_DEVICES= LD_LIBRARY_PATH="$SHADOW" "$B/proc_substitution_probe" > "$B/subst.log" 2>&1 \
    || fail "substitution probe exited non-zero"
grep -E '^(case[0-9]|RESULT)' "$B/subst.log"
grep -E 'FG-PROC-ADDRESS-(SUBSTITUTED|DECLINED)' "$B/subst.log" | sed 's/^/gate | /'
grep -q '^RESULT: PASS failures=0$' "$B/subst.log" || fail "substitution probe did not PASS"
subst_result=$(sed -n 's/^RESULT: \(.*\)$/\1/p' "$B/subst.log" | head -1)
[[ -n "$subst_result" ]] || fail "the substitution probe printed no RESULT line to parse"
grep -q 'case1 .* SUBSTITUTED$' "$B/subst.log" || fail "case1: cuLaunchKernel was not substituted"
grep -q 'case2 .* DECLINED-REAL-POINTER$' "$B/subst.log" || fail "case2: differing entry point was not declined"
grep -q 'case3 .* PASS-THROUGH$' "$B/subst.log" || fail "case3: unwrapped name was not passed through"
grep -q 'case4 .* NO-ENTRY$' "$B/subst.log" || fail "case4: version without entry point was not NO-ENTRY"
grep -q 'case5 .* SUBSTITUTED-V2$' "$B/subst.log" || fail "case5: v2 entry point of cuGetProcAddress was not substituted"
grep -q 'FG-PROC-ADDRESS-DECLINED: cuLaunchHostFunc' "$B/subst.log" \
    || fail "the decline was not announced by name"

if [[ "$cpu_mode" == 1 ]]; then
    log ""
    log "--- CPU MODE: the arms that need a real context are SKIPPED, by name and reason"
    for why in \
        "3b stream-ordering probe -- needs a CUDA context (cudaCreateContext through the shim)" \
        "4 torch CUDA matmul -- needs a GPU" \
        "5/5b 2-rank NCCL arm on real kernels and on vdev -- need a GPU" \
        "5c the two-heap probe's foreign-destination case -- needs a real device allocation" \
        "5d wire-corruption control -- needs the 5b arm's run" \
        "5e/5f torch.distributed at 2 and 8 ranks -- need a GPU"; do
        log "SKIP: $why (CUDA_VISIBLE_DEVICES is empty; the queued record run asserts it)"
    done
    log "--- CPU-mode recogniser replay: the S1 arms that do not need a device"
    TMPDIR="${TMPDIR:-/var/tmp}" python3 -m pytest tests/test_ntf6_kernel_exec.py -q -p no:cacheprovider \
        || fail "the S1 recogniser arms fail CPU-side"
    log "CPU MODE RESULT: PASS -- build, driver identity, the substitution gate and the S1 arms"
    log "ran and asserted; the record (metrics.json/output.log) was NOT written"
    exit 0
fi
# ------------------------------------------ 3b. stream-ordering model semantics ----
# docs/interposer-semantics.md claims the intercepted launch is STREAM-ordered,
# not device-flushed, and that its wait is bounded and announced. Both claims are
# measurable, so both are measured here; a semantics document with no control is
# a wish.
log ""
log "--- 3b. stream ordering vs a device-wide flush, and the bounded wait"
cc -O2 -Wall -Wextra -o "$B/stream_order_probe" "$EXP/stream_order_probe.c" -ldl \
    || fail "build stream_order_probe"
"$B/stream_order_probe" "$root/libfakegpu.so" > "$B/stream_order.log" 2>&1 \
    || fail "stream_order_probe (see $B/stream_order.log)"
grep -E '^phase' "$B/stream_order.log" | sed 's/^/stream | /'
grep -q 'phaseA .*rank=7 (want rank=7)' "$B/stream_order.log" \
    || fail "phaseA: a same-stream copy was not visible to the launch"
grep -q 'phaseB .*rank=5 .*(want rank=5)' "$B/stream_order.log" \
    || fail "phaseB: a DIFFERENT stream saw pending work (global flush, not stream ordering)"
grep -q 'phaseC .*rank=7 (want rank=7)' "$B/stream_order.log" \
    || fail "phaseC: the stream's own copy never became visible"
grep -q 'phaseD .*WARNED' "$B/stream_order.log" \
    || fail "phaseD: a launch blocked 7 s on its stream produced no warning"
grep -q 'the INTERPOSER (not NCCL)' "$B/stream_order.log" \
    || fail "phaseD: the warning does not say the INTERPOSER is waiting"
grep -q '^RESULT: PASS' "$B/stream_order.log" || fail "stream_order_probe did not PASS"
stream_result=$(sed -n 's/^RESULT: \(.*\)$/\1/p' "$B/stream_order.log" | head -1)
[[ -n "$stream_result" ]] || fail "stream_order_probe printed no RESULT line to parse"
log "ASSERT ok: stream-scoped reads (not a device flush) and a bounded, attributed wait"

# ----------------------------------------------- 4. real torch matmul control ----
log ""
log "--- 4. real torch CUDA matmul, real driver vs shim"
python3 -c "import torch" >/dev/null 2>&1 || fail "torch not importable; the real-consumer control cannot run"
timeout 600 python3 "$EXP/matmul_control.py" > "$B/matmul_real.log" 2>&1 || fail "matmul control (real driver)"
timeout 600 env LD_LIBRARY_PATH="$SHADOW" python3 "$EXP/matmul_control.py" > "$B/matmul_shim.log" 2>&1 \
    || fail "matmul control (shim)"
real_sum=$(sed -n 's/^b_sum \([^ ]*\) .*/\1/p' "$B/matmul_real.log" | head -1)
shim_sum=$(sed -n 's/^b_sum \([^ ]*\) .*/\1/p' "$B/matmul_shim.log" | head -1)
real_eq=$(sed -n 's/^b_sum [^ ]* b_max [^ ]* equal_cpu \([^ ]*\)$/\1/p' "$B/matmul_real.log" | head -1)
shim_eq=$(sed -n 's/^b_sum [^ ]* b_max [^ ]* equal_cpu \([^ ]*\)$/\1/p' "$B/matmul_shim.log" | head -1)
grep '^torch\|^device\|^b_sum\|^RESULT' "$B/matmul_real.log" | sed 's/^/real | /'
grep '^torch\|^device\|^b_sum\|^RESULT' "$B/matmul_shim.log" | sed 's/^/shim | /'
grep -E 'FG-LAUNCH-CENSUS|FG-PROC-ADDRESS-CENSUS: total' "$B/matmul_shim.log" | sed 's/^/shim | /'
grep -q '^RESULT: PASS$' "$B/matmul_real.log" || fail "matmul control (real driver) did not PASS"
grep -q '^RESULT: PASS$' "$B/matmul_shim.log" || fail "matmul control (shim) did not PASS"
[[ -n "$real_sum" && "$real_sum" == "$shim_sum" && "$real_eq" == "True" && "$shim_eq" == "True" ]] \
    || fail "matmul numbers moved through the shim (real=$real_sum shim=$shim_sum)"
shim_forwarded=$(sed -n 's/.*FG-LAUNCH-CENSUS: .*forwarded=\([0-9]*\).*/\1/p' "$B/matmul_shim.log" | head -1)
shim_subst=$(grep -c 'FG-PROC-ADDRESS-SUBSTITUTED' "$B/matmul_shim.log" || true)
log "shim launches forwarded=$shim_forwarded (launch-name substitutions=$shim_subst)"
[[ -n "$shim_forwarded" && "$shim_forwarded" -gt 0 ]] || fail "the shim forwarded no torch launch"
log "ASSERT ok: identical matmul through the shim, launches actually forwarded"

# --------------------------------------------- 5. 2-rank NCCL kernel enumeration ----
log ""
log "--- 5. 2-rank NCCL arm: the launch path becomes visible"
FGCUDA_LAUNCH_STATUS=1 ARM_N=1 ARM_INNER=1 timeout 900 bash "$EXP/run_arm2.sh" > "$B/arm.log" 2>&1 || true   # the ARM is EXPECTED red
run_dir=$(sed -n 's/^--- run dir //p' "$B/arm.log" | head -1)
[[ -n "$run_dir" && -d "$run_dir" ]] || fail "the arm did not report a run dir"
log "arm run dir: $(tree_tok "$run_dir")"
# NCCL writes its own WARN lines to the same fd the shim writes to, so a shim
# line can be glued onto the tail of an NCCL line mid-write ("... fFG-KERNEL-
# LAUNCH: ..."). Extract the pattern, never anchor to column 0.
launch_line() {
    grep -oa 'FG-KERNEL-LAUNCH: [^ ]* via=[^ ]*' "$1" | head -1 || true
}
k0=$(launch_line "$run_dir/rank0.log" | sed 's/^FG-KERNEL-LAUNCH: //')
k1=$(launch_line "$run_dir/rank1.log" | sed 's/^FG-KERNEL-LAUNCH: //')
for r in 0 1; do
    grep -hoa 'FG-KERNEL-LAUNCH: [^ ]* via=[^ ]*\|FG-LAUNCH-CENSUS: .*\|FG-KERNEL-VARIANT-CENSUS: cu[^ ]*=[0-9]*' \
        "$run_dir/rank$r.log" | sed "s/^/arm rank$r | /"
    grep -hoa 'ARM ok allreduce[^\n]*bad=[0-9]*\|ARM FAILED: [0-9]* failure(s)' \
        "$run_dir/rank$r.log" | sed "s/^/arm rank$r | /"
done
log "rank0 launch: $k0"
log "rank1 launch: $k1"
[[ -n "$k0" && -n "$k1" ]] || fail "no kernel launch was observed on one of the ranks"
case "$k0" in *ncclDevKernel_AllReduce*) : ;; *) fail "rank0 launch is not an NCCL AllReduce kernel: $k0" ;; esac
case "$k1" in *ncclDevKernel_AllReduce*) : ;; *) fail "rank1 launch is not an NCCL AllReduce kernel: $k1" ;; esac
variant=${k0##* via=}
k0_name=${k0% via=*}
k1_name=${k1% via=*}
log "launch variant: $variant"
[[ "$variant" == "cuLaunchKernelEx" ]] || fail "expected the launch via cuLaunchKernelEx, saw $variant"

# PI 2026-12-11T12:13Z: the last sentence the negative needs.  The launch was
# FORWARDED to the real driver (forwarded=1, below); did the kernel then RUN and
# fail on the fake pointers, or run and write somewhere else?  The interposer
# asked the stream and the context after the launch.  Measured on both ranks:
# launch_rc=0 (accepted), stream and context sync = 700 CUDA_ERROR_ILLEGAL_ADDRESS.
# That is 'the kernel ran and died on pointers that are not device memory', not
# 'the conns were never populated'.
status_of() {
    grep -oa 'FG-KERNEL-STATUS: via=[^ ]* .*cuda_last_error=[0-9-]*' "$1" | head -1 || true
}
s0=$(status_of "$run_dir/rank0.log"); s1=$(status_of "$run_dir/rank1.log")
log "kernel status rank0: ${s0:-missing}"
log "kernel status rank1: ${s1:-missing}"
[[ -n "$s0" && -n "$s1" ]] || fail "the launch-status probe printed no FG-KERNEL-STATUS line (did FGCUDA_LAUNCH_STATUS=1 reach the arm?)"
stat_field() { sed -n "s/.* $2=\([0-9-]*\).*/\1/p" <<<"$1" | head -1; }
lrc0=$(stat_field "$s0" launch_rc); lrc1=$(stat_field "$s1" launch_rc)
ssr0=$(stat_field "$s0" stream_sync_rc); ssr1=$(stat_field "$s1" stream_sync_rc)
csr0=$(stat_field "$s0" ctx_sync_rc); csr1=$(stat_field "$s1" ctx_sync_rc)
cle0=$(stat_field "$s0" cuda_last_error); cle1=$(stat_field "$s1" cuda_last_error)
[[ "$lrc0" == "0" && "$lrc1" == "0" ]] \
    || fail "the forwarded launch call itself failed (launch_rc=$lrc0/$lrc1); the kernel never ran, so this is a different finding -- re-read $run_dir"
[[ "$ssr0" == "700" && "$ssr1" == "700" && "$csr0" == "700" && "$csr1" == "700" ]] \
    || fail "the kernel completion status changed (stream_sync=$ssr0/$ssr1 ctx_sync=$csr0/$csr1); expected 700 CUDA_ERROR_ILLEGAL_ADDRESS on both"
grep -qa 'FG-LAUNCH-CENSUS: .*forwarded=1' "$run_dir/rank0.log" \
    || fail "rank0's launch was not forwarded to the real driver (the status probe would be about the wrong path)"
log "THE OLD ARM'S NEGATIVE, COMPLETED: launch accepted (rc=0), FORWARDED to the real driver, then the kernel faulted on fake pointers -- stream and context sync both 700 CUDA_ERROR_ILLEGAL_ADDRESS on both ranks (cuda_last_error=$cle0/$cle1 is the fake runtime's own state, not the driver's)."

# PI 2026-12-11T12:34Z fix (1): driver_htod_copies was a LITERAL 0 in metrics.
# Parse the interposer's own census from each rank, print the line it comes from,
# and assert the value the record states.
h2d_of() { sed -n 's/.*FG-H2D-CENSUS: copies=\([0-9]*\).*/\1/p' "$1" | head -1; }
h2d0=$(h2d_of "$run_dir/rank0.log"); h2d1=$(h2d_of "$run_dir/rank1.log")
for r in 0 1; do
    grep -hoa 'FG-H2D-CENSUS: copies=[0-9]*.*' "$run_dir/rank$r.log" \
        | sed "s/^/arm rank$r | /"
done
[[ -n "$h2d0" && -n "$h2d1" ]] || fail "no FG-H2D-CENSUS line in the forwarder arm's logs; the driver copy census was not measured"
[[ "$h2d0" == "0" && "$h2d1" == "0" ]] \
    || fail "the driver HtoD census is not zero (copies=$h2d0/$h2d1); every copy NCCL issues here is a RUNTIME call, so a driver copy means a change in the arm"
log "ASSERT ok: driver HtoD copies = $h2d0/$h2d1 (parsed from FG-H2D-CENSUS, not written)"
fwd_of() { sed -n 's/.*FG-LAUNCH-CENSUS: .*forwarded=\([0-9]*\).*/\1/p' "$1" | head -1; }
fwd0=$(fwd_of "$run_dir/rank0.log"); fwd1=$(fwd_of "$run_dir/rank1.log")
[[ "$fwd0" == "1" && "$fwd1" == "1" ]] \
    || fail "the launch was not forwarded exactly once per rank (forwarded=$fwd0/$fwd1); the status probe is about the wrong path"
log "ASSERT ok: launch forwarded to the real driver = $fwd0/$fwd1 (parsed from FG-LAUNCH-CENSUS)"

bad0=$(sed -n 's/.*ARM ok allreduce n=[0-9]* value=[^ ]* expected=[^ ]* bad=\([0-9]*\).*/\1/p' "$run_dir/rank0.log" | head -1)
bad1=$(sed -n 's/.*ARM ok allreduce n=[0-9]* value=[^ ]* expected=[^ ]* bad=\([0-9]*\).*/\1/p' "$run_dir/rank1.log" | head -1)
ps0=$(sed -n 's/.*"post_send_calls":\([0-9]*\).*/\1/p' "$run_dir/counters-rank0.json" | head -1)
ps1=$(sed -n 's/.*"post_send_calls":\([0-9]*\).*/\1/p' "$run_dir/counters-rank1.json" | head -1)
bw0=$(sed -n 's/.*"bytes_written":\([0-9]*\).*/\1/p' "$run_dir/counters-rank0.json" | head -1)
bw1=$(sed -n 's/.*"bytes_written":\([0-9]*\).*/\1/p' "$run_dir/counters-rank1.json" | head -1)
log "arm result unchanged: bad=$bad0/$bad1 post_send=$ps0/$ps1 bytes_written=$bw0/$bw1"
[[ "$bad0" == "1048576" && "$bad1" == "1048576" ]] \
    || fail "the arm's failure CHANGED (bad=$bad0/$bad1); S2a was supposed to change no behaviour"
[[ "$ps0" == "0" && "$ps1" == "0" && "$bw0" == "0" && "$bw1" == "0" ]] \
    || fail "the wire carried bytes already (post_send=$ps0/$ps1 bytes_written=$bw0/$bw1); the S2 control is invalid"
grep -q 'ARM FAIL' "$run_dir/rank0.log" || fail "rank0 did not report the expected failure"
log "ASSERT ok: the launch is enumerated and the arm's failure is unchanged"

# ------------------------------------------- 5b. 2-rank arm on the vdev stack ----
# PI ruling 2026-12-11T11:33Z: stop decoding NCCL internals; present two aliased
# B300s and let NCCL's OWN kernel publish its connFifo on a real device.  This
# section is the measurement that ruling asked for: launch census ->
# post_send/bytes_written -> bad=.
log ""
log "--- 5b. 2-rank arm on vdev (real kernels, our wire)"
# ARM_TRACE=1 makes the shim print one `post_send ... opcode=L len=N` and one
# `deliver_inbound ... nbytes=N` line per WR, so the 16 MB counter below is
# DECOMPOSED from this run's own bytes instead of explained from memory.
ARM_TRACE=1 ARM_N=20 ARM_SHADOW=vdev timeout 900 bash "$EXP/run_arm2.sh" > "$B/arm_vdev.log" 2>&1 || true
# With ARM_N=20 the OUTER gpu_arm.sh prints its own (empty) run dir first; the
# per-rank logs live in run 1's dir, which is cat'd last under "full output of run 1".
vdev_run=$(sed -n 's/^--- run dir //p' "$B/arm_vdev.log" | tail -1)
[[ -n "$vdev_run" && -d "$vdev_run" ]] || fail "the vdev arm did not report a run dir"
log "vdev run dir: $(tree_tok "$vdev_run")"
# PI 2026-12-11T12:34Z fix (3): PARSE the transport, do not assert it by substring.
# Each transport line is `Channel NN/0 : ... via <transport>`; count them, require
# every one to be NET/IB, and require ZERO P2P/SHM/IPC.  The two ranks have 8
# channel lines total (4 each); the count goes into metrics.
vdev_chan=""; vdev_net=""; vdev_other=""
for r in 0 1; do
    f="$vdev_run/rank$r.log"
    c=$(grep -a 'Channel [0-9]*/0 : .* via ' "$f" | wc -l || true)
    n=$(grep -a 'Channel [0-9]*/0 : .* via NET/IB' "$f" | wc -l || true)
    o=$(grep -a 'Channel [0-9]*/0 : .* via ' "$f" | grep -av 'via NET/IB' | wc -l || true)
    vdev_chan+="${vdev_chan:+,}$c"; vdev_net+="${vdev_net:+,}$n"
    vdev_other+="${vdev_other:+,}$o"
    log "vdev rank$r transport: $c channel line(s), $n via NET/IB, $o via another transport"
    [[ "$n" == "$c" ]] || fail "rank$r has a channel line NOT via NET/IB (net=$n of $c); see $f"
    [[ "$o" == "0" ]] || fail "rank$r used a non-IB transport ($o lines); see $f"
    grep -q "ARM OK rank=$r" "$f" || fail "rank$r did not reach ARM OK under vdev"
done
[[ "$(( ${vdev_chan%%,*} + ${vdev_chan##*,} ))" == "8" ]] \
    || fail "the vdev arm printed ${vdev_chan} channel lines, not 8 (2 ranks x 4)"
log "ASSERT ok: all ${vdev_chan} channel lines (rank0,rank1) are NET/IB; P2P/SHM/IPC count = ${vdev_other}"
grep -h -oa 'Channel [0-9]*/0 : .* via [^ ]*' "$vdev_run/rank0.log" "$vdev_run/rank1.log" \
    | sed 's/^/vdev | /' || true

# PI 2026-12-11T12:34Z fix (4): the wrapper used to force ARM_N=1/ARM_INNER=1,
# skipping the committed arm's own N=20 determinism loop.  Restored for this arm
# (ARM_N=20 above; ARM_INNER is left unset so the loop runs).  The controls in
# 5d stay single-iteration BY DESIGN: the flip counter proves the knob fired,
# and 20 repeats would only multiply the already-exact bad counts.
grep -qa '^N=20 exit-code distribution: rc=0 0/20;' "$B/arm_vdev.log" \
    || fail "the arm did not report the expected 20-run exit distribution (see $B/arm_vdev.log)"
grep -qa '^N=20 determinism: distinct signatures.* = 1' "$B/arm_vdev.log" \
    || fail "the arm's 20 runs were not one signature (see $B/arm_vdev.log)"
log "ASSERT ok: determinism -- N=20 runs, rc=0 0/20 (the one known assertion), 1 distinct signature"
vb0=$(sed -n 's/.*ARM ok allreduce n=[0-9]* value=[^ ]* expected=[^ ]* bad=\([0-9]*\).*/\1/p' "$vdev_run/rank0.log" | head -1)
vb1=$(sed -n 's/.*ARM ok allreduce n=[0-9]* value=[^ ]* expected=[^ ]* bad=\([0-9]*\).*/\1/p' "$vdev_run/rank1.log" | head -1)
vps0=$(sed -n 's/.*"post_send_calls":\([0-9]*\).*/\1/p' "$vdev_run/counters-rank0.json" | head -1)
vps1=$(sed -n 's/.*"post_send_calls":\([0-9]*\).*/\1/p' "$vdev_run/counters-rank1.json" | head -1)
vbw0=$(sed -n 's/.*"bytes_written":\([0-9]*\).*/\1/p' "$vdev_run/counters-rank0.json" | head -1)
vbw1=$(sed -n 's/.*"bytes_written":\([0-9]*\).*/\1/p' "$vdev_run/counters-rank1.json" | head -1)
vbs0=$(sed -n 's/.*"bytes_sent":\([0-9]*\).*/\1/p' "$vdev_run/counters-rank0.json" | head -1)
vbs1=$(sed -n 's/.*"bytes_sent":\([0-9]*\).*/\1/p' "$vdev_run/counters-rank1.json" | head -1)
vbr0=$(sed -n 's/.*"bytes_received":\([0-9]*\).*/\1/p' "$vdev_run/counters-rank0.json" | head -1)
vbr1=$(sed -n 's/.*"bytes_received":\([0-9]*\).*/\1/p' "$vdev_run/counters-rank1.json" | head -1)
vfl0=$(sed -n 's/.*"corruption_flips":\([0-9]*\).*/\1/p' "$vdev_run/counters-rank0.json" | head -1)
vfl1=$(sed -n 's/.*"corruption_flips":\([0-9]*\).*/\1/p' "$vdev_run/counters-rank1.json" | head -1)
log "vdev arm: bad=$vb0/$vb1 post_send=$vps0/$vps1 bytes_written=$vbw0/$vbw1"
log "vdev arm: bytes_sent=$vbs0/$vbs1 bytes_received=$vbr0/$vbr1 corruption_flips=$vfl0/$vfl1"
# The go/no-go the epic names: the proxy must POST on our QPs, and bytes must move.
[[ -n "$vps0" && "$vps0" -gt 0 && -n "$vps1" && "$vps1" -gt 0 ]] \
    || fail "the wire is still empty under vdev (post_send=$vps0/$vps1)"
[[ -n "$vbw0" && "$vbw0" -gt 0 && -n "$vbw1" && "$vbw1" -gt 0 ]] \
    || fail "no bytes were written to our QPs under vdev (bytes_written=$vbw0/$vbw1)"
[[ "$vb0" == "0" && "$vb1" == "0" ]] \
    || fail "the collective is not numerically correct under vdev (bad=$vb0/$vb1)"
[[ "$vfl0" == "0" && "$vfl1" == "0" ]] \
    || fail "the clean run flipped bytes (corruption_flips=$vfl0/$vfl1); the control run is contaminated"
log "ASSERT ok: post_send>0 and bytes_written>0 on both ranks, and bad=0 (S2 + S3)"

# ---- byte accounting: DERIVE bytes_written from the WR census of this run ----
# One RDMA WRITE per line in the trace.  opcode=0 is IBV_WR_RDMA_WRITE, opcode=1
# is RDMA_WRITE_WITH_IMM.  The arm issues TWO ncclAllReduce calls (warmup +
# measured), n=1<<20 float32 = 4 MiB each.
count_len() { grep -oa "post_send qpn=[^ ]* opcode=$2 len=$3" "$1" | wc -l; }
for r in 0 1; do
    d=$(count_len "$vdev_run/rank$r.log" 0 524288)
    c=$(count_len "$vdev_run/rank$r.log" 0 64)
    i=$(count_len "$vdev_run/rank$r.log" 1 0)
    log "rank$r WR census: ${d}x524288(opcode0) ${c}x64(opcode0) ${i}x0(opcode1)"
    [[ "$d" == "16" && "$c" == "16" && "$i" == "16" ]] \
        || fail "rank$r WR census changed (${d}x524288 ${c}x64 ${i}x0); re-derive the accounting"
done
for r in 0 1; do
    eval "bs=\$vbs$r br=\$vbr$r bw=\$vbw$r"
    [[ "$bw" == "$((bs + br))" ]] \
        || fail "rank$r: bytes_written=$bw is not bytes_sent=$bs + bytes_received=$br"
    [[ "$bs" == "$br" ]] || fail "rank$r: sent=$bs != received=$br on a symmetric 2-rank ring"
    # 16 x 512 KiB + 16 x 64 B = 8389632 per direction.  16 x 512 KiB = 8 MiB =
    # 2 allreduces x 4 MiB (the ring sends 1x payload per rank per allreduce);
    # the 16 x 64 B are the protocol's control writes.
    [[ "$bs" == "$((16*524288 + 16*64))" ]] \
        || fail "rank$r: bytes_sent=$bs does not match 16x524288 + 16x64"
done
log "BYTE ACCOUNTING: n = 1048576 FLOATS = 4 MiB PER ALLREDUCE (the earlier '1 MiB' label was wrong);"
log "  the arm issues 2 allreduces, so payload = 2 x 4 MiB = 8 MiB = 16 x 512 KiB data WRs;"
log "  48 WRs/rank = 16 x 512 KiB data + 16 x 64 B flags + 16 zero-length WRITE_WITH_IMM;"
log "  sent per rank = 16*524288 + 16*64 = 8389632; bytes_written = sent + received = 2 x 8389632 = 16779264 = 16 MiB + 2 KiB."
log "ASSERT ok: bytes_written is derived, not asserted: sent+received=sum, and the WR census matches"
# The arm's own summary counts one failure per rank that exited nonzero.  Under
# vdev both ranks succeed, so the ONLY assertion that may fail is the rc-file
# race in the committed 7q3w.3 arm (its subshell always writes rank1.rc, whose
# content says rc=0, so '[[ ! -e rank1.rc ]]' can only pass by losing the write).
# PI 2026-12-11T12:34Z fix (4): EXACT NAME, not substring.  The committed arm's
# one known failure is 'rank1 exited 0' (its subshell always writes rank1.rc, so
# '[[ ! -e rank1.rc ]]' can only pass by losing the write).  With N=20 the
# distinct failing assertions are deduped over all runs; a NEW failure name in
# that set fails here instead of hiding inside a wildcard.
vfail_distinct=$(grep -a '^run [0-9]*: ASSERT FAIL:' "$B/arm_vdev.log" \
    | sed 's/.*ASSERT FAIL: //' | sort -u | paste -sd';' -)
vfail_runs=$(grep -ac '^run [0-9]*: ASSERT FAIL:' "$B/arm_vdev.log" || true)
log "vdev arm assertion failures: ${vfail_runs:-0} failing run(s), distinct=${vfail_distinct:-none}"
[[ "$vfail_distinct" == "rank1 exited 0" ]] \
    || fail "the vdev arm's failing-assertion set is not exactly the known rc-file race: '$vfail_distinct'"
[[ "$vfail_runs" == "20" ]] \
    || fail "expected the known assertion in all 20 runs, saw ${vfail_runs:-0}"
# 'Rank did not exit' must not be confused with 'rank failed': both ranks print
# their own exit line and both are rc=0.
for r in 0 1; do
    rc=$(cat "$vdev_run/rank$r.rc" 2>/dev/null || echo 'absent')
    log "rank$r rc file: $rc"
done

# --------------------------------- 5c. the arm's TWO HEAPS (runtime copy probe) ----
# PI 2026-12-11T11:50Z: the driver-side HtoD census (copies=0) must not be read as
# "NCCL did not try".  NCCL dlopens "libcudart.so.13" BY NAME, so on the forwarder
# arm its runtime calls land in the FAKE runtime, not the driver.  This section
# measures both halves: the runtime path itself (census inside src/fakegpu_cuda.c)
# and what that runtime does when handed a destination outside its own pool.
log ""
log "--- 5c. two heaps: the runtime copy path, and what it does with a foreign destination"
TMPDIR="$(python3 "$root/scripts/gate_tmpdir.py")" timeout 300 \
    python3 "$EXP/two_heap_probe.py" > "$B/two_heap.log" 2>&1 || true
grep -a 'FG-TWO-HEAP' "$B/two_heap.log" | sed 's/^/two-heap | /'
rt_copies=$(sed -n 's/.*FG-RT-COPY: \([a-zA-Z]*\).*/\1/p' "$run_dir/rank0.log" | wc -l)
log "runtime copies observed in the forwarder arm (rank0): $rt_copies"
# Both heaps in one sentence, from the measurements themselves:
grep -oa 'FG-RT-COPY: [^[]*' "$run_dir/rank0.log" | sed 's/^/arm | /' | head -4
a_verdict=$(sed -n 's/^FG-TWO-HEAP A VERDICT: //p' "$B/two_heap.log" | head -1)
b_verdict=$(sed -n 's/^FG-TWO-HEAP B VERDICT: //p' "$B/two_heap.log" | head -1)
log "two-heap: fake-pool copy -> ${a_verdict:-missing}; foreign (real device) copy -> ${b_verdict:-missing}"
[[ "$a_verdict" == "COPIED-CORRECTLY" ]] \
    || fail "the runtime no longer copies into its OWN pool correctly (verdict=$a_verdict)"
[[ -n "$b_verdict" ]] || fail "the foreign-destination copy produced no verdict (crashed outside the probe?)"
# Three outcomes are honest; the fourth is the defect.  A known defect is ASSERTED
# BY NAME (so it cannot quietly become something else) but it must not turn the
# run red: the experiment's own measurements are unaffected by it, and the next
# person needs to see it named, not see a red suite they will learn to ignore.
# Three outcomes are possible.  REFUSED is the LANDED gpu-sim-9hvm behaviour and
# may be claimed only when that fix is in this tip's history (the PI's guard: a
# record must not claim behaviour its tip does not have).  COPIED-CORRECTLY is
# honest too.  A fault after 9hvm landed is a REGRESSION, not a known defect: it
# fails the run by name instead of being recorded as acceptable.
guard_sha=""
case "$b_verdict" in
    REFUSED)
        if git -C "$root" merge-base --is-ancestor 93df3acc HEAD; then
            guard_sha=93df3acc
            log "ASSERT ok: the fake runtime REFUSES a foreign destination (REFUSED), and the landed gpu-sim-9hvm fix $guard_sha is an ancestor of code_sha $code_sha -- the claim and the tip agree"
        else
            fail "two-heap verdict is REFUSED but the landed gpu-sim-9hvm fix 93df3acc is NOT an ancestor of code_sha $code_sha; a record must not claim behaviour its tip does not have"
        fi ;;
    COPIED-CORRECTLY)
        log "ASSERT ok: the fake runtime handles a foreign destination honestly ($b_verdict)" ;;
    FAULTED-SIGNAL=*|EXITED-*)
        fail "two-heap: the fake runtime still faults on a foreign destination ($b_verdict) although gpu-sim-9hvm (93df3acc) is an ancestor: the guard regressed, so this record cannot claim REFUSED" ;;
    *)
        fail "unexpected two-heap verdict '$b_verdict' (neither honest nor a regression); re-read the probe output at $B/two_heap.log" ;;
esac

# ------------------------- 5d. THE CONTROL THAT BITES: corrupt the ring staging ----
# PI 2026-12-11T12:09Z(b): "corrupt ONE byte in the ring staging between ranks
# and show bad>0 ... if a single flipped byte in our ring does not move the
# numerics, then either the bytes did not come through the ring or the
# comparison is too loose."
#
# The shim's FAKEIB_CORRUPT_DATA knob flips one byte of every >=4096-byte DATA
# record inside ring_put (the record is still staged, counted, delivered and
# consumed exactly as before; only one payload byte differs).  Two one-sided
# arms, because the ring is bidirectional and a control must show EACH
# direction is load-bearing:
#   A. corrupt rank1's sends -> rank0's result must move (rank1's own retained
#      chunks also move, so both are expected > 0 -- measured 8 and 4);
#   B. corrupt rank0's sends -> rank1's result must move, rank0's must NOT
#      (rank0 does not consume its own sends) -- the direction control.
# The corruption_flips counter is asserted, so a silent no-op cannot pass as
# "the numerics did not move".
log ""
log "--- 5d. wire load-bearing: one flipped byte per data record, each direction"
corrupt_run() {  # corrupt_run <tag> <rank-to-corrupt>
    local tag=$1 cr=$2 d
    FAKEIB_CORRUPT_DATA=1 FAKEIB_CORRUPT_RANK=$cr \
        ARM_SHADOW=vdev ARM_N=1 ARM_INNER=1 timeout 600 \
        bash "$EXP/run_arm2.sh" > "$B/arm_corrupt_$tag.log" 2>&1 || true
    d=$(sed -n 's/^--- run dir //p' "$B/arm_corrupt_$tag.log" | head -1)
    [[ -n "$d" && -d "$d" ]] || fail "corrupt-$tag: no run dir (see $B/arm_corrupt_$tag.log)"
    printf '%s\n' "$d" > "$B/arm_corrupt_$tag.rundir"
}
corrupt_bad() { sed -n 's/.*ARM ok allreduce n=[0-9]* value=[^ ]* expected=[^ ]* bad=\([0-9]*\).*/\1/p' "$1/rank$2.log" | head -1; }
corrupt_flips() { sed -n 's/.*"corruption_flips":\([0-9]*\).*/\1/p' "$1/counters-rank$2.json" | head -1; }
corrupt_sent() { sed -n 's/.*"bytes_sent":\([0-9]*\).*/\1/p' "$1/counters-rank$2.json" | head -1; }

corrupt_run r1sends 1
d=$(cat "$B/arm_corrupt_r1sends.rundir")
cr1_b0=$(corrupt_bad "$d" 0); cr1_b1=$(corrupt_bad "$d" 1)
cr1_f0=$(corrupt_flips "$d" 0); cr1_f1=$(corrupt_flips "$d" 1)
cr1_s0=$(corrupt_sent "$d" 0); cr1_s1=$(corrupt_sent "$d" 1)
log "corrupt rank1 sends: bad=$cr1_b0/$cr1_b1 flips=$cr1_f0/$cr1_f1 bytes_sent=$cr1_s0/$cr1_s1"
[[ "$cr1_f0" == "0" && "$cr1_f1" == "16" ]] \
    || fail "corrupt-rank1 arm: flips=$cr1_f0/$cr1_f1 (want 0/16); the control did not run where it claims"
[[ "$cr1_s0" -gt 0 && "$cr1_s1" -gt 0 ]] || fail "corrupt-rank1 arm: no bytes on the wire"
[[ -n "$cr1_b0" && "$cr1_b0" -gt 0 && -n "$cr1_b1" && "$cr1_b1" -gt 0 ]] \
    || fail "corrupting rank1's ring data did not move the numerics on both ranks (bad=$cr1_b0/$cr1_b1)"
log "ASSERT ok: rank1's flipped bytes reach the result (bad=$cr1_b0/$cr1_b1)"

corrupt_run r0sends 0
d=$(cat "$B/arm_corrupt_r0sends.rundir")
cr0_b0=$(corrupt_bad "$d" 0); cr0_b1=$(corrupt_bad "$d" 1)
cr0_f0=$(corrupt_flips "$d" 0); cr0_f1=$(corrupt_flips "$d" 1)
log "corrupt rank0 sends: bad=$cr0_b0/$cr0_b1 flips=$cr0_f0/$cr0_f1"
[[ "$cr0_f0" == "16" && "$cr0_f1" == "0" ]] \
    || fail "corrupt-rank0 arm: flips=$cr0_f0/$cr0_f1 (want 16/0)"
[[ "$cr0_b0" == "0" ]] \
    || fail "corrupt-rank0 arm: rank0's result moved on its OWN sends (bad=$cr0_b0); the arm is not measuring what it claims"
[[ -n "$cr0_b1" && "$cr0_b1" -gt 0 ]] \
    || fail "corrupting rank0's ring data did not move rank1's numerics (bad=$cr0_b1)"
log "ASSERT ok: rank0's flipped bytes reach rank1 and not rank0 -- the ring direction is load-bearing"

# ------------------------------- 5e. torch.distributed, the epic's literal clause ----
# PI 2026-12-11T12:09Z(c): 7q3w says "a real all-reduce through
# torch.distributed produces numerically correct results on modelled GPUs".
# This runs torch's own process group (NCCL backend, not a direct ncclAllReduce
# call), 2 ranks, 4 MiB, exact bad=0 on BOTH ranks, and asserts the same verbs
# shim counters are non-zero -- so the numerics came through our wire, not a
# local/SHM shortcut (the arm also asserts no P2P channel).
log ""
log "--- 5e. torch.distributed NCCL all-reduce: the epic's literal clause"
torch_log="$B/arm_torch.log"
timeout 900 bash "$EXP/run_torch_arm.sh" > "$torch_log" 2>&1 || true
grep -a '^TORCH-ARM\|^rank[01] | TORCH-ARM\|^rank[01] counters\|^run dir' "$torch_log" \
    | scrub \
    | sed 's/^/torch | /' || true
torch_run=$(sed -n 's/^run dir: //p' "$torch_log" | tail -1)
[[ -n "$torch_run" && -d "$torch_run" ]] || fail "the torch arm did not report a run dir (see $torch_log)"
grep -q '^TORCH-ARM RESULT: PASS' "$torch_log" \
    || fail "the torch.distributed arm did not PASS (see $torch_log)"
tb0=$(sed -n 's/.*TORCH-ARM ok rank=0 .* bad=\([0-9]*\) .*/\1/p' "$torch_run/rank0.log" | head -1)
tb1=$(sed -n 's/.*TORCH-ARM ok rank=1 .* bad=\([0-9]*\) .*/\1/p' "$torch_run/rank1.log" | head -1)
tps0=$(sed -n 's/.*"post_send_calls":\([0-9]*\).*/\1/p' "$torch_run/counters-rank0.json" | head -1)
tps1=$(sed -n 's/.*"post_send_calls":\([0-9]*\).*/\1/p' "$torch_run/counters-rank1.json" | head -1)
tbw0=$(sed -n 's/.*"bytes_written":\([0-9]*\).*/\1/p' "$torch_run/counters-rank0.json" | head -1)
tbw1=$(sed -n 's/.*"bytes_written":\([0-9]*\).*/\1/p' "$torch_run/counters-rank1.json" | head -1)
tbs0=$(sed -n 's/.*"bytes_sent":\([0-9]*\).*/\1/p' "$torch_run/counters-rank0.json" | head -1)
tbs1=$(sed -n 's/.*"bytes_sent":\([0-9]*\).*/\1/p' "$torch_run/counters-rank1.json" | head -1)
tdev=$(sed -n 's/^TORCH-ARM identity rank=0 devices=\([0-9]*\) name=\(.*\) nccl_build=\([^ ]*\) nccl_loaded=\(.*\)$/\1/p' "$torch_run/rank0.log" | head -1)
tname=$(sed -n 's/^TORCH-ARM identity rank=0 devices=[0-9]* name=\(.*\) nccl_build=[^ ]* nccl_loaded=.*$/\1/p' "$torch_run/rank0.log" | head -1)
tnb=$(sed -n 's/^TORCH-ARM identity rank=0 .* nccl_build=\([^ ]*\) nccl_loaded=.*$/\1/p' "$torch_run/rank0.log" | head -1)
tnl=$(sed -n 's/^TORCH-ARM identity rank=0 .* nccl_loaded=\(.*\)$/\1/p' "$torch_run/rank0.log" | head -1)
log "torch arm: bad=$tb0/$tb1 post_send=$tps0/$tps1 bytes_written=$tbw0/$tbw1 bytes_sent=$tbs0/$tbs1"
log "torch arm: devices=$tdev name=$tname nccl_build=$tnb nccl_loaded=$tnl"
[[ "$tb0" == "0" && "$tb1" == "0" ]] \
    || fail "torch.distributed all-reduce is not exact (bad=$tb0/$tb1)"
[[ "$tps0" -gt 0 && "$tps1" -gt 0 ]] \
    || fail "torch.distributed posted nothing on our QPs (post_send=$tps0/$tps1)"
[[ "$tbw0" -gt 0 && "$tbw1" -gt 0 ]] \
    || fail "torch.distributed moved no bytes on our wire (bytes_written=$tbw0/$tbw1)"
[[ "$tbs0" == "4194816" && "$tbs1" == "4194816" ]] \
    || fail "torch bytes_sent=$tbs0/$tbs1, expected 8x524288 + 8x64 = 4194816 (one allreduce)"
[[ "$tdev" == "2" && "$tname" == "NVIDIA B300" ]] \
    || fail "torch saw devices=$tdev name=$tname, not the modelled 2xB300"
log "ASSERT ok: torch.distributed NCCL all-reduce is exact on 2 modelled B300s, over our wire"

# ------------------------------- 5f. S4: the same clause at 8 ranks ----
# The bead's acceptance names 2 AND 8 ranks.  Same launcher, WORLD=8, spec
# b300_1x8.json (derived from WORLD, not a literal); the expected value is
# sum(1..8)=36.0, also derived.  The ring's traffic is 2(n-1)/n x payload per
# rank = 7 MiB = 14 x 512 KiB, plus 56 x 64 B control writes, so the counters
# are asserted against that arithmetic on every rank, not just >0.
log ""
log "--- 5f. S4: torch.distributed NCCL all-reduce at 8 ranks"
t8_log="$B/arm_torch_w8.log"
# PI 2026-12-11T12:22Z: BOUND it and RECORD headroom next to the counters.
# nproc=2 on this box; 8 ranks x one CUDA context each on one GPU is a CPU and
# memory question, so the artifact gets the numbers the next arm inherits.
s4_nproc=$(nproc)
s4_load_before=$(cut -d' ' -f1-3 /proc/loadavg)
s4_memavail_before=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
s4_start=$SECONDS
TORCH_ARM_WORLD=8 timeout 1200 bash "$EXP/run_torch_arm.sh" > "$t8_log" 2>&1 || true
s4_wall=$((SECONDS - s4_start))
s4_load_after=$(cut -d' ' -f1-3 /proc/loadavg)
log "S4 headroom: nproc/load/MemAvailable/wall are HOST observations and are deliberately not part of the committed record (a record is a function of the code, not the environment); the numbers for this run are in its bd comment. timeout=1200s is declared here because it is a bound, not a measurement."
grep -a '^TORCH-ARM\|^rank[0-7] | TORCH-ARM\|^rank[0-7] counters\|^run dir' "$t8_log" \
    | scrub \
    | sed 's/^/torch8 | /' || true
t8_run=$(sed -n 's/^run dir: //p' "$t8_log" | tail -1)
[[ -n "$t8_run" && -d "$t8_run" ]] || fail "the 8-rank torch arm did not report a run dir (see $t8_log)"
grep -q '^TORCH-ARM RESULT: PASS (torch.distributed NCCL all-reduce, 8 ranks' "$t8_log" \
    || fail "the 8-rank torch.distributed arm did not PASS (see $t8_log)"
t8_bads=""; t8_ps=""; t8_bs=""; t8_bw=""; t8_rss=""
t8_chan=""; t8_net=""; t8_other=""
for r in $(seq 0 7); do
    L="$t8_run/rank$r.log"
    b=$(sed -n 's/.*TORCH-ARM ok rank=[0-9]* .* bad=\([0-9]*\) .*/\1/p' "$L" | head -1)
    ps=$(sed -n 's/.*"post_send_calls":\([0-9]*\).*/\1/p' "$t8_run/counters-rank$r.json" 2>/dev/null | head -1 || true)
    bs=$(sed -n 's/.*"bytes_sent":\([0-9]*\).*/\1/p' "$t8_run/counters-rank$r.json" 2>/dev/null | head -1 || true)
    bw=$(sed -n 's/.*"bytes_written":\([0-9]*\).*/\1/p' "$t8_run/counters-rank$r.json" 2>/dev/null | head -1 || true)
    [[ "$b" == "0" ]] || fail "8-rank torch: rank$r bad=$b (want 0)"
    grep -q '^TORCH-ARM ok rank='"$r"' .* value=36.0 ' "$L" || fail "8-rank torch: rank$r value is not 36.0"
    c=$(grep -a 'Channel [0-9]*/0 : .* via ' "$L" | wc -l || true)
    n=$(grep -a 'Channel [0-9]*/0 : .* via NET/IB' "$L" | wc -l || true)
    o=$(grep -a 'Channel [0-9]*/0 : .* via ' "$L" | grep -av 'via NET/IB' | wc -l || true)
    [[ "$n" == "$c" ]] || fail "8-rank torch: rank$r has $n NET/IB of $c channel lines"
    [[ "$o" == "0" ]] || fail "8-rank torch: rank$r used a non-IB transport ($o lines)"
    t8_chan+="${t8_chan:+,}$c"; t8_net+="${t8_net:+,}$n"; t8_other+="${t8_other:+,}$o"
    rss=$(sed -n 's/.*TORCH-ARM rss rank=[0-9]* maxrss_kb=\([0-9]*\).*/\1/p' "$L" | head -1)
    [[ -n "$rss" ]] || fail "8-rank torch: rank$r printed no maxrss line"
    t8_rss+="${t8_rss:+,}$rss"
    [[ "$ps" == "168" ]] || fail "8-rank torch: rank$r post_send=$ps, expected 168"
    [[ "$bs" == "7343616" ]] || fail "8-rank torch: rank$r bytes_sent=$bs, expected 14x524288 + 56x64 = 7343616"
    [[ "$bw" == "14687232" ]] || fail "8-rank torch: rank$r bytes_written=$bw, expected 2 x 7343616"
    t8_bads+="${t8_bads:+,}$b"; t8_ps+="${t8_ps:+,}$ps"
    t8_bs+="${t8_bs:+,}$bs"; t8_bw+="${t8_bw:+,}$bw"
done
t8_rss_max=$(printf '%s\n' "$t8_rss" | tr ',' '\n' | sort -n | tail -1)
log "torch 8 ranks transport: channel_lines=[$t8_chan] netib=[$t8_net] other=[$t8_other]"
log "torch 8 ranks RSS: per-rank maxrss was printed and asserted present above; the values are host observations and are not part of the committed record"
for r in $(seq 0 7); do
    grep -h -oa 'Channel [0-9]*/0 : .* via [^ ]*' "$t8_run/rank$r.log" \
        | sed "s/^/torch8 rank$r | /" || true
done
t8_dev=$(sed -n 's/^TORCH-ARM identity rank=0 devices=\([0-9]*\) name=\(.*\) nccl_build=\([^ ]*\) nccl_loaded=\(.*\)$/\1/p' "$t8_run/rank0.log" | head -1)
t8_name=$(sed -n 's/^TORCH-ARM identity rank=0 devices=[0-9]* name=\(.*\) nccl_build=[^ ]* nccl_loaded=.*$/\1/p' "$t8_run/rank0.log" | head -1)
t8_nb=$(sed -n 's/^TORCH-ARM identity rank=0 .* nccl_build=\([^ ]*\) nccl_loaded=.*$/\1/p' "$t8_run/rank0.log" | head -1)
t8_nl=$(sed -n 's/^TORCH-ARM identity rank=0 .* nccl_loaded=\(.*\)$/\1/p' "$t8_run/rank0.log" | head -1)
[[ "$t8_dev" == "8" && "$t8_name" == "NVIDIA B300" ]] \
    || fail "8-rank torch saw devices=$t8_dev name=$t8_name, not the modelled 8xB300"
log "torch 8 ranks: bad=[$t8_bads] post_send=[$t8_ps] bytes_sent=[$t8_bs] bytes_written=[$t8_bw]"
log "torch 8 ranks: devices=$t8_dev name=$t8_name nccl_build=$t8_nb nccl_loaded=$t8_nl"
log "ASSERT ok: S4 -- torch.distributed NCCL all-reduce exact at 8 ranks, 7 MiB/rank ring traffic derived and asserted"

# ------------------------------------------------------------- 6. metrics ----
cat > "$EXP/metrics.json" <<JSON
{
  "stage": "S2+S3 (vdev arm) + byte accounting + wire-corruption control + torch.distributed",
  "git_head": "$code_sha",
  "git_tree_clean_at_start": true,
  "gate": "none -- the pre-submit gate is requested for this record; no gate run is claimed by it",
  "driver_version_real": $real_ver,
  "driver_version_shim": $shim_ver,
  "driver_version_shim_v1": $shim_v1,
  "driver_version_shim_v2": $shim_v2,
  "shim_symbols_present": $present,
  "shim_symbols_missing": $missing,
  "shim_symbols_forwarded": $forwarded,
  "substitution_gate": "$subst_result",
  "model_semantics": "launch is stream-synchronous (docs/interposer-semantics.md); overlap with other streams not modelled; wait announced after 5 s",
  "stream_ordering_control": "$stream_result",
  "matmul_b_sum_real": $real_sum,
  "matmul_b_sum_shim": $shim_sum,
  "matmul_equal_cpu_real": "$real_eq",
  "matmul_equal_cpu_shim": "$shim_eq",
  "torch_launches_forwarded_through_shim": $shim_forwarded,
  "launch_name_substitutions": $shim_subst,
  "forwarder_arm_rank0_kernel": "$k0_name",
  "forwarder_arm_rank1_kernel": "$k1_name",
  "forwarder_arm_launch_variant": "$variant",
  "forwarder_arm_bad_rank0": $bad0,
  "forwarder_arm_bad_rank1": $bad1,
  "forwarder_arm_post_send_calls": $ps0,
  "forwarder_arm_bytes_written": $bw0,
  "vdev_transport_channels_rank0": ${vdev_chan%%,*},
  "vdev_transport_channels_rank1": ${vdev_chan##*,},
  "vdev_transport_netib_rank0": ${vdev_net%%,*},
  "vdev_transport_netib_rank1": ${vdev_net##*,},
  "vdev_transport_other_rank0": ${vdev_other%%,*},
  "vdev_transport_other_rank1": ${vdev_other##*,},
  "vdev_bad_rank0": $vb0,
  "vdev_bad_rank1": $vb1,
  "vdev_post_send_calls_rank0": $vps0,
  "vdev_post_send_calls_rank1": $vps1,
  "vdev_bytes_written_rank0": $vbw0,
  "vdev_bytes_written_rank1": $vbw1,
  "vdev_bytes_sent_rank0": $vbs0,
  "vdev_bytes_sent_rank1": $vbs1,
  "vdev_bytes_received_rank0": $vbr0,
  "vdev_bytes_received_rank1": $vbr1,
  "vdev_bytes_written_split": {
    "payload_bytes_per_allreduce": 4194304,
    "allreduce_calls_per_rank": 2,
    "data_wr_count_per_rank": 16,
    "data_wr_bytes": 524288,
    "control_wr_count_per_rank": 16,
    "control_wr_bytes": 64,
    "bytes_sent_per_rank": $vbs0,
    "bytes_received_per_rank": $vbr0,
    "note": "n = 1048576 FLOATS = 4 MiB per allreduce (the earlier '1 MiB' label was wrong); 2 allreduces x 4 MiB = 8 MiB = 16 x 512 KiB data WRs; 48 WRs/rank = 16 data + 16 x 64 B flags + 16 zero-length WRITE_WITH_IMM; sent per rank = 16*524288 + 16*64 = 8389632; bytes_written = sent + received = 2 x 8389632 = 16779264 = 16 MiB + 2 KiB"
  },
  "vdev_corruption_flips": $vfl0,
  "corruption_control_rank1_sends": {
    "bad_rank0": $cr1_b0,
    "bad_rank1": $cr1_b1,
    "flips_rank0": $cr1_f0,
    "flips_rank1": $cr1_f1,
    "bytes_sent_rank0": $cr1_s0,
    "bytes_sent_rank1": $cr1_s1
  },
  "corruption_control_rank0_sends": {
    "bad_rank0": $cr0_b0,
    "bad_rank1": $cr0_b1,
    "flips_rank0": $cr0_f0,
    "flips_rank1": $cr0_f1
  },
  "torch_distributed_backend": "nccl",
  "torch_distributed_devices": $tdev,
  "torch_distributed_device_name": "$tname",
  "torch_distributed_nccl_build": "$tnb",
  "torch_distributed_nccl_loaded": "$tnl",
  "torch_distributed_bad_rank0": $tb0,
  "torch_distributed_bad_rank1": $tb1,
  "torch_distributed_post_send_rank0": $tps0,
  "torch_distributed_post_send_rank1": $tps1,
  "torch_distributed_bytes_written_rank0": $tbw0,
  "torch_distributed_bytes_written_rank1": $tbw1,
  "torch_distributed_bytes_sent_rank0": $tbs0,
  "torch_distributed_bytes_sent_rank1": $tbs1,
  "torch_distributed_8ranks_world": 8,
  "torch_distributed_8ranks_expected": 36.0,
  "torch_distributed_8ranks_bad": [$t8_bads],
  "torch_distributed_8ranks_post_send": [$t8_ps],
  "torch_distributed_8ranks_bytes_sent": [$t8_bs],
  "torch_distributed_8ranks_bytes_written": [$t8_bw],
  "torch_distributed_8ranks_devices": $t8_dev,
  "torch_distributed_8ranks_device_name": "$t8_name",
  "torch_distributed_8ranks_nccl_build": "$t8_nb",
  "torch_distributed_8ranks_nccl_loaded": "$t8_nl",
  "torch_distributed_8ranks_transport_channels": [$t8_chan],
  "torch_distributed_8ranks_transport_netib": [$t8_net],
  "torch_distributed_8ranks_transport_other": [$t8_other],
  "s4_timeout_seconds": 1200,
  "torch_distributed_8ranks_ring_arithmetic": "2*(8-1)/8 x 4 MiB = 7 MiB = 14 x 512 KiB data, plus 56 x 64 B control = 7343616 bytes_sent per rank",
  "vdev_arm_assertion_failures": ${vfail_runs:-0},
  "vdev_arm_assertion_failure_names": "$vfail_distinct",
  "vdev_launch_census": "not available: vdev mode has no interposer in the path; the kernel run is evidenced by bad=0",
  "forwarder_arm_runtime_copies": $rt_copies,
  "forwarder_arm_launch_forwarded_rank0": $fwd0,
  "forwarder_arm_launch_forwarded_rank1": $fwd1,
  "forwarder_arm_launch_rc_rank0": $lrc0,
  "forwarder_arm_launch_rc_rank1": $lrc1,
  "forwarder_arm_stream_sync_rc_rank0": $ssr0,
  "forwarder_arm_stream_sync_rc_rank1": $ssr1,
  "forwarder_arm_ctx_sync_rc_rank0": $csr0,
  "forwarder_arm_ctx_sync_rc_rank1": $csr1,
  "forwarder_arm_cuda_last_error_rank0": $cle0,
  "forwarder_arm_cuda_last_error_rank1": $cle1,
  "forwarder_arm_driver_htod_copies_rank0": $h2d0,
  "forwarder_arm_driver_htod_copies_rank1": $h2d1,
  "two_heap_fake_pool_copy": "${a_verdict:-missing}",
  "two_heap_foreign_destination_copy": "${b_verdict:-missing}",
  "two_heap_guard_fix_sha": "${guard_sha:-none}",
  "old_arm_completion_status": "launch accepted (rc=$lrc0/$lrc1), forwarded ($fwd0/$fwd1), then stream/context sync = 700 CUDA_ERROR_ILLEGAL_ADDRESS on both ranks: the kernel ran and died on fake pointers",
  "epic_thesis": "the arithmetic is the real GPU's, the wire is our shim, the topology is modelled, and the numerics were shown to depend on the wire by a control that corrupts it"
}
JSON
log ""
log "metrics written to ${LAB_TREE:-<tree>}/experiments/gpu-sim-ntf6/metrics.json"
log "S2A RESULT: the launch is visible, and the old arm's negative is completed: launch_rc=$lrc0/$lrc1 forwarded=$fwd0/$fwd1, then stream/ctx sync 700 = CUDA_ERROR_ILLEGAL_ADDRESS on both ranks"
log "EPIC THESIS: the arithmetic is the real GPU's, the wire is our shim, the topology is modelled, and the numerics were shown to depend on the wire by a control that corrupts it."
log "S2+S3 RESULT: PASS on vdev (post_send=$vps0/$vps1 bytes_written=$vbw0/$vbw1 bad=$vb0/$vb1, both ranks via NET/IB)"
log "BYTES RESULT: PASS (sent=$vbs0 received=$vbr0 sum=$vbw0 per rank; derived from the WR census)"
log "CONTROL RESULT: PASS (corrupt rank1 sends -> bad=$cr1_b0/$cr1_b1; corrupt rank0 sends -> bad=$cr0_b0/$cr0_b1; flips asserted)"
log "TORCH RESULT: PASS (2 ranks, exact bad=0/0, post_send=$tps0/$tps1, bytes_written=$tbw0/$tbw1)"
log "S4 RESULT: PASS (torch.distributed, 8 ranks, exact 36.0, post_send=[$t8_ps], bytes_sent=[$t8_bs])"
