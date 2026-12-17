#!/usr/bin/env bash
# gpu-sim-ox7m: A1's per-node view is wired, and its record is reproducible.
#
#   bash run.sh
#       Derive metrics.json from the COMMITTED transcript (output.log) and check
#       the probe still carries both VDEV_NODE and VDEV_VIEW_NODE.  CPU-only.
#
#   bash run.sh --measure
#       The artifact's measuring mode (measure.json): re-derive metrics.json
#       from the committed transcript + job.json.  No device, no clock: the
#       record reproduces byte-for-byte.
#
#   bash run.sh --check
#       Same, then compare the committed bytes with a fresh derivation; on a
#       machine where a device is visible, ALSO re-run the probe and require
#       every check to stay true (the full capture is queued, see README).
#
# THE CAPTURE IS NOT RUN HERE ON PURPOSE.  The probe's alias matmul is one real
# 512x512 kernel, so a capture must go through scripts/gpu_run.sh (gpqueue) --
# a gate child runs CPU-side and must not submit GPU work.  The command that
# produced output.log is in the README and its job id is in job.json.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# injp: EXP/ROOT come from THIS FILE, never git: --measure runs inside the
# staleness stage's copy, and a git-derived EXP would write the REAL record.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
PROBE="$ROOT/experiments/gpu-sim-7q3w.4/probe_vdev.py"
B="$ROOT/.lab/tmp/ox7m"
MODE="${1:-run}"

fail() { echo "OX7M FAIL: $*" >&2; exit 1; }

check_wiring() {
    grep -Fq 'env["VDEV_NODE"] = str(args.node)' "$PROBE" \
        || fail "probe_vdev.py no longer sets VDEV_NODE"
    grep -Fq 'env["VDEV_VIEW_NODE"] = str(args.node)' "$PROBE" \
        || fail "probe_vdev.py does not set VDEV_VIEW_NODE; the child would see all 64 devices (s2vc opt-in)"
}

case "$MODE" in
    run)
        python3 "$EXP/gen_metrics.py" --write
        check_wiring
        python3 "$EXP/gen_metrics.py" --check
        ;;
    --measure)
        python3 "$EXP/gen_metrics.py" --write
        check_wiring
        ;;
    --check)
        rm -rf "$B"; mkdir -p "$B"
        python3 "$EXP/gen_metrics.py" --check "$B/metrics.json" >/dev/null
        cmp -s "$B/metrics.json" "$EXP/metrics.json" \
            || fail "metrics.json is not what the committed transcript derives"
        check_wiring
        if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
            # A device is visible: re-run the probe for real (no queue here; run.sh --check is
            # never executed by a gate child with a device, and the full capture is queued).
            TMPDIR="${TMPDIR:-$B}" timeout 300 python3 "$PROBE" --node 3 > "$B/probe.log" 2>&1 \
                || fail "the probe failed on a re-run (see $B/probe.log)"
            grep -q '^VDEV OK: node=3 device_count=8' "$B/probe.log" \
                || fail "the probe did not report VDEV OK node=3 (see $B/probe.log)"
            echo "OX7M CHECK OK: probe re-ran green with the per-node view wired"
        else
            echo "OX7M CHECK OK: record reproduces; probe re-run skipped (no device visible)"
        fi
        ;;
    *)
        echo "usage: $0 [run|--measure|--check]" >&2
        exit 2
        ;;
esac
