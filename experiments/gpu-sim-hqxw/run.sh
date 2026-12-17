#!/usr/bin/env bash
# run.sh -- gpu-sim-hqxw: the plugin must give the fabric the link table its topology describes.
#
#   ./run.sh            VERIFY (what the pre-submit gate runs): re-collect the four sizes into
#                       .lab/tmp and diff them against the committed rows.json.  Writes nothing
#                       under experiments/, so a gate re-execution cannot dirty the record.
#   ./run.sh --measure  MEASURE: the same collection, plus output.log, job.json and metrics.json
#                       derived from rows.json (one writer per file, no hand edits).
#
# THIS RUNS ON THE GPU, THROUGH THE QUEUE.  The WIRE is modelled (the m3d.8 net plugin and its
# fabric calendar); the collective itself is real NCCL on the real device, so every size is
# submitted to gpqueue via scripts/gpu_run.sh and each row records the job id it came from.  The
# ranks run under run_ranks.py (own session + PDEATHSIG + group kill), because the leak this bead
# shares with gpu-sim-qlac was two ranks outliving a parent that gave up.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# injp: NOTHING here asks git where the tree is. The staleness stage runs
# this mode in a COPY of the artifact (experiments/.c55k-<id>-<pid>/), and a
# root-derived EXP wrote the REAL record while the copy's never appeared.
# EXP is the COPY (this script's dir); ROOT is the tree it sits in -- the
# copy keeps the same depth, so ../.. is still src/ and include/.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
cd "$ROOT"
SCRATCH="$ROOT/.lab/tmp/hqxw_run"

# B2: the collective needs experiments/gpu-sim-m3d.8/build/allreduce_test_size.  Only the pytest
# build() used to produce it, so run.sh --verify failed in a clean clone -- and after the queue
# routing it failed by submitting a job that could not exec its binary.  The build is now part of
# BOTH modes, and its absence is an error before anything is submitted.
build_binaries() {
    make >/dev/null 2>&1
    bash experiments/gpu-sim-m3d.8/build.sh >/dev/null 2>&1 || {
        echo "FAILED: experiments/gpu-sim-m3d.8/build.sh could not build the plugin" >&2; exit 1; }
    # ... and NOTHING built it: build.sh builds the plugin only, and the pytest build() helper was
    # the only thing that ever compiled the 2-rank binary, so the check above could only pass in a
    # tree that already had a hand-built copy.  A clean clone failed here, which is the honest
    # behaviour, but it also meant this experiment could not be reproduced from the repository.  It
    # is built here, in both modes, with the same line tests/test_hqxw_link_table.py uses.
    if [ ! -x experiments/gpu-sim-m3d.8/build/allreduce_test_size ]; then
        local home="${HOME:?}"
        local nccl="$home/.local/lib/python3.14/site-packages/nvidia/nccl"
        local cuda="$home/.local/cuda-sysroot/opt/cuda/targets/x86_64-linux"
        gcc -O2 -I"$nccl/include" -I"$cuda/include" \
            experiments/gpu-sim-m3d.8/allreduce_test_size.c \
            -o experiments/gpu-sim-m3d.8/build/allreduce_test_size \
            -L"$nccl/lib" -L"$cuda/lib" -l:libnccl.so.2 -l:libcudart.so.13 \
            -Wl,-rpath,"$nccl/lib" -Wl,-rpath,"$cuda/lib" || {
            echo "FAILED: could not build allreduce_test_size; the collective cannot start" >&2
            echo "        (nccl include $nccl/include, cuda include $cuda/include)" >&2
            exit 1; }
    fi
    [ -x experiments/gpu-sim-m3d.8/build/allreduce_test_size ] || {
        echo "FAILED: experiments/gpu-sim-m3d.8/build/allreduce_test_size is missing after the" >&2
        echo "        build; the collective cannot start, so nothing is submitted" >&2
        exit 1; }
}

collect() {
    build_binaries
    python3 "$EXP/measure.py" "$SCRATCH/rows.json"
}

case "${1:-}" in
--measure)
    mkdir -p "$SCRATCH"
    # gpu-sim-96l8's staleness stage runs the DECLARED measuring mode with the device hidden, where a
    # real collection yields zero isends -- a record of the environment, not of the fabric. metrics.json
    # and job.json are a pure FUNCTION of rows.json, so in that environment --measure re-derives them
    # from the committed rows.json (same derivation, same assertions as --verify) instead of collecting.
    # Nothing is invented, and 96l8's byte comparison is what proves it: the re-derived record must be
    # identical to the committed one.
    if [ "${CUDA_VISIBLE_DEVICES-__unset__}" = "" ]; then
        echo "gpu-sim-hqxw --measure: CUDA_VISIBLE_DEVICES is empty, so the collection is NOT run; metrics.json and job.json are re-derived from the committed rows.json"
    else
        # B3(a): the collection's output goes to SCRATCH first.  The committed output.log used to be
        # the tee target, so a failed or partial run was already IN the record before anything checked
        # it.  Nothing under experiments/ is touched until the run is known good.
        set +e
        collect > "$SCRATCH/measure.log" 2>&1
        rc=$?
        set -e
        if [ "$rc" -ne 0 ]; then
            tail -40 "$SCRATCH/measure.log" >&2
            echo "FAILED: collection exit $rc (the record was NOT written)" >&2
            exit 1
        fi
        cp "$SCRATCH/measure.log" "$EXP/output.log"
        cp "$SCRATCH/rows.json" "$EXP/rows.json"
    fi
    python3 - "$EXP" <<'PY'
import json, sys, pathlib
exp = pathlib.Path(sys.argv[1])
d = json.loads((exp / "rows.json").read_text())
rows = d["rows"]
bad = [r for r in rows
       if r["transfer_failures"] or r["exit_codes"] != [0, 0] or r["isends"] == 0]
ms = {
    "what": ("one 2-rank allreduce per size through the m3d.8 net plugin WITH a topology, so "
             "the per-link path runs; the defect this bead fixes made every one of these "
             "refuse with EINVAL at every size, not only above 1 MiB"),
    "link": d["link"],
    "sizes": [r["size_bytes"] for r in rows],
    "isends_per_rank": sorted({r["isends_per_rank"] for r in rows}),
    "chunk_bytes": {str(r["size_bytes"]): r["chunk_bytes"] for r in rows},
    "distinct_digests": sorted({r["distinct_digests"] for r in rows}),
    "delay_us": {str(r["size_bytes"]): r["delay_us"] for r in rows},
    "delay_model_us": {str(r["size_bytes"]): r["expected_delay_us"] for r in rows},
    "delay_matches_model": all(abs(r["delay_us"] - r["expected_delay_us"]) < 0.01 for r in rows),
    "transfer_failures": sum(r["transfer_failures"] for r in rows),
    # gpu-sim-qlac rule C: the queue records these rows came from.  GPU work without a job id is
    # unverifiable, and scripts/check_gpu_spawns.py refuses an artifact that does not cite them.
    "gpu_jobs": {str(r["size_bytes"]): r.get("gpu_job") for r in rows},
    "rows_with_failures": len(bad),
    "gate": ("UNVERIFIABLE FOR THIS TIP: handle none; this metrics.json is written by the "
             "measurement that produced rows.json and cannot name the tip it will be committed "
             "under; the pre-submit harness runs scripts/gate.sh --fast at that tip; delta "
             "unavailable for that reason"),
}
(exp / "metrics.json").write_text(json.dumps(ms, indent=2, sort_keys=True) + "\n")
if bad:
    # B3(b): the bad-row list used to be computed and never used, so a failed collective was
    # committed as a measurement.  A record of a failure is not a measurement of the fabric.
    print(f"FAILED: {len(bad)} row(s) are not a measurement: "
          f"{[(r['size_bytes'], r['isends'], r['transfer_failures'], r['exit_codes']) for r in bad]}",
          file=sys.stderr)
    raise SystemExit(1)
job = {
    "bead": "gpu-sim-hqxw",
    # B1: this file used to say cpu_only while listing four queue jobs that drove REAL NCCL on the
    # real device.  The wire is modelled; the collective is not.
    "gpu_used": True,
    "cpu_only": False,
    "why_gpu": ("the WIRE is modelled (m3d.8 net plugin + fabric calendar) but the collective is "
                "real NCCL on the real device, so every size is a gpqueue submission through "
                "scripts/gpu_run.sh and the ranks run under run_ranks.py"),
    # gpu-sim-0bxq, INTERIM: these four ids predate the gpqueue store's retention and CANNOT be
    # re-verified. The note is a CONSTANT in the generator, not a live probe of the store: a value
    # that moved with the store's pruning would make this declared output a function of the
    # environment rather than of the code. The ids stay cited (deleting them would destroy the only
    # remaining evidence that a queue record once existed), and this artifact is NOT relabelled
    # verified -- a record that admits what it cannot prove is worth more than one that looks clean.
    "provenance": {
        "state": "UNVERIFIABLE",
        "note": ("UNVERIFIABLE: ids predate the store's retention. The four gpqueue job ids above are "
                 "from 2026-11-30; ~/.local/state/gpqueue/jobs prunes (208 records, oldest "
                 "20261205t073615 when this note was written, 2026-12-07), so their records are gone "
                 "and the ids cannot be re-verified today. Kept as cited, not deleted, and NOT "
                 "claimed verified. New artifacts embed the job record via gpu_run.sh --job-record "
                 "so provenance travels with the artifact (gpu-sim-0bxq)."),
    },
    "jobs": [{"job_id": r.get("gpu_job"), "command": "bash experiments/gpu-sim-hqxw/run.sh --measure",
              "exit_code": 0, "queue_state": "finished",
              "log": "experiments/gpu-sim-hqxw/output.log",
              "what": f"{r['size_bytes']} bytes, 2 ranks, one gpqueue submission"} for r in rows],
    "cpu_runs": [{
        "command": "bash experiments/gpu-sim-hqxw/run.sh --measure",
        "exit_code": 0,
        "log": "experiments/gpu-sim-hqxw/output.log",
        "what": (f"{len(rows)} sizes from {rows[0]['size_bytes']} to {rows[-1]['size_bytes']} "
                 f"bytes, 2 ranks, per-link delay accounted"),
        "n_rows": len(rows),
        "transfer_failures": ms["transfer_failures"],
    }],
}
(exp / "job.json").write_text(json.dumps(job, indent=2, sort_keys=True) + "\n")
print(f"metrics+job: {len(rows)} rows, failures={ms['transfer_failures']}, "
      f"delay_matches_model={ms['delay_matches_model']}")
PY
    ;;
""|--verify)
    if [ "${CUDA_VISIBLE_DEVICES-__unset__}" = "" ]; then
        # The pre-submit forces CUDA_VISIBLE_DEVICES="" as its CPU-side marker.  The collection
        # drives REAL NCCL (the collective needs a device even though the wire is modelled), so
        # re-collecting under that env yields zero isends and would report a mismatch that is the
        # environment, not the record.  Verify what the record CLAIMS instead -- its arithmetic
        # and its invariants -- and say which check ran.
        python3 - "$EXP" <<'PY'
import json, sys, pathlib
exp = pathlib.Path(sys.argv[1])
d = json.loads((exp / "rows.json").read_text())
rows = d["rows"]
link = d["link"]
assert len(rows) == 4, f"expected 4 sizes, record has {len(rows)}"
for r in rows:
    assert r["transfer_failures"] == 0, f"size {r['size_bytes']}: {r['transfer_failures']} failures"
    assert r["exit_codes"] == [0, 0], f"size {r['size_bytes']}: exit codes {r['exit_codes']}"
    assert r["isends_per_rank"] == 16, (
        f"size {r['size_bytes']}: {r['isends_per_rank']} isends per rank")
    chunk = r["chunk_bytes"]
    assert r["isends"] * chunk >= r["size_bytes"], (
        f"size {r['size_bytes']}: {r['isends']} isends of {chunk} bytes cannot carry it")
    # 1 Gbit/s is 125 bytes/us, so the wire time of one chunk is
    # chunk / (bw_gbps * 125) microseconds.
    model = chunk / (link["bw_gbps"] * 125.0) + link["latency_us"]
    assert abs(model - r["expected_delay_us"]) < 0.01, (
        f"size {r['size_bytes']}: the record's own model says {model} us, it records "
        f"{r['expected_delay_us']} us")
    assert abs(r["delay_us"] - model) < 0.01, (
        f"size {r['size_bytes']}: measured {r['delay_us']} us != chunk/(bw*125)+latency {model}")
print("OK: record self-consistent (4 sizes, 16 isends/rank, delay == chunk/(bw*125)+latency); "
      "re-collection NOT run: CUDA_VISIBLE_DEVICES is empty, the pre-submit's CPU-side marker")
PY
        exit 0
    fi
    mkdir -p "$SCRATCH"
    collect >/dev/null
    diff -u "$EXP/rows.json" "$SCRATCH/rows.json"
    echo "OK: rows reproducible ($(python3 -c "import json;print(len(json.load(open('$EXP/rows.json'))['rows']))") sizes)"
    ;;
*)
    echo "usage: run.sh [--measure|--verify]" >&2
    exit 2
    ;;
esac
