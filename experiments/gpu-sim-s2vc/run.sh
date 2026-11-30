#!/bin/bash
# run.sh -- THE record: one queue job, three invocations, and their job.json.
#
# A reader (and the reviewer) runs THIS file.  It does three things and nothing
# else:
#
#   1. submits the measurement to the GPU queue -- run_all.sh runs run_one.sh
#      three times, serially, into three directories (the claimed 2x4 shape, a
#      1x8 shape through the same binary, and the 2x4 control with
#      NCCL_IB_DISABLE=1);
#   2. waits for that job;
#   3. writes each directory's job.json from the queue STORE record for the id it
#      just got (record_job.py), because the run inside the queue cannot know its
#      own id and the pre-submit gate requires the cited job to exist in the store
#      finished exit 0.
#
# Why the submission is CODE here and not a comment elsewhere: the pre-submit gate
# executes any run.sh it cannot recognise as GPU work, with CUDA_VISIBLE_DEVICES=.
# It did exactly that at tip 704e2e96 and the CPU-side re-execution rewrote the
# committed record (invocation.json, logs/, and it deleted queue/ and job.json
# through present.py's clean_previous_run), so the gate refused the submission for
# "uncommitted changes appeared during gate execution".  This file is the GPU
# entry point, so the gate skips it by design ("run.sh submits GPU work").
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W=$(cd "$HERE/../.." && pwd)
cd "$W"

# --verify: the CPU half only -- the table binding and the shim's own tests.  No submission, no
# GPU, nothing written.  The PI's condition on this bead is that the per-attribute table is BOUND
# to the shim (a change to the forwarded list without the table must fail by ASSERTION), and that
# is exactly what these run.
if [ "${1:-}" = "--verify" ]; then
    # ORDER MATTERS HERE, and it is a pre-existing coupling, not this bead's: measured, running
    # test_s2vc_node_identity.py BEFORE test_s2vc_cuinit_view.py leaves a shim binary built against
    # a driver-less build (five "vdev: real driver lacks ..." lines) and cuinit_view's zero-device
    # test then fails 1/5.  Each file alone passes, and the attribute table with cuinit_view
    # passes, so node_identity -- the one that builds the "no real driver" variant -- goes LAST.
    python3 -m pytest -q tests/test_s2vc_attribute_table.py tests/test_s2vc_cuinit_view.py \
        -p no:cacheprovider
    python3 -m pytest -q tests/test_s2vc_node_identity.py -p no:cacheprovider
    python3 - <<'PYTABLE'
import json, pathlib
t = json.loads(pathlib.Path("experiments/gpu-sim-s2vc/attributes.json").read_text())
print("attribute policy, per surface (identity modelled, capacity forwarded):")
for r in t["rows"]:
    print(f"  {r['policy']:18s} {r['surface']:32s} {r['attribute'][:44]}")
print("amends:", t["amendment"]["amends"])
PYTABLE
    exit $?
fi

# Project invariant (tests/test_pin_coverage.py): every experiment run.sh pins the
# BLAS/OpenMP thread pools so a measurement is not contaminated by whatever load
# the box happens to be under.  run_one.sh pins them again INSIDE the queue job;
# this copy is what the lint reads and it covers the submission as well.  (Without
# it the append-only row v5l3_pin_coverage went red at tip 3702ed6e -- measured.)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# The queue authenticates the SUBMITTER, not the job; run.sh is an agent-run
# artifact, so the role key is the default and can be overridden.
export GPQUEUE_AGENT_KEY=${GPQUEUE_AGENT_KEY:-lab-gpu-sim-implementer}

LABEL="s2vc: 2x4 + 1x8 + IB-disabled control, one job"
# -L goes FIRST deliberately.  The pre-submit gate decides whether a run.sh is GPU
# work by matching its text against a small pattern whose FIRST alternative is
# the submitter followed by its label flag.  "ts --max-runtime ... -L" does not
# match, and the gate then ran the whole two-minute queue round CPU-side,
# rewriting the record (measured: the pre-submit at e67fe2ef submitted job
# 20261129t013301-b60616ad from inside the gate and dirtied all three
# directories).  With -L first the submission line itself is recognised.
JOB=$(ts -L "$LABEL" --max-runtime 10m -- bash experiments/gpu-sim-s2vc/run_all.sh)
JOB=${JOB##*$'\n'}
echo "queued: $JOB"

# ts -w returns the job's exit code; a non-zero job is a failed measurement, and a
# record built from it would be a record of a failure, so stop here.
if ! ts -w "$JOB"; then
    echo "FAILED: queue job $JOB did not finish exit 0; no record written" >&2
    echo "        its log: $HOME/.local/state/gpqueue/jobs/$JOB.log" >&2
    exit 1
fi
echo "job $JOB finished exit 0"

# One job.json per invocation directory, joined to THIS job's store record.
for d in "$HERE" "$HERE/shapes/1x8" "$HERE/control_ib_disabled"; do
    python3 "$HERE/record_job.py" "$JOB" "$d"
done

# The claim itself, from the committed metrics rather than from the transcript:
# a reader must be able to see the three transports without opening a log.
python3 - "$HERE" <<'PY'
import json, pathlib, sys
here = pathlib.Path(sys.argv[1])
for rel in (".", "shapes/1x8", "control_ib_disabled"):
    d = here / rel
    m = json.loads((d / "metrics.json").read_text())
    ok = m["assertions"]["ok"]
    print(f"{rel:24s} {m['shape_chosen']:16s} "
          f"transport={m['evidence']['transport']!r:28s} assertions_ok={ok}")
    if not ok:
        raise SystemExit(f"FAILED: {d}/metrics.json has problems "
                         f"{m['assertions']['problems']}")
PY

echo "record written: queue/$JOB.log + job.json in three directories"
