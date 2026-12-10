#!/usr/bin/env bash
# gpu-sim-etof: the regeneration half, run with cwd = a disposable worktree at HEAD.
#
# Two --write runs. The FIRST must reproduce the committed artifact byte-for-byte
# (that is the generator's-bytes claim); the SECOND must be a no-op (idempotency).
# The expected sha is the caller's committed artifact, so this refuses if either
# run drifts or if the two runs disagree.
set -euo pipefail
expected=${1:?expected sha256}
: "${ETOF_OUT:?ETOF_OUT must name the log directory}"
for i in 1 2; do
  python3 scripts/check_docs_model_numbers.py --write > "$ETOF_OUT/write$i.log" 2>&1
  sha=$(sha256sum docs/model_facts.json | cut -d' ' -f1)
  echo "WRITE${i}_SHA=$sha"
  [ "$sha" = "$expected" ] || {
    echo "FAIL: write $i produced $sha, committed artifact is $expected"; exit 1; }
done
echo "OK: two regenerations are byte-identical to the committed artifact ($expected)"
python3 scripts/check_docs_model_numbers.py --full > "$ETOF_OUT/full.log" 2>&1 && rc=0 || rc=$?
echo "FULL_RC=$rc"
[ "$rc" -eq 0 ] || { echo "FAIL: --full exited $rc"; exit 1; }
echo "OK: --full accepts the committed artifact and the prose"
