#!/usr/bin/env bash
# gpu-sim-9pa0 smoke, 8 ranks: the bead's own rank count and the spec's own 8 devices.
#
# The 2-rank stage of the earlier smoke did its job and is retired: it reached "Connected all rings, use ring
# PXN 0 GDR 0" (the interposer's NET/IB path) and then failed on OUR OWN refusal, by design --
# "FAKEIB_LINK_TABLE: the table has 8 ranks but the run declares 2 ... refusing to fall back to the glob".
# The table is derived from the 8-device spec, so the rank count is 8; a 2-rank table would have to invent a
# 2-device spec, which is a different experiment.
set -uo pipefail
ROOT=${GPU_SIM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
# injp: THIS artifact's dir (the COPY the staleness stage runs in);
# ROOT stays the tree, for src/ and the landed siblings.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="$ROOT/.lab/tmp/build-9pa0/smoke8-$(date +%H%M%S)" N=8 ITERS=1 ARM=1to1 \
    BYTES_SMALL=262144 BYTES_LARGE=262144 bash "$EXP/run.sh" 2>&1 | tail -14
exit ${PIPESTATUS[0]}
