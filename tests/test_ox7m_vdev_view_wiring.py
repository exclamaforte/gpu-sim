"""gpu-sim-ox7m: the per-node vdev view is wired wherever a record asserts it.

`s2vc` (9acafbe5) made the per-node view OPT-IN: `shim/vdev.c`'s
`vdev_view_count` returns 8 when `VDEV_VIEW_NODE` is set and 64 otherwise ("the
earlier behaviour").  `probe_vdev.py` (A1) set only `VDEV_NODE`, so on main its
child enumerated all 64 devices and five checks failed -- measured at this
branch's base, before the fix:

    device_count_is_N, cudart_count_is_N, nvml_count_is_N,
    nvml_private_count_is_N, nvml_uuids_distinct

These tests are the guard.  They fail against the old form (no wiring line,
a run.sh that sets VDEV_NODE and cannot present its own devices), and they
carry the MEASURED reason each exception is an exception -- prose is not an
exemption.

The run.sh exceptions are the two arms whose per-rank assertions do not read
the per-node view; both still read `cudaGetDeviceCount` for a `>= 1` sanity
check and then use ordinal 0 only:

  * gpu-sim-7q3w.5: nccl_numerics.c:122-126 (CHECK(ndev >= 1)), assertions on
    numerics;
  * gpu-sim-9pa0: nccl_allreduce_bw.c:85-86 (prints ndev), assertions on busbw
    numbers and the spec model, not device identity.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP4 = ROOT / "experiments" / "gpu-sim-7q3w.4"

ALLOW = {
    "experiments/gpu-sim-7q3w.5/run.sh":
        "nccl_numerics.c:122-126 reads cudaGetDeviceCount for CHECK(ndev>=1) and uses device 0; "
        "no count/bus/name/uuid assertion",
    "experiments/gpu-sim-9pa0/run.sh":
        "nccl_allreduce_bw.c:85-86 prints ndev and uses device 0; its assertions are busbw numbers "
        "and the spec model, not device identity",
}


def _sets(text, var):
    return re.search(r"\b%s=" % re.escape(var), text) is not None


def test_probe_vdev_wires_the_view_to_its_own_node():
    text = (EXP4 / "probe_vdev.py").read_text()
    assert 'env["VDEV_NODE"] = str(args.node)' in text, (
        "probe_vdev.py no longer sets VDEV_NODE")
    assert 'env["VDEV_VIEW_NODE"] = str(args.node)' in text, (
        "probe_vdev.py does not set VDEV_VIEW_NODE: s2vc made the per-node view opt-in, so the "
        "child enumerates all 64 devices and the A1 counts/uuids fail (gpu-sim-ox7m)")


def test_every_run_sh_that_sets_vdev_node_sets_the_view_or_is_measured():
    offenders = []
    for run_sh in sorted((ROOT / "experiments").glob("*/run.sh")):
        text = run_sh.read_text()
        if _sets(text, "VDEV_NODE") and not _sets(text, "VDEV_VIEW_NODE"):
            rel = run_sh.relative_to(ROOT).as_posix()
            if rel not in ALLOW:
                offenders.append(rel)
    assert offenders == [], (
        "these run.sh files set VDEV_NODE without VDEV_VIEW_NODE and are not on the measured "
        "allowlist: %s" % offenders)


def test_the_allowlist_is_live_and_still_the_measured_shape():
    for rel, reason in ALLOW.items():
        text = (ROOT / rel).read_text()
        assert _sets(text, "VDEV_NODE"), (
            "%s no longer sets VDEV_NODE: the allowlist entry is stale" % rel)
        assert not _sets(text, "VDEV_VIEW_NODE"), (
            "%s now sets VDEV_VIEW_NODE: remove it from the allowlist instead of leaving a stale "
            "exemption (%s)" % (rel, reason))
        assert reason.strip()
