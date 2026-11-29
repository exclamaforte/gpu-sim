"""gpu-sim-3v6d.4: the step schedule must reproduce parallelism_search's byte budget.

The bead's value is that a WRONG MODEL TERM shows up as a named term.  That is only
true if the schedule that feeds the fabric is the model's own decomposition -- so
these tests pin the two defects that made the reviewer refuse the first attempt:

  * the schedule is driven from comm_bytes' KEYS (a fixed family tuple priced 0 bytes
    for dp whenever zero>=2, where the model charges reducescatter + allgather and
    dp_allreduce == 0), and
  * every key's message sizes sum EXACTLY to the model's byte budget for that key, so
    a schedule cannot quietly measure different bytes than the model charges.

CPU only: no CUDA context, no fabric, just the model and the schedule.
"""
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from epic_cluster import parallelism_search as ps  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "cluster_step", REPO / "scripts" / "cluster_step.py")
assert _spec is not None and _spec.loader is not None
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)

# 5o4.5's BASE: the contract the bead compares against.
HW = {"peak_flops": 989e12, "mem_gb": 80.0, "fabric": "nvlink4_h100",
      "alpha_s": 1.0e-6, "bw_gbps": 900.0}
TARGET = (1, 1, 1, 8, 3)          # tp, pp, cp, dp, zero -- 5o4.5's recommendation


def target_cfg():
    _, feas = ps.search(8, HW)
    for c in feas:
        if (c.tp, c.pp, c.cp, c.dp, c.zero) == TARGET:
            return c
    raise AssertionError(f"config {TARGET} is not feasible at N=8 under 5o4.5's BASE")


def budget(cfg):
    return ps.comm_bytes(cfg.tp, cfg.pp, cfg.cp, cfg.dp, cfg.zero, HW, ps.MODEL)


class TestScheduleCoversEveryChargedKey:
    def test_every_charged_key_has_a_schedule(self):
        """No key the model charges may be left without a primitive to measure it.

        This is the defect that priced dp at 0 for the 5o4.5 winner: the schedule had
        a fixed 'dp_allreduce' family while the model charged reducescatter+allgather.
        """
        cfg = target_cfg()
        b = budget(cfg)
        missing = [k for k, v in b.items() if k != "total" and v > 0
                   and k not in cs.COLLECTIVES]
        assert missing == [], (
            f"comm_bytes charges {missing} for {TARGET} but the schedule has no "
            f"primitive for it -- dp would be measured as zero bytes")

    def test_sizes_sum_to_the_model_budget_for_every_key(self):
        cfg = target_cfg()
        b = budget(cfg)
        for key, (op, group) in cs.COLLECTIVES.items():
            total = int(b.get(key, 0) or 0)
            if total <= 0:
                continue
            sizes = cs.message_sizes(key, cfg, HW, ps.MODEL, total)
            assert sizes, f"{key}: no messages for {total} bytes"
            assert sum(sizes) == total, (
                f"{key}: schedule moves {sum(sizes)} bytes, the model charges {total}")

    def test_zero3_dp_is_reducescatter_plus_allgather(self):
        """The 5o4.5 winner's dp family is two collectives, not one all-reduce."""
        cfg = target_cfg()
        b = budget(cfg)
        assert b["dp_allreduce"] == 0, b["dp_allreduce"]
        assert b["dp_reducescatter"] > 0 and b["dp_allgather"] > 0
        for key in ("dp_reducescatter", "dp_allgather"):
            assert cs.COLLECTIVES[key][0] in ("reducescatter", "allgather")


class TestMetricsAreDerived:
    """metrics.json must be a function of summary.json, not hand-copied numbers."""

    OUT = REPO / "experiments" / "gpu-sim-3v6d.4"

    def test_committed_metrics_matches_the_derivation(self):
        summary = json.loads((self.OUT / "summary.json").read_text())
        want = json.dumps(cs.derive_metrics(summary), indent=2, sort_keys=True) + "\n"
        assert want == (self.OUT / "metrics.json").read_text(), (
            "metrics.json is not what the committed summary.json derives -- regenerate "
            "it with `bash experiments/gpu-sim-3v6d.4/run.sh --measure`")

    def test_assertions_bite_on_a_truncated_config_set(self):
        """The generator's own assertion: fewer measured configs than feasible fails."""
        summary = json.loads((self.OUT / "summary.json").read_text())
        truncated = dict(summary, n_feasible=summary["n_feasible"] + 1)
        doc = cs.derive_metrics(truncated)
        assert doc["assertions"]["ok"] is False
        assert any("feasible" in p for p in doc["assertions"]["problems"])
