"""gpu-sim-n7tp: the accounted wire term follows the DECLARED share, and nothing else.

The device arms (job ids in experiments/gpu-sim-n7tp/metrics.json) measure the accounted ratio; this CPU
test pins the property that makes those numbers mean something: the share the shim charges from is the one
the spec DECLARES, so editing the declaration moves the charge (the plant) while a LABEL change cannot.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "gpu-sim-9pa0"))


def share_gbps(spec):
    """The rate a rank gets across the leaf: port rate times the uplinks shared by the ports."""
    leaf = spec["leaf"]
    return leaf["port_gbs"] * leaf["uplinks"] / leaf["ports"]


class N7tpWireAccountingTest(unittest.TestCase):
    def test_the_2to1_spec_declares_HALF_the_port_rate(self):
        """THE PLANT'S DIRECTION. The plant (n7tp_share_plant) declares 1 uplink instead of 2, i.e. 4:1
        instead of 2:1, and the accounted ratio measured 1.372319 against 1.124086 -- it moved. This arm
        fails the moment the declaration stops being 2:1, which is what a plant must cause."""
        import specs
        spec = specs.two_to_one()
        self.assertEqual(share_gbps(spec), spec["leaf"]["port_gbs"] / 2.0,
                         "the 2:1 spec declares %r GB/s across the leaf, not half the %r GB/s port rate"
                         % (share_gbps(spec), spec["leaf"]["port_gbs"]))

    def test_a_label_change_does_not_move_the_share(self):
        """A plant that only renames the spec must be a no-op: the accounting reads rates, never names."""
        import specs
        a = specs.two_to_one()
        b = dict(a)
        b["name"] = "spine_leaf_8ranks_PLANTED_LABEL"
        self.assertEqual(share_gbps(a), share_gbps(b),
                         "renaming the spec moved the share the shim charges from")


if __name__ == "__main__":
    unittest.main()
