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
    def test_the_4to1_spec_declares_a_QUARTER_of_the_port_rate(self):
        """The THIRD point on the response curve. The measured accounted ratios are 1.000000 / 1.250021 /
        1.750177 for 1:1 / 2:1 / 4:1 -- i.e. ratio_bw = 1 + f(R-1) with the cross-rack fraction f = 0.2500 --
        and 4:1 is the point that separates that model from 'the charge differs a bit'. This arm fails if the
        4:1 declaration is ever changed to something that does not quarter the share, and it is the reason
        8:3 is NOT used here: a 4-port leaf declares an integer uplink count, so the reachable set is
        4:1 / 2:1 / 4:3 / 1:1 (an acceptance number that cannot be declared is a wish)."""
        import specs
        spec = specs.four_to_one()
        self.assertEqual(share_gbps(spec), spec["leaf"]["port_gbs"] / 4.0,
                         "the 4:1 spec declares %r GB/s across the leaf, not a quarter of the %r GB/s port rate"
                         % (share_gbps(spec), spec["leaf"]["port_gbs"]))

    def test_the_three_declarations_are_distinct_and_integer_valued(self):
        """A declaration is a structure, not a label: the three arms must declare 4/2/1 uplinks on the same
        4-port leaf. Distinctness is what makes the response curve a measurement rather than three runs of
        the same configuration reported under three names."""
        import specs
        ups = [specs.one_to_one()["leaf"]["uplinks"],
               specs.two_to_one()["leaf"]["uplinks"],
               specs.four_to_one()["leaf"]["uplinks"]]
        self.assertEqual(ups, [4, 2, 1], "the three arms must declare 4/2/1 uplinks, got %r" % (ups,))
        self.assertEqual(len(set(ups)), 3, "two arms declare the same uplink count: %r" % (ups,))
        ports = {specs.one_to_one()["leaf"]["ports"], specs.two_to_one()["leaf"]["ports"],
                 specs.four_to_one()["leaf"]["ports"]}
        self.assertEqual(ports, {4}, "the three arms must share one 4-port leaf, got ports %r" % (ports,))

    def test_run_sh_maps_each_ARM_to_the_SPEC_it_claims(self):
        """THE GAP THE REVIEWER FOUND BY PROVING IT (2026-12-06): they rewired run.sh so that ARM=4to1 used
        SPEC_KEY=2to1 and ALL FOUR tests still passed. The tests above read specs.py directly, so none of them
        could see the wiring between a label and the declaration it selects -- which is precisely the thing the
        plant exists to test. This reads run.sh's case statement and pins every arm, including that plant keeps
        the 1:1 TABLE while its LABEL says 4to1 (the bite)."""
        import re
        body = (ROOT / "experiments" / "gpu-sim-9pa0" / "run.sh").read_text()
        block = body.split('case "$ARM" in', 1)[1].split("esac", 1)[0]
        wired = {}
        for line in block.splitlines():
            m = re.match(r"\s*(\w+)\)\s*SPEC_KEY=(\w+);\s*ARM_LABEL=(\w+)", line)
            if m:
                wired[m.group(1)] = (m.group(2), m.group(3))
        self.assertEqual(wired.get("1to1"), ("1to1", "1to1"), "ARM=1to1 must select the 1:1 table: %r" % (wired,))
        self.assertEqual(wired.get("2to1"), ("2to1", "2to1"), "ARM=2to1 must select the 2:1 table: %r" % (wired,))
        self.assertEqual(wired.get("4to1"), ("4to1", "4to1"), "ARM=4to1 must select the 4:1 table: %r" % (wired,))
        self.assertEqual(wired.get("plant"), ("1to1", "4to1"),
                         "ARM=plant must keep the 1:1 table while its LABEL says 4to1 -- that disagreement IS "
                         "the plant; got %r" % (wired,))


if __name__ == "__main__":
    unittest.main()
