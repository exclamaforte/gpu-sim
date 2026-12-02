#!/usr/bin/env python3
"""gpu-sim-vg7i: the switch abstraction's properties, asserted as verdicts (not as helper return values).

Each arm drives the code a reader would drive -- the LOADER (fabric_spec.load_spec), the GENERATOR
(spine_leaf.build_spec), and the PATH SEARCH the runtime uses (link_model.point_to_point) -- and asserts the
property the record claims. Every arm is bound to a ledger row whose mutation restores the pre-fix behaviour,
so a regression fails here instead of being discovered by a reviewer reading prose.

The three refusals the bead names are arms of their own:
  * a switch without a declared port count FAILS the load (no default);
  * a declared oversubscription ratio that disagrees with ports:uplinks FAILS;
  * a spine-less spec RAISES instead of silently routing direct (acceptance c).
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from epic_cluster import fabric_spec, link_model, spine_leaf   # noqa: E402

MIB = 1024 * 1024


def _acceptance():
    spec = importlib.util.spec_from_file_location(
        "vg7i_acceptance", REPO / "experiments" / "gpu-sim-vg7i" / "acceptance.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load(spec, tmp):
    p = Path(tmp) / "spec.json"
    p.write_text(json.dumps(spec))
    return fabric_spec.load_spec(p)


class SwitchSpecTest(unittest.TestCase):
    def test_a_switch_without_a_declared_port_count_fails_the_load(self):
        """No defaults: a switch vertex without `ports` is refused, not guessed."""
        bad = spine_leaf.build_spec(spine_leaf.describe(2, 4, 8, 4))
        del bad["switches"][0]["ports"]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                _load(bad, tmp)
        self.assertIn("ports", str(ctx.exception))
        self.assertIn("refused rather than defaulted", str(ctx.exception))

    def test_a_declared_ratio_that_disagrees_with_the_ports_fails(self):
        """'2:1' with 8 ports and 3 uplinks is refused: the ratio must AGREE with the port counts."""
        bad = spine_leaf.build_spec(spine_leaf.describe(2, 4, 8, 4))
        bad["switches"][0]["oversubscription"] = "4:1"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                _load(bad, tmp)
        self.assertIn("must AGREE", str(ctx.exception))

    def test_switch_links_may_not_type_their_own_bandwidth(self):
        """The rate is DERIVED from the port and the declaration; a typed rate is refused."""
        bad = spine_leaf.build_spec(spine_leaf.describe(2, 4, 8, 4))
        downlink = next(l for l in bad["links"] if "switch" in [k for e in (l["a"], l["b"]) for k in e])
        downlink["bw_gbs"] = 1234.0
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                _load(bad, tmp)
        self.assertIn("DERIVED", str(ctx.exception))

    def test_one_description_generates_every_instance(self):
        """8x8, 4x8 and the UNEVEN 6+10 all come from describe()/build_spec() -- and the description moves the
        spec, which is what proves the instances are generated rather than hand-authored."""
        for desc, devices, racks in ((spine_leaf.eight_by_eight(), 64, 8),
                                     (spine_leaf.four_by_eight(), 32, 4),
                                     (spine_leaf.uneven_6_10(), 16, 2)):
            with self.subTest(racks=desc["racks"]):
                spec = spine_leaf.build_spec(desc)
                self.assertEqual(len(spec["ranks"]), devices)
                self.assertEqual(len(spec["nodes"]), racks)
                # one downlink per device, derived: no link in the emitted spec carries a bandwidth
                self.assertTrue(all("bw_gbs" not in l and "bw_gbps" not in l for l in spec["links"]),
                                "the generator typed a bandwidth instead of leaving it to the loader")
        # the UNEVEN split really is uneven, and the generator followed it
        uneven = spine_leaf.build_spec(spine_leaf.uneven_6_10())
        self.assertEqual([len(n["devices"]) for n in uneven["nodes"]], [6, 10])
        # and a second description with another shape yields another spec from the SAME code path
        wider = spine_leaf.build_spec(spine_leaf.describe(3, 6, 8, 4))
        self.assertEqual(len(wider["ranks"]), 18)

    def test_intra_rack_keeps_the_port_rate_as_the_rack_grows(self):
        """ACCEPTANCE (a), through the same path search the runtime uses."""
        acc = _acceptance()
        m = acc.measure_intra_rack()
        rates = [r["gbs"] for r in m["rows"]]
        self.assertLessEqual(m["spread_pct"], 0.1,
                             "the intra-rack rate moved with the rack size: %r" % rates)
        for r in m["rows"]:
            self.assertAlmostEqual(r["gbs"], acc.PORT_GBS, delta=acc.PORT_GBS * 0.01)

    def test_a_two_to_one_leaf_costs_about_twice_and_the_declaration_moves_it(self):
        """ACCEPTANCE (b): measured ratio, and the ratio is DERIVED (editing the declaration moves the cost)."""
        acc = _acceptance()
        m = acc.measure_cross_rack()
        self.assertAlmostEqual(m["measured_ratio"], 2.0, delta=0.1)
        probe = acc.probe_declared_ratio()["rows"]
        self.assertEqual([r["declared"] for r in probe], ["8:3", "2:1", "1:1"])
        shares = [r["share_gbs"] for r in probe]
        times = [r["us"] for r in probe]
        self.assertEqual(shares, sorted(shares), "a larger declared share must be a larger derived rate")
        self.assertEqual(times, sorted(times, reverse=True),
                         "editing the declared ratio did not move the measured cost")

    def test_removing_the_spine_path_raises_instead_of_routing_direct(self):
        """ACCEPTANCE (c): the silent direct-link fallback is the bug this bead exists to prevent."""
        acc = _acceptance()
        m = acc.measure_no_silent_fallback()
        self.assertFalse(m["silent_fallback"])
        self.assertEqual(m["outcome"], "raised")
        self.assertIn("no path", m["message"])

    def test_the_committed_record_is_this_tree_s_measurement(self):
        """The artifact's numbers are not prose: metrics.json must equal what the generator derives now."""
        art = REPO / "experiments" / "gpu-sim-vg7i"
        spec = importlib.util.spec_from_file_location("vg7i_gen", art / "gen_metrics.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fresh = json.loads(json.dumps(mod.build()))
        self.assertEqual(json.loads((art / "metrics.json").read_text()), fresh)
        # and the UNMODELLED limitation is stated in the record, not left for a reviewer to find
        self.assertTrue(any("QUEUEING" in u for u in fresh["unmodelled"]))


if __name__ == "__main__":
    unittest.main()


class NcclTopologyTest(unittest.TestCase):
    """Piece 3: NCCL's own view comes from the SAME description, and the gap is stated, not invented."""

    def _topo(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("vg7i_nccl_topo", REPO / "epic_cluster" / "nccl_topo.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_the_xml_covers_exactly_the_description_s_devices_and_racks(self):
        topo = self._topo()
        import xml.etree.ElementTree as ET
        for desc in (spine_leaf.eight_by_eight(), spine_leaf.four_by_eight(), spine_leaf.uneven_6_10()):
            with self.subTest(racks=desc["racks"]):
                xml = topo.emit(desc)
                topo.validate(xml)
                root = ET.fromstring(xml)
                gpus = root.findall(".//gpu")
                self.assertEqual(len(gpus), sum(desc["racks"]))
                numa = [int(g.get("numa")) for g in gpus]
                # one NUMA domain per RACK, in order: the library sees the rack layout our model prices
                self.assertEqual(numa, [r for r, n in enumerate(desc["racks"]) for _ in range(n)])
                buses = [p.get("busid") for p in root.findall(".//pci")]
                self.assertEqual(len(set(buses)), len(buses), "two GPUs share a PCI bus")

    def test_the_xml_vocabulary_is_the_reference_dump_s_and_nothing_else(self):
        """A `<switch>` element does not appear in the captured dump, so emitting one would be invented."""
        topo = self._topo()
        ok = topo.emit(spine_leaf.eight_by_eight())
        topo.validate(ok)
        with self.assertRaises(ValueError) as ctx:
            topo.validate(ok.replace("</cpu>", "  <switch name='leaf0'/>\n  </cpu>"))
        self.assertIn("switch", str(ctx.exception))
        self.assertIn("UNREPRESENTED" if False else "never emits", str(ctx.exception))
        # and the gap is NAMED in the module and in the record rather than left implicit
        self.assertIn("leaf/spine graph", topo.UNREPRESENTED)

    def test_the_header_generator_and_a_description_share_one_emitter(self):
        """'one source' as a property of the code: the old CLI's XML is the shared emitter's output."""
        topo = self._topo()
        import subprocess
        tmp = Path(tempfile.mkdtemp(prefix="vg7i-hdr-"))
        (tmp / "b300_spec.h").write_text(
            "#define B300_NVDEV 8\n#define B300_NODES 4\n#define B300_SM_COUNT 120\n"
            "#define B300_PCI_BUS_BASE 1\n#define B300_PCI_BUS_NODE_STRIDE 32\n")
        r = subprocess.run([sys.executable, str(REPO / "experiments" / "gpu-sim-s2vc" / "gen_topo_xml.py"),
                            str(tmp), str(tmp / "out.xml")], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        derived = topo.from_header(tmp / "b300_spec.h")
        shared = topo.emit(derived, base_bus=derived["base_bus"], node_stride=derived["node_stride"],
                           sm=derived["sm"])
        self.assertEqual((tmp / "out.xml").read_text().strip(), shared.strip())
