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

from epic_cluster import fabric_spec, spine_leaf   # noqa: E402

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

    def test_no_switch_port_carries_two_links(self):
        """REQUIRED 1 (reviewer at c713ca0d): a declared port count is only real if the WIRING respects it.

        The first generator wrote {"switch": spine, "port": r} for EVERY uplink of leaf r, so the 8x8 spec put
        32 uplinks on 8 spine ports while declaring 32: the declared count was decorative and the instance was
        not a physically consistent spine-leaf. No test could see it, because the instance arm counts devices.
        """
        import collections
        for name, desc in (("8x8", spine_leaf.eight_by_eight()),
                           ("4x8", spine_leaf.four_by_eight()),
                           ("uneven6x10", spine_leaf.uneven_6_10()),
                           ("1x1", spine_leaf.one_to_one())):
            with self.subTest(instance=name):
                spec = spine_leaf.build_spec(desc)
                declared = {sw["name"]: sw["ports"] for sw in spec["switches"]}
                used = collections.Counter()
                for link in spec["links"]:
                    for end in (link["a"], link["b"]):
                        if "switch" in end and "port" in end:
                            used[(end["switch"], end["port"])] += 1
                twice = {k: n for k, n in used.items() if n > 1}
                self.assertEqual(twice, {}, "a (switch, port) carries more than one link: %r" % twice)
                over = sorted((sw, p) for (sw, p) in used if p >= declared[sw])
                self.assertEqual(over, [], "port index beyond the switch's declared count: %r" % over)
                # and every uplink lands on its OWN spine port, not on a shared one
                uplinks_in = collections.Counter()
                for link in spec["links"]:
                    if "uplink" in link["a"]:
                        uplinks_in[link["b"]["switch"]] += 1
                for sw, n in uplinks_in.items():
                    self.assertLessEqual(n, declared[sw],
                                         "%s receives %d uplinks on %d declared ports" % (sw, n, declared[sw]))

    def test_a_spine_that_cannot_host_its_uplinks_is_refused(self):
        """The port rule's other half: a description whose uplinks cannot each get a port fails loudly."""
        with self.assertRaises(ValueError) as ctx:
            spine_leaf.describe(4, 8, 8, 4, spines=1, spine_ports_per_leaf=2)
        self.assertIn("must cover the uplinks", str(ctx.exception))
        # the same shape with enough ports builds: the refusal is about capacity, not about the shape
        spine_leaf.build_spec(spine_leaf.describe(4, 8, 8, 4, spines=1, spine_ports_per_leaf=4))

    def test_the_committed_specs_equal_the_generator_s_output(self):
        """A committed spec that no longer matches the generator is a stale artifact, not a description."""
        gen = REPO / "specs" / "generated"
        for inst, fn in (("8x8", spine_leaf.eight_by_eight), ("4x8", spine_leaf.four_by_eight),
                         ("uneven6x10", spine_leaf.uneven_6_10), ("1x1", spine_leaf.one_to_one)):
            with self.subTest(instance=inst):
                fresh = spine_leaf.build_spec(fn())
                committed = json.loads((gen / ("spine_leaf_%s.json" % inst)).read_text())
                self.assertEqual(committed, fresh,
                                 "specs/generated/spine_leaf_%s.json is stale: re-run spine_leaf.py" % inst)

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

    def test_the_header_generator_cannot_emit_without_the_shared_emitter(self):
        """The byte-equality arm above cannot see a BYPASS on its own: the pre-vg7i emitter produced the same
        bytes for a uniform header, so a legacy path would pass it. This arm POISONS the shared emitter and
        requires the CLI to fail -- i.e. the CLI has no second way to produce XML."""
        import os
        import subprocess
        with tempfile.TemporaryDirectory(prefix="vg7i-poison-") as tmpd:
            tmp = Path(tmpd)
            (tmp / "b300_spec.h").write_text(
                "#define B300_NVDEV 8\n#define B300_NODES 4\n#define B300_SM_COUNT 120\n"
                "#define B300_PCI_BUS_BASE 1\n#define B300_PCI_BUS_NODE_STRIDE 32\n")
            (tmp / "sitecustomize.py").write_text(
                "import epic_cluster.nccl_topo as t\n"
                "def _boom(*a, **k):\n"
                "    raise RuntimeError('the shared emitter must be consulted')\n"
                "t.emit = _boom\n")
            env = dict(os.environ)
            env["PYTHONPATH"] = str(tmp) + os.pathsep + str(REPO)
            r = subprocess.run([sys.executable, str(REPO / "experiments" / "gpu-sim-s2vc" / "gen_topo_xml.py"),
                                str(tmp), str(tmp / "out.xml")],
                               capture_output=True, text=True, timeout=120, env=env)
            self.assertNotEqual(r.returncode, 0,
                                "the CLI produced XML while the shared emitter was refusing: it must have a "
                                "second emitter of its own\n" + r.stdout + r.stderr)
            self.assertIn("must be consulted", r.stderr + r.stdout)
            self.assertFalse((tmp / "out.xml").exists(), "XML was written without the shared emitter")

if __name__ == "__main__":
    unittest.main()
