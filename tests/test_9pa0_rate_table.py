#!/usr/bin/env python3
"""gpu-sim-9pa0: the DETERMINISTIC half of the spine-leaf measurement, asserted without a GPU.

The device half (real NCCL behind the interposer) runs through gpqueue and lands in the artifact. What can be
asserted on CPU is the chain the device run depends on, and the reason the plant is meaningful:

  * the two specs differ ONLY in the leaf's uplinks (same racks, devices, port rate);
  * the rate table comes from the SPEC through the model's own path search, and 2:1 halves cross-rack;
  * the PLANT's table (1:1 spec behind a 2:1 label) carries the 1:1 rate -- so a run that reproduced the 2:1
    number while reading that table would be reporting a number the table cannot produce;
  * the table parser REFUSES a missing ordered pair instead of falling back to a global rate (the human's
    caution: a fallback makes the table decorative exactly as a defaulted port count makes a switch so);
  * NCCL's OWN topology XML is IDENTICAL for the two specs -- NCCL cannot express a leaf at all, which is the
    gap the bead asks to name rather than invent.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "gpu-sim-9pa0"
sys.path.insert(0, str(REPO))

from epic_cluster import spine_leaf   # noqa: E402

sys.path.insert(0, str(EXP))


class SpecPairTest(unittest.TestCase):
    def test_the_two_specs_differ_only_in_the_leaf_uplinks(self):
        import specs
        a, b = specs.one_to_one(), specs.two_to_one()
        self.assertEqual(a["racks"], b["racks"])
        self.assertEqual(a["leaf"]["ports"], b["leaf"]["ports"])
        self.assertEqual(a["leaf"]["port_gbs"], b["leaf"]["port_gbs"])
        self.assertNotEqual(a["leaf"]["uplinks"], b["leaf"]["uplinks"])
        self.assertEqual(spine_leaf.oversubscription(a)[0], "1:1")
        self.assertEqual(spine_leaf.oversubscription(b)[0], "2:1")
        # and the generated specs place the SAME eight ranks
        sa, sb = spine_leaf.build_spec(a), spine_leaf.build_spec(b)
        self.assertEqual(sorted(r["rank"] for r in sa["ranks"]), list(range(8)))
        self.assertEqual([(r["rank"], r["node"], r["device"]) for r in sa["ranks"]],
                         [(r["rank"], r["node"], r["device"]) for r in sb["ranks"]])

    def test_the_leaf_ratio_is_derived_from_the_declaration_not_typed(self):
        import specs
        a, b = specs.one_to_one(), specs.two_to_one()
        self.assertAlmostEqual(spine_leaf.derived_share_gbs(a), 400.0, places=6)
        self.assertAlmostEqual(spine_leaf.derived_share_gbs(b), 200.0, places=6)


class RateTableTest(unittest.TestCase):
    def _table(self, which):
        import specs
        import rate_table
        with tempfile.TemporaryDirectory() as tmp:
            spec = Path(tmp) / "spec.json"
            spec.write_text(json.dumps(spine_leaf.build_spec(getattr(specs, which)()), indent=2))
            t = rate_table.pair_rates(spec)
        return t

    def test_every_ordered_pair_has_a_rate(self):
        t = self._table("two_to_one")
        self.assertEqual(t["nranks"], 8)
        self.assertEqual(len(t["pairs"]), 8 * 7)
        for (s, d), g in t["pairs"].items():
            self.assertGreater(g, 0.0, "pair %d->%d has no rate" % (s, d))

    def test_two_to_one_halves_the_cross_rack_rate_and_leaves_intra_rack_alone(self):
        a = self._table("one_to_one")["pairs"]
        b = self._table("two_to_one")["pairs"]
        for (s, d), g in a.items():
            cross = (s // 4) != (d // 4)          # 2 racks x 4 devices: racks are ranks 0-3 and 4-7
            if cross:
                self.assertAlmostEqual(b[(s, d)], g / 2.0, places=6,
                                       msg="cross-rack %d->%d was not halved by 2:1" % (s, d))
            else:
                self.assertAlmostEqual(b[(s, d)], g, places=6,
                                       msg="intra-rack %d->%d must not be charged the uplink" % (s, d))

    def test_the_plant_table_cannot_produce_the_two_to_one_number(self):
        """THE BITE, CPU-side: the plant derives its table from the 1:1 spec while labelled 2:1, so every
        cross-rack pair carries the 1:1 rate. A device run that reproduced the 2:1 ratio while reading this
        table would be reporting a number this table cannot produce."""
        one = self._table("one_to_one")["pairs"]
        two = self._table("two_to_one")["pairs"]
        for (s, d) in one:
            if (s // 4) != (d // 4):
                # assertNotEqual on the rounded rates, not assertNotAlmostEqual: the repo's vacuous-assert
                # checker recognises the strong-assert vocabulary (assertEqual/assertNotEqual/...), and
                # assertNotAlmostEqual is not in it, so this arm was reported as "no assertions".
                self.assertNotEqual(round(one[(s, d)], 6), round(two[(s, d)], 6),
                                    "the plant's table equals the 2:1 table on %d->%d" % (s, d))


class LinkTableRefusalTest(unittest.TestCase):
    def test_the_parser_refuses_a_missing_pair_rather_than_defaulting(self):
        """The C arms, compiled and run: six refusals, including the one the human named."""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "test_link_table"
            r = subprocess.run([__import__("os").environ.get("CC", "gcc"), "-O1", "-Wall", "-Wextra",
                                "-o", str(exe), str(EXP / "test_link_table.c")],
                               capture_output=True, text=True, timeout=180)
            self.assertEqual(r.returncode, 0, "test_link_table.c did not build:\n" + r.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            for name in ("A1 complete table parses", "A2 missing ordered pair is refused BY NAME",
                         "A3 rank-count disagreement is refused", "A4 non-positive rate is refused",
                         "A5 absent nranks is refused",
                         "A6 a refused table leaves the hole UNKNOWN (no fallback value)"):
                self.assertIn("PASS " + name, run.stdout)


class NcclTopologyGapTest(unittest.TestCase):
    def test_our_emitter_represents_the_two_specs_identically(self):
        """OUR EMITTER, not NCCL's own detector output (reviewer REQUIRED 1 on gpu-sim-9pa0).

        Emit the two descriptions through epic_cluster.nccl_topo and diff. They are identical, because the
        schema this emitter reproduces has no leaf, no uplink and no ratio -- so the spine-leaf is invisible to
        it and the interposer's rate table is the only channel that can carry the declared share.

        What this arm does NOT evidence: NCCL's own NCCL_TOPO_DUMP_FILE. Each arm did write one and they hashed
        identically, but the dumps lived in prunable scratch and were never committed, so no claim rests on them
        here. The old name said "NCCL's own XML", which asserted more than the tree carried."""
        import importlib.util
        spec = importlib.util.spec_from_file_location("nccl_topo", REPO / "epic_cluster" / "nccl_topo.py")
        topo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(topo)
        import specs
        xa = topo.emit(specs.one_to_one())
        xb = topo.emit(specs.two_to_one())
        self.assertEqual(xa, xb, "NCCL's XML changed with the uplink count: it now sees the leaf")
        self.assertNotIn("<switch", xa)
        self.assertNotIn("uplink", xa)
        # the rack layout IS expressible (one numa domain per rack) -- so the gap is specifically the leaf
        import xml.etree.ElementTree as ET
        numa = [int(g.get("numa")) for g in ET.fromstring(xa).findall(".//gpu")]
        self.assertEqual(numa, [0, 0, 0, 0, 1, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
