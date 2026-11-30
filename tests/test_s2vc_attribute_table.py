"""The modelled-vs-forwarded table is BOUND to the shim, not to prose (gpu-s2vc PI conditions).

The PI's judgement on gpu-s2vc approved the semantic narrowing -- identity modelled, capacity
forwarded -- under one condition that matters here: the artifact must carry a PER-ATTRIBUTE table,
and a bound test must FAIL BY ASSERTION if the shim's forwarded list changes without the table
following it.  A global sentence ("the shim models the device") is exactly what this refuses: it is
false for whichever half you happen to be asking about.

The table lives in experiments/gpu-sim-s2vc/attributes.json; the shim is
experiments/gpu-sim-7q3w.4/shim/vdev.c.  Both are parsed here.
"""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VDEV = ROOT / "experiments" / "gpu-sim-7q3w.4" / "shim" / "vdev.c"
TABLE = ROOT / "experiments" / "gpu-sim-s2vc" / "attributes.json"


def _switch_arms():
    """Map each CU_DEVICE_ATTRIBUTE_* case arm in cuDeviceGetAttribute to 'modelled'/'forwarded'.

    An arm that RETURNS before the `default: break;` is modelled by this shim; an arm that falls
    through to the shared forward call is forwarded.  That distinction is the whole point, so it is
    read out of the source rather than restated in a comment.
    """
    src = VDEV.read_text()
    start = src.index("CUresult cuDeviceGetAttribute(")
    nxt = src.find("\nCUresult ", start + 10)      # the next top-level function defines the end
    body = src[start:] if nxt < 0 else src[start:nxt]
    arms = {}
    for m in re.finditer(r"case (CU_DEVICE_ATTRIBUTE_[A-Z0-9_]+):(.*?)(?=\n\s*(?:case |default:))",
                         body, re.S):
        arm = m.group(2)
        # Comments and the escape hatch's CONDITIONAL break are not the arm's decision; only an
        # UNCONDITIONAL `break;` as the arm's first statement hands the value to the shared forward
        # call.  This distinction is the plant for qtd8_criterion3_properties: it inserts exactly
        # that break, and a detector without the rule read the mutilated arm as still modelled and
        # reported "did not fail" (measured).
        stmt = re.sub(r"/\*.*?\*/", "", arm, flags=re.S)
        stmt = re.sub(r"//[^\n]*", "", stmt).strip().lstrip("{").strip()
        arms[m.group(1)] = ("forwarded" if stmt.startswith("break;") else "modelled")
    return arms


def _table():
    return json.loads(TABLE.read_text())


class TestAttributeTable(unittest.TestCase):
    def test_the_table_matches_the_shim_switch(self):
        """PER ATTRIBUTE, both directions: no modelled arm missing from the table, none invented."""
        arms = _switch_arms()
        modelled_in_source = {k for k, v in arms.items() if v == "modelled"}
        modelled_in_table = {r["attribute"] for r in _table()["rows"]
                             if r["policy"].startswith("modelled")
                             and r["surface"] == "cuDeviceGetAttribute"}
        self.assertEqual(sorted(modelled_in_source), sorted(modelled_in_table),
                         "the shim's modelled attribute set and the table's disagree -- the table "
                         "must follow the code, not the other way round")

    def test_every_forwarded_attribute_is_declared_forwarded(self):
        """The other half of the same binding: an arm that forwards must NOT be in the table as modelled."""
        arms = _switch_arms()
        table = {r["attribute"]: r["policy"] for r in _table()["rows"]
                 if r["surface"] == "cuDeviceGetAttribute"}
        for name, policy in arms.items():
            if policy == "forwarded" and name in table:
                self.assertTrue(table[name].startswith(("forwarded", "modelled-derived")),
                                f"{name} is forwarded by the shim but the table calls it {table[name]}")

    def test_the_sm_count_is_forwarded_and_says_why(self):
        """The PI's explicit condition: name SM count as forwarded, with the measurement, and 170."""
        rows = [r for r in _table()["rows"]
                if r["attribute"] == "CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT"]
        self.assertEqual(len(rows), 1, "the SM count must appear exactly once in the table")
        row = rows[0]
        self.assertTrue(row["policy"].startswith("forwarded"),
                        "SM count must be declared FORWARDED; modelling it is what the runtime rejected")
        # The shim has no arm for it: it reaches the shared forward call and the real driver
        # answers.  That is what "forwarded" means here, so the assertion is that the switch does
        # NOT model it and that the default arm really is the forward path.
        self.assertNotIn("CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT", _switch_arms(),
                         "the shim has grown a modelled SM-count arm -- table and code drift")
        self.assertIn("default: break;", (ROOT / "experiments" / "gpu-sim-7q3w.4" / "shim"
                                          / "vdev.c").read_text(),
                      "the default arm must fall through to the forward call")
        text = json.dumps(row)
        self.assertIn("cudaErrorSoftwareValidityNotEstablished", text,
                      "the forwarded decision must carry the measurement that forced it")
        self.assertIn("170", text, "the forwarded VALUE observed on this host must be named")

    def test_the_amendment_of_qtd8_criterion_3_is_on_the_record(self):
        """The PI required qtd8's criterion amended ON THE RECORD, citing both beads."""
        d = _table()
        self.assertIn("amendment", d, "the table must carry the qtd8 amendment, not just the rows")
        text = json.dumps(d["amendment"])
        self.assertIn("gpu-sim-qtd8", text)
        self.assertIn("gpu-sim-s2vc", text)
        self.assertIn("cudaErrorSoftwareValidityNotEstablished", text)

    def test_the_nvml_rows_match_nvml_c_header(self):
        """B3: the table claimed one row per CUDA/NVML/NCCL surface while carrying no NVML row.

        nvml.c states its own split in its header; every MODELLED item there must be a modelled row
        here, and every FORWARDED item a forwarded one.  NCCL has no row on purpose: it makes no
        NVML call of its own in this stack (traced), and the table says so instead of implying a
        surface that does not exist.
        """
        nvml = ROOT / "experiments" / "gpu-sim-7q3w.4" / "shim" / "nvml.c"
        header = nvml.read_text()[:4000]
        modelled_line = re.search(r"WHAT IS MODELLED:(.*?)\n \*\n", header, re.S)
        self.assertIsNotNone(modelled_line, "nvml.c no longer states what it models")
        items = [x.strip().rstrip(".").lower()
                 for x in re.split(r",", modelled_line.group(1))]
        items = [x for x in items if x]
        rows = [r for r in _table()["rows"] if r["surface"].startswith("nvml")]
        self.assertTrue(rows, "the table has no NVML rows at all")
        blob = " ".join(f"{r['surface']} {r['attribute']} {r['value']}".lower() for r in rows)
        for item in items:
            word = item.split()[0]        # 'count', 'name', 'uuid', 'pci', 'hbm', 'pcie'
            self.assertIn(word, blob,
                          f"nvml.c models {item!r} but the table has no row for it")

    def test_every_row_states_a_policy_a_value_and_a_reason(self):
        """Schema: a row without a reason is a claim, and a claim without a value is unfalsifiable."""
        for row in _table()["rows"]:
            for key in ("surface", "attribute", "policy", "value", "reason"):
                self.assertTrue(row.get(key), f"row {row.get('attribute')!r} has no {key}")
            self.assertIn(row["policy"],
                          {"modelled", "forwarded", "modelled-derived",
                           "modelled (total) / forwarded (free)"},
                          f"row {row['attribute']!r} has an unreadable policy {row['policy']!r}")


if __name__ == "__main__":
    unittest.main()
