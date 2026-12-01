"""Collect enf/pred table for gpu-sim-43hn (single-collective regime)."""
import json, re, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
import importlib.util
spec = importlib.util.spec_from_file_location("t", os.path.join(os.path.dirname(__file__), "..", "..", "tests", "test_3v6d3_nccl_enforce.py"))
# can't import test module directly (pytest fixtures); instead replicate via exec of function
src = open(os.path.join(os.path.dirname(__file__), "..", "..", "tests", "test_3v6d3_nccl_enforce.py")).read()
# extract _run_once by exec in a namespace with needed imports
ns = {"__file__": os.path.join(os.path.dirname(__file__), "..", "..", "tests", "test_3v6d3_nccl_enforce.py")}
# gpu-sim-43hn N3: the marker is OWNED by the test file (RUN_ONCE_SPLIT_MARKER) and asserted
# there, so a rename breaks the owner's suite rather than the collector's KeyError path.
_marker = re.search(r'^RUN_ONCE_TEST_NAME = "(.*)"$', src, re.M)
if _marker is None:
    raise SystemExit("collect_table.py: tests/test_3v6d3_nccl_enforce.py no longer defines "
                     "RUN_ONCE_TEST_NAME; the splice below cannot be aimed")
marker_text = "def %s():" % _marker.group(1)
if src.count(marker_text) != 1:
    raise SystemExit("collect_table.py: the split marker %r appears %d times, expected exactly 1"
                     % (marker_text, src.count(marker_text)))
exec(compile(src.split(marker_text)[0], "mod", "exec"), ns)
_run_once = ns["_run_once"]

SHAPES = [1 << s for s in range(20, 28)]
NRANKS = [2, 4, 8]
rows = []
for N in SHAPES:
    for nr in NRANKS:
        samples = []
        for _ in range(3):
            delta, rec = _run_once(N, nr, return_rec=True)
            samples.append((delta, rec))
            rows.append({
                "N": N,
                "nranks": nr,
                "sample_delta_pct": round(delta, 4),
                "predicted_s": rec["predicted_s"],
                "enforced_s": rec["enforced_s"],
                "grank": rec.get("grank"),
            })
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "contention_table.json")
# Print a path relative to the repo: output.log is a committed artifact, and an
# artifact must not name the checkout it was produced in (gpu-sim-u6j5).
_root = os.path.join(os.path.dirname(__file__), "..", "..")
with open(out, "w") as f:
    json.dump({"regime": "single-collective, contention-free (one ncclAllReduce records one collective; nr changes model log-n and per-rank bytes, not concurrent transfers)",
               "rows": rows}, f, indent=2)
print("wrote", os.path.relpath(out, _root), "rows", len(rows))
