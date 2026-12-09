#!/usr/bin/env python3
"""gpu-sim-etof: is the whole model_facts drift caused by 8a17f45d's FABRICS table?

Run with cwd = a disposable worktree at the branch tip (scripts/disposable_worktree.sh).
It restores the two pre-8a17f45d values in epic_cluster/nccl_cost.py, regenerates the
facts with the real generator, and asserts the result equals the COMMITTED-BEFORE
artifact (the branch's merge-base with main) on every leaf outside the appended block
and the retirement list.

If this prints numeric_differences=0, the 26 numeric key paths are attributable to that
one commit and not to the link_model rewrite or the spec additions. If it prints
anything else, the causal claim must be narrowed: the script exits 1.

Usage: causal_in_scratch.py <base-commit> <output-json>
"""
import json
import subprocess
import sys
from pathlib import Path

BASE = sys.argv[1]
OUT = Path(sys.argv[2])

# The exact 8a17f45d hunk, asserted rather than assumed: each line must occur once.
PATCH = [
    ('"nvlink4_h100": {"alpha_s": 1.0e-6, "bw_gbps": 450.0}',
     '"nvlink4_h100": {"alpha_s": 1.5e-6, "bw_gbps": 450.0}'),
    ('"ib_400g":      {"alpha_s": 5.0e-6, "bw_gbps": 50.0}',
     '"ib_400g":      {"alpha_s": 2.5e-6, "bw_gbps": 45.0}'),
]

src = Path("epic_cluster/nccl_cost.py")
text = src.read_text()
for old, new in PATCH:
    if text.count(old) != 1:
        print(f"FAIL: expected exactly one occurrence of {old!r}; found {text.count(old)}")
        sys.exit(1)
    text = text.replace(old, new)
src.write_text(text)
print("patched FABRICS: nvlink4_h100 alpha 1.0e-6 -> 1.5e-6; "
      "ib_400g 5.0e-6/50.0 -> 2.5e-6/45.0")

# The generator's own entry point, the same one a maintainer runs.
r = subprocess.run([sys.executable, "scripts/check_docs_model_numbers.py", "--write"],
                   capture_output=True, text=True)
print(r.stdout, end="")
print(r.stderr, end="", file=sys.stderr)
if r.returncode != 0:
    print(f"FAIL: --write exited {r.returncode}")
    sys.exit(1)

base = json.loads(subprocess.check_output(
    ["git", "show", f"{BASE}:docs/model_facts.json"], text=True))
new = json.load(open("docs/model_facts.json"))
# The two keys excluded BY NAME: the appended bch9 block (retired at this tip) and the
# retirement list (metadata the base predates). Everything else is compared.
for d in (base, new):
    d.pop("fabric_band_robustness", None)
    d.pop("_retired_fact_blocks", None)


def leaves(o, path=""):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items():
            out.update(leaves(v, f"{path}.{k}" if path else k))
    elif isinstance(o, list):
        out[path] = json.dumps(o, sort_keys=True)
    else:
        out[path] = o
    return out


lb, ln = leaves(base), leaves(new)
paths = sorted(set(lb) | set(ln))
diffs = [p for p in paths if lb.get(p) != ln.get(p)]
numeric_diffs = [p for p in diffs
                 if isinstance(lb.get(p), (int, float)) or isinstance(ln.get(p), (int, float))]
print(f"compared {len(paths)} leaves; differences={len(diffs)}; "
      f"numeric_differences={len(numeric_diffs)}")
for p in diffs[:20]:
    print(f"  {p}: base={lb.get(p)!r} reverted={ln.get(p)!r}")

result = {
    "base_commit": BASE,
    "reverted_fabrics": {
        "nvlink4_h100": {"alpha_s": 1.5e-6, "bw_gbps": 450.0},
        "ib_400g": {"alpha_s": 2.5e-6, "bw_gbps": 45.0},
    },
    "change_attributed": "8a17f45d (gpu-sim-3v6d.5): nvlink4_h100 alpha 1.0e-6, "
                         "ib_400g 5.0e-6/50.0",
    "compared_leaves": len(paths),
    "differences": len(diffs),
    "numeric_differences": len(numeric_diffs),
    "diff_paths": diffs,
    "verdict": "ok" if not diffs else "mismatch",
}
OUT.write_text(json.dumps(result, indent=2) + "\n")
print(f"wrote {OUT}")
sys.exit(0 if not diffs else 1)
