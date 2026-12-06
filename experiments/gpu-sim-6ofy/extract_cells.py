#!/usr/bin/env python3
"""gpu-sim-6ofy: extract the 56-cell corpus (a property of a NAMED corpus) into cells.json.

WHY A COPY AND NOT A READ: the corpus lives on gpu-sim-qfgy's branch, which is in flight and may
be reworked at any tip. This artifact's record must be a function of committed bytes in THIS tree,
so the admission re-derivation reads `cells.json` -- a pinned copy carrying (a) the source path,
(b) the source commit, (c) the source blob sha and (d) a sha256 of the exact rows -- and never
reaches across branches at measurement or verification time.

Only the fields the admission rule actually consumes are copied (plus size/grid/block, so the
copy can be checked against the corpus geometry); every copied field is listed in FIELDS and
asserted present, so a source row that loses one fails here instead of silently becoming None
three stages later.

Usage:
    python3 extract_cells.py --src <pair rows.jsonl> --src-commit <sha> --out cells.json
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

FIELDS = ["size", "grid", "block", "kernel_us", "within_std_us", "grid_capped",
          "dispatch_us", "family", "build_idx"]
SIZES_EXPECTED = [1048576, 2097152, 4194304, 8388608, 16777216]


def blob_sha(path):
    return subprocess.run(["git", "hash-object", str(path)], capture_output=True,
                          text=True, check=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--src-commit", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src = Path(args.src)
    raw = src.read_bytes()
    rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    cells = []
    for r in rows:
        missing = [f for f in FIELDS if f not in r]
        if missing:
            raise SystemExit(f"source row lacks {missing}: keys={sorted(r)}")
        cells.append({f: r[f] for f in FIELDS})
    sizes = sorted({c["size"] for c in cells})
    if sizes != SIZES_EXPECTED:
        raise SystemExit(f"corpus sizes {sizes} != expected {SIZES_EXPECTED}")
    geoms = {}
    for c in cells:
        geoms.setdefault(c["size"], set()).add((tuple(c["grid"]), int(c["block"])))
    multi = {s: sorted(g) for s, g in geoms.items() if len(g) != 1}
    if multi:
        raise SystemExit(f"sizes with more than one launch geometry {multi}: "
                         "per-size and per-cell residuals are then not the same quantity")
    out = {
        "bead": "gpu-sim-6ofy",
        "what": "the 56-cell divergent_branch corpus of gpu-sim-qfgy's pair (admission arm of record), "
                "copied field-for-field with provenance",
        "source_path": "experiments/gpu-sim-qfgy/pair_20261206_after.jsonl",
        "source_commit": args.src_commit,
        "source_blob_sha": blob_sha(src),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "fields": FIELDS,
        "geometries": {str(s): {"grid": list(g0[0]), "block": int(g0[1])}
                       for s, g in sorted(geoms.items()) for g0 in [list(g)[0]]},
        "cells": cells,
    }
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"cells.json: {len(cells)} cells, sizes {sizes}, one geometry per size, "
          f"source sha256 {out['source_sha256'][:16]}")


if __name__ == "__main__":
    main()
