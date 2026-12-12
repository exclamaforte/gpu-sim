#!/usr/bin/env python3
"""gpu-sim-bbx5: the PIN. Re-derives the successor record and fails on drift.

Checks, in order:
  1. the landed records are APPEND-ONLY: their bytes still hash to the values
     the record pinned (a claim to test, not a promise);
  2. the record is CURRENT: regenerating it into a scratch path reproduces it
     byte for byte (every stated number is the generator's output, and the
     generator is deterministic -- no tolerance anywhere);
  3. the code is the FIXED price: the collapsed ring formula is in the Python
     mirror, and the declared measurement base is an ancestor of HEAD;
  4. the record's own counts hang together: n_moved equals the listed fields,
     the named flip is the one that moved, the aggregate is the stated one,
     and bch9's own elq2 cross-check names exactly that flip.

Exit 0 only when every check passes. This REPLACES bch9's run.sh pin, which
xyy1 retired by name (see the record's pins.supersedes).
"""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
RECORD = HERE / "metrics.json"
MIRROR = ROOT / "epic_cluster" / "nccl_cost.py"


def fail(msg):
    print("FAIL: " + msg)
    return 1


def main():
    record = json.loads(RECORD.read_text())

    # 1. append-only: the landed bytes are pinned
    for rel, pin in (record.get("pins") or {}).items():
        if not rel.startswith("experiments/"):
            continue
        path = ROOT / rel
        import hashlib
        got = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        if got != pin:
            return fail(f"landed record {rel} changed: {pin} -> {got} "
                        f"(the landed records are append-only)")
    print("OK: landed bch9+elq2 records are byte-identical to their pins")

    # 2. current: regeneration is byte-equal
    scratch = ROOT / ".lab" / "tmp" / "bbx5-verify" / "metrics.json"
    proc = subprocess.run([sys.executable, str(HERE / "gen_record.py"),
                           str(scratch)], cwd=str(ROOT),
                          capture_output=True, text=True)
    if proc.returncode != 0:
        return fail("the generator failed: " + (proc.stdout + proc.stderr)[-800:])
    if scratch.read_bytes() != RECORD.read_bytes():
        return fail("the committed record is NOT what the generator produces "
                    "on this tree (drift; regenerate it)")
    print("OK: record regenerates byte-identically")

    # 3. the code is the FIXED price
    text = MIRROR.read_text()
    if "steps * alpha + steps * hop_s" not in text:
        return fail("epic_cluster/nccl_cost.py does not charge "
                    "steps*(alpha+hop_s): the record is for the FIXED price")
    base = record["code"]["main"]
    anc = subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor",
                          base, "HEAD"], capture_output=True, text=True)
    if anc.returncode != 0:
        return fail(f"declared measurement base {base} is not an ancestor of "
                    f"HEAD: this tree does not carry the code the record "
                    f"describes")
    print(f"OK: the mirror charges the collapsed price; {base} is an ancestor")

    # 4. the record's counts hang together
    d = record["delta_vs_bch9"]
    if d["n_moved"] != len(d["moved"]):
        return fail("delta_vs_bch9.n_moved does not equal its listed fields")
    d2 = record["delta_vs_elq2"]
    if d2["n_moved"] != len(d2["moved"]):
        return fail("delta_vs_elq2.n_moved does not equal its listed fields")
    if len(d["base_winner_flips"]) != 1:
        return fail("expected exactly ONE base_winner flip on the fixed tree, "
                    f"found {len(d['base_winner_flips'])}")
    flip = d["base_winner_flips"][0]
    if (flip["model"], flip["convention"], flip["batch"]) != (
            "llama3-8b", "ring all_to_all", 1) or flip["old"] != (
            "tp=5 pp=10 cp=16 dp=1 zero=0") or flip["new"] != (
            "tp=2 pp=20 cp=20 dp=1 zero=0"):
        return fail(f"the named flip is not the measured one: {flip}")
    agg = record["aggregate"]["worst_regret_pct_max"]
    if (agg["old"], agg["new"]) != (3.3173, 3.3176):
        return fail(f"the aggregate change is not the measured one: {agg}")
    cross = record["bch9_own_elq2_cross_check"]
    if cross["n_mismatches"] != 1 or not cross["mismatches"]:
        return fail("bch9's own elq2 cross-check must name the ONE mismatch "
                    "the flip creates (measured 0 -> 1)")
    if flip["old"] not in cross["mismatches"][0] or flip["new"] not in \
            cross["mismatches"][0]:
        return fail("the cross-check mismatch does not name both the old and "
                    "the new winner")
    print("OK: counts, the named flip, the aggregate and the cross-check agree")

    print("\nWORKING: bch9+elq2 are re-pinned on the collapsed price "
          f"({d['n_moved']} fields vs bch9, {d2['n_moved']} vs elq2)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
