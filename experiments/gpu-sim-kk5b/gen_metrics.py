"""kk5b evidence: the row is REPLANTED by this repo's own checker, not argued.

What the bead claims: a mutation_plant row is unplantable when the bound test grades a
disposable worktree, because that tree is HEAD and the applier leaves the mutation
UNCOMMITTED in ROOT. kk5b fixes that by syncing ROOT's dirt into the tree, and the row
`kk5b_dirty_state_travels_to_the_worktree` is the liveness claim for the fix.

This script measures three separate things and never rests on a prose claim:

 1. CONVENTIONS (both are gpu-sim on-disk contracts, and both were gate refusals before):
    the registry discovers scripts/fs2y_mutations.d/<key>.json and imports <key>.py for
    apply(root); the ledger row file in tests/fs2y_ledger.d/ is ONE object carrying
    name/test and "verification": "mutation_plant".
 2. The arms in tests/test_kk5b_dirty_sync.py, run as pytest runs them.
 3. The REPLAY: `scripts/check_append_only.py --rows <row>` applies the shard's mutation,
    requires the bound test to go RED, restores, and requires it GREEN again. "bit" means
    the plant was not vacuous.

Two-phase write on purpose: the checker refuses a dirty tree, and the gate's staleness
stage can move the outputs aside before re-executing this file, so the outputs are
rewritten as a stub FIRST (recreating them if they were moved) and only then measured.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROW = "kk5b_dirty_state_travels_to_the_worktree"
SHARD = "kk5b_sync_returns_nothing"


def run(cmd):
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=840)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def _restore_committed(rel):  # injp: rel is resolved against HERE (the copy)
    """Put HEAD's bytes back at `rel` when they differ (or the file is missing)."""
    want = subprocess.run(["git", "show", "HEAD:experiments/gpu-sim-kk5b/" + rel], cwd=str(ROOT),
                          capture_output=True, text=True)
    if want.returncode != 0:
        return  # not committed yet (first generation): nothing to restore
    p = HERE / rel
    cur = p.read_text() if p.exists() else None
    if cur != want.stdout:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(want.stdout)


def _write(metrics, log):
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    (HERE / "output.log").write_text("\n".join(log) + "\n")


def main():
    # Phase A: make the outputs match their COMMITTED bytes (recreating them if the gate's
    # staleness stage moved them aside). The checker below refuses a dirty tree, so a stub
    # here would refuse the replay -- and a stub is not what "clean" means. Restoring HEAD's
    # bytes makes the tree clean again; step C then regenerates the SAME bytes, which is
    # what run.sh's `git diff --exit-code` proves.
    _restore_committed("metrics.json")
    _restore_committed("output.log")

    checks, log = {}, []

    # 1. the registry sees the shard (the <key>.json + <key>.py convention)
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_append_only as C  # noqa: E402
    reg, err = C._load_mutations(str(ROOT))
    muts, mfns = reg if reg else ({}, {})
    checks["registry_loads"] = 1 if err is None else 0
    checks["registry_has_kk5b_mutation"] = 1 if SHARD in muts else 0
    checks["registry_has_kk5b_apply"] = 1 if SHARD in mfns else 0
    checks["registry_total_mutations"] = len(muts)
    log.append("registry: err=%r mutations=%d name=%s apply=%s"
               % (err, len(muts), SHARD in muts, SHARD in mfns))

    # 2. the row file is ONE object with a verification strength
    # The FILE NAME is not the row name here (shard files are named by when they landed),
    # so find the row the way the loader does: parse every shard in the directory.
    row_paths = sorted((ROOT / "tests" / "fs2y_ledger.d").glob("*.json"))
    found = [(p, json.loads(p.read_text())) for p in row_paths]
    mine = [(p, d) for p, d in found if isinstance(d, dict) and d.get("name") == ROW]
    row_path, row = mine[0] if len(mine) == 1 else (None, {})
    checks["row_files_scanned"] = len(found)
    checks["row_found_exactly_once"] = 1 if len(mine) == 1 else 0
    single = bool(mine) and isinstance(row, dict) and "entries" not in row
    checks["row_is_single_object"] = 1 if single else 0
    checks["row_has_name_and_test"] = 1 if (single and row.get("name") and row.get("test")) else 0
    checks["row_verification_is_mutation_plant"] = (
        1 if single and row.get("verification") == "mutation_plant" else 0)
    log.append("row %s: single_object=%s name=%r verification=%r"
               % (ROW, single, row.get("name") if single else None,
                  row.get("verification") if single else None))

    # 3. the arms, exactly as pytest runs them
    rc, out = run([sys.executable, "-m", "pytest", "-q", "tests/test_kk5b_dirty_sync.py"])
    import re
    m = re.search(r"(\d+) passed", out)
    passed = int(m.group(1)) if m else 0
    checks["arms_rc"] = rc
    checks["arms_passed"] = passed
    # The raw pytest tail carries an elapsed time ("5 passed in 0.17s"), which would make
    # this transcript differ on every run; the parsed count is the fact, so only it is kept.
    log.append("arms: rc=%d passed=%d" % (rc, passed))

    # 4. the repo's own replay: plant must BITE, restore must be clean
    rc, out = run([sys.executable, "scripts/check_append_only.py", "--rows", ROW])
    bit = ("plant %s (%s) bit" % (ROW, SHARD)) in out
    ok = "OK: append-only check passed" in out
    checks["replay_rc"] = rc
    checks["replay_plant_bit"] = 1 if bit else 0
    checks["replay_restored_clean"] = 1 if ok else 0
    log.append("replay: rc=%d plant_bit=%s restored_clean=%s" % (rc, bit, ok))
    for ln in out.splitlines():
        if ln.startswith("row " + ROW) or "plant " + ROW in ln or ln.startswith("OK:"):
            log.append("  | " + ln.strip())

    checks["gate"] = "none -- CPU-only repo check, no gate run"
    checks["row"] = ROW
    checks["shard"] = SHARD
    _write(checks, log)
    print("\n".join(log))
    bad = [k for k, v in checks.items()
           if isinstance(v, int) and k.endswith(("_plant_bit", "_apply", "_mutation",
                                                 "_single_object", "_test",
                                                 "_mutation_plant", "loads", "_clean"))
           and v == 0]
    if bad:
        print("kk5b: MEASUREMENT FAILED for %s" % ", ".join(sorted(bad)), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
