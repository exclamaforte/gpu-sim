#!/usr/bin/env python3
"""gpu-sim-0bxq: the three-outcome provenance rule, MEASURED against a controlled store.

The check under test is scripts/check_gpu_spawns.py, on a synthetic artifact tree so the
retention boundary is a fact we set rather than a fact the host happens to have.

  case 1  an id whose record EXISTS                    -> verified   (violations: 0, notes: 0)
  case 2  an id OLDER than the store's oldest record    -> unverifiable-now (violations: 0, notes: 1,
                                                          and the note names the id and the boundary)
  case 3  an id INSIDE the window with no record        -> FAILURE    (violations: 1, notes: 0)
  case 4  an artifact that EMBEDS its job record, store EMPTY -> verified from its own bytes
                                                          (violations: 0, notes: 0)
  case 5  the same embedded record with ONE EDITED FIELD -> FAILURE   (the digest is checked)

Every expectation is ASSERTED here, and metrics.json is written from the counts -- a record that
cannot fail is not a record (PI rule B).
"""
import hashlib
import json
import os
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
BOUNDARY = "20261205t073615-890b0c70"
PRUNED = "20261130t182301-1d49dadb"
IN_WINDOW = "20261206t101010-abcdef01"

MEASURE_PY = (
    "import subprocess, sys\n"
    "BIN = '/opt/x/allreduce_test_size'\n"
    "def go():\n"
    "    return subprocess.run([sys.executable, 'scripts/gpu_run.sh', '180s',\n"
    "                           '--job-file', 'jobs.txt', '-L', 'bead', '--', BIN])\n")


def _tree(root, entry):
    d = pathlib.Path(root) / "tree"
    bead = d / "experiments" / "bead"
    bead.mkdir(parents=True)
    (bead / "measure.py").write_text(MEASURE_PY)
    (bead / "job.json").write_text(json.dumps({"jobs": [entry]}) + "\n")
    return d


def _store(root, ids):
    s = pathlib.Path(root) / "store"
    s.mkdir()
    for jid in ids:
        (s / (jid + ".json")).write_text(json.dumps({"job_id": jid, "exit_code": 0}) + "\n")
    return s


def _run_case(root, entry, store_ids):
    sys.path.insert(0, str(REPO / "scripts"))
    os.environ["QGPU_JOB_STORE"] = str(_store(root, store_ids))
    import importlib
    import check_gpu_spawns as guard
    importlib.reload(guard)
    notes = []
    bad = guard.check(str(_tree(root, entry)), notes)
    return bad, notes


def main(argv):
    measure = "--measure" in argv
    root = REPO / ".lab" / "tmp" / "0bxq-arms"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)

    canon = json.dumps({"job_id": PRUNED, "exit_code": 0, "command": "stub", "wall_s": 1.5},
                       sort_keys=True, separators=(",", ":"))
    good_embed = {"job_id": PRUNED,
                  "job_record": {"job_id": PRUNED, "exit_code": 0, "command": "stub", "wall_s": 1.5},
                  "job_record_sha256": hashlib.sha256(canon.encode()).hexdigest()}
    bad_embed = dict(good_embed, job_record=dict(good_embed["job_record"], wall_s=99.0))

    cases = [
        ("resolves", {"job_id": BOUNDARY}, [BOUNDARY], 0, 0),
        ("pruned", {"job_id": PRUNED}, [BOUNDARY], 0, 1),
        ("inside_window_absent", {"job_id": IN_WINDOW}, [BOUNDARY], 1, 0),
        ("embedded_empty_store", good_embed, [], 0, 0),
        ("embedded_tampered", bad_embed, [], 1, 0),
    ]
    results = []
    failures = 0
    for name, entry, store_ids, want_bad, want_notes in cases:
        sub = root / name
        sub.mkdir()
        bad, notes = _run_case(sub, entry, store_ids)
        ok = len(bad) == want_bad and len(notes) == want_notes
        failures += 0 if ok else 1
        print("CASE %-22s violations=%d notes=%d  expected violations=%d notes=%d  %s"
              % (name, len(bad), len(notes), want_bad, want_notes, "OK" if ok else "MISMATCH"))
        for b in bad:
            print("    VIOLATION: %s" % b.replace(str(REPO), "<tree>"))
        for n in notes:
            print("    NOTE: %s" % n.replace(str(REPO), "<tree>"))
        if name == "pruned":
            named = bool(notes) and PRUNED in notes[0] and BOUNDARY in notes[0]
            failures += 0 if named else 1
            print("    BOUNDARY NAMED (id AND oldest record): %s" % ("YES" if named else "NO"))
        results.append({"case": name, "violations": len(bad), "notes": len(notes),
                        "expected_violations": want_bad, "expected_notes": want_notes,
                        "ok": ok})

    shutil.rmtree(root)
    print()
    print("RESULT: %s (%d case(s) mismatched)" % ("PASS" if failures == 0 else "FAIL", failures))
    if measure:
        metrics = {"bead": "gpu-sim-0bxq", "gpu_used": False, "cpu_only": True,
                   # The gate citation is DECLARED, not claimed: this record is a CPU-only
                   # measurement of scripts/check_gpu_spawns.py against a synthetic store, and
                   # the gate that would cite a tip is requested separately by the pre-submit
                   # path. A record that named a gate run it did not have would be the defect
                   # this bead exists to fix, one level over (gpu-sim-ptr5's convention).
                   "gate": "none -- CPU-only change to the provenance checker; no gate run is "
                           "claimed by this record (the pre-submit gate is requested separately)",
                   "retention_boundary": BOUNDARY, "cases": results,
                   "mismatches": failures}
        (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
        print("wrote metrics.json")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
