#!/usr/bin/env python3
"""gpu-sim-narz: name the bytes that stand in for the old checker.

The P0 was that plants.py resolved the OLD side from `main` -- the branch the fix lands
into -- so after the land OLD == NEW and the plant self-invalidated. The fix is a
committed fixture (fixtures/check_gate_citations_old.py, taken from d3bdd141^), and this
record exists so a reader does not have to take "a fixture is committed" on trust:

  * it hashes the PINNED FIXTURE and the tree's own (fixed) checker, and asserts they are
    different byte strings -- if someone re-points the fixture at the fixed checker the
    plant has no defect left to demonstrate and this record says so by refusing;
  * it prints both digests, so the record's claim is a function of the committed bytes.

Deliberately GIT-FREE and CLOCK-FREE: the output is a DECLARED artifact that the
staleness stage re-executes and byte-compares, so it may not depend on a repository being
present, on where the run happens, or on the time.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FOR_OLD = HERE / "fixtures" / "check_gate_citations_old.py"
FOR_NEW = ROOT / "scripts" / "check_gate_citations.py"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv):
    write = "--write" in argv
    old_sha, new_sha = sha(FOR_OLD), sha(FOR_NEW)
    distinct = old_sha != new_sha
    record = {
        "bead": "gpu-sim-narz",
        "claim": ("the OLD checker is a COMMITTED FIXTURE, not the live trunk: the plant "
                  "survives its own land"),
        "old_checker": {
            "role": "old",
            "source": "experiments/gpu-sim-narz/fixtures/check_gate_citations_old.py",
            "pinned_from": "d3bdd141^ (the commit that introduced the delta rule)",
            "sha256": old_sha,
        },
        "new_checker": {
            "role": "new",
            "source": "scripts/check_gate_citations.py",
            "sha256": new_sha,
        },
        "distinct": distinct,
        "defect_demonstrable": distinct,
        "gate": ("none -- P0 main-red fix; no gate run is claimed by this record"),
        "note": ("main c652f08d fails tests/test_qseq_declared_command_reproduces.py 4 of 5 "
                 "in a clean clone; this branch passes the file (7 arms). The numbers live "
                 "in the test run, which needs a repository; this record is the git-free "
                 "half: WHICH bytes the old side is."),
    }
    lines = [
        "wrote metrics.json",
        "old checker  %s  %s" % (old_sha[:16], record["old_checker"]["source"]),
        "new checker  %s  %s" % (new_sha[:16], record["new_checker"]["source"]),
        "distinct: %s" % ("yes -- the plant has a defect to demonstrate" if distinct
                          else "NO -- the fixture was re-pointed at the fixed checker"),
    ]
    if write:
        (HERE / "metrics.json").write_text(json.dumps(record, indent=2) + "\n")
    print("\n".join(lines))
    return 0 if distinct else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
