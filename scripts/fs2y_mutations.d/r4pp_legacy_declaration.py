"""gpu-sim-r4pp: put tbc7's LEGACY measure.json schema back.

The defect the bead fixes: a string command and tree-relative output paths, predating the copy
contract -- the stage runs the command with cwd = a copy of the artifact, so
"experiments/gpu-sim-tbc7/metrics.json" cannot resolve and the declared output never appears.
This mutation restores the exact pre-fix declaration, so
tests/test_r4pp_declaration_truth.py::test_every_declaration_has_the_kind_the_bead_decided
must FAIL BY ASSERTION (the audit names "legacy schema" and the tree-relative output).

The mutant changes the target's byte length (the legacy file is shorter), so 96uk's
same-length trap does not apply.
"""
MUTATIONS = {
    "r4pp_legacy_declaration":
        "r4pp: tbc7's measure.json regresses to the legacy schema (string command, tree-relative output)",
}

LEGACY = """{
  "bead": "gpu-sim-tbc7",
  "mode": "log-derived",
  "hypothesis": "the alias-free template lets the validated 7q3w.5 demo complete; the same control segfaults on main",
  "inputs": [
    "experiments/gpu-sim-7q3w.4/probe_vdev.py",
    "experiments/gpu-sim-tbc7/output.log"
  ],
  "outputs": [
    "experiments/gpu-sim-tbc7/metrics.json"
  ],
  "command": "python3 experiments/gpu-sim-tbc7/gen_metrics.py --check",
  "device_job": "20261204t001259-d82769bb"
}
"""


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-tbc7", "measure.json")
    backup = open(path).read()
    if '"command": [' not in backup or '"gpu": false' not in backup:
        raise RuntimeError(
            "r4pp mutation did not apply: tbc7's measure.json is not the migrated declaration "
            "this plant reverts")
    with open(path, "w") as f:
        f.write(LEGACY)
    return backup, path
