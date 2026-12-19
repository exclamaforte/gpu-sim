"""1u8n: re-attribute 1.7-3.5x to the 25.0 GB/s constant in both places.

Restores gpu-sim-4z2e's stale wording that read 1.7-3.5x as the gap to the
modelled 25.0 GB/s constant, instead of separating the pinned/pageable ratio
(1.73x/3.49x) from the constant/pageable ratio (1.70x/2.88x).

Bound test: tests/test_1u8n_pcie_scope_wording.py::test_pcie_ratios_are_attributed_to_the_right_baseline
fails by assertion.

The replacement is shorter than the corrected wording, changing the target's
byte length (gpu-sim-96uk).
"""
import os

MUTATIONS = {
    "1u8n_pcie_ratio_attribution":
        "1u8n: 1.7-3.5x pageable slowdown attributed to the 25.0 GB/s constant again",
}


def apply(root):
    path = os.path.join(root, "epic_cluster", "nccl_cost.py")
    backup = open(path).read()
    new_doc = (
        "Memory pinning is also not modelled: `pcie5_x16` prices PINNED-memory traffic,\n"
        "while measured pageable host traffic is 1.73x (H2D) to 3.49x (D2H) slower than\n"
        "the measured pinned rate, and pricing it at the modelled 25.0 GB/s constant is\n"
        "1.70x (H2D) to 2.88x (D2H) too fast (gpu-sim-4z2e; gpu-sim-aiy1).\n"
    )
    old_doc = (
        "Memory pinning is also not modelled: `pcie5_x16` prices PINNED-memory traffic,\n"
        "while pageable host traffic is 1.7-3.5x slower (gpu-sim-4z2e; gpu-sim-aiy1).\n"
    )
    new_comment = (
        "    # The pinned/pageable ratio is 1.73x (H2D) to 3.49x (D2H); pricing a\n"
        "    # pageable buffer at this 25.0 GB/s constant is 1.70x (H2D) to 2.88x (D2H)\n"
        "    # too fast (under-predicts transfer time by that factor). No pinned/pageable\n"
        "    # switch is modelled here.\n"
    )
    old_comment = (
        "    # Pageable host traffic is 1.7x (H2D) to 3.5x (D2H) slower, so pricing a\n"
        "    # pageable buffer with this constant under-predicts transfer time by that\n"
        "    # factor. No pinned/pageable switch is modelled here.\n"
    )
    if backup.count(new_doc) != 1:
        raise RuntimeError("1u8n_pcie_ratio_attribution: corrected docstring block not found")
    if backup.count(new_comment) != 1:
        raise RuntimeError("1u8n_pcie_ratio_attribution: corrected comment block not found")
    mutated = backup.replace(new_doc, old_doc, 1).replace(new_comment, old_comment, 1)
    if mutated == backup or len(mutated.encode()) == len(backup.encode()):
        raise RuntimeError("1u8n_pcie_ratio_attribution: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
