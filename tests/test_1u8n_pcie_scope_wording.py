"""gpu-sim-1u8n: keep pinned/pageable and constant/pageable ratios separate.

gpu-sim-4z2e recorded pinned H2D 25.36 / D2H 30.32 GB/s and pageable H2D 14.68 /
D2H 8.68 GB/s, but its wording made 1.7-3.5x read as the gap to the modelled
25.0 GB/s constant.  The 1.73x/3.49x range is pinned-vs-pageable; against the
constant the pageable rates are 1.70x (H2D) / 2.88x (D2H) slower.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NCCL_COST = ROOT / "epic_cluster" / "nccl_cost.py"

# Recorded on RTX 5090 PCIe5 x16, 1 GiB, median of 5, synchronised (gpu-sim-aiy1).
PINNED_H2D, PINNED_D2H = 25.36, 30.32
PAGEABLE_H2D, PAGEABLE_D2H = 14.68, 8.68
CONSTANT = 25.0


def test_pcie_ratios_are_attributed_to_the_right_baseline():
    src = NCCL_COST.read_text()
    assert '"pcie5_x16":    {"alpha_s": 8.0e-6, "bw_gbps": 25.0}' in src

    pp_h2d = f"{PINNED_H2D / PAGEABLE_H2D:.2f}x"
    pp_d2h = f"{PINNED_D2H / PAGEABLE_D2H:.2f}x"
    cp_h2d = f"{CONSTANT / PAGEABLE_H2D:.2f}x"
    cp_d2h = f"{CONSTANT / PAGEABLE_D2H:.2f}x"
    assert (pp_h2d, pp_d2h) == ("1.73x", "3.49x")
    assert (cp_h2d, cp_d2h) == ("1.70x", "2.88x")

    doc_block = (
        "Memory pinning is also not modelled: `pcie5_x16` prices PINNED-memory traffic,\n"
        f"while measured pageable host traffic is {pp_h2d} (H2D) to {pp_d2h} (D2H) slower than\n"
        "the measured pinned rate, and pricing it at the modelled 25.0 GB/s constant is\n"
        f"{cp_h2d} (H2D) to {cp_d2h} (D2H) too fast (gpu-sim-4z2e; gpu-sim-aiy1).\n"
    )
    comment_block = (
        f"    # The pinned/pageable ratio is {pp_h2d} (H2D) to {pp_d2h} (D2H); pricing a\n"
        f"    # pageable buffer at this 25.0 GB/s constant is {cp_h2d} (H2D) to {cp_d2h} (D2H)\n"
        "    # too fast (under-predicts transfer time by that factor). No pinned/pageable\n"
        "    # switch is modelled here.\n"
    )
    assert doc_block in src
    assert comment_block in src

    # The stale attribution (3.5x as the gap to the 25.0 constant) must be gone.
    assert "pageable host traffic is 1.7-3.5x slower" not in src
    assert "Pageable host traffic is 1.7x (H2D) to 3.5x (D2H) slower" not in src
