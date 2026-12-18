"""q2lx: count withheld lines by line text instead of printed positions."""
import os

MUTATIONS = {
    "q2lx_withheld_positions":
        "q2lx withheld count collapses repeated lines by text set (gpu-sim-q2lx)",
}

TARGET = '''    printed_positions = ([i for i, _ in id_hits[-printed_ids:]]
                         if printed_ids else [])
    shown_positions = set(printed_positions) | set(range(total - tail_n, total))
    withheld = total - len(shown_positions)
'''

REPLACEMENT = '''    shown = set(id_lines[-printed_ids:]) | set(lines[-tail_n:])  # MUTATION: text set collapses repeats
    withheld = total - len(shown) if total > len(shown) else 0
'''


def apply(root):
    path = os.path.join(root, "scripts", "gate_stage_report.py")
    backup = open(path).read()
    if backup.count(TARGET) != 1:
        raise RuntimeError("q2lx_withheld_positions: position-count block moved")
    mutated = backup.replace(TARGET, REPLACEMENT, 1)
    if mutated == backup:
        raise RuntimeError("q2lx_withheld_positions: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
