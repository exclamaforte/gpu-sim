"""gpu-sim-jg22: the 7q3w.4 launchers must opt each child into ITS node's view.

s2vc (9acafbe5) made the shim's per-node view OPT-IN via VDEV_VIEW_NODE: unset
means "the whole 64-device cluster" (the earlier behaviour).  The 7q3w.4 probes
pre-date that change and set only VDEV_NODE, so on current main every node and
every rank saw all 64 devices and the deliverable's isolation checks
(every_process_sees_8, each_child_has_8_ids, bus_set_is_d1_exact,
nodes_have_distinct_first_bus) could not pass.  jg22's first re-capture
reproduced that failure; the witness is committed at
experiments/gpu-sim-jg22/witness-increment1-unwired.log, and the regression is
gpu-sim-ox7m.

THE ASSERTION IS STRUCTURAL, NOT A GREP.  Each launcher's CHILD environment must
give VDEV_VIEW_NODE the SAME expression it gives VDEV_NODE: the view node is the
device node, including in the A2 negative control where both are pinned to one
node (that control must still fail its isolation checks, which it does by
pinning BOTH).  A launcher that sets one key without the other, or that points
the view at a different node, fails here.

The probe modules are scripts whose child programs are strings and whose
environment is built in main(), so this reads the module's AST rather than
importing (importing would build the shims and run torch).
"""
import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
EXPERIMENT = REPO / "experiments" / "gpu-sim-7q3w.4"
LAUNCHERS = (
    "probe_nodes.py",
    "probe_concurrent.py",
    "probe_distributed.py",
    "probe_training.py",
)


def child_env_assignments(path):
    """{key: {source expression, ...}} for `env["KEY"] = expr` sites in one module."""
    tree = ast.parse(path.read_text(), filename=str(path))
    found = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (isinstance(target, ast.Subscript)
                    and isinstance(target.slice, ast.Constant)
                    and isinstance(target.slice.value, str)):
                found.setdefault(target.slice.value, set()).add(
                    ast.unparse(node.value))
    return found


class TestVdevViewNodeWiring:
    def test_each_launcher_sets_the_view_node_to_the_device_node(self):
        for name in LAUNCHERS:
            env = child_env_assignments(EXPERIMENT / name)
            assert "VDEV_NODE" in env, "%s no longer sets VDEV_NODE per child" % name
            assert "VDEV_VIEW_NODE" in env, (
                "%s sets VDEV_NODE but NOT VDEV_VIEW_NODE: s2vc made the per-node "
                "view opt-in, so every child sees the whole 64-device cluster and "
                "the 7q3w.4 isolation checks cannot pass (gpu-sim-jg22, gpu-sim-ox7m)"
                % name)
            assert env["VDEV_VIEW_NODE"] == env["VDEV_NODE"], (
                "%s gives the child VDEV_NODE=%s but VDEV_VIEW_NODE=%s; the view "
                "node must be the device node (the A2 negative control pins BOTH)"
                % (name, sorted(env["VDEV_NODE"]), sorted(env["VDEV_VIEW_NODE"])))

    def test_the_view_wiring_is_a_real_expression_not_a_constant(self):
        """The child's node is a loop/argument value, never the same constant for all."""
        for name in LAUNCHERS:
            env = child_env_assignments(EXPERIMENT / name)
            for expr in env.get("VDEV_VIEW_NODE", set()):
                assert not (expr.startswith(("'", '"')) or expr.isdigit()), (
                    "%s hard-codes VDEV_VIEW_NODE=%s for every child, which would "
                    "disable isolation just as effectively (gpu-sim-jg22)" % (name, expr))
