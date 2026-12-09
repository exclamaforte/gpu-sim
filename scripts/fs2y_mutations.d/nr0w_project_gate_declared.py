"""nr0w plant: drop the declared project gate, restoring the measured hole.

With presubmit.project_gate absent, the harness presubmit reports "project gate: skipped
loudly" and grades ok from its own lint -- which is exactly how gpu-sim-eedx at 52f24ef0
arrived with ok=true while this repo's "deletes landed" stage was red. The bound test must
go RED under this plant; if it stays green the row proves nothing.
"""
MUTATIONS = {"nr0w_project_gate_declared":
             "the presubmit declares the repo's own deletion checker, so ok is derived "
             "from a gate that runs"}


def apply(root):
    import json
    import os
    path = os.path.join(str(root), "lab.gate.json")
    with open(path) as f:
        backup = f.read()
    policy = json.loads(backup)
    pre = policy.get("presubmit") or {}
    assert "project_gate" in pre, ("plant site missing", sorted(pre))
    del pre["project_gate"]
    policy["presubmit"] = pre
    with open(path, "w") as f:
        json.dump(policy, f, indent=2)
        f.write("\n")
    return backup, path
