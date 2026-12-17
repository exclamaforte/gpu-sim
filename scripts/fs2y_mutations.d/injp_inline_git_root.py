"""injp: put the inline git-root declaration back into ntf6's measure.json.

The pre-fix gpu-sim-ntf6/measure.json declared `bash -lc 'cd "$(git rev-parse
--show-toplevel)" && ... bash experiments/gpu-sim-ntf6/run.sh'`. That body lives
in a JSON argument, not a .sh file; the extended static guard must inspect
declared command strings and inline shell bodies directly and catch this. This
mutation restores that declaration as a negative control for
test_no_artifact_script_asks_git_for_the_tree; restored, the guard passes.
"""
MUTATIONS = {
    "injp_inline_git_root":
        "injp: ntf6 declaration asks git for the tree via inline bash -lc",
}

OLD_BODY = (
    'cd "$(git rev-parse --show-toplevel)" && bash scripts/gpu_run.sh 10m '
    "-L 'ntf6: record re-execution (pre-submit)' -- "
    "bash experiments/gpu-sim-ntf6/run.sh"
)


def apply(root):
    import json
    import os
    path = os.path.join(root, "experiments", "gpu-sim-ntf6", "measure.json")
    body = open(path).read()
    data = json.loads(body)
    cmd = data.get("command") or data.get("commands")
    if (not isinstance(cmd, list) or len(cmd) < 3 or cmd[0] != "bash"
            or cmd[1] != "-lc" or "rev-parse" in cmd[2]):
        raise RuntimeError("injp inline mutation did not apply: command shape moved "
                           "(re-point the mutation)")
    data["command"] = ["bash", "-lc", OLD_BODY]
    with open(path, "w") as f:
        f.write(json.dumps(data, indent=2) + "\n")
    return body, path
