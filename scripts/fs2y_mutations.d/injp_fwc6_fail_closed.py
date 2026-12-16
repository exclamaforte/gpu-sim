"""injp: restore fwc6's fail-open empty-backup fallback as a negative control.

The pre-fix experiments/gpu-sim-fwc6/run.sh did `git ... show HEAD:...metrics.json
> backup 2>/dev/null || : > backup`, so a failed (or empty) HEAD read produced an
EMPTY backup that the mismatch branch then copied over metrics.json. This
mutation puts that line back inside the fail-closed markers; the focused
test_injp_fwc6_fail_closed.py then fails because metrics.json is no longer left
byte-identical, while the restored script passes.
"""
MUTATIONS = {
    "injp_fwc6_fail_closed":
        "injp: fwc6 run.sh falls back to an empty backup on git read failure",
}

BEGIN = "# injp-fail-closed: begin"
END = "# injp-fail-closed: end"
OLD = (
    'git -C "$REPO" show HEAD:experiments/gpu-sim-fwc6/metrics.json > "$backup" '
    '2>/dev/null || : > "$backup"\n'
)


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-fwc6", "run.sh")
    body = open(path).read()
    if BEGIN not in body or END not in body or "injp-fail-closed" not in body:
        raise RuntimeError("injp fwc6 mutation did not apply: fail-closed markers moved")
    start = body.index(BEGIN)
    end = body.index(END) + len(END)
    if "|| : > \"$backup\"" in body[start:end]:
        raise RuntimeError("injp fwc6 mutation: fallback already present")
    replacement = BEGIN + "\n" + OLD + END
    backup = body
    with open(path, "w") as f:
        f.write(body[:start] + replacement + body[end:])
    return backup, path
