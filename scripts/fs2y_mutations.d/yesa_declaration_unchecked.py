MUTATIONS = {"yesa_declaration_unchecked": 'the staleness stage stops requiring the declared command to produce each declared generated output (gpu-sim-yesa)'}

def apply(root):
    """Drop the 'the declared command must actually produce it' check.

    That check is what makes a declared generator-owned output safe to exempt from the deletes-landed
    guard (gpu-sim-yesa): without it, an artifact could declare a hand-written file as generated, the
    guard would skip it, and nothing would re-derive it.  The plant must fail the arm that asserts a
    false declaration is refused.
    """
    import os
    path = os.path.join(root, "scripts", "check_metrics_staleness.py")
    backup = open(path).read()
    old = "    if not_produced:"
    new = "    if False:  # MUTATED: a declaration is taken on trust"
    if old not in backup:
        raise RuntimeError("yesa_declaration_unchecked: the produce check is not where it was")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("yesa_declaration_unchecked: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
