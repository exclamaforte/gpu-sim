MUTATIONS = {"hc4w_syntax_parse_dropped": "the local syntax classifier always reports a parseable module (gpu-sim-hc4w)"}

def apply(root):
    """Blind plant_verify.syntax_error() by making its classifier return ''.

    It targets plant_verify (not check_append_only) on purpose: the bound test IMPORTS the classifier in
    process, which the ledger's self-reference rule allows (gpu-sim-sxtg separates an in-process import
    from executing the checker), and the end-to-end VERDICT arms in the same module drive the checker as a
    program.  With the classifier blind, a syntax break is caught only by the pytest-collection fallback --
    the host-dependent path that gpu-sim-hc4w removes.
    """
    import os
    path = os.path.join(root, "scripts", "plant_verify.py")
    backup = open(path).read()
    old = 'def _classify_syntax(p):\n    """The parse itself, in one place so a plant can blind it without touching the wrapper."""\n    import ast\n'
    new = 'def _classify_syntax(p):\n    """The parse itself, in one place so a plant can blind it without touching the wrapper."""\n    return ""  # MUTATED: never classifies a syntax break\n    import ast\n'
    if old not in backup:
        raise RuntimeError("hc4w_syntax_parse_dropped: the classifier is not where it was")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("hc4w_syntax_parse_dropped: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
