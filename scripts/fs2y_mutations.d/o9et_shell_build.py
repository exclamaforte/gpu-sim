MUTATIONS = {"o9et_shell_build": 'o9et: shell-mediated build failure counted as a bite (build helper not classified)'}


def apply(root):
    """Pre-fix behaviour: only compiler tokens name a build error, so a shell-mediated build is a "bite".

    The replacement keeps the line continuation and adds no comment after it -- a comment there is a
    SyntaxError, which the append-only walk caught immediately ('mutation left the test module
    unparseable'), and it is right: an unparseable tree is not a plant.
    """
    import os
    path = os.path.join(root, "scripts", "plant_verify.py")
    backup = open(path).read()
    needle = "            or _shell_mediated_build(text) \\"
    if needle not in backup:
        raise RuntimeError("o9et_shell_build mutation did not apply: the classifier call moved")
    with open(path, "w") as f:
        f.write(backup.replace(needle, "            or (False and _shell_mediated_build(text)) \\", 1))
    return backup, path
