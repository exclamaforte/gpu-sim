MUTATIONS = {"o9et_shell_build": 'o9et: shell-mediated build failure counted as a bite (build helper not classified)'}


def apply(root):
    """Pre-fix behaviour: only compiler tokens name a build error, so a shell-mediated build is a "bite".

    Then tests/test_o9et_shell_mediated_build.py's first two tests fail BY ASSERTION (the classifier
    returns "" for `bash .../build.sh`).
    """
    import os
    path = os.path.join(root, "scripts", "plant_verify.py")
    backup = open(path).read()
    needle = "            or _shell_mediated_build(text) \\"
    if needle not in backup:
        raise RuntimeError("o9et_shell_build mutation did not apply: the classifier call moved")
    with open(path, "w") as f:
        f.write(backup.replace(needle, "            or False \\  # PRE-FIX: shell-mediated builds unnamed", 1))
    return backup, path
