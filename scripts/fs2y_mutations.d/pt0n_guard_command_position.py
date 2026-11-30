MUTATIONS = {"pt0n_guard_command_position": 'pt0n: a test, a message or a compiler -o is not a spawn: the guard loses its command-position gate'}


def apply(root):
    """Remove the gate that decides whether a command line EXECUTES anything.

    gpu-sim-pt0n measured the false-positive cost on main 1c6e05ee: hqxw's run.sh opened with a
    POSIX test (`[ -x .../allreduce_test_size ]`) and an error message (`echo "FAILED: ..."`), and
    the guard reported both as direct GPU spawns. With the gate gone the negative test must fail by
    ASSERTION -- a test that merely fails to run certifies nothing.
    """
    import os
    path = os.path.join(root, "scripts", "check_gpu_spawns.py")
    backup = open(path).read()
    needle = ("        if _command_position(toks) is None:\n"
              "            continue          # a test, a message, a file probe: nothing is executed here\n")
    if needle not in backup:
        raise RuntimeError("pt0n_guard_command_position mutation did not apply: the gate moved")
    with open(path, "w") as f:
        f.write(backup.replace(needle, "", 1))
    return backup, path
