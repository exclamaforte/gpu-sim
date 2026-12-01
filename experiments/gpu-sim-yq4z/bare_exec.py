"""Do exactly what the harness's shard loader fallback does: exec the module in a BARE namespace.

  python3 bare_exec.py <tree>/scripts/fs2y_mutations.py [cwd]
"""
import os
import sys

path = os.path.abspath(sys.argv[1])
if len(sys.argv) > 2:
    os.chdir(sys.argv[2])
src = open(path).read()
ns = {}
try:
    exec(compile(src, path, "exec"), ns)
    print("COUNT", len(ns["MUTATIONS"]))
except BaseException as e:                      # noqa: BLE001 - the point is to report, not raise
    print("EXEC-FAILED", type(e).__name__)
    msg = str(e)
    # committed artifacts carry no machine paths (the lint scans text, including a message that is
    # merely EXPLAINING the rule): show the tree as <tree>.
    for pref in {os.getcwd(), os.path.dirname(os.path.dirname(os.path.abspath(path)))}:
        if pref and pref != "/":
            msg = msg.replace(pref, "<tree>")
    print("WHY", msg[:300].replace("\n", " "))
