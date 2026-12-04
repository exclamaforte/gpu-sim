"""Mutation for pdvc_summary_on_failure (gpu-sim-pdvc).

Restores the PRE-FIX shape of scripts/gate.sh: the summary is printed only at the normal tail, so the
manifest-failure path exits before it and prints no status line at all.  A plant must go red by
TEST OUTCOME: tests/test_pdvc_summary_on_every_exit_path.py asserts the summary on that path, so it
fails on the missing line rather than on a collection error.
"""
import os

MUTATIONS = {"pdvc_summary_on_failure":
             "pdvc: print the gate summary only at the normal tail (the pre-fix shape)"}


def apply(root):
    path = os.path.join(root, "scripts", "gate.sh")
    backup = open(path).read()
    old_manifest = """if [ $manifest_fail -ne 0 ]; then
  echo
  print_summary          # gpu-sim-pdvc: the summary and the FAILED names, on THIS path too
  summary_printed=1
  printf 'ran: %s\\n' "${RAN[*]}"
  exit 1
fi"""
    new_manifest = """if [ $manifest_fail -ne 0 ]; then
  printf 'ran: %s\\n' "${RAN[*]}"
  exit 1
fi"""
    old_trap = """  if [ "$summary_printed" -eq 0 ]; then
    # gpu-sim-pdvc: a path that never reached the tail -- a signal, an abort -- still gets the summary.
    # The absence of this line used to be indistinguishable from a killed or truncated run.  (The
    # manifest path prints it itself, earlier, so the line lands where a reader looks for it.)
    echo
    print_summary
    summary_printed=1
  fi
"""
    if old_manifest not in backup:
        raise RuntimeError("pdvc_summary_on_failure: manifest anchor not found")
    if old_trap not in backup:
        raise RuntimeError("pdvc_summary_on_failure: trap anchor not found")
    mutated = backup.replace(old_manifest, new_manifest, 1).replace(old_trap, "", 1)
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
