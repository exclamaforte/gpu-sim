"""Count processes that actually RUN a path -- not wrappers that mention it.

Two ways this goes wrong, both measured tonight:
  * `pgrep -f` matched the SHELL whose command line contained the pattern (reported 'stray_procs=1'
    with nothing running);
  * matching the whole cmdline matched a `bash -c '... <path> ...'` wrapper -- a parent OF the thing,
    not the thing.
So look at argv[0]/argv[1] only: a rank is `allreduce_test_size ...` or `sh <script> ...`. A wrapper
keeps its path in argv[2] of a `-c`, which never matches.
"""
import os
import pathlib
import sys

needle = sys.argv[1]
found = []
for p in pathlib.Path("/proc").iterdir():
    if not p.name.isdigit() or p.name == str(os.getpid()):
        continue
    try:
        argv = [a.decode("utf-8", "replace")
                for a in (p / "cmdline").read_bytes().split(b"\0") if a]
        exe = os.readlink(str(p / "exe"))
    except OSError:
        continue
    head = argv[:2] + [exe]
    if any(h == needle or h.endswith("/" + needle.rsplit("/", 1)[-1]) for h in head if h):
        found.append((int(p.name), " ".join(argv)[:110]))
for pid, cmd in sorted(found):
    print("  stray %d %s" % (pid, cmd), file=sys.stderr)
print(len(found))
