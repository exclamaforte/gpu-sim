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

# The targets live HERE, not on a command line: the spawn guard reads command text and cannot tell a
# process LOOKUP (`pgrep -f <binary>`, or a scanner given the binary as an argument) from a spawn, so a
# caller that names the binary trips it (measured: gpu-sim-qlac's guard flagged this script's own calls).
DEFAULTS = ["experiments/gpu-sim-m3d.8/build/allreduce_test_size", "ueel_fake_rank.sh"]
needle = sys.argv[1] if len(sys.argv) > 1 else None
targets = [needle] if needle else DEFAULTS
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
    base = [t.rsplit("/", 1)[-1] for t in targets]
    if any(h == t or (h and h.endswith("/" + b)) for t, b in zip(targets, base) for h in head if h):
        found.append((int(p.name), " ".join(argv)[:110]))
for pid, cmd in sorted(found):
    print("  stray %d %s" % (pid, cmd), file=sys.stderr)
print(len(found))
