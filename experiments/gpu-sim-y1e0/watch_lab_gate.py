#!/usr/bin/env python3
"""gpu-sim-y1e0 discriminator: catch the actor that deletes the shared gate scratch root.

The bead's cheapest discriminator: poll the shared parent /var/tmp/lab-gate and,
the moment its identity (st_dev, st_ino) changes -- i.e. it was removed, replaced
or recreated -- snapshot the host's process table so the actor is named by its
command line, cwd and LAB_ROOT/TMPDIR environment instead of inferred.

Usage: watch_lab_gate.py LOG_PATH [MAX_SECONDS]   (exit 0 = event, 3 = timeout)

Read-only: never creates, writes or chdir's into the watched root, so the watcher
cannot itself be the deleter or a liveness holder.
"""
import glob
import os
import sys
import time

ROOT = "/var/tmp/lab-gate"
ENV_KEYS = ("TMPDIR", "TMP", "TEMP", "LAB_ROOT", "LAB_ROLE",
            "LAB_GATE_SUBMITTER", "LAB_GATE_SCRATCH")
STAMP = "%Y-%m-%dT%H:%M:%SZ"


def cmdline(pid):
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as fh:
            return fh.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
    except OSError:
        return ""


def environ(pid):
    try:
        with open("/proc/%d/environ" % pid, "rb") as fh:
            raw = fh.read()
    except OSError:
        return {}
    out = {}
    for chunk in raw.split(b"\0"):
        for key in ENV_KEYS:
            prefix = (key + "=").encode()
            if chunk.startswith(prefix):
                out[key] = chunk[len(prefix):].decode("utf-8", "replace")
    return out


def cwd_of(pid):
    try:
        return os.readlink("/proc/%d/cwd" % pid)
    except OSError:
        return ""


def ident():
    """(dev, ino, kind) of the watched root; None when it does not exist."""
    try:
        st = os.stat(ROOT)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, "dir" if os.path.isdir(ROOT) else "other")


def snapshot(log, why, prev):
    log.write("%s === EVENT %s (prev ident=%r)\n" % (
        time.strftime(STAMP, time.gmtime()), why, prev))
    pids = sorted(int(p.rsplit("/", 1)[1]) for p in glob.glob("/proc/[0-9]*"))
    holders, labprocs = [], []
    for pid in pids:
        if pid == os.getpid():
            continue
        cl = cmdline(pid)
        if not cl:
            continue
        low = cl.lower()
        env = environ(pid)
        cwd = cwd_of(pid)
        blob = " ".join([cl, cwd] + list(env.values()))
        if "lab-gate" in blob:
            holders.append("HOLDER pid=%d cwd=%s env=%s cmd=%s"
                           % (pid, cwd, env, cl[:300]))
        if ("lab.py" in low or "pytest" in low or "gate.sh" in low
                or "bin/lab" in low or "reap" in low or "clean" in low):
            labprocs.append("LABPROC pid=%d cwd=%s env=%s cmd=%s"
                            % (pid, cwd, env, cl[:300]))
    log.write("--- processes referencing lab-gate (%d) ---\n" % len(holders))
    for line in holders[:80]:
        log.write(line + "\n")
    log.write("--- lab/pytest/reap/clean processes (%d) ---\n" % len(labprocs))
    for line in labprocs[:150]:
        log.write(line + "\n")
    # y1e0 rework: EVERY process, not only the lab-ish ones. A deleter that is
    # 'rm -rf' or a short python/teardown lives for a fraction of a second, so
    # the filter above can miss it entirely even when the 0.5s sample lands on
    # it. Print all cmdlines (truncated), with ppid, so the actor and its
    # parent chain are in the record. fds are scanned too: an open fd under the
    # root names a process holding it even when its env/cwd do not.
    allprocs = []
    fdrefs = []
    for pid in pids:
        if pid == os.getpid():
            continue
        cl = cmdline(pid)
        if not cl:
            continue
        try:
            with open("/proc/%d/stat" % pid) as fh:
                stat = fh.read()
            ppid = stat[stat.rfind(")") + 2:].split()[1]
        except OSError:
            ppid = "?"
        allprocs.append("ALL pid=%d ppid=%s cmd=%s" % (pid, ppid, cl[:220]))
        try:
            for fd in os.listdir("/proc/%d/fd" % pid):
                try:
                    tgt = os.readlink("/proc/%d/fd/%s" % (pid, fd))
                except OSError:
                    continue
                if ROOT in tgt:
                    fdrefs.append("FD pid=%d %s -> %s" % (pid, fd, tgt[:200]))
        except OSError:
            continue
    log.write("--- ALL processes (%d) ---\n" % len(allprocs))
    for line in allprocs[:400]:
        log.write(line + "\n")
    log.write("--- open fds under %s (%d) ---\n" % (ROOT, len(fdrefs)))
    for line in fdrefs[:80]:
        log.write(line + "\n")
    try:
        entries = []
        for name in sorted(os.listdir("/var/tmp")):
            if name.startswith(("lab-gate", "lab-suite", "lab-unit", "lab-shard")):
                try:
                    st = os.stat(os.path.join("/var/tmp", name))
                    entries.append("  %-28s mtime=%s" % (
                        name, time.strftime("%H:%M:%S", time.localtime(st.st_mtime))))
                except OSError:
                    pass
        log.write("--- /var/tmp lab-* entries at event time (%d) ---\n" % len(entries))
        for line in entries[:120]:
            log.write(line + "\n")
    except OSError:
        pass
    log.write("%s === END EVENT\n" % time.strftime(STAMP, time.gmtime()))


def main(argv):
    global ROOT
    if len(argv) < 2:
        print("usage: watch_lab_gate.py LOG_PATH [MAX_SECONDS] [ROOT]",
              file=sys.stderr)
        return 2
    log_path = argv[1]
    max_s = float(argv[2]) if len(argv) > 2 else 5400.0
    if len(argv) > 3:
        ROOT = argv[3]  # testability: exercise the event path on a throwaway dir
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "a", buffering=1) as log:
        prev = ident()
        log.write("%s WATCH start pid=%d root=%s ident=%r max=%.0fs\n"
                  % (time.strftime(STAMP, time.gmtime()), os.getpid(), ROOT,
                     prev, max_s))
        started = time.time()
        while time.time() - started < max_s:
            cur = ident()
            if cur != prev:
                snapshot(log, "root identity changed %r -> %r" % (prev, cur), prev)
                log.write("%s WATCH end\n" % time.strftime(STAMP, time.gmtime()))
                return 0
            time.sleep(0.5)
        log.write("%s WATCH timeout after %.0fs (ident=%r)\n"
                  % (time.strftime(STAMP, time.gmtime()), max_s, prev))
    return 3


if __name__ == "__main__":
    sys.exit(main(sys.argv))
