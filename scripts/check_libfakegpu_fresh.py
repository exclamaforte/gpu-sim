"""Guard: libfakegpu.so must have been built from the sources that are on disk NOW.

The source list comes from the Makefile's SRCS variable (parsed, never repeated here). That list has
included src/fakegpu_fabric.c since gpu-sim-3v6d.1 -- the fabric is the link-cost ENFORCER and is
compiled INTO this library, not only into the fabric test binaries. A docstring that described the
earlier era ("SRCS does not compile it") was the same defect as a stale citation: it told a reader the
check could not be affected by a fabric edit, which is exactly what failed.

HOW FRESHNESS IS DECIDED (gpu-sim-en2g): by CONTENT, not by mtime. `make` embeds the hash of SRCS in
the library (`GPUSIM_SRCS_SHA=<sha256 of the concatenated sources>`, see the Makefile), and this check
recomputes that hash from the files on disk and compares. mtime was the wrong question: a land MERGES a
branch (rewriting a source with the content it already had, or with a real change), and a failed land
resets the tree (rewriting it again) -- after either, mtime says "stale" even when the library was built
from exactly those bytes, and no action can fix it, which makes the gate unsatisfiable and poisons the
tree it refused. Content asks the question the property actually needs: does the .so match the sources?

A library built before the marker existed has no embedded hash; that case falls back to the old mtime
comparison with a message naming the rebuild, so an old tree is refused rather than silently trusted.

Single source of truth: ask the Makefile what it compiles.

Usage:
    python3 scripts/check_libfakegpu_fresh.py          # exits 0 if fresh, 1 if stale
    python3 scripts/check_libfakegpu_fresh.py --so PATH --src GLOB   (explicit source list override)
"""
import argparse
import glob
import os
import re
import sys


def srcs_from_makefile(path="Makefile"):
    """Parse the Makefile's SRCS assignment (with backslash continuations) into a list of source paths.

    Returns [] when the Makefile or the variable is absent, so callers can fall back rather than explode.
    """
    try:
        text = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return []
    m = re.search(r"^SRCS\s*[:+]?=\s*((?:.*\\\n)*.*)$", text, re.MULTILINE)
    if not m:
        return []
    body = m.group(1).replace("\\\n", " ")
    body = body.split("#", 1)[0]
    return [t for t in body.split() if t.endswith((".c", ".cc", ".cpp"))]


def extra_deps_from_makefile(path="Makefile"):
    """Header prerequisites of the build, parsed from the Makefile.

    mtime is still the right question for a HEADER: a header edit changes what the objects mean, and
    nothing embeds its hash. So the content question below governs the SRCS, and the mtime question is
    kept, narrowly, for the files make lists as prerequisites but SRCS does not compile (include/*.h,
    shim/*.h) -- parsed here rather than listed a second time.
    """
    try:
        text = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return []
    deps = set()
    for line in text.splitlines():
        if ":" not in line or line.lstrip().startswith("#") or line.startswith("\t"):
            continue
        _, _, rhs = line.partition(":")
        for tok in rhs.split():
            if tok.endswith(".h"):
                deps.add(tok)
    return sorted(deps)


def freshness(so_path, srcs, extra_deps=None):
    """Return (fresh: bool, message: str).

    `srcs` is an explicit list of paths, or a glob string for the legacy callers (tests/test_libfakegpu_freshness
    and conftest used to pass "src/*.c"). Accepting both keeps the strict Makefile-SRCS list as the default
    without breaking a caller that was written against the glob API.
    """
    if isinstance(srcs, str):
        srcs = sorted(glob.glob(srcs))
    # NOT sorted when a list is given: the Makefile's SRCS order is the order its hash concatenates,
    # and sorting it here made the comparison fail against a library that was freshly built (measured:
    # embedded fd152d97, "on disk" 66d4b185 -- the same files, re-ordered).
    if not srcs:
        return True, "no sources found"
    if not os.path.exists(so_path):
        return False, "%s is missing (run `make`)" % so_path
    if extra_deps:
        so_mtime = os.path.getmtime(so_path)
        newer = [d for d in extra_deps if os.path.exists(d) and os.path.getmtime(d) > so_mtime]
        if newer:
            return False, ("%s is older than %s (a header is not covered by the source-set hash; "
                           "run `make`)" % (so_path, ", ".join(newer)))
    want = _srcs_sha(srcs)
    have = _embedded_sha(so_path)
    if have is None:
        # A library built before the marker: fall back to mtime rather than trust it.
        so_mtime = os.path.getmtime(so_path)
        stale = [s for s in srcs if os.path.getmtime(s) > so_mtime]
        if stale:
            return False, ("%s is stale by mtime (it carries no embedded source-set hash, so it "
                           "predates gpu-sim-en2g) and older than %s; run `make` to embed the hash"
                           % (so_path, ", ".join(stale)))
        return True, "fresh (no embedded hash; mtime comparison only -- rebuild to embed it)"
    if have != want:
        return False, ("%s was built from a DIFFERENT source set: embedded %s, on disk %s (run `make`; "
                       "this is a content mismatch, not an mtime one)"
                       % (so_path, have[:12], want[:12]))
    note = ""
    if make_says_stale(so_path) is True:
        note = (". `make -q` still calls it out of date -- that is an MTIME view of an unchanged source "
                "set, which is the failure gpu-sim-en2g fixed; the content question is the one that "
                "decides")
    return True, "fresh (content: sources hash %s matches the library's build)%s" % (want[:12], note)


def _srcs_sha(srcs):
    """sha256 over the concatenated source bytes, in the Makefile's order -- the same computation the
    Makefile embeds (`cat $(SRCS) | sha256sum`)."""
    import hashlib
    h = hashlib.sha256()
    for s in srcs:
        with open(s, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def _embedded_sha(so_path):
    """The GPUSIM_SRCS_SHA=<hex> marker the build embeds, or None when the library predates it."""
    with open(so_path, "rb") as f:
        blob = f.read()
    at = blob.find(b"GPUSIM_SRCS_SHA=")
    while at >= 0:
        tail = blob[at + len(b"GPUSIM_SRCS_SHA="):at + len(b"GPUSIM_SRCS_SHA=") + 64]
        hexpart = tail[:64]
        if len(hexpart) == 64 and all(chr(c) in "0123456789abcdef" for c in hexpart):
            return hexpart.decode()
        at = blob.find(b"GPUSIM_SRCS_SHA=", at + 1)
    return None


def make_says_stale(so_path="libfakegpu.so", target=None):
    """Ask make itself: `make -q <target>` exits 1 when the target is out of date.

    gpu-sim-en2g demoted this from AUTHORITY to SECOND OPINION. Make answers from the dependency graph
    it builds from, and that graph is mtime-based: after a land merges a branch -- or a failed land
    resets the tree -- it reports "out of date" for sources whose BYTES are the ones the library was
    built from, and no action can make it say otherwise until something rewrites the file again. That is
    how the landing gate became unsatisfiable and left main poisoned.

    So the decision is the content question in freshness(); this stays for the message (a reader is told
    when the two disagree) and for callers that want make's view. It never decides alone.
    """
    import subprocess
    try:
        rc = subprocess.run(("make", "-q", target or so_path), capture_output=True).returncode
    except OSError:
        return None
    return rc == 1


def assert_fresh(so_path="libfakegpu.so", srcs=None):
    srcs = srcs_from_makefile() if srcs is None else srcs
    fresh, msg = freshness(so_path, srcs, extra_deps_from_makefile())
    if not fresh:
        raise RuntimeError("libfakegpu.so freshness guard: " + msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default="libfakegpu.so")
    ap.add_argument("--src", default=None, help="explicit glob override (default: the Makefile's SRCS)")
    ap.add_argument("--makefile", default="Makefile")
    a = ap.parse_args()
    srcs = sorted(glob.glob(a.src)) if a.src else srcs_from_makefile(a.makefile)
    fresh, msg = freshness(a.so, srcs,
                           None if a.src else extra_deps_from_makefile(a.makefile))
    print(msg if srcs or a.src else "no sources found (Makefile SRCS not parsed)")
    return 0 if fresh else 1


if __name__ == "__main__":
    sys.exit(main())
