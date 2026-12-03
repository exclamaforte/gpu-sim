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

Single source of truth: ask the Makefile what it compiles, and ask MAKE how many libraries it
produces. gpu-sim-ffcc: `all: $(LIB) libfakecuda.so libfakenccl.so` -- THREE preload shims -- while
this checker named only the first, so the other two could be arbitrarily stale and still pass every
check. That is how a stale libfakenccl.so (it created /dev/shm segments under the OLD naming while
fg_fab_unlink() recomputed the new one) leaked 604 MB per sample and sent an investigation after the
fabric (gpu-sim-ga1b). A hardcoded list of names here would be the same defect one level up, so the
list is read from make's own database (`make --print-data-base ... all`) and a target added to `all:`
with no build FAILS by name the first time it is checked.

MECHANISM, per library: the embedded `GPUSIM_SRCS_SHA` answers the content question for the sources
the Makefile's SRCS lists (all three shims link those objects). A target can also compile sources
OUTSIDE SRCS (libfakecuda.so compiles src/fakecuda.c) and can link a version script; a change there
cannot move that hash, so for exactly those prerequisites the mtime question is asked -- the same
narrow reason the module already keeps mtime for headers. A library that predates the marker falls
back to mtime and is refused rather than trusted.

Usage:
    python3 scripts/check_libfakegpu_fresh.py          # exits 0 if fresh, 1 if stale
    python3 scripts/check_libfakegpu_fresh.py --so PATH --src GLOB   (explicit source list override)
"""
import argparse
import glob
import os
import re
import subprocess
import sys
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

LIB = "libfakegpu.so"
LIBRARY_SUFFIX = ".so"


def _make_db(makefile):
    """make's own database for `all` (parsing, not building: --print-data-base).

    Empty string when make or the Makefile is unusable; callers fall back to reading the Makefile.
    """
    try:
        out = subprocess.run(
            ["make", "-f", makefile, "--print-data-base",
             "--no-builtin-rules", "--no-builtin-variables", "all"],
            capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout


def shims_from_make(makefile="Makefile"):
    """Every shared library `make all` produces, asked of make itself (gpu-sim-ffcc).

    The checker used to name libfakegpu.so and nothing else. The build ships three preload shims
    (`all: $(LIB) libfakecuda.so libfakenccl.so`) and the other two could be arbitrarily stale while
    every check passed -- measured: a stale libfakenccl.so created /dev/shm segments under the old
    naming while fg_fab_unlink() computed the new one, leaking 604 MB per sample until /dev/shm
    filled and the next NCCL call SIGBUSed (gpu-sim-ga1b/d47g). A list of NAMES here would repeat
    the defect one level up, so the list comes from the build description. A target added to `all:`
    with no built file therefore FAILS by name, without an edit to this file.
    """
    for source in (_shims_from_make_db(makefile), _shims_from_makefile_text(makefile)):
        if source:
            return source
    return [LIB]  # last resort: the library this guard was originally written for


def _shims_from_make_db(makefile):
    db = _make_db(makefile)
    if not db:
        return []
    m = re.search(r"^all:[ \t]*(.*)$", db, re.MULTILINE)
    if not m:
        return []
    return [t for t in m.group(1).split() if t.endswith(LIBRARY_SUFFIX)]


def _shims_from_makefile_text(makefile):
    """Fallback for a machine without make: the same `all:` line, read as text."""
    try:
        text = open(makefile, encoding="utf-8", errors="replace").read()
    except OSError:
        return []
    m = re.search(r"^all:[ \t]*(.*)$", text, re.MULTILINE)
    if not m:
        return []
    return [t for t in m.group(1).split() if t.endswith(LIBRARY_SUFFIX)]


def target_deps_from_make(makefile="Makefile"):
    """{target: [prerequisites]} for every shim, from make's database (one level: what the link uses)."""
    deps = {}
    for line in _make_db(makefile).splitlines():
        m = re.match(r"^([\w./-]+\.so):[ \t]*(.*)$", line)
        if m:
            deps[m.group(1)] = m.group(2).split()
    return deps


def uncovered_sources(target, deps, srcs):
    """Prerequisites the embedded SRCS hash does NOT cover, for one target.

    All shims link the SRCS objects, so the content hash answers for those. A target can also compile
    a source outside SRCS (libfakecuda.so builds src/fakecuda.c) or link a version script; a edit
    there cannot move that hash, so the mtime question is asked for exactly those paths -- the same
    narrow reason headers are mtime-checked in extra_deps_from_makefile().
    """
    out = []
    for dep in deps:
        if dep.endswith(".o"):
            src = dep[:-2] + ".c"
            if src not in srcs and os.path.exists(src):
                out.append(src)
        elif dep.endswith((".h", ".map")) and dep not in srcs:
            out.append(dep)
    return out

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
            return False, ("%s is older than %s (a prerequisite the source-set hash does not cover -- "
                           "a header, a target-only source, or a link script; run `make`)"
                           % (so_path, ", ".join(newer)))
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


def assert_fresh(so_path=None, srcs=None):
    """Raise unless every preload shim `make all` builds is fresh (gpu-sim-ffcc).

    `so_path` keeps the old single-library API for callers that mean one file; the default is now
    EVERY shim, because conftest used to certify libfakegpu.so and let the other two be stale -- the
    hole that let a stale libfakenccl.so poison a whole investigation (gpu-sim-ga1b/d47g).
    """
    srcs = srcs_from_makefile() if srcs is None else srcs
    base_deps = extra_deps_from_makefile()
    targets = [so_path] if so_path is not None else shims_from_make()
    deps = target_deps_from_make() if so_path is None else {}
    stale = []
    for so in targets:
        extra = list(base_deps or []) + uncovered_sources(so, deps.get(so, []), srcs)
        fresh, msg = freshness(so, srcs, extra)
        if not fresh:
            stale.append(msg)
    if stale:
        raise RuntimeError("shim freshness guard: " + "; ".join(stale))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=None,
                    help="check ONE library (default: every shim `make all` builds)")
    ap.add_argument("--src", default=None, help="explicit glob override (default: the Makefile's SRCS)")
    ap.add_argument("--makefile", default="Makefile")
    a = ap.parse_args()
    srcs = sorted(glob.glob(a.src)) if a.src else srcs_from_makefile(a.makefile)
    base_deps = None if a.src else extra_deps_from_makefile(a.makefile)
    if a.so is not None:
        fresh, msg = freshness(a.so, srcs, base_deps)
        print(msg if srcs or a.src else "no sources found (Makefile SRCS not parsed)")
        return 0 if fresh else 1
    targets = shims_from_make(a.makefile)
    deps = {} if a.src else target_deps_from_make(a.makefile)
    print("shims from `make all`: " + ", ".join(targets))
    stale = []
    for so in targets:
        extra = list(base_deps or []) + uncovered_sources(so, deps.get(so, []), srcs)
        fresh, msg = freshness(so, srcs, extra)
        print(("PASS " if fresh else "FAIL ") + so + ": " + msg)
        if not fresh:
            stale.append(so)
    return 0 if not stale else 1


if __name__ == "__main__":
    sys.exit(main())
