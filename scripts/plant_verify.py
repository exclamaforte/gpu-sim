"""Plant-verification primitives (gpu-sim-vuoq).

Extracted from scripts/check_append_only.py so a ledger row can bind a
PRODUCT test of the contract: a registered mutation must leave the bound
target parseable, must fail as a test outcome, and its replaced span must
be reported.  A test that imported the checker itself would be refused as
self-referential, which is why these live here.
"""

import difflib
import re


def collection_failure(run):
    """Return '<Error> at <file>:<line>' when the mutated target could not be
    COLLECTED, else '' (gpu-sim-vuoq).

    A mutation that breaks the target's syntax also makes pytest exit nonzero,
    so the old check -- 'the bound test failed, therefore the plant bit' --
    certified any syntax-breaking mutation.  On gpu-sim-f1sl a plant that
    replaced one line of a four-line pytest.fail(...) left an IndentationError
    and was recorded as covering the rule.  A plant must fail as a TEST
    OUTCOME; not parsing is not an outcome.
    """
    text = (run.stdout or "") + (run.stderr or "")
    loc = ""
    # IndentationError/SyntaxError carry 'path:line: Type'; fall back to the
    # 'E   Type: message' block when only that is present.
    lm = re.search(r"(\S+\.py):(\d+): ([A-Za-z_]*Error)", text)
    fm = re.search(r'File "([^"]+\.py)", line (\d+)', text)
    em = re.search(r"^E\s+([A-Za-z_]*Error): (.+)$", text, re.M)
    if lm:
        loc = f"{lm.group(3)} at {lm.group(1)}:{lm.group(2)}"
    elif fm and em:
        # the import-traceback form: File ".../test_x.py", line 3 THEN
        # "E   IndentationError: unexpected indent"
        loc = f"{em.group(1)} at {fm.group(1)}:{fm.group(2)}"
    elif em:
        loc = f"{em.group(1)}: {em.group(2).strip()}"
    nothing_ran = (run.returncode in (2, 4) or "no tests ran" in text
                   or "errors during collection" in text
                   or "ERROR collecting" in text)
    if nothing_ran and loc:
        return loc
    if nothing_ran:
        return "collection error (no tests ran)"
    return ""


def syntax_error(path):
    """Return '<Error> at <path>:<line>' when `path` cannot be parsed, else '' (gpu-sim-hc4w).

    Deterministic counterpart to collection_failure(): a mutation whose only effect is broken syntax
    must be refused WITHOUT depending on a pytest subprocess.  When the host takes that subprocess away
    (SIGBUS under memory pressure, or a timeout) the collector reports nothing, the row falls through to
    the mutated RUN, and the refusal arrives as a DIFFERENT sentence -- which is how
    tests/test_vuoq_collect_guard.py::test_checker_refuses_syntax_breaking_plant became the flake that
    flipped a fresh-base-0 / branch-1 delta.  Parsing the mutated file answers the syntax question
    locally, exactly, and even when pytest cannot report anything at all.
    """
    from pathlib import Path as _Path
    return _classify_syntax(_Path(path))


def _classify_syntax(p):
    """The parse itself, in one place so a plant can blind it without touching the wrapper."""
    import ast
    if p.suffix != ".py" or not p.is_file():
        return ""
    try:
        src = p.read_text()
    except OSError:
        return ""
    try:
        ast.parse(src, filename=str(p))
    except SyntaxError as exc:
        return f"{type(exc).__name__} at {p}:{exc.lineno or 0}"
    return ""

def _shell_mediated_build(text):
    """A CalledProcessError whose command is a BUILD SCRIPT, not a compiler (gpu-sim-o9et).

    Direction (a) of that bead, and the shape it named: this repo builds through helpers
    (`bash experiments/gpu-sim-m3d.8/build.sh`), so a mutation that makes the COMPILER fail reaches the
    bound test as `CalledProcessError: Command '['bash', '.../build.sh']'`. The compiler-token rule above
    cannot see it, and when the script's own stderr does not reach pytest's captured output there is no
    source diagnostic either -- so the row was recorded as "the plant bit" with no assertion anywhere.

    Deliberately NOT "any shell command": a fixture's `git checkout` also arrives as a CalledProcessError,
    and condemning every shell-mediated failure would trade this hole for its mirror image (the round that
    scoped the classifier to compilers measured exactly that). The command must name a build SCRIPT.
    """
    # the command arrives as a repr of argv: Command '['bash', '/path/build.sh']' returned non-zero ...
    for m in re.finditer(r"Command '\[([^\]]*)\]'", text):
        argv = [a.strip().strip("'\"") for a in m.group(1).split(",") if a.strip()]
        if not argv:
            continue
        first = argv[0].rsplit("/", 1)[-1]
        if first not in ("bash", "sh", "dash", "zsh"):
            continue
        script = next((a for a in argv[1:] if not a.startswith("-")), "")
        base = script.rsplit("/", 1)[-1]
        # a BUILD script, not any script: a shell-mediated TEST RUNNER (`bash run_tests.sh`) failing is
        # its own question, and condemning it here would trade this hole for its mirror image.
        if base in ("configure", "make", "Makefile") or re.search(r"build", base, re.I):
            return True
    return False


def non_assertion_failure(run):
    """Classify a nonzero mutation run that failed for a reason other than the
    rule under test, so the message names WHICH kind of not-a-plant it was
    (gpu-sim-vuoq, cf. gpu-sim-i6pt).  Collection, import and usage errors are
    named; an assertion that raises is the caller's business.
    """
    text = (run.stdout or "") + (run.stderr or "")
    if "errors during collection" in text:
        return "a COLLECTION error (the module never loaded)"
    if "no tests ran" in text:
        return "NO TESTS RAN (nothing was executed)"
    m = re.search(r"^E\s+(ImportError|ModuleNotFoundError)\b", text, re.M)
    if m:
        return f"an {m.group(1)} (import failure, not a test outcome)"
    # gpu-sim-njh1: a test-body EXCEPTION is not an assertion (see the row).
    m2 = re.search(r"^(?:FAILED \S+ - |E\s+)(NameError|AttributeError|TypeError|"
                   r"KeyError|IndexError|UnboundLocalError|ZeroDivisionError|"
                   r"StopIteration|RuntimeError)\b", text, re.M)
    if m2:
        return f"a {m2.group(1)} raised inside the bound test (an exception, not an assertion)"
    # gpu-sim-s2vc review: a plant that BREAKS THE BUILD also makes the bound test exit nonzero,
    # and the caller used to accept that as "the plant bit".  Measured on
    # qtd8_criterion3_properties: the mutation produced an uncompilable vdev.c, the test's build
    # step raised CalledProcessError, and the row was recorded as covering the criterion -- with no
    # assertion anywhere.  A build error is infrastructure, not an outcome: name it here.
    #
    # SCOPED TO COMPILERS on purpose.  A CalledProcessError from a NON-compiler command (a fixture
    # whose `git` call fails, say) is not a build error; treating every such exception as one would
    # trade this hole for its mirror image.  Scoping it means a git-level fixture explosion still
    # passes a row of the shape it always did -- a question for the bead that owns that row, not a
    # verdict this classifier should invent.
    if re.search(r"^E\s+subprocess\.CalledProcessError: Command '\[[^\]]*\b(?:gcc|g\+\+|clang|"
                 r"make|cmake|nvcc|c99)\b", text, re.M) \
            or _shell_mediated_build(text) \
            or re.search(r"^\S+\.(?:c|cc|cpp|h):\d+:\d*:?\s*(?:fatal )?error:", text, re.M) \
            or re.search(r"^E\s+.*(?:BUILD FAILED|make: \*\*\*)", text, re.M):
        return ("a BUILD error raised inside the bound test (the mutation did not compile, so no "
                "assertion ran)")
    if run.returncode == 2:
        return "a pytest usage/interrupt error (rc=2)"
    if run.returncode == 4:
        return "a pytest usage error (rc=4, nothing collected)"
    return ""


def mutation_diff(backup, mutated_path, limit=6):
    """The exact replaced span, so a reader can see whether an anchor covered a
    whole statement or one line of it (gpu-sim-vuoq requirement 4)."""
    try:
        before = (backup or "").splitlines()
        after = open(mutated_path, encoding="utf-8", errors="replace").read().splitlines()
    except Exception:
        return ""
    out = []
    for line in difflib.unified_diff(before, after, "before", "after", lineterm="", n=0):
        out.append(line)
        if len(out) >= limit:
            out.append("...")
            break
    return "\n".join(out)

