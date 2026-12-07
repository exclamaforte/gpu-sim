#!/usr/bin/env python3
"""Refuse a GPU binary spawned OUTSIDE scripts/gpu_run.sh (gpu-sim-qlac).

HUMAN DIRECTIVE, 2026-11-30, after two leaked GPU hangs in one night: "EVERYTHING using the GPU
goes through gpqueue -- no direct spawns from measure.py, run.sh, tests, worktrees or shells."

THE MEASURED FAILURE: experiments/gpu-sim-hqxw/measure.py spawned two `allreduce_test_size` ranks
with subprocess.Popen and `p.wait(timeout=180)`. On a timeout that call RAISES; it does not kill
anything. The ranks kept the shared device at 100% for 2.5 minutes, 942 MiB each, with no queue
record and no parent -- killed by hand, twice in one evening. `scripts/gpu_run.sh` already existed
and documented exactly this failure; the spawn simply never went through it.

WHAT THIS CHECK ENFORCES (gpu-sim-qlac, tightened after the PI's correction):

  A. QUEUE, NOT A TIMEOUT.  A GPU binary spawned by an experiment's measure.py or run.sh must be
     spawned THROUGH scripts/gpu_run.sh, which SUBMITS it to gpqueue.  A spawn wrapped in
     `timeout 180 ...` is a VIOLATION, named as such: the timeout is the second line of defence,
     it records nothing, and it is what the leaked ranks had (a Python wait that raised and killed
     nothing).  An artifact claiming GPU work with no job id is unverifiable.
  B. NO ORPHANS.  A GPU binary spawned anywhere else under experiments/ (a helper invoked by the
     job, say) must be spawned into its OWN SESSION and killed as a group -- `start_new_session`,
     `os.setsid`, or a `PR_SET_PDEATHSIG` preexec -- plus an `os.killpg`.  Tonight's leaks were
     exactly children outliving their parent; a bound on the child is not a bound on the group.
  C. A JOB ID IN THE ARTIFACT.  An experiment that spawns a GPU binary must record at least one
     gpqueue job id (job.json jobs[].job_id, or a gpu_jobs list) and pass --job-file to
     gpu_run.sh; when the queue store is present the id must resolve to a record.

HOW A SPAWN IS RECOGNISED
  * a command token naming a known GPU test binary (allreduce_test_size, nccl*_test, *_bench),
    or
  * a command token that is an existing file whose `ldd` output pulls libcuda / libcudart /
    libnccl (so a NEW binary is covered without editing a list),
  * in Python via the AST (subprocess.run/Popen/call/check_output/check_call, os.system,
    os.exec*/spawn*), in shell via the command lines themselves.

A spawn is COMPLIANT when its argv carries scripts/gpu_run.sh; a token that says `gpu_run.sh`
anywhere in the same argv is enough, because that is the only supported shape:
    subprocess.run([..., "scripts/gpu_run.sh", "180s", "-L", label, "--", GPU_BIN, ...])
A bare filename listed in a constant and spawned later is caught at the spawn site, because the
check resolves constant names to their string values before deciding.

USAGE
    python3 scripts/check_gpu_spawns.py            # exit 0 clean, 1 violations, 2 usage error
    python3 scripts/check_gpu_spawns.py --root DIR
"""
import argparse
import ast
import os
import re
import subprocess
import sys
from pathlib import Path

GPU_NAME_RE = re.compile(
    r"(allreduce_test_size|allreduce_test|nccl_?\w*_?(test|bench)\w*|\w*_bench\b|\w*_test_size\b)")
GPU_LIBS = ("libcuda", "libcudart", "libnccl")
WRAPPER = "gpu_run.sh"
SKIP_DIRS = {".git", ".lab", "build", "__pycache__", "node_modules"}


def _links_gpu(path):
    """True when this file is a binary/script that pulls a CUDA or NCCL library."""
    try:
        if not os.path.isfile(path) or os.path.getsize(path) > 500_000_000:
            return False
        out = subprocess.run(["ldd", path], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    text = (out.stdout or "") + (out.stderr or "")
    return any(lib in text for lib in GPU_LIBS)


NON_BINARY_SUFFIXES = (".c", ".h", ".cc", ".cpp", ".md", ".json", ".txt", ".log", ".csv",
                       ".py", ".sh", ".so", ".o", ".a", ".yaml", ".yml")


def _is_gpu_token(tok, root):
    """True for a token that NAMES or LINKS a GPU binary -- not for a path that mentions one.

    The first version of this predicate matched "allreduce_test_nu.c" (the SOURCE of the binary)
    and so reported a compile line as a direct GPU spawn.  A guard that cries wolf on a filename
    teaches its readers to ignore it, which is the same as being blind.
    """
    if not isinstance(tok, str) or not tok or tok.startswith("-"):
        return False
    if tok.lower().endswith(NON_BINARY_SUFFIXES):
        return False
    base = os.path.basename(tok)
    if GPU_NAME_RE.search(base):
        return True
    for cand in (os.path.join(root, tok), tok):
        if os.path.isabs(cand) and os.path.exists(cand) and _links_gpu(cand):
            return True
    return False


def _const_map(tree):
    """name -> the ASSIGNED EXPRESSION, so a spawn through a NAME or a path expression resolves.

    gpu-sim-qlac: the first version of this check collected only plain string constants, and the
    measured leak walked straight past it:
        bin_ = M3D8 / "build" / "allreduce_test_size"        # a BinOp, not a constant
        subprocess.Popen([str(bin_), ...])                    # argv holds only a str() call
    A guard that cannot see the shape it was filed for is the defect it was filed against, so the
    expression is kept and its string leaves are collected (over-inclusive on purpose: a false
    positive costs one `gpu_run.sh` prefix, a false negative costs a hung GPU).
    """
    vals = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name):
                vals[tgt.id] = node.value
    return vals


def _expr_strings(node, consts, depth=0):
    """Every string leaf reachable from an expression, following names one level at a time."""
    if depth > 6:
        return []
    out = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.append(sub.value)
        elif isinstance(sub, ast.Name) and sub.id in consts:
            out.extend(_expr_strings(consts[sub.id], consts, depth + 1))
    return out


def _argv_strings(node, consts):
    """Every string leaf in the call's arguments (over-inclusive; see _const_map)."""
    out = []
    for arg in list(node.args) + [kw.value for kw in node.keywords]:
        out.extend(_expr_strings(arg, consts))
    return out


TIMEOUT_TOKENS = ("timeout", "gtimeout", "timeout.exe")

# gpu-sim-qlac B2: the spawn surface, not the spawn surface I happened to think of.  The reviewer
# measured two standard APIs walking past the first version (asyncio.create_subprocess_exec and
# os.posix_spawn), and a detector that only knows the calls it was written against is a detector
# for last week's leak.  A false positive costs one gpu_run.sh prefix; a false negative costs a
# hung GPU, so the set is deliberately closed rather than curated.
SPAWN_CALLS = frozenset({
    "run", "Popen", "call", "check_output", "check_call", "system",
    "create_subprocess_exec", "create_subprocess_shell", "posix_spawn", "posix_spawnp",
    "spawn", "fork_exec",
    "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
    "execv", "execve", "execvp", "execvpe", "execl", "execle", "execlp", "execlpe",
})

ALLOWLIST_NAME = ".gpu_spawn_allowlist.json"


def _timeout_wrapped(argv):
    return any(os.path.basename(a) in TIMEOUT_TOKENS for a in argv)


SESSION_MARKERS = ("start_new_session", "os.setsid", "setsid", "PR_SET_PDEATHSIG", "prctl")
KILL_MARKERS = ("killpg", "kill_process_group", "os.killpg")


def _session_and_kill(path):
    """(has_session_marker, has_kill_marker) for a Python file that spawns children."""
    text = Path(path).read_text(errors="replace")
    return (any(m in text for m in SESSION_MARKERS), any(m in text for m in KILL_MARKERS))


def _iter_experiment_files(root):
    exp = os.path.join(root, "experiments")
    for bead in sorted(os.listdir(exp)):
        d = os.path.join(exp, bead)
        if not os.path.isdir(d):
            continue
        for dirpath, dirnames, filenames in os.walk(d):
            dirnames[:] = [x for x in dirnames if x not in SKIP_DIRS]
            for fn in sorted(filenames):
                if fn.endswith(".py") or fn.endswith(".sh"):
                    yield os.path.join(dirpath, fn)


def _python_spawns(path, root):
    """Yield (line, argv) for every spawn-ish call in a Python file."""
    src = Path(path).read_text(errors="replace")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    consts = _const_map(tree)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
        if name not in SPAWN_CALLS:
            continue
        found.append((node.lineno, _argv_strings(node, consts)))
    return found


def _shell_vars(text):
    """NAME -> value for simple assignments, so `timeout 120s "$TEST_BIN"` resolves to a binary.

    The reviewer measured the first version reporting OK on eight scripts that spawn GPU ranks;
    part of the reason is that the interesting command lines name their binary through a variable
    (`"$TEST_BIN"`, `"$HERE/build/allreduce_test"`), and a scanner that only matches literal paths
    sees neither.
    """
    vals = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$", s)
        if m:
            vals[m.group(1)] = m.group(2).strip().strip('"\'')
    return vals


def _expand_shell(tok, vals, depth=0):
    """Expand $VAR / ${VAR} / ${VAR:-default} one level at a time (depth-limited)."""
    if depth > 4 or "$" not in tok:
        return tok
    def sub(m):
        name = m.group(1) or m.group(2)
        return vals.get(name, "")
    out = re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-[^}]*)?\}|\$([A-Za-z_][A-Za-z0-9_]*)", sub, tok)
    return _expand_shell(out, vals, depth + 1) if out != tok else out


# gpu-sim-pt0n: a command line spawns something only if its COMMAND POSITION holds an executor.
# Measured on main 1c6e05ee, in hqxw's run.sh: the guard read
#     [ -x experiments/gpu-sim-m3d.8/build/allreduce_test_size ] || {
#     echo "FAILED: ..." >&2
# as two direct GPU spawns. Neither runs anything: the first is a POSIX test of a path, the second an
# error message. A false positive here manufactures work -- the branch's only escapes are a waiver
# (which teaches the guard to ignore a real pattern) or renaming a path so a text heuristic stops
# noticing it -- and it is the same family as qlac's own two detection bugs.
#
# So: the first token decides. These are the non-executors seen in this repo's shell code (tests,
# messages, file probes, stream tools). A line whose command position is one of them is not a spawn;
# a line that merely MENTIONS a GPU binary inside quotes or arguments still is, if something executes.
_NON_EXECUTORS = frozenset({
    # tests and messages
    "[", "[[", "test", "echo", "printf", ":", "true", "false", "return", "exit",
    # lookups that do not execute the thing they look up
    "command", "which", "type", "hash", "whereis",
    # file inspection
    "ls", "stat", "file", "cat", "head", "tail", "wc", "sha256sum", "md5sum", "sha1sum",
    "readlink", "realpath", "basename", "dirname", "find", "du", "df", "touch", "mkdir", "rm",
    "cp", "mv", "chmod", "chown", "ln",
    # text tools
    "grep", "egrep", "fgrep", "rg", "sed", "awk", "sort", "uniq", "tr", "cut", "diff", "cmp",
    # BUILDERS: a compiler does not run its output. Measured in hqxw's run.sh:42, where
    #     gcc -O2 ... allreduce_test_size.c -o .../build/allreduce_test_size
    # was reported as a spawn of the binary it BUILDS -- the guard reading an output path as a
    # command. The spawn site (measure.py -> gpu_run.sh) is where the routing rule applies.
    "gcc", "cc", "g++", "c++", "clang", "clang++", "ld", "ar", "nm", "objdump", "readelf",
    "make", "cmake", "ninja", "install", "tar", "zip", "unzip",
    # shell structure keywords: the condition of an `if`/`while` is not a command level of its own
    "if", "then", "else", "elif", "fi", "for", "while", "until", "do", "done", "case", "esac",
    "function", "select", "time", "!", "{", "}",
})

# Executors that run their ARGUMENTS: `bash script`, `exec BIN`, `env A=1 BIN`, `nohup BIN &`. The
# token after them is the real command position, so it is what decides.
_EXECUTOR_WRAPPERS = frozenset({"bash", "sh", "zsh", "dash", "exec", "env", "nohup", "setsid",
                                "stdbuf", "timeout", "xargs", "sudo", "nice", "ionice", "chrt"})


def _strip_assignments(s):
    """Drop leading NAME=value prefixes, and STOP AT THE CLOSING QUOTE of a quoted value.

    pt0n, third defect: the previous regex (`NAME=\\S*\\s+`) split an assignment whose value
    contained spaces -- SPAWN_LINE='GPUSIM_RANK=0 "$BIN" 0 2 ...' -- and handed the REST of the
    string to the guard as if it were a command line, so a composed test fixture was reported as a
    spawn. An assignment whose value is quoted executes nothing, however many spaces it contains.
    """
    i, n = 0, len(s)
    while True:
        m = re.match(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=", s[i:])
        if not m:
            return s[i:]
        j = i + m.end()
        if j < n and s[j] in "\"'":
            q = s[j]
            k = s.find(q, j + 1)
            if k < 0:
                return s[i:]
            j = k + 1
        else:
            while j < n and not s[j].isspace():
                j += 1
        while j < n and s[j].isspace():
            j += 1
        i = j


def _command_position(toks):
    """The first token that is actually EXECUTED, or None when the line executes nothing.

    `GPUSIM_RANK=0 "$BIN" 0 2 "$UID" &` -> "$BIN" (real spawn: assignment prefix already stripped).
    `[ -x "$BIN" ]`                       -> None  (a test of a path)
    `echo "missing $BIN"`                 -> None  (a message)
    `bash "$W/scripts/gpu_run.sh" ...`    -> gpu_run.sh (an executor's argument)
    `timeout 180 "$BIN"`                  -> "$BIN" (the timeout is not the spawn; it is the
                                                     second line of defence qlac warns about)
    """
    if not toks:
        return None
    head = toks[0]
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", head):
        return None          # a bare assignment (`BIN=.../allreduce_test_size`): names a binary,
                             # executes nothing -- it is the SPAWN SITE that gets judged
    if head in _NON_EXECUTORS:
        return None
    if head in _EXECUTOR_WRAPPERS:
        rest = toks[1:]
        # skip the wrapper's own options (`-lc`), its duration (`180s`), and its env assignments
        while rest and (rest[0].startswith("-") or re.fullmatch(r"\d+[smhd]?", rest[0])
                        or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", rest[0])):
            rest = rest[1:]
        if not rest:
            return None
        return rest[0]
    return head


def _shell_spawns(path):
    """Yield (line, argv) for command lines in a shell script that look like invocations."""
    text = Path(path).read_text(errors="replace")
    vals = _shell_vars(text)
    # pt0n: JOIN BACKSLASH CONTINUATIONS FIRST. A multi-line command was being read as one command
    # per fragment, so hqxw's run.sh:42 -- the `-o .../build/allreduce_test_size` line of a gcc
    # invocation that starts on :40 -- looked like a command whose name was a GPU binary. A
    # continuation is one command; judging fragments judges a sentence by its second word.
    logical = []
    buf, start = "", None
    for n, raw in enumerate(text.splitlines(), 1):
        if start is None:
            start = n
        if raw.rstrip().endswith("\\"):
            buf += raw.rstrip()[:-1] + " "
            continue
        logical.append((start, buf + raw))
        buf, start = "", None
    if buf:
        logical.append((start, buf))
    out = []
    for i, line in logical:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        # A leading NAME=value prefix is not a spawn -- but `GPUSIM_RANK=0 "$BIN" 0 2 "$UID" &` IS
        # one, and the first version of this filter threw that line away with the assignment.  The
        # prefix is stripped and the REST of the line is scanned.
        body = _strip_assignments(s)
        if not body.strip():
            continue          # a pure assignment: recorded in vals, not a spawn
        s = body
        # a command line, or a token list inside a $(...) / pipeline; keep it crude and
        # over-inclusive: this check must be hard to slip past, and a false positive is one
        # explicit gpu_run.sh prefix away.
        toks = []
        for t in re.split(r"[\s|;&]+", s):
            if not t:
                continue
            t = t.strip('"\'`')
            toks.append(_expand_shell(t, vals))
        if _command_position(toks) is None:
            continue          # a test, a message, a file probe: nothing is executed here
        out.append((i, toks))
    return out


def _allowlist(root):
    """{relpath: reason} from experiments/.gpu_spawn_allowlist.json (reviewed exemptions).

    An allowlist is how a check admits a case it cannot yet fix; it is NOT how a check admits the
    class of case it was filed for.  Every entry needs a non-empty reason, and an entry that no
    longer matches a live spawn is reported so the list cannot rot into a licence.
    """
    path = os.path.join(root, "experiments", ALLOWLIST_NAME)
    if not os.path.isfile(path):
        return {}
    import json
    try:
        data = json.loads(Path(path).read_text())
    except ValueError as exc:
        raise SystemExit(f"{path}: not valid JSON ({exc})")
    out = {}
    for k, v in (data or {}).items():
        if not isinstance(v, str) or not v.strip():
            raise SystemExit(f"{path}: entry {k!r} has no reason; an unexplained exemption is a "
                             f"hole with paperwork")
        out[k] = v
    return out


def _measure_commands(root):
    """(path, argv) for every experiments/<id>/measure.json declaring a command (gpu-sim-96l8).

    measure.json is a NEW command surface: scripts/check_metrics_staleness.py executes it inside the
    pre-submit. It is not a .sh or a .py, so this scanner used to walk past it -- a declared direct GPU
    spawn there would run outside gpu_run.sh, in the gate, with no queue record.
    """
    import json
    for path in _iter_experiment_files(root):
        if os.path.basename(path) != "measure.json":
            continue
        try:
            cmd = json.loads(Path(path).read_text()).get("command")
        except Exception:                                  # noqa: BLE001 - unreadable is reported elsewhere
            continue
        if isinstance(cmd, str):
            cmd = ["bash", "-lc", cmd]
        if isinstance(cmd, list) and cmd:
            yield path, [str(a) for a in cmd]


def _scan_targets(root):
    """Every .sh and .py under experiments/, plus tests/*.py (N1: the directive names tests)."""
    for path in _iter_experiment_files(root):
        yield path
    tests = os.path.join(root, "tests")
    if os.path.isdir(tests):
        for dirpath, dirnames, filenames in os.walk(tests):
            dirnames[:] = [x for x in dirnames if x not in SKIP_DIRS]
            for fn in sorted(filenames):
                if fn.endswith(".py"):
                    yield os.path.join(dirpath, fn)


def _routes_through_queue(path, sites, gpu_sites):
    """True when EVERY GPU spawn in this file is reached through scripts/gpu_run.sh.

    Two shapes, both read from ARGV:

    * Python -- the spawn call's own argv names the wrapper, e.g.
      `subprocess.run([... "scripts/gpu_run.sh", "180s", "--", ...])`;
    * shell  -- a command line BEFORE the first GPU spawn re-executes this script through the
      wrapper (`exec bash "$W/scripts/gpu_run.sh" ... bash "$0" "$@"`), so the GPU lines below it
      only ever run inside the job.

    A file that mentions the wrapper anywhere else does not qualify: the PI's point is that the
    text is a proxy for the argv, and the argv is the thing that decides where the process runs.
    """
    first_gpu_line = min(ln for ln, _argv, _gpu in gpu_sites)
    if path.endswith(".py"):
        return all(any(WRAPPER in a for a in argv) for ln, argv, _gpu in gpu_sites)
    # A shell script routes its own body by INVOKING the wrapper as the command of an executor
    # (exec/bash/sh) on a line that also names THIS script (`$0` / BASH_SOURCE) -- i.e. the exec
    # line at the top of the eight launchers.  A line that merely prints the wrapper's name (an
    # echo, a usage string) is not an invocation, which is exactly the distinction the PI asked for:
    # the argv decides, the prose does not.
    lines = Path(path).read_text(errors="replace").splitlines()
    invoke = re.compile(r"^\s*(?:exec\s+|env\s+)?(?:bash|sh|/bin/bash|/bin/sh)\s+\S*gpu_run\.sh\b")
    self_ref = re.compile(r"\$0\b|BASH_SOURCE")
    for i, raw in enumerate(lines[:first_gpu_line - 1], 1):
        if invoke.search(raw) and self_ref.search(raw):
            return True
    return False


def check(root, notes=None):
    """Return a list of human-readable violations (empty == clean).

    `notes` is the NON-VERDICT channel (gpu-sim-0bxq): facts a reader must see that
    are neither a pass nor a failure -- today, a cited job id the store's retention
    has pruned. Pass a list and it is filled; leave it out and only the verdict is
    returned, which is what the arms that assert `bad == []` want.

    RULE A (queue, not a timeout): a GPU binary is reached through scripts/gpu_run.sh, which
    SUBMITS to gpqueue.  Rule B (no orphans): where a helper must spawn for itself -- gpu_run.sh's
    -- command is a helper, and a test may drive one -- it starts the child in its own session and
    kills the GROUP.  An un-timeouted spawn is not a substitute for either, and a timeout is not a
    queue: it bounds one child and records nothing.
    """
    root = os.path.abspath(root)
    if notes is None:
        notes = []
    violations = []
    exp = os.path.join(root, "experiments")
    if not os.path.isdir(exp):
        return [f"{exp}: no experiments directory; refusing to pass vacuously"]
    allowed = _allowlist(root)
    seen_allow = set()
    scanned = 0
    routed_files = 0

    for path, declared in _measure_commands(root):
        rel = os.path.relpath(path, root)
        gpu = [a for a in declared if _is_gpu_token(a, root)]
        if gpu and not any("scripts/gpu_run.sh" in a for a in declared):
            violations.append(
                "%s: declares a GPU command outside gpu_run.sh (%s) -- the pre-submit EXECUTES this "
                "declaration, so it must be a queue submission (gpu-sim-96l8)" % (rel, " ".join(gpu)))
            seen_allow.add(rel)

    for path in _scan_targets(root):
        rel = os.path.relpath(path, root)
        sites = _python_spawns(path, root) if path.endswith(".py") else _shell_spawns(path)
        text = Path(path).read_text(errors="replace")
        gpu_sites = [(ln, argv, [a for a in argv if _is_gpu_token(a, root)])
                     for ln, argv in sites]
        gpu_sites = [(ln, argv, gpu) for ln, argv, gpu in gpu_sites if gpu]
        if not gpu_sites:
            continue
        scanned += 1
        # PI, 2026-11-30: routing is a property of the SPAWN'S ARGV, not of the file's text.  A
        # comment, a docstring or a --help line that merely mentions gpu_run.sh used to certify the
        # whole file; a file can mention the wrapper in ten comments and still spawn a rank.
        if _routes_through_queue(path, sites, gpu_sites):
            routed_files += 1
            continue
        if rel in allowed:
            seen_allow.add(rel)
            continue
        # Not routed: rule B.  The file must start its children in their own session and kill the
        # group on every exit path; only then may it spawn for itself.
        has_session = any(m in text for m in SESSION_MARKERS)
        has_kill = any(m in text for m in KILL_MARKERS)
        for ln, argv, gpu in gpu_sites:
            if _timeout_wrapped(argv):
                violations.append(
                    f"{rel}:{ln}: spawns GPU binary {os.path.basename(gpu[0])!r} under a TIMEOUT "
                    f"WRAPPER but not through {WRAPPER} -- a timeout bounds the child, it does "
                    f"not submit to gpqueue or bound the process group, and it records no job id "
                    f"(gpu-sim-qlac)")
            elif has_session and has_kill:
                violations.append(
                    f"{rel}:{ln}: spawns GPU binary {os.path.basename(gpu[0])!r} outside "
                    f"{WRAPPER}, with its own session and a group kill")
                # ^ reported at --verbose only; it satisfies rule B, so not a violation
                violations.pop()
            else:
                violations.append(
                    f"{rel}:{ln}: spawns GPU binary {os.path.basename(gpu[0])!r} outside "
                    f"{WRAPPER} and without its own session + group kill "
                    f"({'' if has_session else 'no start_new_session/setsid/PR_SET_PDEATHSIG; '}"
                    f"{'' if has_kill else 'no killpg'}) -- the 2026-11-30 leak shape: a child "
                    f"that outlives its parent holds the device at 100% with nothing to reap it "
                    f"(gpu-sim-qlac)")

    for rel in sorted(set(allowed) - seen_allow):
        violations.append(f"experiments/{ALLOWLIST_NAME}: entry {rel!r} matches no live GPU spawn "
                          f"any more; drop it rather than leave a licence lying around "
                          f"(gpu-sim-qlac)")

    vacuous = None
    if scanned == 0:
        vacuous = (f"{exp} and tests/: scanned no file that spawns a GPU binary; refusing to pass "
                   f"vacuously")

    # C: an experiment that spawns GPU work must record the job id its queue submission produced.
    for bead in sorted(os.listdir(exp)):
        d = os.path.join(exp, bead)
        if not os.path.isdir(d):
            continue
        # Rule C is about the RECORD: the entry point a reader runs to reproduce the artifact
        # (measure.py / run.sh).  A manual helper script that submits its own job prints the id
        # to its stdout; requiring it to rewrite job.json would make helpers the record.
        entry_points = [os.path.join(d, n) for n in ("measure.py", "run.sh")
                        if os.path.isfile(os.path.join(d, n))]
        if not any(WRAPPER in Path(ep).read_text(errors="replace") for ep in entry_points):
            continue
        spawns_gpu = False
        job_file_used = False
        for dirpath, dirnames, filenames in os.walk(d):
            dirnames[:] = [x for x in dirnames if x not in SKIP_DIRS]
            for fn in sorted(filenames):
                if not (fn.endswith(".py") or fn.endswith(".sh")):
                    continue
                path = os.path.join(dirpath, fn)
                sites = (_python_spawns(path, root) if fn.endswith(".py")
                         else _shell_spawns(path))
                for _ln, argv in sites:
                    if any(_is_gpu_token(a, root) for a in argv):
                        spawns_gpu = True
                        if "--job-file" in argv or any("job_file" in a for a in argv):
                            job_file_used = True
                try:
                    if "--job-file" in Path(path).read_text(errors="replace"):
                        job_file_used = True
                except OSError:
                    pass
        if not spawns_gpu:
            continue
        ids = _artifact_job_ids(d)
        if not ids:
            violations.append(
                f"experiments/{bead}: spawns GPU work but records no gpqueue job id in its "
                f"artifact (job.json jobs[].job_id or a gpu_jobs list) -- GPU work without a job "
                f"id is unverifiable (gpu-sim-qlac)")
        elif not job_file_used:
            violations.append(
                f"experiments/{bead}: cites job ids but does not pass --job-file to gpu_run.sh, "
                f"so the artifact cannot be the source of the citation (gpu-sim-qlac)")
        else:
            unknown = [j for j in ids if not JOB_ID_RE.match(j)]
            if unknown:
                violations.append(
                    f"experiments/{bead}: artifact job id(s) {unknown} are not gpqueue ids "
                    f"(gpu-sim-qlac)")
            store = _job_store()
            embedded = _artifact_job_records(d)
            if os.path.isdir(store):
                missing = [j for j in ids
                           if not os.path.exists(os.path.join(store, j + ".json"))
                           and not _embedded_record_verified(embedded.get(j))]
                # THREE OUTCOMES, not two (gpu-sim-0bxq / PI 2026-12-07): the store PRUNES,
                # so "no record" means one of two very different things and a check that
                # reports ABSENT for what it can no longer SEE goes red with the passage
                # of time (measured: hqxw's 2026-11-30 ids against a store whose oldest
                # record is 2026-12-05, main red with nobody touching the tree).
                #   inside the retention window -> a fabrication: FAIL, and stay red;
                #   older than the store's oldest -> UNVERIFIABLE-NOW: report it, name
                #                                    the boundary, do NOT fail.
                # An artifact that EMBEDS its job record is verified from its own bytes
                # and never consults this boundary at all.
                oldest = _store_oldest(store)
                fabricated, pruned = [], []
                for j in missing:
                    if oldest is not None and _id_time(j) < _id_time(oldest):
                        pruned.append(j)
                    else:
                        fabricated.append(j)
                if fabricated:
                    violations.append(
                        f"experiments/{bead}: artifact cites job id(s) {fabricated} with no record in "
                        f"{store} and INSIDE its retention window (oldest record "
                        f"{oldest or 'NONE -- the store holds no records at all'}) -- a job id "
                        f"that does not resolve is not provenance (gpu-sim-qlac, gpu-sim-0bxq)")
                if pruned:
                    notes.append(
                        f"experiments/{bead}: UNVERIFIABLE-NOW: job id(s) {pruned} predate the "
                        f"oldest record in {store} ({oldest}) -- the store's retention has "
                        f"pruned them, so neither their existence nor their absence can be "
                        f"established from it. NOT a pass, NOT a failure; an artifact that "
                        f"embeds its job record does not need this boundary (gpu-sim-0bxq)")
    if vacuous and not violations:
        violations.append(vacuous)
    return violations


JOB_ID_RE = re.compile(r"^[0-9]{8}t[0-9]{6}-[0-9a-f]{8}$")


def _job_store():
    """The queue's job store. QGPU_JOB_STORE lets the durability arm point it at an
    EMPTY directory: 'the embedded record still verifies with no store at all'."""
    return os.environ.get("QGPU_JOB_STORE") or os.path.expanduser("~/.local/state/gpqueue/jobs")


def _id_time(job_id):
    """A job id's own UTC stamp (YYYYMMDDtHHMMSS). Fixed width, so string order is time order."""
    return job_id[:15]


def _store_oldest(store):
    """The oldest record name in the store, or None. The store prunes, so this is a
    moving boundary and every verdict about an older id must name it."""
    names = sorted(f[:-5] for f in os.listdir(store)
                   if f.endswith(".json") and JOB_ID_RE.match(f[:-5]))
    return names[0] if names else None


def _canonical_sha(record):
    import hashlib
    import json as _json
    return hashlib.sha256(_json.dumps(record, sort_keys=True,
                                      separators=(",", ":")).encode()).hexdigest()


def _embedded_record_verified(entry):
    """True when an artifact's jobs[] entry EMBEDS its job record and the digest matches.

    PROVENANCE TRAVELS WITH THE ARTIFACT (gpu-sim-0bxq): the store is an operational
    log with a retention policy; it cannot be the evidence for a permanent record.
    The digest makes the embedded record self-consistent -- editing a field after the
    digest was taken is detected -- which is exactly what 'verify a year later without
    the store' needs. It is NOT a claim of cryptographic provenance by the queue.
    """
    if not isinstance(entry, dict):
        return False
    rec, said = entry.get("job_record"), entry.get("job_record_sha256")
    if not isinstance(rec, dict) or not isinstance(said, str):
        return False
    return _canonical_sha(rec) == said


def _artifact_job_ids(bead_dir):
    """gpqueue ids an experiment's artifact records, wherever the artifact puts them."""
    import json as _json
    ids = []
    for rel in ("job.json", "metrics.json", "rows.json"):
        path = os.path.join(bead_dir, rel)
        if not os.path.isfile(path):
            continue
        try:
            d = _json.load(open(path))
        except (ValueError, OSError):
            continue
        stack = [d]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                for k, v in cur.items():
                    if k in ("job_id", "gpu_job", "gpu_jobs", "job_ids") and isinstance(v, str):
                        ids.append(v)
                    elif k in ("gpu_jobs", "job_ids") and isinstance(v, list):
                        ids.extend(x for x in v if isinstance(x, str))
                    else:
                        stack.append(v)
            elif isinstance(cur, list):
                stack.extend(cur)
    return sorted(set(ids))


def _artifact_job_records(bead_dir):
    """The job records an artifact EMBEDS, keyed by job id (gpu-sim-0bxq).

    Shape: jobs[] entry {"job_id": ..., "job_record": {...}, "job_record_sha256": ...}.
    gpu_run.sh --job-record writes exactly this object when the run finishes, so an
    artifact can carry the store's record instead of depending on it.
    """
    import json as _json
    out = {}
    for rel in ("job.json", "metrics.json", "rows.json"):
        path = os.path.join(bead_dir, rel)
        if not os.path.isfile(path):
            continue
        try:
            d = _json.load(open(path))
        except (ValueError, OSError):
            continue
        stack = [d]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                jid = cur.get("job_id")
                if isinstance(jid, str) and "job_record" in cur:
                    out.setdefault(jid, cur)
                stack.extend(cur.values())
            elif isinstance(cur, list):
                stack.extend(cur)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args(argv)
    notes = []
    bad = check(args.root, notes)
    for n in notes:
        print(f"NOTE: {n}")
    for b in bad:
        print(f"FAIL: {b}")
    if bad:
        print(f"gpu-spawn guard: {len(bad)} direct GPU spawn(s) outside {WRAPPER}")
        return 1
    print(f"OK: every GPU spawn under experiments/ and tests/ is either submitted through "
          f"{WRAPPER} or starts its child in its own session and kills the group")
    return 0


if __name__ == "__main__":
    sys.exit(main())
