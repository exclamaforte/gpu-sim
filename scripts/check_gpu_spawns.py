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


def _is_gpu_token(tok, root):
    if not isinstance(tok, str) or not tok or tok.startswith("-"):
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
        if name not in ("run", "Popen", "call", "check_output", "check_call", "system",
                        "spawnv", "spawnvp", "execv", "execvp", "execve"):
            continue
        found.append((node.lineno, _argv_strings(node, consts)))
    return found


def _shell_spawns(path):
    """Yield (line, argv) for command lines in a shell script that look like invocations."""
    out = []
    for i, line in enumerate(Path(path).read_text(errors="replace").splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        # a command line, or a token list inside a $(...) / pipeline; keep it crude and
        # over-inclusive: this check must be hard to slip past, and a false positive is one
        # explicit gpu_run.sh prefix away.
        toks = [t.strip('"\'`') for t in re.split(r"[\s|;&]+", s) if t]
        out.append((i, toks))
    return out


def check(root):
    """Return a list of human-readable violations (empty == clean)."""
    root = os.path.abspath(root)
    violations = []
    exp = os.path.join(root, "experiments")
    if not os.path.isdir(exp):
        return [f"{exp}: no experiments directory; refusing to pass vacuously"]
    scanned = 0
    for bead in sorted(os.listdir(exp)):
        d = os.path.join(exp, bead)
        if not os.path.isdir(d):
            continue
        for name in ("measure.py", "run.sh"):
            path = os.path.join(d, name)
            if not os.path.isfile(path):
                continue
            scanned += 1
            sites = _python_spawns(path, root) if name.endswith(".py") else _shell_spawns(path)
            for lineno, argv in sites:
                wrapped = any(WRAPPER in a for a in argv)
                gpu = [a for a in argv if _is_gpu_token(a, root)]
                if gpu and not wrapped:
                    if _timeout_wrapped(argv):
                        violations.append(
                            f"{os.path.relpath(path, root)}:{lineno}: spawns GPU binary "
                            f"{os.path.basename(gpu[0])!r} under a TIMEOUT WRAPPER but not "
                            f"through {WRAPPER} -- a timeout bounds the child, it does not "
                            f"submit to gpqueue or bound the process group, and it records no "
                            f"job id (gpu-sim-qlac)")
                    else:
                        violations.append(
                            f"{os.path.relpath(path, root)}:{lineno}: spawns GPU binary "
                            f"{os.path.basename(gpu[0])!r} outside {WRAPPER} (gpu-sim-qlac: GPU "
                            f"work must go through the queue; a direct spawn leaves no job id "
                            f"and leaks the device if the parent dies)")
    vacuous = None
    if scanned == 0:
        # Keep going: a tree with only helpers still has to satisfy B and C, and the vacuity
        # note is REPORTED alongside them rather than short-circuiting the scan.
        vacuous = f"{exp}: scanned no measure.py/run.sh; refusing to pass vacuously"

    # B: a GPU binary spawned elsewhere under experiments/ must not be able to outlive its parent.
    for path in _iter_experiment_files(root):
        if os.path.basename(path) in ("measure.py", "run.sh"):
            continue
        if not path.endswith(".py"):
            continue
        sites = _python_spawns(path, root)
        gpu_sites = [(ln, argv) for ln, argv in sites
                     if any(_is_gpu_token(a, root) for a in argv)]
        if not gpu_sites:
            continue
        has_session, has_kill = _session_and_kill(path)
        if not (has_session and has_kill):
            violations.append(
                f"{os.path.relpath(path, root)}:{gpu_sites[0][0]}: spawns a GPU binary without "
                f"its own session and a group kill "
                f"({'' if has_session else 'no start_new_session/os.setsid/PR_SET_PDEATHSIG; '}"
                f"{'' if has_kill else 'no os.killpg'}) -- a child that outlives its parent holds "
                f"the device at 100% with nothing to reap it (gpu-sim-qlac)")

    # C: an experiment that spawns GPU work must record the job id its queue submission produced.
    for bead in sorted(os.listdir(exp)):
        d = os.path.join(exp, bead)
        if not os.path.isdir(d):
            continue
        spawns_gpu = False
        job_file_used = False
        for name in ("measure.py", "run.sh"):
            path = os.path.join(d, name)
            if not os.path.isfile(path):
                continue
            sites = _python_spawns(path, root) if name.endswith(".py") else _shell_spawns(path)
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
            store = os.path.expanduser("~/.local/state/gpqueue/jobs")
            if os.path.isdir(store):
                missing = [j for j in ids if not os.path.exists(os.path.join(store, j + ".json"))]
                if missing:
                    violations.append(
                        f"experiments/{bead}: artifact cites job id(s) {missing} with no record in "
                        f"{store} -- a job id that does not resolve is not provenance "
                        f"(gpu-sim-qlac)")
    if vacuous and not violations:
        violations.append(vacuous)
    return violations


JOB_ID_RE = re.compile(r"^[0-9]{8}t[0-9]{6}-[0-9a-f]{8}$")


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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args(argv)
    bad = check(args.root)
    for b in bad:
        print(f"FAIL: {b}")
    if bad:
        print(f"gpu-spawn guard: {len(bad)} direct GPU spawn(s) outside {WRAPPER}")
        return 1
    print(f"OK: every GPU spawn in experiments/*/{{measure.py,run.sh}} goes through {WRAPPER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
