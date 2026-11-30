#!/usr/bin/env python3
"""Refuse a GPU binary spawned OUTSIDE scripts/gpu_run.sh (gpu-sim-qlac).

HUMAN DIRECTIVE, 2026-11-30, after two leaked GPU hangs in one night: "EVERYTHING using the GPU
goes through gpqueue -- no direct spawns from measure.py, run.sh, tests, worktrees or shells."

THE MEASURED FAILURE: experiments/gpu-sim-hqxw/measure.py spawned two `allreduce_test_size` ranks
with subprocess.Popen and `p.wait(timeout=180)`. On a timeout that call RAISES; it does not kill
anything. The ranks kept the shared device at 100% for 2.5 minutes, 942 MiB each, with no queue
record and no parent -- killed by hand, twice in one evening. `scripts/gpu_run.sh` already existed
and documented exactly this failure; the spawn simply never went through it.

WHAT THIS CHECK ENFORCES: every GPU binary spawned by an experiment's measure.py or run.sh is
spawned THROUGH scripts/gpu_run.sh, which submits it to gpqueue (so the job id, wall time, exit
code and GPU utilisation are recorded) and bounds it with --max-runtime.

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
                    violations.append(
                        f"{os.path.relpath(path, root)}:{lineno}: spawns GPU binary "
                        f"{os.path.basename(gpu[0])!r} outside {WRAPPER} (gpu-sim-qlac: GPU work "
                        f"must go through the queue; a direct spawn leaves no job id and leaks "
                        f"the device if the parent dies)")
    if scanned == 0:
        return [f"{exp}: scanned no measure.py/run.sh; refusing to pass vacuously"]
    return violations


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
