"""y1e0: Python-level audit hook that names the caller of a gate-root removal.

The LD_PRELOAD shim (../lab_trace.c) proved the root is rmdir'd by a unittest
shard process, but a libc frame cannot say WHICH test. This hook logs the full
Python stack for any remove/rename/mkdir/rmtree whose path mentions the gate
scratch root, so the offending test file and line are named exactly.

Installed via PYTHONPATH=<this dir> so every python in the suite inherits it
(sitecustomize is imported at interpreter start).
"""
import os
import sys
import time
import traceback

_LOG = os.environ.get("AUDIT_LOG")
_NEEDLE = os.environ.get("AUDIT_NEEDLE", "lab-gate")
_EVENTS = {
    "os.rmdir", "os.remove", "os.rename", "os.mkdir",
    "shutil.rmtree", "tempfile.mkstemp",
}
_busy = [False]


def _hook(event, args):
    if _LOG is None or event not in _EVENTS or _busy[0]:
        return
    try:
        paths = [str(a) for a in args if isinstance(a, (str, bytes, os.PathLike))]
    except Exception:
        return
    if any(os.path.normpath(p) == _NEEDLE for p in paths):
        pass
    elif (event in ("os.rmdir", "shutil.rmtree") and any(
              os.path.basename(os.path.normpath(p)) == os.path.basename(_NEEDLE)
              for p in paths)):
        pass
    else:
        return
    _busy[0] = True
    try:
        with open(_LOG, "a", encoding="utf-8", errors="replace") as fh:
            fh.write("== %s pid=%d %s %r\n"
                     % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        os.getpid(), event, paths))
            fh.write("".join(traceback.format_stack()))
            fh.write("\n")
    except Exception:
        pass
    finally:
        _busy[0] = False


sys.addaudithook(_hook)
