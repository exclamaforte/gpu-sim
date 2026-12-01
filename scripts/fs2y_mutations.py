"""Mutation registry for the fs2y ledger.

Discovers mutations from scripts/fs2y_mutations.d/*.json (one file per mutation).
Each mutation's apply function lives in scripts/fs2y_mutations.d/<key>.py exporting
apply(root) -> (backup, path). This lets concurrent beads add mutations by
creating new files without editing a shared block.
"""
import glob
import importlib.util
import json
import os

def _here():
    """This file's directory, WITHOUT requiring __file__ (gpu-sim-yq4z).

    The pre-submit execs this module in a BARE namespace (the shard loader's single-file
    fallback), where `__file__` does not exist. The old first line raised NameError on that path,
    the loader recorded a skip, and the registry came back EMPTY -- which makes every ledger row's
    mutation check vacuous while the log shows one line nobody reads.

    So resolve in three steps, each of which names what it used:
      1. __file__, when the module was imported normally (every normal caller);
      2. GPUSIM_FS2Y_MUTATIONS_DIR, for a caller that knows the tree and says so;
      3. the working directory upward, for an exec whose cwd is (or is inside) the repo.
    If none of them finds the shard directory, the caller gets a RuntimeError that names every
    place that was searched -- never an empty registry.
    """
    g = globals()
    if "__file__" in g:
        return os.path.dirname(os.path.abspath(g["__file__"])), "__file__"
    env = os.environ.get("GPUSIM_FS2Y_MUTATIONS_DIR")
    if env:
        return os.path.abspath(env), "GPUSIM_FS2Y_MUTATIONS_DIR=%s" % env
    d = os.path.abspath(os.getcwd())
    searched = []
    while True:
        cand = os.path.join(d, "scripts", "fs2y_mutations.d")
        searched.append(cand)
        if os.path.isdir(cand):
            return os.path.join(d, "scripts"), "cwd %s (found %s)" % (d, cand)
        parent = os.path.dirname(d)
        if parent == d:
            raise RuntimeError(
                "fs2y_mutations: cannot find scripts/fs2y_mutations.d and __file__ is not defined "
                "(this module was exec'd without it). Searched: %s. Pass "
                "GPUSIM_FS2Y_MUTATIONS_DIR=/path/to/repo/scripts, or import the module normally. "
                "Refusing to build an EMPTY registry: an empty one makes every ledger row's "
                "mutation check vacuous (gpu-sim-yq4z)." % ", ".join(searched))
        d = parent


_HERE, _HERE_FROM = _here()
_MUTATIONS_DIR = os.path.join(_HERE, "fs2y_mutations.d")

MUTATIONS = {}
MUTATION_FUNCTIONS = {}

for _json_path in sorted(glob.glob(os.path.join(_MUTATIONS_DIR, "*.json"))):
    _key = os.path.splitext(os.path.basename(_json_path))[0]
    with open(_json_path) as _f:
        _meta = json.load(_f)
    MUTATIONS[_key] = _meta.get("description", "")
    _data_only = bool(_meta.get("data_only", False)) or ("function" in _meta and _meta.get("function") is None)
    _py_path = os.path.join(_MUTATIONS_DIR, _key + ".py")
    if not os.path.exists(_py_path):
        if not _data_only:
            raise RuntimeError(
                f"mutation {_key!r}: .py is missing; declare \"function\": null / "
                f"\"data_only\": true in its .json for a data-only mutation, or "
                f"restore the apply file")
    else:
        _spec = importlib.util.spec_from_file_location(f"mutation_{_key}", _py_path)
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        if hasattr(_mod, "apply"):
            MUTATION_FUNCTIONS[_key] = _mod.apply
        elif not _data_only:
            raise RuntimeError(
                f"mutation {_key!r}: .py exists but exports no apply; "
                f"declare \"function\": null / \"data_only\": true in its .json "
                f"or restore the apply function")

if not MUTATIONS:
    raise RuntimeError(
        "fs2y_mutations: the shard directory %r yielded ZERO mutations (resolved via %s). An empty "
        "registry is not a clean registry: every ledger row's mutation check would pass vacuously "
        "(gpu-sim-yq4z). Refusing." % (_MUTATIONS_DIR, _HERE_FROM))
