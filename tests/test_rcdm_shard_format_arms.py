"""gpu-sim-rcdm: check_shard_format.py's ceiling message and empty-MUTATIONS hole.

Arm 1 (misleading message): the description ceiling used to be hardcoded as 120
twice (comparison and message).  With the module constant MAX_DESC patched to
100 and a 110-char description planted, the rule must fail and the message must
say "110 > 100", not "> 120".

Arm 2 (dedupe hole): a shard with an existing .py that exports no MUTATIONS (or
an empty dict) used to pass when data_only was not declared.  It must now be
refused; data_only true (or function: null) remains the opt-out, and a normal
non-empty MUTATIONS dict still validates as before.
"""
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHECKER = REPO / "scripts" / "check_shard_format.py"


def _load_checker():
    spec = importlib.util.spec_from_file_location(
        "check_shard_format_rcdm", CHECKER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_shard(root, key, description, *, py=None, extra=None):
    mdir = root / "scripts" / "fs2y_mutations.d"
    mdir.mkdir(parents=True, exist_ok=True)
    meta = {"key": key, "description": description}
    if extra:
        meta.update(extra)
    (mdir / (key + ".json")).write_text(json.dumps(meta))
    if py is not None:
        (mdir / (key + ".py")).write_text(py)


def test_max_desc_ceiling_is_single_sourced_in_message(tmp_path, monkeypatch):
    mod = _load_checker()
    _write_shard(tmp_path, "ceiling_probe", "c" * 110,
                 extra={"data_only": True})

    monkeypatch.setattr(mod, "MAX_DESC", 100)
    errors = mod.check(tmp_path)
    assert errors, "110-char description passed with MAX_DESC=100"
    matches = [e for e in errors if "description too long" in e]
    assert matches, errors
    assert any("(110 > 100)" in e for e in matches), errors
    assert all("120" not in e for e in matches), errors

    # With the shipped ceiling (120) the same 110-char description is allowed.
    monkeypatch.setattr(mod, "MAX_DESC", 120)
    assert mod.check(tmp_path) == []


def test_py_without_nonempty_mutations_must_declare_data_only(tmp_path):
    mod = _load_checker()

    root_bad = tmp_path / "bad_empty_py"
    _write_shard(root_bad, "empty_probe", "empty probe description", py="")
    errors = mod.check(root_bad)
    assert errors and any(
        "empty_probe" in e and "no MUTATIONS" in e and "data_only" in e
        for e in errors), errors

    root_empty_dict = tmp_path / "bad_empty_dict"
    _write_shard(root_empty_dict, "empty_dict", "empty dict probe",
                 py="MUTATIONS = {}\n")
    errors = mod.check(root_empty_dict)
    assert errors and any("empty_dict" in e and "no MUTATIONS" in e
                          for e in errors), errors

    root_ok = tmp_path / "data_only_ok"
    _write_shard(root_ok, "empty_ok", "empty data only", py="",
                 extra={"data_only": True})
    assert mod.check(root_ok) == []

    root_fn = tmp_path / "function_null_ok"
    _write_shard(root_fn, "empty_fn", "empty fn null", py="# nothing\n",
                 extra={"function": None})
    assert mod.check(root_fn) == []

    root_mut = tmp_path / "mut_ok"
    _write_shard(root_mut, "mut_ok", "probe ok",
                 py='MUTATIONS = {"mut_ok": "probe ok"}\n')
    assert mod.check(root_mut) == []

    root_mismatch = tmp_path / "mut_mismatch"
    _write_shard(root_mismatch, "mut_bad", "probe ok",
                 py='MUTATIONS = {"mut_bad": "other"}\n')
    errs = mod.check(root_mismatch)
    assert any("description != .json description" in e for e in errs), errs
