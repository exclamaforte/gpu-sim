#!/usr/bin/env python3
"""Mechanical guard against row-count `n_usable` overstating precision (gpu-sim-pm9b).

Predicate (PI ruling 16:27Z), applied PER ARM/FAMILY ROWS ONLY (never pool
files or families):

    N   = the record's reported n_usable
    D_u = number of distinct configuration signatures among that arm's USABLE
          rows, where a configuration signature is (family, size, grid, block)
          as in gpu-sim-qaiu's audit

    FAIL when D_u < 2 OR N > 2 * D_u

Measured checks from the ruling:
  * gpu-sim-u5r4 divergent_branch (unrestated): D_u=5, N=43 -> FAIL (43 > 10)
  * gpu-sim-u5r4 gemm_naive v2 per-family:   D_u=21, N=23 -> PASS (23 <= 42)
  * positive plant 5 configs x ~11 repeats, 43 usable -> FAIL
  * positive plant 1 config, 10 usable -> FAIL (D_u < 2)
  * negative control 2 configs / 2 usable -> PASS

An arm whose predicate trips is accepted ONLY when it has been restated:
it must carry an effective configuration count (`n_effective_configurations`
or `n_units`) AND label INSUFFICIENT (or model_verdict INSUFFICIENT for an
explicitly scoped protocol record such as nlgf), with the effective count < 2
rejecting any precision-bearing label.  Numeric row-level values are never
changed by the restatement; the annotation and label carry the correction.

Restatement cross-validation (gpu-sim-0nu8): whenever a record carries
`n_effective_configurations` or `n_units`, recompute the effective count from
its source corpus rows using qaiu's configuration signature (family, size,
grid, block) and per-configuration supermajority rule (usable-positive repeats
>= max(3, ceil(2 * repeats / 3))); a mismatch fails closed.  Explicit,
byte-grounded exceptions live in SUPERMAJORITY_EXCEPTIONS below.

Usage:
  python3 scripts/check_metrics_config_units.py
  python3 scripts/check_metrics_config_units.py PATH [PATH...]
  python3 scripts/check_metrics_config_units.py --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import hashlib
import math

PRECISION_LABELS = {"BETTER", "WORSE", "TIE", "UNRESOLVED"}
USABLE_KEYS = ("corrected_usable", "target_usable", "usable", "gate_pass")

REPO_ROOT = Path(__file__).resolve().parents[1]

# Explicit, byte-grounded exceptions for the qaiu supermajority cross-check.
# The landed u5r4 restatement says n_effective_configurations/n_units=1 from
# qaiu's pooled 3-replicate corpus (its restatement.effective_configurations.
# rule says so; qaiu metrics corrected_over_configs.n_units=1), while the
# record's row-level source_corpus measured_rows_sizescale.jsonl yields 3
# supermajority-usable configurations (4M 11/11, 8M 10/11, 16M 11/11 under
# max(3, ceil(2*repeats/3))).  Pinning the declared fields, source corpus
# sha256, computed value, and qaiu evidence sha256 keeps the exception narrow:
# any tamper in the record, corpus, or qaiu evidence falls back to a mismatch
# violation rather than silently weakening the check.
SUPERMAJORITY_EXCEPTIONS = (
    {
        "metrics": "experiments/gpu-sim-u5r4/metrics.json",
        "record": "per_family.divergent_branch",
        "fields": {"n_effective_configurations": 1, "n_units": 1},
        "source_corpus": "measured_rows_sizescale.jsonl",
        "source_corpus_sha256":
            "cbc26f4da813699893fbe41dd9de05bb92834ed74ffb70a16b3c2b6edf074983",
        "source_supermajority": 3,
        "qaiu_evidence": {
            "path": "experiments/gpu-sim-qaiu/metrics.json",
            "sha256":
                "4db4be7d04c8141cc7a7bbb48ecff72b5ec559d037cc89e3ac90ed4fedb59093",
            "corrected_n_units": 1,
        },
        "why": (
            "landed u5r4 restatement declares qaiu's pooled 3-replicate "
            "supermajority effective count 1; its row-level v1 source_corpus "
            "measured_rows_sizescale.jsonl alone has supermajority count 3"
        ),
    },
    {
        "metrics": "experiments/gpu-sim-u5r4/metrics.json",
        "record": "size_scaling_arm",
        "fields": {"n_effective_configurations": 1, "n_units": 1},
        "source_corpus": "measured_rows_sizescale.jsonl",
        "source_corpus_sha256":
            "cbc26f4da813699893fbe41dd9de05bb92834ed74ffb70a16b3c2b6edf074983",
        "source_supermajority": 3,
        "qaiu_evidence": {
            "path": "experiments/gpu-sim-qaiu/metrics.json",
            "sha256":
                "4db4be7d04c8141cc7a7bbb48ecff72b5ec559d037cc89e3ac90ed4fedb59093",
            "corrected_n_units": 1,
        },
        "why": (
            "same landed u5r4 restatement as per_family.divergent_branch: "
            "declared 1 is qaiu pooled 3-replicate effective count, not the "
            "v1 source_corpus supermajority count 3"
        ),
    },
)


def _shape(v):
    return tuple(v) if isinstance(v, (list, tuple)) else (v,)


def _config_sig(row):
    if not isinstance(row, dict):
        return None
    phys = row.get("phys") if isinstance(row.get("phys"), dict) else {}
    size = row.get("size", phys.get("n"))
    grid = row.get("grid", phys.get("grid"))
    block = row.get("block", phys.get("block"))
    if size is None or grid is None or block is None:
        return None
    fam = row.get("family", row.get("op_type", ""))
    return (fam, size, _shape(grid), _shape(block))


def _load_jsonl(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            return None
    return rows


def _usable_flag(row):
    for key in USABLE_KEYS:
        if key in row:
            return bool(row[key])
    return None


def _row_usable_positive(row):
    flag = _usable_flag(row)
    if flag is False:
        return False
    if "kernel_us" in row:
        try:
            if not (row["kernel_us"] > 0):
                return False
        except TypeError:
            return False
    return True


def supermajority_usable_configs(rows):
    """qaiu's per-configuration supermajority rule over config-sig groups.

    A configuration is usable iff usable-positive repeats >= max(3,
    math.ceil(2 * repeats / 3)) (gpu-sim-qaiu analyze_power.py
    group_configs); signature is (family, size, grid, block).
    """
    groups = {}
    for row in rows:
        sig = _config_sig(row)
        if sig is None:
            continue
        groups.setdefault(sig, []).append(row)
    usable = 0
    for group in groups.values():
        repeats = len(group)
        good = sum(1 for row in group if _row_usable_positive(row))
        if good >= max(3, math.ceil(2 * repeats / 3)):
            usable += 1
    return usable


def _sha256(path):
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def corpus_census(rows):
    """Census over one arm/family's rows only (caller filters families)."""
    all_sigs, usable_sigs = set(), set()
    usable_rows = 0
    flagged_rows = 0
    for row in rows:
        sig = _config_sig(row)
        if sig is None:
            continue
        all_sigs.add(sig)
        flag = _usable_flag(row)
        if flag is not None:
            flagged_rows += 1
        if flag is None or flag:
            usable_rows += 1
            usable_sigs.add(sig)
    if flagged_rows == 0:
        usable_sigs = set(all_sigs)
    return {
        "rows": len(rows),
        "distinct_configs": len(all_sigs),
        "usable_rows": usable_rows,
        "distinct_usable_configs": len(usable_sigs),
        "supermajority_usable_configs": supermajority_usable_configs(rows),
    }


def _iter_records(obj, path=()):
    if isinstance(obj, dict):
        yield path, obj
        for key, val in obj.items():
            yield from _iter_records(val, path + (str(key),))
    elif isinstance(obj, list):
        for idx, val in enumerate(obj):
            yield from _iter_records(val, path + (str(idx),))


def _candidate_records(data):
    """Records reporting n_usable that make a statistical/arm claim."""
    for path, record in _iter_records(data):
        if "n_usable" not in record or not isinstance(record["n_usable"], (int, float)):
            continue
        if record.get("label") in PRECISION_LABELS or record.get("verdict") in PRECISION_LABELS:
            yield path, record
        elif any(k in record for k in ("paired_delta_ci", "paired_delta_mean", "ci")):
            yield path, record
        elif "n_effective_configurations" in record or "n_units" in record:
            yield path, record


def _effective_count(record):
    if "n_effective_configurations" in record:
        return record["n_effective_configurations"]
    if "n_units" in record:
        return record["n_units"]
    return None


def _is_config_unit(record):
    rule = record.get("unit_rule")
    return isinstance(rule, str) and "configuration" in rule.lower()


def _families_in_dir(metrics_path: Path):
    families = set()
    for jf in sorted(metrics_path.parent.glob("*.jsonl")):
        rows = _load_jsonl(jf)
        if not rows:
            continue
        for row in rows:
            if isinstance(row, dict) and "family" in row and _config_sig(row) is not None:
                families.add(row["family"])
    return families


def _record_family(path, record, families, explicit_rows):
    if isinstance(record.get("family"), str):
        return record["family"]
    for part in reversed(path):
        if part in families:
            return part
    if explicit_rows:
        fams = {r.get("family") for r in explicit_rows if _config_sig(r) is not None and r.get("family")}
        if len(fams) == 1:
            return next(iter(fams))
    for token in str(record.get("arm", "")).split():
        if token in families:
            return token
    return None


def _corpus_candidates(metrics_path: Path, family, n_usable):
    """Sibling corpora filtered to the arm's family; prefer corpora whose usable
    row count matches n_usable (so unrelated arms' files are never pooled)."""
    exact, others = [], []
    for jf in sorted(metrics_path.parent.glob("*.jsonl")):
        rows = _load_jsonl(jf)
        if not rows:
            continue
        parsed = [r for r in rows if _config_sig(r) is not None]
        if not parsed:
            continue
        if family is not None:
            parsed = [r for r in parsed if r.get("family", r.get("op_type", "")) == family]
            if not parsed:
                continue
        census = corpus_census(parsed)
        entry = (jf, census)
        if census["usable_rows"] == n_usable:
            exact.append(entry)
        else:
            others.append(entry)
    return exact if exact else others


def _repo_relative(path):
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except (OSError, ValueError):
        return None


def _declared_matches(declared, expected):
    if isinstance(declared, bool) or isinstance(expected, bool):
        return False
    return (isinstance(declared, (int, float))
            and isinstance(expected, (int, float))
            and declared == expected)


def _matching_exception_entries(metrics_path, where):
    rel = _repo_relative(metrics_path)
    if rel is None:
        return []
    return [entry for entry in SUPERMAJORITY_EXCEPTIONS
            if rel == entry["metrics"] and where == entry["record"]]


def _qaiu_evidence_error(entry):
    ev = entry["qaiu_evidence"]
    qp = REPO_ROOT / ev["path"]
    if _sha256(qp) != ev["sha256"]:
        return (f"qaiu evidence {ev['path']} sha256 mismatch "
                f"(pinned {ev['sha256']})")
    try:
        qdata = json.loads(qp.read_text())
    except (OSError, ValueError) as exc:
        return f"qaiu evidence {ev['path']} unreadable: {exc}"
    corrected = qdata.get("corrected_over_configs", {})
    if not isinstance(corrected, dict) or not _declared_matches(
            corrected.get("n_units"), ev["corrected_n_units"]):
        return (f"qaiu {ev['path']} corrected_over_configs.n_units="
                f"{corrected.get('n_units')!r} != pinned "
                f"{ev['corrected_n_units']!r}")
    return None


def _exception_pin_errors(entry, record, source_name, source_sha, computed):
    errors = []
    pinned_fields = entry["fields"]
    present = {f for f in ("n_effective_configurations", "n_units")
               if f in record}
    if present != set(pinned_fields):
        errors.append(
            f"declared effective fields {sorted(present)} != pinned "
            f"{sorted(pinned_fields)}")
    for field, expected in pinned_fields.items():
        if field in record and not _declared_matches(record[field], expected):
            errors.append(
                f"record {field}={record[field]!r} != pinned {expected!r}")
    if source_name != entry["source_corpus"]:
        errors.append(
            f"source corpus {source_name!r} != pinned "
            f"{entry['source_corpus']!r}")
    if source_sha != entry["source_corpus_sha256"]:
        errors.append(
            f"source corpus sha256 {source_sha!r} != pinned "
            f"{entry['source_corpus_sha256']!r}")
    if not _declared_matches(computed, entry["source_supermajority"]):
        errors.append(
            f"computed supermajority {computed!r} != pinned "
            f"{entry['source_supermajority']!r}")
    qerr = _qaiu_evidence_error(entry)
    if qerr is not None:
        errors.append(qerr)
    return errors


def _supermajority_exception(metrics_path, where, field, declared, source_name,
                             source_sha, computed):
    entries = _matching_exception_entries(metrics_path, where)
    if len(entries) != 1:
        return False
    entry = entries[0]
    if field not in entry["fields"]:
        return False
    if not _declared_matches(declared, entry["fields"][field]):
        return False
    if source_name != entry["source_corpus"]:
        return False
    if source_sha != entry["source_corpus_sha256"]:
        return False
    if not _declared_matches(computed, entry["source_supermajority"]):
        return False
    return _qaiu_evidence_error(entry) is None


def check_metrics_file(metrics_path: Path):
    data = json.loads(metrics_path.read_text())
    violations, notes = [], []
    checked = 0
    families = None
    for path, record in _candidate_records(data):
        checked += 1
        where = ".".join(path) or "<root>"
        n_usable = record["n_usable"]
        eff = _effective_count(record)

        explicit = record.get("source_corpus") or record.get("corpus_file")
        explicit_rows = None
        if explicit:
            files = explicit if isinstance(explicit, list) else [explicit]
            rows = []
            for name in files:
                p = Path(name)
                if not p.is_absolute():
                    p = metrics_path.parent / p
                if not p.exists():
                    violations.append(
                        f"{metrics_path}:{where}: named source corpus {name!r} does not exist"
                    )
                    rows = None
                    break
                part = _load_jsonl(p)
                if part is None:
                    violations.append(f"{metrics_path}:{where}: source corpus {name!r} is not JSONL")
                    rows = None
                    break
                rows.extend(part)
            if rows is not None:
                explicit_rows = rows
        if explicit is not None and explicit_rows is None:
            continue

        if families is None:
            families = _families_in_dir(metrics_path)
        family = _record_family(path, record, families, explicit_rows)

        if explicit_rows is not None:
            arm_rows = explicit_rows
            if family is not None:
                arm_rows = [r for r in arm_rows
                            if r.get("family", r.get("op_type", "")) == family]
            corpora = [(Path(str(explicit)), corpus_census(arm_rows))]
        else:
            corpora = _corpus_candidates(metrics_path, family, n_usable)

        if not corpora:
            if "n_effective_configurations" in record or "n_units" in record:
                violations.append(
                    f"{metrics_path}:{where}: restated effective count has no source corpus to cross-validate")
            notes.append(f"{metrics_path}:{where}: no source corpus for family {family!r}; skipped")
            continue

        for corpus_path, census in corpora:
            d_u = census["distinct_usable_configs"]
            pred_trips = (d_u < 2) or (n_usable > 2 * d_u)
            if explicit_rows is not None and "n_configurations" in record:
                if record["n_configurations"] != census["distinct_configs"]:
                    violations.append(
                        f"{metrics_path}:{where}: n_configurations={record['n_configurations']} "
                        f"!= source corpus distinct_configs={census['distinct_configs']}"
                    )
            if pred_trips:
                restated = (
                    eff is not None
                    and isinstance(eff, (int, float))
                    and (record.get("label") == "INSUFFICIENT"
                         or record.get("model_verdict") == "INSUFFICIENT")
                )
                if not restated:
                    violations.append(
                        f"{metrics_path}:{where}: N=n_usable={n_usable}, "
                        f"D_u={d_u} distinct usable configurations in {corpus_path.name} "
                        f"(FAIL: D_u<2 or N>2*D_u) and record is not restated with an "
                        f"effective configuration count + INSUFFICIENT label"
                    )
            if eff is not None and isinstance(eff, (int, float)) and eff < 2:
                if record.get("label") != "INSUFFICIENT" \
                        and record.get("model_verdict") != "INSUFFICIENT":
                    violations.append(
                        f"{metrics_path}:{where}: effective configurations={eff} < 2 "
                        f"but label={record.get('label')!r} is not INSUFFICIENT"
                    )
            source_path = corpus_path
            if not source_path.is_absolute():
                source_path = metrics_path.parent / source_path
            source_sha = _sha256(source_path)
            computed = census["supermajority_usable_configs"]
            entries = _matching_exception_entries(metrics_path, where)
            if entries:
                # Matching exception entries are pinned unconditionally (even
                # when declared == computed), and any duplicate/conflicting
                # entry fails closed instead of broadening the pin.
                if len(entries) != 1:
                    violations.append(
                        f"{metrics_path}:{where}: duplicate exception entries "
                        f"for this record; refusing to broaden the pin"
                    )
                    continue
                pin_errors = _exception_pin_errors(
                    entries[0], record, corpus_path.name, source_sha, computed)
                if pin_errors:
                    violations.append(
                        f"{metrics_path}:{where}: pinned exception violated in "
                        f"{corpus_path.name}: " + "; ".join(pin_errors)
                    )
                continue
            for field in ("n_effective_configurations", "n_units"):
                if field not in record:
                    continue
                declared = record[field]
                if _declared_matches(declared, computed):
                    continue
                violations.append(
                    f"{metrics_path}:{where}: restated {field}={declared!r} != "
                    f"source corpus supermajority usable configurations={computed} "
                    f"in {corpus_path.name} (qaiu rule: config signature "
                    f"(family,size,grid,block); usable iff usable-positive repeats "
                    f">= max(3, ceil(2*repeats/3)))"
                )
    return violations, checked, notes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="metrics.json files (default: experiments/*/metrics.json)")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    paths = [Path(p) for p in args.paths] if args.paths else sorted(root.glob("experiments/*/metrics.json"))
    results = {"files": len(paths), "checked_records": 0, "violations": [], "notes": []}
    for path in paths:
        if not path.exists():
            results["violations"].append(f"{path}: does not exist")
            continue
        violations, checked, notes = check_metrics_file(path)
        results["violations"].extend(violations)
        results["checked_records"] += checked
        results["notes"].extend(notes)
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for note in results["notes"]:
            print("NOTE:", note)
        for violation in results["violations"]:
            print("FAIL:", violation)
        print(
            f"metrics config-unit check: {len(results['violations'])} violation(s), "
            f"{results['checked_records']} arm record(s) across "
            f"{results['files']} metrics file(s)"
        )
    return 1 if results["violations"] else 0


if __name__ == "__main__":
    sys.exit(main())
