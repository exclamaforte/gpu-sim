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

PRECISION_LABELS = {"BETTER", "WORSE", "TIE", "UNRESOLVED"}
USABLE_KEYS = ("corrected_usable", "target_usable", "usable", "gate_pass")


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
