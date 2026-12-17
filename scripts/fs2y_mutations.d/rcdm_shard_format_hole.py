"""rcdm: restore the two shard-format holes fixed by gpu-sim-rcdm.

Reverts MAX_DESC usage in the description ceiling comparison/message to the
old hardcoded 120 (so tightening MAX_DESC no longer affects the rule/message),
and removes the new refusal for an existing .py that exports no/empty MUTATIONS
without a data_only declaration.

tests/test_rcdm_shard_format_arms.py::
test_py_without_nonempty_mutations_must_declare_data_only and
test_max_desc_ceiling_is_single_sourced_in_message must fail by ASSERTION.
"""
import os

MUTATIONS = {
    "rcdm_shard_format_hole":
        "rcdm: restore shard-format hardcoded 120 message and empty-MUTATIONS pass",
}

NEW_CEIL = '''        elif len(desc) > MAX_DESC:
            errors.append(f"{key}: description too long ({len(desc)} > {MAX_DESC})")
'''

OLD_CEIL = '''        elif len(desc) > 120:
            errors.append(f"{key}: description too long ({len(desc)} > 120)")
'''

NEW_ELSE = '''            else:
                data_only = bool(meta.get("data_only", False)) or (
                    "function" in meta and meta.get("function") is None)
                if not data_only:
                    errors.append(
                        f"{key}: .py exports no MUTATIONS and not declared data_only")
'''

OLD_ELSE = '''            else:
                pass  # MUTATION: dedupe hole restored (gpu-sim-rcdm)
'''


def apply(root):
    path = os.path.join(root, "scripts", "check_shard_format.py")
    backup = open(path).read()
    if backup.count(NEW_CEIL) != 1:
        raise RuntimeError("rcdm_shard_format_hole: ceiling block moved")
    if backup.count(NEW_ELSE) != 1:
        raise RuntimeError("rcdm_shard_format_hole: empty-MUTATIONS else block moved")
    mutated = backup.replace(NEW_CEIL, OLD_CEIL, 1).replace(NEW_ELSE, OLD_ELSE, 1)
    if mutated == backup:
        raise RuntimeError("rcdm_shard_format_hole: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
