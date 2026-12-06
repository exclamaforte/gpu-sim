MUTATIONS = {"a71c_stage_scope_all_files": "is_record says every touched file is a record, so a code-only edit demands a declaration again (gpu-sim-a71c)"}

def apply(root):
    """Restore the over-broad scope the PI ruled against: every file under experiments/<id>/ is a record.

    Bound test: tests/test_a71c_staleness_scope.py::A71cStalenessScopeTest::test_a_code_only_edit_is_not_asked_for_a_declaration
    -- with the scope widened, a branch that edits only an artifact's run.sh is refused for "declares no
    measuring mode", which is the over-reach the ruling named.
    """
    import os
    path = os.path.join(root, "scripts", "check_metrics_staleness.py")
    text = open(path).read()
    old = '''    if name in RECORD_NAMES or name in declared_outputs:
        return True'''
    if old not in text:
        raise RuntimeError("a71c_stage_scope_all_files: is_record is not where it was")
    mutated = text.replace(old, '''    if True:  # MUTATED: pre-fix scope, every touched file counts as a record
        return True''', 1)
    if mutated == text:
        raise RuntimeError("a71c_stage_scope_all_files: mutation changed nothing")
    open(path, "w").write(mutated)
    return text, path
