MUTATIONS = {"9pa0_plant_reads_the_label": "9pa0: the table is derived from the 2:1 spec even when the arm points at the 1:1 spec (the plant stops biting)"}

def apply(root):
    """Derive from the 2:1 spec unconditionally, so the plant's table carries the 2:1 rates and the bite becomes unobservable. Bound test: test_the_plant_table_cannot_produce_the_two_to_one_number."""
    import os
    path = os.path.join(root, 'experiments/gpu-sim-9pa0/rate_table.py')
    text = open(path).read()
    old = '    spec = fabric_spec.load_spec(Path(spec_path))'
    if old not in text:
        raise RuntimeError("9pa0_plant_reads_the_label: anchor not found")
    open(path, "w").write(text.replace(old, '    spec = fabric_spec.load_spec(Path(spec_path).parent / "spec_2to1.json")  # MUTATED', 1))
    return text, path
