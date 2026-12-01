#!/usr/bin/env bash
# gpu-sim-yq4z: the mutation registry must not load EMPTY when exec'd without __file__.
#   run.sh            verify    run.sh --measure   the same, recorded into output.log + metrics.json
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WT="$(cd "$HERE/../.." && pwd)"
cd "$WT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p .lab/tmp   # a fresh tree has no .lab/tmp; the capture below tees into it
mode="${1:-}"
if [ "$mode" = "--measure" ]; then exec > >(tee "$HERE/output.log") 2>&1; fi
SCAN="python3 experiments/gpu-sim-yq4z/bare_exec.py scripts/fs2y_mutations.py"

echo "== A: the pre-submit's path -- bare exec, cwd = the repo root (must load every shard)"
$SCAN . | tee .lab/tmp/yq4z_a.txt
echo "caseA=$(sed -n 's/^COUNT //p' .lab/tmp/yq4z_a.txt | head -1)"
echo "shards_on_disk=$(ls scripts/fs2y_mutations.d/*.json | wc -l)"

echo "== B: cwd is a subdirectory -- the search must walk up, not guess"
$SCAN tests | tee .lab/tmp/yq4z_b.txt
echo "caseB=$(sed -n 's/^COUNT //p' .lab/tmp/yq4z_b.txt | head -1)"

echo "== C: cwd has no repo above it (/) -- must REFUSE, never return an empty registry"
$SCAN / | tee .lab/tmp/yq4z_c.txt
echo "caseC=$(grep -c 'Refusing to build an EMPTY registry' .lab/tmp/yq4z_c.txt || echo 0)"
echo "caseC_searched=$(grep -c 'Searched:' .lab/tmp/yq4z_c.txt || echo 0)"

echo "== D: a shard directory that exists and holds nothing -- must REFUSE too"
rm -rf .lab/tmp/yq4z_empty && mkdir -p .lab/tmp/yq4z_empty/scripts/fs2y_mutations.d
cp scripts/fs2y_mutations.py .lab/tmp/yq4z_empty/scripts/
# cwd matters: the resolver reads the TREE from the working directory when __file__ is absent, so the
# scenario must stand in the empty tree, not in the repo.
python3 experiments/gpu-sim-yq4z/bare_exec.py "$PWD/.lab/tmp/yq4z_empty/scripts/fs2y_mutations.py" .lab/tmp/yq4z_empty | tee .lab/tmp/yq4z_d.txt
echo "caseD=$(grep -c 'ZERO mutations' .lab/tmp/yq4z_d.txt || echo 0)"

echo "== E: the tests that pin all of it"
# pytest appends " in 0.21s": a run-variable token that makes two identical runs differ byte for byte.
# Keep the COUNT and drop the duration, so output.log is a function of the tree.
python3 -m pytest tests/test_yq4z_mutation_registry_loading.py -q -p no:cacheprovider 2>&1 \
  | tail -1 | sed 's/ in [0-9.]*s$//' | tee .lab/tmp/yq4z_e.txt || true
caseE="$(sed -n 's/^\([0-9]\+\) passed.*/\1/p' .lab/tmp/yq4z_e.txt | head -1)"
echo "caseE=${caseE:-0}"
# a collection failure would print no count; that must FAIL the artifact, not be recorded as 0
if [ "${caseE:-0}" != "5" ]; then echo "YQ4Z FAIL: the tests did not collect/run (caseE=${caseE:-missing})"; exit 1; fi

echo "== F: the repo's own checker still sees the whole registry"
python3 -c "import scripts.fs2y_mutations as m; print('registry', len(m.MUTATIONS))" | tee .lab/tmp/yq4z_f.txt
echo "registry=$(sed -n 's/^registry //p' .lab/tmp/yq4z_f.txt)"

if [ "$mode" = "--measure" ]; then python3 "$HERE/make_metrics.py" --write; else python3 "$HERE/make_metrics.py" --verify; fi
