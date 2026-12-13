#!/usr/bin/env bash
# Build a throwaway artifact whose measuring mode writes <measured> shards into metrics.json while the
# COMMITTED file says <committed>. Third argument 'nodeclare' omits measure.json on purpose.
set -euo pipefail
D="$1"; COMMITTED="$2"; MEASURED="$3"; DECL="${4:-declare}"; MOVE="${5:-keep}"
rm -rf "$D"; mkdir -p "$D/experiments/bead1" "$D/scripts"
cat > "$D/experiments/bead1/run.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
if [ "\${1:-}" = "--measure" ]; then
  echo '{"shards": $MEASURED}' > metrics.json
  exit 0
fi
echo "default mode: verify only, writes nothing (the --measure/--verify convention)"
SH
echo '{"shards": '"$COMMITTED"'}' > "$D/experiments/bead1/metrics.json"
if [ "$DECL" = "declare" ]; then
  printf '{"command": ["bash", "run.sh", "--measure"], "gpu": false, "wall_bound_s": 60}\n' \
    > "$D/experiments/bead1/measure.json"
fi
echo "print('main')" > "$D/scripts/resolve_trunk.py"
git -C "$D" init -q -b main
git -C "$D" config user.email t@example.com
git -C "$D" config user.name t
git -C "$D" add -A && git -C "$D" commit -qm "artifact"
echo note > "$D/experiments/bead1/notes.md"
if [ "$MOVE" = "touchrecord" ]; then
  # the branch EDITS the record itself: the j27s pin must not exempt it any more
  echo '{"shards": '"$((COMMITTED - 1))"'}' > "$D/experiments/bead1/metrics.json"
fi
git -C "$D" add -A && git -C "$D" commit -qm "branch touches the artifact"
