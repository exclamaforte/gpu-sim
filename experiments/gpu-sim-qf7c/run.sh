#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 -m pytest tests/test_qf7c_deletes_landed.py -q
