#!/usr/bin/env bash
# Full pipeline: (later phases add) generate data -> run CLI -> pytest -> benchmark.
# Used by Docker CMD, `make local` and CI.
set -euo pipefail

cd "$(dirname "$0")/.."
START=$(date +%s)

echo "== Running test suite =="
python -m pytest -q

END=$(date +%s)
echo "== Pipeline finished in $((END - START)) s =="
