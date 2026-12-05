#!/usr/bin/env bash
# Full pipeline: generate data -> run CLI -> pytest -> benchmark.
# Used by Docker CMD, `make local` and CI.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-$PWD/src}"
START=$(date +%s)

echo "== 1/4 Generating sample data (seed 42, 1000 bonds) =="
python scripts/generate_data.py --seed 42 --n 1000 --out data

echo "== 2/4 Running the pricing CLI =="
mkdir -p out
python -m bondengine run --bonds data/bonds.csv --curve data/curve.csv \
    --settlement 2025-01-15 --out out/results.csv

echo "== 3/4 Running test suite =="
python -m pytest -q

echo "== 4/4 Benchmarks =="
if [ -f benchmarks/bench.py ]; then
    python benchmarks/bench.py
else
    echo "(benchmarks/bench.py not added yet - skipped)"
fi

END=$(date +%s)
echo "== Pipeline finished in $((END - START)) s =="
