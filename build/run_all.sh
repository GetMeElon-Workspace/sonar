#!/bin/zsh
# Data in, everything out: train, score the public test, build the dashboard.
cd "$(dirname "$0")"
until [ -f data/READY ]; do sleep 2; done
echo "training data here $(date +%T)"
uv run python -m detector.train || exit 1
echo "trained $(date +%T)"
uv run python -m detector.cases --print | cut -c1-260
until [ -f data/READY_TEST ]; do sleep 2; done
uv run predict --input data/public_test --output out/predictions.parquet
echo "finished $(date +%T)"
