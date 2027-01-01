#!/usr/bin/env bash
# Offline sanity check on synthetic data (a few minutes on CPU). NOT real results.
set -e
python -m src.make_synthetic --config configs/smoke.yaml --n 300
python -m src.experiments    --config configs/smoke.yaml
python -m src.analyze        --config configs/smoke.yaml
