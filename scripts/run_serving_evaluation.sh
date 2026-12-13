#!/usr/bin/env bash
# Measure capacity, generate bursty arrivals and evaluate all policies on a 16k KV pool.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -m scripts.sweep experiments/selective_kv/peak_capacity_16k.yaml
uv run python -m analysis.capacity_tuning results/p3_cap16k --json results/p3_cap16k/tune.json
uv run python -m scripts.generate_bursty_workloads --from-runs results/p3_cap16k/base_r1.75
# The load levels follow the plan only if the capacity is in the range seen so far (tuning 48.5, smoke 56.4);
# anything else means something broke, so stop before the main runs.
cap=$(cat results/p3_main16k_capacity.txt)
python3 -c "import sys; c=float('$cap'); sys.exit(0 if 40 <= c <= 75 else 1)" \
    || { echo "capacity $cap tasks/min outside 40-75: stopping before the main runs" >&2; exit 1; }
uv run python -m scripts.sweep experiments/selective_kv/bursty_traffic_16k.yaml
uv run python -m analysis.serving_evaluation results/p3_main16k --capacity "$(cat results/p3_main16k_capacity.txt)" \
    --json results/p3_main16k/main.json
