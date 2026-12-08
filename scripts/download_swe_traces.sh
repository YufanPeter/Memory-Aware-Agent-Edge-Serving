#!/usr/bin/env bash
# Download one shard (~89 MB, ~6.7k trajectories) of nebius/SWE-agent-trajectories (CC BY 4.0)
# into data/traces/, then convert it to the replay format (data/traces/swe_agent.jsonl).
set -euo pipefail
cd "$(dirname "$0")/.."
SHARD="${SHARD:-data/train-00000-of-00012.parquet}"
hf download nebius/SWE-agent-trajectories --repo-type dataset \
  --include "$SHARD" --local-dir data/traces/swe_agent_raw
uv run python scripts/convert_swe_traces.py "data/traces/swe_agent_raw/$SHARD" data/traces/swe_agent.jsonl "$@"
