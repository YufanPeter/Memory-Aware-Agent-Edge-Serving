#!/usr/bin/env bash
# Backfill OpenMetrics files from deploy/observability/import/ into the running Prometheus.
#   deploy/observability/backfill.sh <file.om>...      (names relative to import/)
# Prometheus loads the new blocks on its next block reload (within about a minute).
set -euo pipefail
cd "$(dirname "$0")"
for f in "$@"; do
  echo "backfilling $f"
  docker compose exec -T prometheus promtool tsdb create-blocks-from openmetrics "/import/$f" /prometheus >/dev/null
done
