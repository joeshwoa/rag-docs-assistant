#!/bin/sh
set -e
# Only the API container migrates (RUN_MIGRATIONS=1); workers start after it is healthy.
if [ "${RUN_MIGRATIONS:-0}" = "1" ]; then
  echo "Running database migrations..."
  alembic upgrade head
fi
# Fresh directory for merged Prometheus metrics of all uvicorn worker processes.
if [ -n "${PROMETHEUS_MULTIPROC_DIR:-}" ]; then
  rm -rf "$PROMETHEUS_MULTIPROC_DIR" && mkdir -p "$PROMETHEUS_MULTIPROC_DIR"
fi
exec "$@"
