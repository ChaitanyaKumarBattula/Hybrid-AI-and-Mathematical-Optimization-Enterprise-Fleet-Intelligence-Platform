#!/bin/sh
set -eu
if [ "${1:-serve}" != "serve" ]; then
  echo "Expected SageMaker serve argument" >&2
  exit 2
fi
exec python -m uvicorn fleet_cloud.inference:app --host 0.0.0.0 --port 8080
