#!/usr/bin/env bash
set -euo pipefail

_shutdown() {
  if [[ -n "${API_PID:-}" ]]; then
    kill "${API_PID}" 2>/dev/null || true
  fi
}

trap _shutdown SIGTERM SIGINT

echo "Starting FastAPI on :8000"
uvicorn main:app --host 0.0.0.0 --port 8000 &
API_PID=$!

echo "Starting Streamlit UI on :8501"
streamlit run ui/__init__.py \
  --server.address=0.0.0.0 \
  --server.port=8501

_shutdown
