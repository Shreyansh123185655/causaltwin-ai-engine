#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "Virtualenv not found at $PYTHON_BIN"
  exit 1
fi

if [ ! -f "${ROOT_DIR}/models/sensefusion.pt" ]; then
  echo "Trained model not found. Running initial training..."
  "$PYTHON_BIN" -m backend.train
fi

echo "Starting SenseFusion FastAPI backend on http://127.0.0.1:8000 ..."
"$PYTHON_BIN" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

cleanup() {
  echo "Shutting down SenseFusion..."
  kill "$BACKEND_PID" 2>/dev/null || true
}
trap cleanup EXIT

sleep 2
echo "Starting SenseFusion Streamlit dashboard on http://127.0.0.1:8501 ..."
"${ROOT_DIR}/.venv/bin/streamlit" run frontend/app.py --server.port 8501 --server.address 0.0.0.0
