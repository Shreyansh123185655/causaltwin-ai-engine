#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python3.11 || command -v python3)"
fi

if [ ! -f "${ROOT_DIR}/models/causaltwin.pt" ]; then
  echo "Training CausalTwin checkpoint..."
  "$PYTHON_BIN" -m backend.train
fi

UI_PORT="${PORT:-8501}"
echo "Starting CausalTwin FastAPI on http://127.0.0.1:8000 ..."
"$PYTHON_BIN" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

cleanup() {
  kill "$BACKEND_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "Waiting for /healthz ..."
for _ in $(seq 1 30); do
  if "$PYTHON_BIN" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" 2>/dev/null; then
    break
  fi
  sleep 0.5
done

echo "Starting CausalTwin Dashboard on http://0.0.0.0:${UI_PORT} ..."
exec "$PYTHON_BIN" -m streamlit run frontend/app.py --server.port "${UI_PORT}" --server.address 0.0.0.0 --server.headless true
