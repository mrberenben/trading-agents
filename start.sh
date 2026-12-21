#!/usr/bin/env bash
# Start all Trading Agents services (FastAPI backend + Next.js frontend) in one command.
# Works in Windows Git Bash, WSL, macOS, and Linux.

set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-3000}"

# Resolve shared Python virtual environment (Windows .venv/Scripts or Unix .venv/bin)
if [[ -x "$ROOT_DIR/.venv/Scripts/python.exe" ]]; then
  PYTHON_BIN="$ROOT_DIR/.venv/Scripts/python.exe"
elif [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
else
  echo "[error] Shared Python virtualenv not found at $ROOT_DIR/.venv" >&2
  echo "        Create it with: uv venv .venv --python 3.12" >&2
  exit 1
fi

# Resolve frontend package manager (prefer pnpm per AGENTS.md)
if command -v pnpm >/dev/null 2>&1; then
  FRONTEND_CMD=(pnpm run dev --port "$FRONTEND_PORT")
elif command -v npm >/dev/null 2>&1; then
  FRONTEND_CMD=(npm run dev -- --port "$FRONTEND_PORT")
else
  echo "[error] Neither pnpm nor npm was found in PATH." >&2
  exit 1
fi

if [[ ! -d "$ROOT_DIR/frontend/node_modules" ]]; then
  echo "[warn] frontend/node_modules not found. Installing dependencies..."
  if command -v pnpm >/dev/null 2>&1; then
    (cd "$ROOT_DIR/frontend" && pnpm install)
  else
    (cd "$ROOT_DIR/frontend" && npm install)
  fi
fi

BACKEND_PID=""
FRONTEND_PID=""
CLEANED_UP=0

cleanup() {
  if [[ "$CLEANED_UP" -eq 1 ]]; then
    return
  fi
  CLEANED_UP=1
  echo ""
  echo "[start.sh] Shutting down services..."

  for pid in "$BACKEND_PID" "$FRONTEND_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done

  wait 2>/dev/null || true
  echo "[start.sh] All services stopped."
}

trap cleanup INT TERM EXIT

echo "============================================================"
echo " Trading Agents — Starting All Services"
echo "============================================================"
echo "  Frontend : http://localhost:${FRONTEND_PORT}"
echo "  Backend  : http://${BACKEND_HOST}:${BACKEND_PORT}"
echo "  API Docs : http://${BACKEND_HOST}:${BACKEND_PORT}/docs"
echo "  WS Stream: ws://${BACKEND_HOST}:${BACKEND_PORT}/ws/stream?symbol=BTCUSDT&interval=1m"
echo "============================================================"
echo "Press Ctrl+C to stop all services."
echo ""

(
  cd "$ROOT_DIR/backend"
  exec "$PYTHON_BIN" -m uvicorn app.main:app --reload --host "$BACKEND_HOST" --port "$BACKEND_PORT"
) &
BACKEND_PID=$!

(
  cd "$ROOT_DIR/frontend"
  exec "${FRONTEND_CMD[@]}"
) &
FRONTEND_PID=$!

# Wait until either service exits, then tear down both cleanly
while true; do
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "[start.sh] Backend exited."
    break
  fi
  if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
    echo "[start.sh] Frontend exited."
    break
  fi
  sleep 1
done
