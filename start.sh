#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[ERROR] python3 not found. Please install Python 3.11+ first." >&2
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[NoteLens] Creating virtual environment in .venv ..."
  "$PYTHON_BIN" -m venv .venv
  echo "[NoteLens] Installing Python dependencies from requirements.txt ..."
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi

export PYTHONUTF8=1
export PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/vendor/copisteria/src"
HOST="${NOTELENS_HOST:-${IKAYAS_HOST:-127.0.0.1}}"
PORT="${NOTELENS_PORT:-${IKAYAS_PORT:-8000}}"

echo "[NoteLens] Starting workbench at http://${HOST}:${PORT}"
(
  sleep 2
  if command -v open >/dev/null 2>&1; then
    open "http://${HOST}:${PORT}" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "http://${HOST}:${PORT}" >/dev/null 2>&1 || true
  fi
) &

exec .venv/bin/python -X utf8 -m uvicorn app.server:app --host "$HOST" --port "$PORT"
