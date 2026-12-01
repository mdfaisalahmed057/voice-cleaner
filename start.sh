#!/usr/bin/env bash
set -euo pipefail

APP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${VENV:-$APP/venv}"
PORT="${PORT:-8000}"

if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi

"$VENV/bin/python" -m pip install -q --upgrade pip
"$VENV/bin/python" -m pip install -q -r "$APP/requirements.txt"

export PYTHONPATH="$APP${PYTHONPATH:+:$PYTHONPATH}"
echo "Voice Cleaner running at http://127.0.0.1:$PORT"
exec "$VENV/bin/python" -m uvicorn backend.app:app \
  --app-dir "$APP" --host 127.0.0.1 --port "$PORT"
