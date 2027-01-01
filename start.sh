#!/usr/bin/env bash
# Starts the inference service (8001) and the robot controller + dashboard (8000).
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/uvicorn ]; then
  echo "First run: installing Python packages (PyBullet compiles for about a minute)..."
  PY=$(command -v python3.11 || command -v python3.12 || command -v python3)
  "$PY" -m venv .venv
  # PyBullet has no Apple Silicon wheel. Recent Xcode SDKs clash with its bundled zlib
  # unless fdopen is predefined.
  if [ "$(uname)" = Darwin ]; then
    export CFLAGS="-Dfdopen=fdopen ${CFLAGS:-}" ARCHFLAGS="-arch $(uname -m)"
  fi
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
fi
[ -d frontend/node_modules ] || (cd frontend && npm ci --no-fund --no-audit)
if [ ! -d frontend/dist ] || [ -n "$(find frontend/src frontend/index.html -newer frontend/dist/index.html)" ]; then
  (cd frontend && npm run build)
fi

for port in 8000 8001; do
  if lsof -nP -iTCP:$port -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port $port is already in use. Stop that program and try again."; exit 1
  fi
done

pids=()
cleanup() { trap - EXIT INT TERM; kill "${pids[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT INT TERM

if command -v ollama >/dev/null && ! curl -sf -m 2 http://127.0.0.1:11434/api/version >/dev/null; then
  echo "Starting Ollama..."
  ollama serve >/dev/null 2>&1 & pids+=($!)
  sleep 2
fi
.venv/bin/uvicorn backend.inference.app:app --port 8001 --log-level info --no-access-log & pids+=($!)
.venv/bin/uvicorn backend.robot.app:app --port 8000 --log-level warning & pids+=($!)
for _ in $(seq 60); do curl -sf -m 1 http://127.0.0.1:8000/api/health >/dev/null && break; sleep 0.5; done
echo; echo "  Dashboard: http://localhost:8000   (Ctrl+C to stop)"; echo
wait
