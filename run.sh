#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if command -v py.exe >/dev/null 2>&1; then
  exec py.exe -3.12 backend/app.py
elif command -v python3 >/dev/null 2>&1; then
  exec python3 backend/app.py
else
  echo "Python not found. Run 'py.exe -3.12 backend/app.py' on Windows/WSL."
  exit 1
fi
