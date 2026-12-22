#!/usr/bin/env bash
# hand-portal one-command runner. Usage: ./run.sh [video.mp4]
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "First run: creating virtual environment..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi
export PYTHONPATH=src
.venv/bin/python -m hand_portal --source "${1:-0}"
