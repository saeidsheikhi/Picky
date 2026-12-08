#!/usr/bin/env bash
# One-step setup on Linux or macOS: virtual environment, dependencies, demonstration pack, tests.
#   bash scripts/setup.sh
# No model server, key or account is needed. Re-running is safe.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  [[ -d .venv ]] || "$PY" -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/prepare_demo.py --check
python -m pytest
printf '\nSetup complete. Start the demonstration with:\n  source .venv/bin/activate && bash scripts/demo.sh\n'
