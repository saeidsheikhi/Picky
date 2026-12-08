#!/usr/bin/env bash
# Start the demonstration (Streamlit). Binds to 127.0.0.1 unless DEMO_HOST is exported.
#   bash scripts/demo.sh            ->  http://127.0.0.1:8501
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${VIRTUAL_ENV:-}" && -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
exec python -m streamlit run app.py --server.address "${DEMO_HOST:-127.0.0.1}" --server.port "${DEMO_PORT:-8501}" \
     --server.headless true --browser.gatherUsageStats false
