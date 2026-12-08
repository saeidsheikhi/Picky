#!/usr/bin/env bash
# Download the public datasets and build the full corpora and indexes used in the experiments.
#   bash scripts/prepare_data.sh [hotpot] [squad]        (default: both)
# Needs: pip install -r requirements-experiments.txt, network access, and an Ollama server with the
# embedding model (ollama pull nomic-embed-text). The HotpotQA index takes about an hour on a GPU
# and needs about 300 MB of disk. Not needed for the prepared demonstration.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${VIRTUAL_ENV:-}" && -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
sets=("$@"); [[ ${#sets[@]} -gt 0 ]] || sets=(hotpot squad)
for ds in "${sets[@]}"; do
  [[ "$ds" == hotpot || "$ds" == squad ]] || { echo "unknown dataset: $ds"; exit 2; }
  want=$(python -c "import json;print(json.load(open('data/${ds}_meta.json'))['corpus_sha256'])")
  cp "data/${ds}_meta.json" "data/${ds}_meta.reference.json"
  cp "data/${ds}_questions.jsonl" "data/${ds}_questions.reference.jsonl"
  python -m rag_audit.whynot.corpus "$ds" > /dev/null   # downloads the raw data to data/raw/ and rewrites passages, questions and meta
  got=$(python -c "import json;print(json.load(open('data/${ds}_meta.json'))['corpus_sha256'])")
  if [[ "$want" != "$got" ]]; then
    mv "data/${ds}_meta.reference.json" "data/${ds}_meta.json"; mv "data/${ds}_questions.reference.jsonl" "data/${ds}_questions.jsonl"
    echo "ERROR: the rebuilt ${ds} corpus differs from the one used in the experiments (the upstream dataset may have changed)."
    echo "       The reference files were restored; the released results and the demonstration pack refer to corpus ${want:0:12}."
    exit 1
  fi
  if ! cmp -s "data/${ds}_questions.jsonl" "data/${ds}_questions.reference.jsonl"; then
    mv "data/${ds}_questions.reference.jsonl" "data/${ds}_questions.jsonl"; mv "data/${ds}_meta.reference.json" "data/${ds}_meta.json"
    echo "ERROR: the rebuilt ${ds} question file differs from the released one; the reference files were restored."; exit 1
  fi
  rm "data/${ds}_meta.reference.json" "data/${ds}_questions.reference.jsonl"
  echo "${ds}: corpus rebuilt and identical to the released one (${got:0:12})"
  if ! python - <<'PY'
import sys
import requests
from rag_audit.config import env
from rag_audit.whynot.index import embed_model
try:
    names = [m["name"] for m in requests.get(env("OLLAMA_BASE_URL").rstrip("/") + "/api/tags", timeout=10).json()["models"]]
except Exception:
    sys.exit("The corpus is ready, but no Ollama server answers at OLLAMA_BASE_URL. Set it in .env (see configs/local-ollama.env) and run this script again.")
if embed_model() not in names:
    sys.exit(f"The corpus is ready, but the embedding model {embed_model()} is not installed: run  ollama pull nomic-embed-text  and run this script again.")
PY
  then exit 3; fi
  python -m rag_audit.whynot.index "$ds"                # BM25 + dense embeddings (resumable)
done
