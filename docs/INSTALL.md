# Installation

Picky is run from a checkout of this repository; there is nothing to install system-wide.

## Requirements

| | |
|---|---|
| Operating system | Linux or macOS. On Windows use WSL 2 (the experiment runners use POSIX file locks). Developed and tested on Ubuntu. |
| Python | 3.12 is the tested version (`requirements.lock` is a 3.12 environment). Older versions are untested. |
| Disk | about 1 GB for the demonstration (most of it Python packages); about 1.5 GB more for the full HotpotQA index, raw downloads and model caches |
| Memory | 2 GB are enough for the demonstration; 8 GB are comfortable for experiments |
| Network | needed for `pip install`; not needed to run the prepared demonstration or the tests |
| GPU | not needed. Only a local Ollama server benefits from one. |

## Level 1: the prepared demonstration and the tests

```bash
git clone https://github.com/saeidsheikhi/Picky.git
cd Picky
bash scripts/setup.sh
```

or step by step:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt            # version ranges;  pip install -r requirements.lock  gives the exact tested versions
python scripts/prepare_demo.py --check     # about 20 seconds
python -m pytest                           # 66 tests
bash scripts/demo.sh                       # http://127.0.0.1:8501
```

`scripts/prepare_demo.py` reads `demo_pack/` and writes only inside the repository:

- `data/hotpot_passages.jsonl`, `data/squad_passages.jsonl` (unpacked corpora, verified against the
  checksums in `data/*_meta.json`);
- `state/index/<corpus>/` (BM25 index, stored query scores, reranker scores; for SQuAD the complete
  dense index);
- `state/llm_cache.sqlite` (the recorded generator calls; an existing cache is kept and extended).

It is idempotent. `data/*_passages.jsonl`, `state/`, `.venv/` and `.env` are ignored by git.

`python scripts/preflight.py` reports what the installation can do (packages, corpora, whether
Ollama is reachable, whether a key is configured). It prints no secret and makes no paid call.

## Level 2: your own questions

Copy an example configuration and edit it (`configs/README.md`, `.env.example`):

```bash
cp configs/local-ollama.env .env && chmod 600 .env
```

| Variable | Meaning | Default |
|---|---|---|
| `OLLAMA_BASE_URL` | address of the Ollama server | `http://127.0.0.1:11434` in the examples; empty if there is no `.env` |
| `OLLAMA_EMBED_MODEL` | embedding model; the released indexes and caches use `nomic-embed-text:latest` | `nomic-embed-text:latest` |
| `OLLAMA_TIMEOUT` | seconds to wait for a local generation | `240` |
| `OPENROUTER_API_KEY` | key of a dedicated OpenRouter account key with a non-resetting credit limit | empty |
| `OPENROUTER_ENABLED` | `0` disables every paid call | `1` |
| `OPENROUTER_MAX_USD` | hard cap of the budget guard, in USD; the key's credit limit must not exceed it | `10` |
| `OPENROUTER_MAX_OUTPUT`, `OPENROUTER_MAX_INPUT_BYTES` | per-call limits of the budget guard | `256`, `24000` |
| `DEMO_REMOTE_MODELS` | hosted generators offered in the sidebar, comma separated | `openai/gpt-4o-mini` |
| `WORK_STOP_UTC` | optional time after which experiment runners start no new work | empty |
| `DEMO_HOST`, `DEMO_PORT` | read by `scripts/demo.sh` from the shell environment (not from `.env`) | `127.0.0.1`, `8501` |

**Ollama.** Install it from <https://ollama.com>, then:

```bash
ollama pull nomic-embed-text      # required for new questions and index builds
ollama pull qwen2.5:7b            # optional local generator
```

**OpenRouter.** Create a key at <https://openrouter.ai> with a credit limit (for example 5 USD)
that does not reset, set `OPENROUTER_MAX_USD` to that limit or higher, and paste the key into
`.env`. The budget guard (`rag_audit/providers.py`) checks the key before every call, reserves the
worst-case price of the call (the model's full context length at its listed prices), settles the
reservation with the reported cost, and keeps it if the outcome of the call is unknown. Because of
the worst-case reservation, a model with a very long context window can block the budget with a
few failed calls; prefer models with moderate context lengths. The ledger is
`state/budget.sqlite`; `python scripts/preflight.py` shows the accounted total.

On the SQuAD corpus your own questions work as soon as the embedding model is reachable. On the
HotpotQA corpus they need the full dense index (Level 3).

## Level 3: corpora, indexes, experiments

```bash
pip install -r requirements-experiments.txt
bash scripts/prepare_data.sh               # both corpora; or: bash scripts/prepare_data.sh hotpot
```

See [REPRODUCE.md](REPRODUCE.md).

## Troubleshooting

| Symptom | Cause and remedy |
|---|---|
| "No corpus is prepared" in the application | run `python scripts/prepare_demo.py` |
| Yellow banner "Cache-only mode" | no generator is configured or reachable. Expected for the prepared demonstration; configure a generator for anything else |
| "This run needs a generator call that is not in the call cache" | the step is not part of the recorded scenarios (changed sidebar setting, edited context, own question). Reset the sidebar to the defaults or configure a generator |
| "This question is not part of the demonstration pack" | own question on HotpotQA without the full dense index; build it (Level 3) or use the SQuAD corpus |
| "its embedding could not be computed" | the Ollama server or the embedding model is not reachable; check `OLLAMA_BASE_URL` and `ollama list` |
| `demo_pack/... is missing or damaged` | the checkout is incomplete or files were converted (line endings); clone again. `.gitattributes` disables conversion |
| First use of an uncached question downloads a model | the cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`, on the order of 100 MB) is fetched by `fastembed` into `.cache/` |
| `ModuleNotFoundError: fcntl` | native Windows is not supported; use WSL 2 |
| "Use a dedicated non-resetting OpenRouter API key …" | the key has no credit limit, a resetting one, or one above `OPENROUTER_MAX_USD` |

## Removing everything

All state is inside the checkout: delete `.venv/`, `state/`, `.cache/`, `data/*_passages.jsonl`,
`data/raw/` and `.env`, or delete the whole directory.
