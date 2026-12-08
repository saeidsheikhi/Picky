# Example configurations

Picky reads its settings from a `.env` file in the repository root (never committed). Copy one of
these files to `.env` and edit it:

| File | Use |
|---|---|
| `offline-demo.env` | prepared demonstration only; no model server and no key (an absent `.env` behaves the same) |
| `local-ollama.env` | embeddings and generator from a local Ollama server; no paid call is possible |
| `openrouter.env` | local embeddings, hosted generator through OpenRouter behind the budget guard |

```bash
cp configs/local-ollama.env .env && chmod 600 .env
```

`.env.example` in the repository root documents every variable. The pipeline configuration itself
(hybrid weight, retrieval depth, reranking, context size) is not a file: it is set in the sidebar of
the demonstration and by the options of `python -m rag_audit.whynot.experiment freeze`, and it is
recorded in the manifest of every experiment (`results/<namespace>/manifest.json`).
