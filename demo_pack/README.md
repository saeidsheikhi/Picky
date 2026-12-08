# Demonstration pack

Everything the prepared scenarios need, so that the demonstration runs without an embedding model,
a generator or a key. Install it with `python scripts/prepare_demo.py` (see `docs/DEMO.md`).

| File | Content |
|---|---|
| `hotpot_passages.jsonl.xz`, `squad_passages.jsonl.xz` | the passage corpora (66,581 and 2,067 passages), xz-compressed; their SHA-256 after unpacking is `corpus_sha256` in `data/<corpus>_meta.json` |
| `<corpus>/dense_scores.npz` | for every question the scenarios score: the cosine of its embedding with every passage, computed once with the full dense index (float32, one vector per question; 28 for HotpotQA, 3 for SQuAD) |
| `<corpus>/query_cache.sqlite` | the query embeddings and the cross-encoder scores the scenarios use (1,908 and 238 scores) |
| `squad/dense.npy`, `squad/dense_meta.json` | the complete dense index of the SQuAD corpus (2,067 × 768, `nomic-embed-text`) |
| `llm_cache.sqlite` | the 206 generator calls of the scenarios (request and response of `openrouter:openai/gpt-4o-mini`, temperature 0, seed 2027), copied from the call cache of the study |
| `expected.json` | the outcome of every step of every scenario, as computed with the full index |
| `MANIFEST.json` | sizes and SHA-256 of all files, corpus hashes, model names |

How it was made: `scripts/build_demo_pack.py` replayed every example of `demo/examples.json`
through `rag_audit/demo_scenarios.py` on a full installation, with a generator that can only
answer from the call cache, and exported exactly the calls, score vectors and reranker scores that
were used. Nothing was generated for the pack; a step whose calls were not in the cache is marked
`"available": false` in `expected.json`.

Why score vectors: the full dense index of the HotpotQA corpus is a 205 MB file that takes about an
hour to build. The score vector of a question is the result of the one step that needs it; all
later steps (normalisation, hybrid score, ranks, the exact weight sweep, reranking, selection) are
computed by the unchanged engine at run time (`rag_audit/demo_index.py`).

Licence: the corpora, the prompts in the call cache and the questions are derived from HotpotQA and
SQuAD v1.1 (CC BY-SA 4.0); see `DATA_LICENSES.md` in the repository root.
