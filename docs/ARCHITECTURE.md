# Architecture

## The pipeline under inspection

`rag_audit/whynot/pipeline.py` implements the cascade

    retrieve(alpha, k)  →  rerank  →  select(m)  →  generate

- **retrieve.** Hybrid score `s_alpha(d) = alpha * e(d) + (1 - alpha) * b(d)`, where `b` is the BM25
  score divided by its maximum over the corpus and `e` is the min-max normalised cosine similarity
  of the query and passage embeddings, both normalised per query over the *whole* corpus. The score
  is therefore linear in `alpha` and independent of the depth `k`. The top `k` passages are kept
  (`k ≤ 100`).
- **rerank.** Optional cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`, ONNX, CPU).
- **select.** The first `m` passages form the context (`m ≤ 10`).
- **generate.** The generator answers from the numbered passages only and returns a JSON object
  with a short answer and citations (temperature 0, fixed seed).

Every stage is a pure function of its inputs. Score components are cached per query, cross-encoder
scores per (query, passage) and generator outputs per (model identity, messages, decoding
parameters). Replaying a refined configuration therefore recomputes only what changed.

## The why-not engine (`rag_audit/whynot/engine.py`)

| Step | Function | Generator calls |
|---|---|---|
| Candidate evidence: hybrid search with the expected answer appended, plus passages that contain the answer string, ordered with the cross-encoder | `candidates` | 0 |
| Witness discovery: a speculative replay of the cheapest refinement that carries the top candidate into the context, then sufficiency probes on growing candidate sets; a found set is shrunk by one leave-one-out pass | `discover`, `minimise` | counted against the budget |
| Lineage and picky operator: rank of each witness after retrieval and after reranking; the first stage that drops a witness | `lineage`, `picky` | 0 |
| Exact sweep: for a witness, the rank under `s_alpha` changes only where its score line crosses another passage's line; all breakpoints are computed in one pass | `RankCurve`, `required_depth` | 0 |
| Enumeration: configurations `(alpha, k, rerank, m)` under which every witness reaches the context, with penalty `w_alpha·|Δalpha| + w_k·|Δk|/k + w_m·|Δm|/m + w_rerank·[toggled]` | `propose` | 0 |
| Verification: replay only the generator on the refined context, cheapest first, until the answer is the expected one or the budget is spent | `verify` | counted against the budget |
| Witness-free baselines with the same budget: penalty order, answer string first, random order, a fixed ladder | `blind_search`, `ladder`, `grid` | counted against the budget |

`explain` ties these together and returns the witnesses, the probe log, the lineage, the picky
operator, the list of refinements and the verified repair. A `Meter` counts the distinct logical
generator calls a method needs, independently of what the cache already holds, so that reported
costs do not depend on the order in which methods were run.

## Controls and triage (`rag_audit/grounding.py`)

- `controls`: the generator with no passage, with `m` unrelated passages (taken from a fixed rank
  of the same retrieval), and closed-book with a prompt that asks for its own knowledge.
- `attribution`: the verified repair context with the witnesses removed, and with as many
  non-witness passages removed (a seeded placebo).
- `triage`: for a failure without a witness, classifies the probe answers as *abstains*,
  *stable alternative answer* or *unstable*.

`rag_audit/controls.py` runs these for every failure of a namespace, asks two LLM judges whether
answers are acceptable, and computes the statistics of the corresponding hypotheses.

## Generators, cache and budget

`rag_audit/whynot/llm.py` talks to Ollama (`/api/chat`) and, for hosted models, only to
`rag_audit/providers.py`. Each call is stored in `state/llm_cache.sqlite` under the hash of its
complete request. `providers.py` is the single place from which a paid request is sent: it checks
the key's credit limit, reserves the worst-case price in `state/budget.sqlite` before the request,
settles with the reported cost afterwards and never retries a paid request automatically.

## Experiments (`rag_audit/whynot/experiment.py`, `report.py`, `followup.py`)

A run is a *namespace* under `results/`: a manifest frozen before the run, raw records appended
during the run, and summaries computed from the raw records only. The unit of analysis is a failing
query; intervals are percentile bootstraps over queries (10,000 resamples, seed 2027); paired
binary outcomes use the exact McNemar test with Holm correction. `followup.py` adds the determinism
audit, the side-effect analysis and the fair-space control.

## The demonstration (`app.py`, `rag_audit/demo_*.py`)

`app.py` is a Streamlit script that calls the same engine functions. `demo_llm.py` provides a
generator that answers only from the call cache when no model can be reached. `demo_index.py`
loads the evaluated index and, for the prepared questions, takes the dense scores from the
demonstration pack instead of computing them from the 205 MB embedding matrix. `demo_scenarios.py`
expresses the prepared scenarios as engine calls; it is used to export the pack and to check it.

## Working directories (all inside the checkout, all ignored by git)

| Path | Content |
|---|---|
| `state/index/<corpus>_<hash>/` | BM25 matrix, vocabulary, dense embeddings or stored scores, per-query caches |
| `state/llm_cache.sqlite` | call cache |
| `state/budget.sqlite` | ledger of the budget guard |
| `state/*.lock`, `state/progress_*.json` | runner locks and progress |
| `data/raw/`, `data/*_passages.jsonl` | downloads and corpora |
| `.cache/` | model files downloaded by `fastembed` and Hugging Face |
