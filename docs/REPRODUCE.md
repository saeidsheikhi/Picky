# Reproducing the results

There are three levels. The first needs nothing but this repository.

## Level 1: recompute every statistic from the raw records

`results/` contains, for every run ("namespace"), the manifest that was frozen before the run, one
record per question and method (`trials.jsonl`), every attempt including errors
(`attempts.jsonl`), and for some runs the fair-space control (`fairspace.jsonl`), the control
replays (`controls.jsonl`), the judge decisions (`judge.jsonl`), the determinism audit and the
side-effect analysis. `results/EXPERIMENT_INDEX.md` describes every namespace.

```bash
python scripts/reproduce_summaries.py
```

recomputes `results/summary_<ns>.json`, `results/summary_fairspace_<ns>.json` and
`results/summary_controls_<ns>.json` in a temporary directory and compares every number with the
released files (bootstrap intervals use a fixed seed). It also checks that the source hash of the
engine in the checkout equals the hash frozen in each manifest. Expected output: `OK ... identical`
for the thirteen summaries of the seven analysed namespaces that were run with the final engine, `PILOT` for
the four early development pilots (run with earlier engine versions; their summaries are kept as
written at the time), and `SKIP` for the aborted run. It takes a few seconds.

Single commands (these overwrite the summary files in `results/` with identical content):

```bash
python -m rag_audit.whynot.report --namespace test_hotpot_4omini_v3                # --figures also writes paper/figures/budget_curve_<ns>.pdf (needs matplotlib)
python -m rag_audit.whynot.followup fairspace-summary --namespace reserve_hotpot_4omini_v3
python -m rag_audit.controls summary --namespace reserve_hotpot_4omini_v3
python scripts/show_summary.py test_hotpot_4omini_v3                               # compact console view
```

The summaries of the determinism audit, the side-effect analysis and the enumeration benchmark
(`summary_determinism_*`, `summary_sideeffects_*`, `summary_enumeration_*`) are written by the runs
themselves and cannot be recomputed without the generator or the full index.

## Level 2: rebuild the corpora and the indexes

Needs network access, `pip install -r requirements-experiments.txt`, and an Ollama server with
`nomic-embed-text`.

```bash
bash scripts/prepare_data.sh            # or: bash scripts/prepare_data.sh squad
```

For each dataset the script

1. downloads the raw data (HotpotQA distractor validation set through Hugging Face Datasets; SQuAD
   v1.1 dev from the SQuAD site) into `data/raw/`;
2. rebuilds the passage corpus and the question file with `python -m rag_audit.whynot.corpus`, and
   compares them with the released checksums (`data/<corpus>_meta.json`). If the upstream data
   changed, it restores the released files and stops;
3. builds the BM25 index and the dense embeddings with `python -m rag_audit.whynot.index` (resumable).

The HotpotQA corpus has 66,581 passages; embedding them took about an hour on our GPU server and
produces a 205 MB file under `state/index/`. SQuAD (2,067 passages) took about three minutes; its dense
index is also part of the demonstration pack.

Splits are fixed by seed 2027: question ids are sorted and shuffled once; the first 300 questions
are the development split, the next 1,200 the test split, the rest the reserve split.

Embeddings computed on another machine or with another version of the embedding model can differ
in the last digits. Ranks then differ occasionally, so a pipeline run may build a context that is
not in a call cache recorded elsewhere, and a re-run issues a fresh generator call for it.

## Level 3: run experiments

A namespace is created once and never changed. `freeze` writes the immutable manifest (question
ids, generator identity, base configuration, call budget, penalty weights, grid, source hash,
corpus hash); `run` refuses to start if code, corpus or generator identity differ, checkpoints
after every method of every question, and can be interrupted and resumed.

```bash
python -m rag_audit.whynot.experiment freeze --namespace my_run --dataset hotpot --split test --n 600 \
       --model openrouter:openai/gpt-4o-mini
python -m rag_audit.whynot.experiment run --namespace my_run --workers 8
python -m rag_audit.whynot.report --namespace my_run

python -m rag_audit.whynot.followup determinism --namespace my_run --n 200
python -m rag_audit.whynot.followup sideeffects --namespace my_run
python -m rag_audit.whynot.followup fairspace --namespace my_run --workers 6     # witness-free searches over the fine space

python -m rag_audit.controls run     --namespace my_run --workers 1              # control replays for every failure
python -m rag_audit.controls judge   --namespace my_run                          # two LLM judges (see below)
python -m rag_audit.controls summary --namespace my_run

python scripts/bench_enumeration.py my_run                                       # wall time of the generator-free part
```

Options of `freeze`: `--alpha`, `--k`, `--m`, `--no-rerank` (base configuration), `--budget`
(generator calls per failure), `--offset` (first question within the split), `--purpose`.
Generators are named `openrouter:<model id>` or `ollama:<model name>`.

Practical notes:

- **Do not reuse the names of the released namespaces.** `freeze` refuses an existing namespace; a
  re-run under a new name leaves the released records untouched.
- **Cost.** All hosted-model calls of the study, including pilots, controls and judges, were made
  under a spending cap of 15 USD in total. In the primary run (600 questions, 251 failures) the
  methods spent on average between 2.8 and 8.5 generator calls per failing question
  (`mean_calls_all` in the summary); identical calls of different methods are issued only once
  because of the call cache. Set `OPENROUTER_MAX_USD` and the key's credit limit accordingly.
- **Concurrency.** Run remote namespaces one after another and with at most 8 workers: the budget
  guard verifies the key before every call, and the provider rate-limits that check.
- **Judges.** `controls judge` uses a local `mistral-small3.1:latest` (Ollama) and
  `microsoft/phi-4` (OpenRouter). Because the budget guard reserves the worst-case price of a call,
  do not run a judge with a very long context window next to a running experiment: in the study,
  one such attempt exhausted the accounted budget and a planned confirmatory run
  (`reserve2_hotpot_4omini_v3`) was stopped after 188 of 600 questions. That run is released as it
  is and not analysed.
- **Local generators.** `--model ollama:qwen2.5:7b` costs nothing; the model must be stored
  locally (cloud-backed Ollama models are refused).
- **Determinism.** Hosted models are not guaranteed to return identical outputs for identical
  requests; the determinism audit of the study is in `results/summary_determinism_*.json`.
- **Transient errors.** A failed attempt (a timeout of the model server, or `database is locked`
  when several workers fill a new cache at the same moment) is recorded in `attempts.jsonl`, and the
  summary then has the status `partial`. Give the same `run` command again: finished work is kept
  and only the open questions are retried.
- **Stopping.** Create an empty file `state/STOP`, or set `WORK_STOP_UTC`; the runners finish the
  current question and stop. Runs resume from their checkpoints.

## Relation to the evaluated code

- The engine files of `rag_audit/whynot/` (everything except `report.py` and `followup.py`) are
  byte-identical to the code that produced the reported runs; their source hash (`7e49c66e…`) is
  the `code_sha256` of the manifests (`python -m pytest tests/test_release_integrity.py`).
  In `report.py` and `followup.py` one comment line each was reworded (a reference to an internal
  document); `scripts/reproduce_summaries.py` shows that they reproduce every released summary.
- `rag_audit/grounding.py`, `rag_audit/controls.py`, `rag_audit/providers.py` and `rag_audit/config.py`
  are unchanged. The starter modules of an earlier, superseded prototype are not included.
- Three things were added for this public repository so that the demonstration runs without a
  model: `rag_audit/demo_index.py` (uses the stored scores of the demonstration pack for prepared
  questions), `rag_audit/demo_scenarios.py` and the scripts around `demo_pack/`. `app.py` differs
  from the evaluated application in three places: it loads the index through `demo_index`, it says
  what to do when no corpus is prepared, and it has a specific message for questions outside the
  pack. `rag_audit/demo_llm.py` additionally treats a hosted generator without a configured key as
  cache-only without contacting the provider.
- One SQuAD example of the development snapshot (`5706111a52bb89140068984d`) is not listed in
  `demo/examples.json`, because its generator calls are not in the call cache.
- In `results/`, the absolute path of an optional figure file was removed from two summaries, and
  references to internal documents in `EXPERIMENT_INDEX.md` and `NOTES.json` now point to
  `docs/EVALUATION.md`. No record and no statistic was changed. Superseded judge outputs of the
  development split are not included.
- The engine's docstrings are older than the final analysis in two places: the witness set is
  shrunk by one greedy leave-one-out pass (the docstring says "1-minimal"; minimality is not
  certified), and the minimum-penalty property of the enumeration holds only without reranking and
  when a witness is missing from the context. `docs/EVALUATION.md` is the statement of record.
