# Picky: why-not provenance for debugging RAG pipelines

Picky is a provenance-based debugger for retrieval-augmented generation (RAG) pipelines. You give it
a question, the answer the pipeline produced and the answer you **expected**, and it explains *why
the pipeline did not give that answer*: which passages would have supported it, which pipeline
operator lost them, which smallest change of the configuration brings them back, and whether those
passages are really the reason for the answer.

This repository contains the complete implementation, an interactive demonstration that runs
without any model or API key, the automated tests, and all raw records and scripts of the
evaluation.

> **Status.** Research software accompanying a demonstration paper that is under review. Nothing
> here implies acceptance at any venue. The evaluation includes negative results; read
> [Known limitations](#known-limitations) before relying on Picky.

![Why-not explanation for a retrieval failure](docs/images/02_why_not_explanation.png)

## Contents

- [Motivation](#motivation)
- [What Picky does](#what-picky-does)
- [Quick start: the demonstration without models or keys](#quick-start-the-demonstration-without-models-or-keys)
- [Screenshots](#screenshots)
- [Architecture and workflow](#architecture-and-workflow)
- [Installation in detail](#installation-in-detail)
- [Using your own generator: Ollama or OpenRouter](#using-your-own-generator-ollama-or-openrouter)
- [Prepared demonstration scenarios](#prepared-demonstration-scenarios)
- [Evaluation results](#evaluation-results)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Repository structure](#repository-structure)
- [Known limitations](#known-limitations)
- [Citation](#citation)
- [License, data and authors](#license-data-and-authors)

## Motivation

A RAG pipeline is a cascade: it retrieves passages with a hybrid score, reranks them, keeps a few
as context and lets a language model generate an answer. When the answer is wrong, the developer
usually knows which answer was expected, but not which stage is responsible. Tracing tools show
what each stage produced; they do not say what was *missing*, and trying configurations blindly
costs one generator call per attempt.

Database research has a name for this question. *Why-not provenance* explains why an expected tuple
is absent from a query result, typically by naming the *picky operator* that filtered out its
witnesses, and *query refinement* proposes minimal changes that bring it back. Picky transfers these
ideas to a pipeline whose last operator is a language model, which raises two problems that
relational why-not provenance does not have: the evidence for an answer is not given (it has to be
found and tested with the generator), and an answer may come from the model's own knowledge rather
than from the context (so the explanation needs controls).

## What Picky does

For a failing question, a pipeline configuration `(alpha, k, rerank, m)` and an expected answer:

1. **Witness discovery.** Picky searches candidate passages and probes them with the *same
   generator*: a witness set is a set of passages from which this generator, given only these
   passages, derives the expected answer. No relevance labels are used.
2. **Picky operator and lineage.** It traces each witness through retrieval, reranking and
   selection and names the operator that removed it: `retrieve`, `select` or `generate` (the
   evidence reached the generator, which answered differently). If no witness is found, it says so
   and stops instead of searching configurations.
3. **Exact why-not sweep.** The rank of a witness under the hybrid score
   `alpha * dense + (1 - alpha) * BM25` is a step function of `alpha`. Picky computes it exactly
   for all weights, without a generator call.
4. **Evidence-reaching configurations and verified refinements.** From the sweep it enumerates the
   configurations that carry every witness into the context, ordered by a penalty (distance from
   the current configuration), again without a generator call, and verifies them by replaying only
   the generator, cheapest first.
5. **Counterfactual controls.** Is the witness the reason for the answer? Picky replays the
   generator with the witness alone, with no passage, with unrelated passages and closed-book, and
   replays the repaired context with the witness removed and with a placebo passage removed.
6. **Side effects.** A regression suite replays other questions under the refined configuration,
   because a small change is not automatically safe.
7. **Triage without a witness.** When no witness is found, the answers of the probes are classified
   (the generator abstains, gives a stable alternative answer, or is unstable) at no extra cost.

The demonstration also offers witness-free baselines with the same call budget (penalty-ordered
blind search and an answer-string heuristic) and a manual what-if in which you edit the context and
replay the generator. Paid generator calls go through a budget guard with a hard spending cap, and
every generator call is stored in a content-addressed cache, so that an explanation can be replayed.

## Quick start: the demonstration without models or keys

Requirements: Linux or macOS (on Windows use WSL 2), Python 3.12 (the tested version), about 1 GB
of free disk including the Python packages. No GPU, no Ollama, no API key.

```bash
git clone https://github.com/saeidsheikhi/Picky.git
cd Picky
bash scripts/setup.sh          # virtual environment, dependencies, demonstration pack, tests
source .venv/bin/activate
bash scripts/demo.sh           # open http://127.0.0.1:8501
```

`scripts/setup.sh` installs the *demonstration pack* (`demo_pack/`, 25 MB): the passage corpora,
precomputed retrieval scores for the prepared questions, and the 206 recorded generator calls that
the prepared scenarios need. It then replays every scenario and compares the outcome with the
recorded one, and runs the test suite.

In the application, pick an example in the first selection box, press **① Run pipeline**, then
**② Why not …?**, then **④ Run controls**. A yellow banner states that the generator is in
*cache-only mode*: recorded calls are replayed, and anything that would need a new generator call
(your own question, a changed configuration) is refused with a message rather than invented.
[docs/DEMO.md](docs/DEMO.md) walks through all scenarios.

The same steps by hand:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/prepare_demo.py --check     # installs demo_pack/ into data/ and state/, verifies every scenario
python -m pytest                           # 66 tests, no network needed
python -m streamlit run app.py
```

## Screenshots

All screenshots were taken from this repository running in cache-only mode.

| | |
|---|---|
| ![The failing pipeline run](docs/images/01_pipeline_failure.png) **The failure.** The pipeline answers "unknown"; the expected answer is "County Louth". | ![Counterfactual controls](docs/images/03_controls.png) **Controls.** The witness alone yields the answer; no passage, unrelated passages and the model's own knowledge do not; removing the witness from the repaired context loses the answer, removing a placebo does not. |
| ![Side effects of a refinement](docs/images/04_side_effects.png) **Side effects.** A refinement with a small penalty repairs one question and breaks one of fifteen others. | ![No witness found](docs/images/05_no_witness.png) **No witness.** Picky stops after four probes, proposes no change and classifies the failure. |

## Architecture and workflow

```mermaid
flowchart LR
    Q["question + expected answer"] --> P
    subgraph P["RAG pipeline under inspection"]
        direction LR
        R["retrieve<br/>hybrid top-k<br/>(alpha, k)"] --> RR["rerank<br/>cross-encoder"] --> S["select<br/>top-m"] --> G["generate"]
    end
    G --> A["answer ≠ expected"]
    A --> W["1 witness discovery<br/>(probes with the generator)"]
    W -->|no witness| T["verdict + triage"]
    W --> L["2 lineage → picky operator"]
    L --> SW["3 exact weight sweep<br/>(no generator call)"]
    SW --> E["4 evidence-reaching configurations<br/>ordered by penalty (no generator call)"]
    E --> V["verified refinement<br/>(generator replay only)"]
    V --> C["5 counterfactual controls"]
    V --> SE["6 side effects on other questions"]
```

| Component | Module | Role |
|---|---|---|
| Corpus and splits | `rag_audit/whynot/corpus.py` | builds the passage corpora and the fixed development / test / reserve splits |
| Index | `rag_audit/whynot/index.py` | exact BM25, dense embeddings (Ollama), cross-encoder reranker; per-query caches |
| Pipeline | `rag_audit/whynot/pipeline.py` | `retrieve → rerank → select → generate`; every stage is a pure function of its inputs |
| Why-not engine | `rag_audit/whynot/engine.py` | witness discovery, lineage and picky operator, exact sweep, enumeration, verification, baselines |
| Generators and call cache | `rag_audit/whynot/llm.py` | Ollama and OpenRouter clients, content-addressed call cache, cache-independent call meter |
| Budget guard | `rag_audit/providers.py` | every paid call reserves its worst-case price against a hard cap before it is issued |
| Controls and triage | `rag_audit/grounding.py`, `rag_audit/controls.py` | counterfactual controls, placebo, triage; held-out runner and judge-based analysis |
| Experiments and statistics | `rag_audit/whynot/experiment.py`, `report.py`, `followup.py` | frozen manifests, checkpointed runner, bootstrap statistics, determinism / side-effect / fair-space analyses |
| Demonstration | `app.py`, `rag_audit/demo_*.py` | Streamlit application, cache-only generator, demonstration pack |

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Installation in detail

[docs/INSTALL.md](docs/INSTALL.md) covers requirements, the three levels of installation
(demonstration only; own questions with a local model; full experiments), the environment
variables, troubleshooting and how to remove everything again. In short:

| You want to | You need |
|---|---|
| run the prepared demonstration and the tests | `pip install -r requirements.txt`, `python scripts/prepare_demo.py` |
| recompute all statistics from the raw records | the same; `python scripts/reproduce_summaries.py` |
| ask your own questions | additionally an Ollama server with `nomic-embed-text`, a generator (local or OpenRouter) and, for the HotpotQA corpus, the dense index |
| re-run the experiments | `pip install -r requirements-experiments.txt`, `bash scripts/prepare_data.sh`, a generator |

`requirements.txt` gives version ranges; `requirements.lock` lists the exact versions of the
environment in which the reported runs were executed (Python 3.12).

## Using your own generator: Ollama or OpenRouter

Settings live in a `.env` file in the repository root (never committed). Start from
`.env.example` or from one of the examples in [`configs/`](configs/).

**Local models with Ollama (no cost).**

```bash
ollama pull nomic-embed-text          # embeddings: needed for new questions and for building an index
ollama pull qwen2.5:7b                # a local generator
cp configs/local-ollama.env .env && chmod 600 .env
python scripts/preflight.py           # shows what is reachable; prints no secret
bash scripts/demo.sh
```

The sidebar then offers `ollama:qwen2.5:7b` (the application lists `qwen2.5:7b`, `qwen2.5:14b`,
`gemma3:12b`, `llama3.1:latest` and `mistral-small3.1:latest` when they are installed). Picky
refuses Ollama models that are not stored locally, so that no call leaves the machine unaccounted.

**Hosted models through OpenRouter (paid).**

```bash
cp configs/openrouter.env .env && chmod 600 .env     # then paste the key into .env
```

Create a *dedicated* OpenRouter key with a non-resetting credit limit that is not larger than
`OPENROUTER_MAX_USD`. The client refuses any other key, reserves the worst-case price of a call
before sending it, keeps the reservation when the outcome of a call is unknown, and refuses calls
once the accounted total would exceed the cap. The accounted total is kept in `state/budget.sqlite`.

With a generator configured, the prepared examples are still replayed from the call cache (free)
unless you switch off "replay known generator calls from the call cache" in the sidebar. The SQuAD
corpus ships with its complete dense index, so your own questions work there as soon as the
embedding model is reachable; for HotpotQA build the index first (about an hour with a GPU,
[docs/REPRODUCE.md](docs/REPRODUCE.md)).

## Prepared demonstration scenarios

Eight hand-picked examples from the development split, each replayable without a generator. They
illustrate the explanation types; **they are not evidence for any claim.**

| # | Corpus | Expected answer | Picky operator | Outcome |
|---|---|---|---|---|
| 1 | HotpotQA | County Louth | retrieve | witness at retrieval rank 23, below the cut at 20; refinement `alpha 0.5→0.871, k 20→5` verified with the first call; witness is a counterfactual cause |
| 2 | HotpotQA | Argentine | select | reranker puts the witness fifth, the context holds four; `m 4→5` repairs it and breaks 1 of 15 other questions |
| 3 | HotpotQA | Conservatorio Verdi | select | the reranker demotes the witness; a tighter retrieval repairs it |
| 4 | HotpotQA | Colman Andrews | generate | both witnesses reach the generator, a competing passage wins; removing it in the manual what-if gives the expected answer |
| 5 | HotpotQA | John Sullivan | select | two-passage witness set (multi-hop) |
| 6 | HotpotQA | 16–21 | retrieve | penalty-ordered blind search fails within ten calls |
| 7 | HotpotQA | French and English | none | no witness found after four probes; triage: unstable answers |
| 8 | SQuAD | 61% | generate | the evidence is in the context, a competing figure wins |

[docs/DEMO.md](docs/DEMO.md) lists, per scenario, which buttons are covered by the recorded calls,
and [`demo_pack/expected.json`](demo_pack/expected.json) holds the exact outcomes that
`python scripts/check_demo.py` verifies.

## Evaluation results

The evaluation plan (hypotheses, splits, methods, statistics) was frozen before the held-out runs.
[docs/EVALUATION.md](docs/EVALUATION.md) is its public version with all outcomes. The pipeline is
hybrid retrieval over 66,581 pooled HotpotQA passages, cross-encoder reranking, four context
passages and `gpt-4o-mini` as generator; a *failure* is a question whose answer does not match the
reference answer, and every method may spend at most ten generator calls per failure.

| Percent of failing queries [95% bootstrap interval] | Primary held-out run (`test_hotpot_4omini_v3`) | Confirmatory run (`reserve_hotpot_4omini_v3`) |
|---|---|---|
| Questions / failures | 600 / 251 | 600 / 252 |
| Witness found | 49.4 [43.0, 55.4] | 49.6 [43.7, 55.6] |
| Repaired within ten calls: **Picky** | 29.1 [23.5, 34.7] | 27.8 [22.2, 33.3] |
| … answer-string heuristic | 35.9 [29.9, 41.8] | 33.7 [28.2, 39.7] |
| … random-order grid search | 34.3 [28.7, 40.2] | 30.6 [25.0, 36.1] |
| … penalty-ordered blind search | 26.3 [20.7, 31.9] | 27.0 [21.8, 32.5] |
| Repaired with the first call: Picky / answer-string / random / blind | 19.9 / 21.5 / 9.2 / 4.4 | 19.8 / 20.6 / 9.9 / 2.4 |
| Mean generator calls per failure: Picky / blind | 5.02 / 8.51 | 4.86 / 8.80 |
| Witness sets that are context-grounded | 96.7 (118 of 122) | 98.4 (123 of 125) |
| Expected answer also known closed-book (witness cases) | 13.1 (16 of 122) | 16.8 (21 of 125) |
| Repaired answer lost without the witness / without a placebo passage | 97.3 (71 of 73) / 17.5 (11 of 63) | 95.7 (67 of 70) / 11.1 (7 of 63) |

Sources: `results/summary_<namespace>.json` and `results/summary_controls_<namespace>.json`; the
controls of the primary run cover the first 245 of its 251 failures.

How to read this:

- **Picky does not repair more failures.** Within ten calls the answer-string heuristic and
  random-order search repair at least as many failures as Picky, and with the first call the
  answer-string heuristic is slightly ahead.
- **What Picky adds is tested evidence.** For about half of the failures it finds a witness; where
  it does, the witness sets are almost always context-grounded, and removing the witness from a
  repaired context loses the answer far more often than removing a placebo passage. It spends fewer
  calls than penalty-ordered blind search and stops with an informative verdict when there is no
  witness.
- Several pre-specified hypotheses were **not supported** (smaller repairs than the answer-string
  heuristic; the closed-book criterion; non-inferiority to random-order search), and the advantage
  over blind search did not replicate with a 7B local model. See below and
  [docs/EVALUATION.md](docs/EVALUATION.md).

## Reproducing the experiments

Three levels, described in [docs/REPRODUCE.md](docs/REPRODUCE.md):

1. **Statistics from the raw records** (seconds, no model, no network). Every trial, control and
   judge record of every run is in `results/`:

   ```bash
   python scripts/reproduce_summaries.py      # recomputes all summaries and compares them with the released ones
   python scripts/show_summary.py test_hotpot_4omini_v3
   ```

2. **Corpora and indexes** (network, Ollama with `nomic-embed-text`, about an hour):

   ```bash
   pip install -r requirements-experiments.txt
   bash scripts/prepare_data.sh               # downloads HotpotQA and SQuAD, rebuilds and verifies the corpora, builds the indexes
   ```

3. **New runs** (a generator; hosted generators cost money):

   ```bash
   python -m rag_audit.whynot.experiment freeze --namespace my_run --dataset hotpot --split test --n 600 \
          --model openrouter:openai/gpt-4o-mini          # or  --model ollama:qwen2.5:7b
   python -m rag_audit.whynot.experiment run --namespace my_run --workers 8
   python -m rag_audit.whynot.report --namespace my_run
   ```

   A namespace is frozen before it runs (question ids, generator identity, configuration, budget,
   source and corpus hashes) and the runner refuses to continue if any of them changes.
   [`results/EXPERIMENT_INDEX.md`](results/EXPERIMENT_INDEX.md) lists every run of the study with
   its exact commands, including pilots and one aborted run.

The source hash of the engine in this repository (`rag_audit/whynot`) equals the hash frozen in the
manifests of the reported runs; `python -m pytest tests/test_release_integrity.py` checks it.

## Repository structure

```
app.py                      Streamlit demonstration
rag_audit/
  whynot/                   the evaluated engine (corpus, index, pipeline, engine, llm, experiment, report, followup)
  grounding.py, controls.py counterfactual controls, triage, held-out control and judge runs
  providers.py              budget-gated client for paid model calls
  demo_llm.py               cache-only generator for the demonstration
  demo_index.py             index loader that can use the stored scores of the demonstration pack
  demo_scenarios.py         the prepared scenarios as engine calls (pack export and check)
scripts/
  setup.sh, demo.sh         one-step setup; start the demonstration
  prepare_demo.py           install the demonstration pack     check_demo.py   verify the scenarios
  prepare_data.sh           download datasets, rebuild corpora and indexes
  reproduce_summaries.py    recompute every summary from the raw records
  show_summary.py, bench_enumeration.py, preflight.py, build_demo_pack.py
tests/                      66 automated tests (deterministic fakes; no network, no model)
demo/examples.json          the prepared examples
demo_pack/                  corpora, stored scores and recorded generator calls for the offline demonstration
data/                       question files and corpus metadata (checksums, splits, licences)
results/                    manifests, raw trial / control / judge records and summaries of every run
configs/                    example .env files          .env.example    every setting, documented
docs/                       INSTALL, DEMO, REPRODUCE, EVALUATION, ARCHITECTURE, screenshots
```

The Python package is called `rag_audit` for historical reasons; renaming it would change the
source hash recorded in the experiment manifests.

## Known limitations

- **No higher repair rate.** Picky repairs no more failures within ten generator calls than an
  answer-string heuristic or random-order grid search, and its repairs are not smaller than those
  of the answer-string heuristic once that heuristic searches a fine configuration space.
- **A witness is found for about half of the failures.** For the rest Picky gives a verdict and a
  triage, not an explanation.
- **Witnesses are generator-specific and not certified minimal.** A witness set is shrunk by one
  greedy leave-one-out pass. The docstring in the frozen `engine.py` says "1-minimal"; minimality is
  not guaranteed for a generator that is not monotone in its context.
- **The minimum-penalty property of the enumeration is limited.** It holds only without reranking
  and when a witness is missing from the context.
- **Answers may be parametric.** In 13–17% of the witness cases the generator also knows the
  expected answer without any passage; the controls detect this per question but do not remove it.
- **Small local models.** With `qwen2.5:7b` the advantage over blind search did not replicate.
- **Side effects.** Refinements can break other questions, and a small penalty does not predict few
  side effects.
- **Scope of the evidence.** One corpus family (Wikipedia paragraphs from HotpotQA and SQuAD), one
  pipeline shape, exact-match style answer comparison, mostly one hosted generator. One planned
  confirmatory run was stopped by the spending cap after 188 of 600 questions and is not analysed.
- **Hosted models are not perfectly deterministic.** Re-running a reported run issues fresh calls
  whose outputs may differ; the determinism audit in `results/` quantifies this.
- **Demonstration pack.** Without a generator only the prepared examples at the default
  configuration can be replayed; for three HotpotQA scenarios and the SQuAD scenario the regression
  suite is not in the recorded calls. A rebuilt dense index may differ slightly from the one used
  for the recorded calls.
- **Platform.** Developed and tested on Linux with Python 3.12. The experiment runners use POSIX
  file locks; native Windows is not supported (use WSL 2).

## Citation

The paper is under review. Until it is published, please cite the software
(see [`CITATION.cff`](CITATION.cff); GitHub shows a "Cite this repository" button):

```bibtex
@software{sheikhi_loven_picky_2026,
  author  = {Sheikhi, Saeid and Loven, Lauri},
  title   = {Picky: Why-Not Provenance for Debugging Retrieval-Augmented Generation Pipelines},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/saeidsheikhi/Picky}
}
```

## License, data and authors

- **Code:** MIT License, see [`LICENSE`](LICENSE).
- **Data and recorded outputs:** the question files, the passage corpora, the recorded generator
  calls and the result records contain text from HotpotQA and SQuAD v1.1 (both CC BY-SA 4.0, built
  from English Wikipedia) and are distributed under CC BY-SA 4.0; see
  [`DATA_LICENSES.md`](DATA_LICENSES.md), which also lists the third-party models.
- **Authors:** Saeid Sheikhi and Lauri Loven, Faculty of Information Technology and Electrical
  Engineering, University of Oulu, Finland.
- **Use of AI tools:** an AI coding assistant (Claude Code, Anthropic) was used under the authors'
  direction for the software, the experiments, the analysis and the documentation. The authors
  reviewed the material and are responsible for it.

Questions and bug reports: please open an issue on GitHub.
