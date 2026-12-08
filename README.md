<a id="top"></a>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <img src="docs/assets/logo-light.svg" alt="Picky" width="400">
</picture>

<h1>Picky: Why-Not Provenance for Debugging<br>Retrieval-Augmented Generation Pipelines</h1>

<p>
Give Picky a question, the answer your RAG pipeline produced and the answer you <b>expected</b>.
It finds the passages that would have supported that answer, names the pipeline operator that lost them,
computes the smallest configuration change that brings them back, and tests whether they are really the reason.
</p>

<p>
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-1f78d1?labelColor=1b1f24"></a>
<a href="DATA_LICENSES.md"><img alt="Data: CC BY-SA 4.0" src="https://img.shields.io/badge/data-CC%20BY--SA%204.0-1f78d1?labelColor=1b1f24"></a>
<a href="#installation-in-detail"><img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-1f78d1?labelColor=1b1f24&amp;logo=python&amp;logoColor=white"></a>
<a href="#using-your-own-generator-ollama-or-openrouter"><img alt="Generators: Ollama and OpenRouter" src="https://img.shields.io/badge/generators-Ollama%20%C2%B7%20OpenRouter-1f78d1?labelColor=1b1f24"></a>
<br>
<a href="#quick-start-the-offline-demonstration"><img alt="Demo: Streamlit, offline replay" src="https://img.shields.io/badge/demo-Streamlit%20%C2%B7%20offline%20replay-e8590c?labelColor=1b1f24&amp;logo=streamlit&amp;logoColor=white"></a>
<a href="docs/EVALUATION.md"><img alt="Evaluation plan frozen before the held-out runs" src="https://img.shields.io/badge/evaluation-frozen%20before%20held--out%20runs-e8590c?labelColor=1b1f24"></a>
<a href="#pre-specified-hypotheses-and-their-outcomes"><img alt="Pre-specified tests: 7 supported, 3 not supported" src="https://img.shields.io/badge/pre--specified%20tests-7%20supported%20%C2%B7%203%20not%20supported-9a6700?labelColor=1b1f24"></a>
<a href="#known-limitations"><img alt="Paper: under review" src="https://img.shields.io/badge/paper-under%20review-59636e?labelColor=1b1f24"></a>
</p>

<p>
<a href="#quick-start-the-offline-demonstration"><b>Quick start</b></a> &nbsp;·&nbsp;
<a href="#demonstration-walkthrough"><b>Demo</b></a> &nbsp;·&nbsp;
<a href="#architecture-and-workflow"><b>Architecture</b></a> &nbsp;·&nbsp;
<a href="#experimental-highlights"><b>Results</b></a> &nbsp;·&nbsp;
<a href="#reproducing-the-experiments"><b>Reproduce</b></a> &nbsp;·&nbsp;
<a href="#documentation"><b>Documentation</b></a> &nbsp;·&nbsp;
<a href="#citation"><b>Cite</b></a>
</p>

<a href="docs/images/02_why_not_explanation.png"><img src="docs/images/02_why_not_explanation.png" width="92%" alt="A why-not explanation in the Picky demonstration: one witness, the picky operator RETRIEVE, the exact sweep over the retrieval weight and the cheapest verified refinement"></a>

<sub>A why-not explanation in the demonstration: the witness, the picky operator, the exact sweep over the retrieval weight, and the cheapest verified refinement.</sub>

</div>

<br>

> [!NOTE]
> **Status.** Research software accompanying a demonstration paper that is under review. Nothing
> here implies acceptance at any venue. The evaluation includes negative results: Picky does **not**
> repair more failures than simple baselines. Read [Known limitations](#known-limitations) before
> relying on it.

## Contents

| The system | Using it | The evidence | About |
|---|---|---|---|
| [Overview](#overview) | [Quick start](#quick-start-the-offline-demonstration) | [Experimental highlights](#experimental-highlights) | [Known limitations](#known-limitations) |
| [Motivation](#motivation) | [Demonstration walkthrough](#demonstration-walkthrough) | [Evaluation results](#evaluation-results) | [Documentation](#documentation) |
| [How Picky works](#how-picky-works) | [Installation](#installation-in-detail) | [Hypotheses and outcomes](#pre-specified-hypotheses-and-their-outcomes) | [Citation](#citation) |
| [Key features](#key-features) | [Ollama or OpenRouter](#using-your-own-generator-ollama-or-openrouter) | [Reproducing the experiments](#reproducing-the-experiments) | [License, data and authors](#license-data-and-authors) |
| [Architecture](#architecture-and-workflow) | [Prepared scenarios](#prepared-scenarios) | [Repository structure](#repository-structure) | |

## Overview

Picky is a provenance-based debugger for retrieval-augmented generation (RAG) pipelines. You give it
a question, the answer the pipeline produced and the answer you **expected**, and it explains *why
the pipeline did not give that answer*: which passages would have supported it, which pipeline
operator lost them, which smallest change of the configuration brings them back, and whether those
passages are really the reason for the answer.

This repository contains the complete implementation, an interactive demonstration that runs
without any model or API key, the automated tests, and all raw records and scripts of the
evaluation.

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

## How Picky works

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

## Key features

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/assets/icon-witness.svg" width="44" alt=""><br>
<b>Generator-tested witnesses</b><br>
The evidence for the expected answer is found by probing candidate passages with the same generator. No relevance labels are needed, and the probe log is shown.
</td>
<td width="50%" valign="top">
<img src="docs/assets/icon-operator.svg" width="44" alt=""><br>
<b>Picky operator and lineage</b><br>
Each witness is traced through retrieval, reranking and selection. Picky names the stage that drops it: <code>retrieve</code>, <code>select</code> or <code>generate</code>.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/assets/icon-sweep.svg" width="44" alt=""><br>
<b>Exact why-not sweep</b><br>
The rank of a witness for every retrieval weight <code>alpha</code> is computed exactly and without a generator call. On 66,581 passages the sweep took 0.8 ms and listing the refinements 14.5 ms on average, with the scores read from the local cache.
</td>
<td width="50%" valign="top">
<img src="docs/assets/icon-refine.svg" width="44" alt=""><br>
<b>Verified refinements</b><br>
Evidence-reaching configurations are enumerated in order of penalty and verified by replaying only the generator, cheapest first. The result is the cheapest refinement that was verified, not a certified minimum.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/assets/icon-controls.svg" width="44" alt=""><br>
<b>Counterfactual controls</b><br>
Six replays per explanation separate evidence from the model's own knowledge: witness alone, no passage, unrelated passages, closed-book, and the repaired context without the witness and without a placebo.
</td>
<td width="50%" valign="top">
<img src="docs/assets/icon-effects.svg" width="44" alt=""><br>
<b>Side-effect check</b><br>
A regression suite replays other questions under the refined configuration and reports which answers break and which are additionally fixed.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/assets/icon-verdict.svg" width="44" alt=""><br>
<b>An honest verdict without a witness</b><br>
When no candidate set yields the expected answer, Picky stops, proposes no change and classifies the failure from the probe answers at no extra cost.
</td>
<td width="50%" valign="top">
<img src="docs/assets/icon-replay.svg" width="44" alt=""><br>
<b>Replayable and budget-guarded</b><br>
Every generator call is stored in a content-addressed cache, paid calls pass a guard with a hard spending cap, and the demonstration replays its scenarios offline without a model or a key.
</td>
</tr>
</table>

## Experimental highlights

The pipeline is hybrid retrieval over 66,581 pooled HotpotQA passages, cross-encoder reranking, four
context passages and `gpt-4o-mini` as generator. A *failure* is a question whose answer does not
match the reference answer. **T1** is the primary held-out run (600 questions, 251 failures) and
**T6** the confirmatory run on questions never used before (600 questions, 252 failures).

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/highlights-dark.svg">
  <img src="docs/assets/highlights-light.svg" width="100%" alt="Four figures of run T1, with run T6 below each. A tested witness is found for 49.4% of the failures (124 of 251; T6 49.6%). The repaired answer is lost in 97% of the replays without the witness and in 17% of the replays without a placebo passage (T6 96% and 11%). Picky spends 5.0 generator calls per failure, penalty-ordered blind search 8.5 (T6 4.9 and 8.8). Within ten calls Picky repairs 29% of the failures and the answer-string heuristic 36% (T6 28% and 34%): Picky repairs fewer.">
</picture>
</div>

**Picky against three witness-free baselines.** All methods get the same question, expected answer,
generator and budget of ten generator calls per failure.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-dark.svg">
  <img src="docs/assets/results-light.svg" width="100%" alt="Bar charts for runs T1 and T6. Repaired with the first call, in percent of the failing queries: Picky 19.9 and 19.8, answer-string heuristic 21.5 and 20.6, random-order grid search 9.2 and 9.9, penalty-ordered blind search 4.4 and 2.4. Repaired within ten calls: Picky 29.1 and 27.8, answer-string heuristic 35.9 and 33.7, random-order grid search 34.3 and 30.6, penalty-ordered blind search 26.3 and 27.0. Mean generator calls per failure: Picky 5.02 and 4.86, answer-string heuristic 7.24 and 7.49, random-order grid search 7.89 and 7.89, penalty-ordered blind search 8.51 and 8.80.">
</picture>
</div>

**Is the witness really the reason for the answer?**

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/controls-dark.svg">
  <img src="docs/assets/controls-light.svg" width="100%" alt="Bar chart of the counterfactual controls for runs T1 and T6. Witness sets that are context-grounded: 96.7% and 98.4%. Repaired answer lost when the witness is removed: 97.3% and 95.7%. Lost when a placebo passage is removed instead: 17.5% and 11.1%. Lost when the passages containing the answer string are removed instead: 94.4% and 95.5%. Expected answer also known closed-book in the witness cases: 13.1% and 16.8%.">
</picture>
</div>

How to read this:

- **Picky does not repair more failures.** Within ten calls the answer-string heuristic and
  random-order search repair at least as many failures as Picky, and with the first call the
  answer-string heuristic is slightly ahead.
- **What Picky adds is tested evidence.** For about half of the failures it finds a witness; where
  it does, the witness sets are almost always context-grounded, and removing the witness from a
  repaired context loses the answer far more often than removing a placebo passage. It spends fewer
  calls than penalty-ordered blind search and stops with an informative verdict when there is no
  witness.
- **A simple heuristic gets close.** On these benchmarks, whose reference answers are mostly
  verbatim spans, removing the passages that contain the answer string loses the repaired answer
  as often as removing the verified witness.
- Several pre-specified hypotheses were **not supported** (smaller repairs than the answer-string
  heuristic; the closed-book criterion; non-inferiority to random-order search), and the advantage
  over blind search did not replicate with a 7B local model. See
  [Evaluation results](#evaluation-results) and [docs/EVALUATION.md](docs/EVALUATION.md).

All figures are drawn from `results/summary_test_hotpot_4omini_v3.json`,
`results/summary_reserve_hotpot_4omini_v3.json` and the two `results/summary_controls_*.json` files;
`python scripts/reproduce_summaries.py` recomputes these files from the raw records.

## Architecture and workflow

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture-light.svg" width="100%" alt="Architecture of Picky. Top: the RAG pipeline under inspection, retrieve (hybrid top-k), rerank (cross-encoder), select (top-m) and generate, whose answer differs from the expected one; the picky operator is retrieve, select or generate. Middle: the why-not engine in five steps: witness discovery with generator probes, lineage and picky operator, exact why-not sweep, evidence-reaching configurations ordered by penalty (these three without a generator call), and verified refinement by generator replays. Bottom: verdict and triage when no witness is found, counterfactual controls and side effects after a verified refinement; a call cache, a budget guard and frozen manifests support every step.">
</picture>
</div>

<br>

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

## Quick start: the offline demonstration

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

The same steps by hand:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/prepare_demo.py --check     # installs demo_pack/ into data/ and state/, verifies every scenario
python -m pytest                           # 66 tests, no network needed
python -m streamlit run app.py
```

## Demonstration walkthrough

The five steps below follow the prepared scenarios. All screenshots were taken from this repository
running in cache-only mode; [docs/DEMO.md](docs/DEMO.md) describes every part of the screen and
gives a five-minute script.

<table>
<tr>
<td width="56%" valign="top"><a href="docs/images/01_pipeline_failure.png"><img src="docs/images/01_pipeline_failure.png" alt="The failing pipeline run: the answer is unknown, the expected answer is County Louth"></a></td>
<td width="44%" valign="top">
<b>1 · Run the pipeline</b><br><br>
Choose the first example and press <b>① Run pipeline</b>. The pipeline answers "unknown"; the expected answer is "County Louth". The four context passages are about concert tours, and none names the band's home county. The banner states that recorded generator calls are being replayed.
</td>
</tr>
<tr>
<td width="56%" valign="top"><a href="docs/images/02_why_not_explanation.png"><img src="docs/images/02_why_not_explanation.png" alt="The why-not explanation: witness The Corrs, picky operator RETRIEVE, sweep and verified refinement"></a></td>
<td width="44%" valign="top">
<b>2 · Ask why not</b><br><br>
Press <b>② Why not "County Louth"?</b> Picky finds one witness, the passage "The Corrs", and names the picky operator: <code>retrieve</code>. The witness is at retrieval rank 23, below the cut at <code>k = 20</code>. The sweep shows its rank for every weight. Of 15 evidence-reaching configurations, computed with 0 generator calls, the cheapest one (<code>alpha 0.5→0.871, k 20→5</code>, penalty 0.558) is verified with the first replay. Two of ten calls are used.
</td>
</tr>
<tr>
<td width="56%" valign="top"><a href="docs/images/03_controls.png"><img src="docs/images/03_controls.png" alt="Counterfactual controls: six replays and the verdict context-grounded, counterfactual cause"></a></td>
<td width="44%" valign="top">
<b>3 · Run the controls</b><br><br>
Press <b>④ Run controls</b>. The witness alone yields "County Louth". No passage and four unrelated passages yield "unknown", and closed-book the model says "Donegal". Without the witness the repaired context yields "unknown"; without a placebo passage it still yields "County Louth". Verdict: context-grounded, and the witness is a counterfactual cause of the repair.
</td>
</tr>
<tr>
<td width="56%" valign="top"><a href="docs/images/04_side_effects.png"><img src="docs/images/04_side_effects.png" alt="Side effects: fifteen questions replayed, one broken by the refinement"></a></td>
<td width="44%" valign="top">
<b>4 · Check the side effects</b><br><br>
In the second example (expected answer "Argentine") the refinement <code>m 4→5</code> repairs the question. Replaying fifteen other development questions under the refined configuration changes all fifteen contexts and breaks one answer. A small penalty does not guarantee few side effects.
</td>
</tr>
<tr>
<td width="56%" valign="top"><a href="docs/images/05_no_witness.png"><img src="docs/images/05_no_witness.png" alt="No witness found after four probes; triage: unstable answers"></a></td>
<td width="44%" valign="top">
<b>5 · See a failure without a witness</b><br><br>
In the seventh example (expected answer "French and English") four sufficiency probes over the best six candidate passages fail. Picky stops after four of ten calls, proposes no change and classifies the failure: the answers are unstable.
</td>
</tr>
</table>

The application also offers a comparison with witness-free search under the same call budget, a
manual what-if in which you edit the context and replay only the generator, and a JSON export of
everything shown for the current question.

### Prepared scenarios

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

## Evaluation results

The evaluation plan (hypotheses, splits, methods, statistics) was frozen before the held-out runs.
[docs/EVALUATION.md](docs/EVALUATION.md) is its public version with all outcomes. The pipeline is
hybrid retrieval over 66,581 pooled HotpotQA passages, cross-encoder reranking, four context
passages and `gpt-4o-mini` as generator; a *failure* is a question whose answer does not match the
reference answer, and every method may spend at most ten generator calls per failure.

| Percent of failing queries [95% bootstrap interval] | Primary held-out run T1 (`test_hotpot_4omini_v3`) | Confirmatory run T6 (`reserve_hotpot_4omini_v3`) |
|---|---|---|
| Questions / failures | 600 / 251 | 600 / 252 |
| Witness found | 49.4 [43.0, 55.4] | 49.6 [43.7, 55.6] |
| Repaired within ten calls: **Picky** | 29.1 [23.5, 34.7] | 27.8 [22.2, 33.3] |
| … answer-string heuristic | 35.9 [29.9, 41.8] | 33.7 [28.2, 39.7] |
| … random-order grid search | 34.3 [28.7, 40.2] | 30.6 [25.0, 36.1] |
| … penalty-ordered blind search | 26.3 [20.7, 31.9] | 27.0 [21.8, 32.5] |
| Repaired with the first call: Picky / answer-string / random / blind | 19.9 / 21.5 / 9.2 / 4.4 | 19.8 / 20.6 / 9.9 / 2.4 |
| Mean generator calls per failure: Picky / answer-string / random / blind | 5.02 / 7.24 / 7.89 / 8.51 | 4.86 / 7.49 / 7.89 / 8.80 |
| Witness sets that are context-grounded | 96.7 (118 of 122) | 98.4 (123 of 125) |
| Expected answer also known closed-book (witness cases) | 13.1 (16 of 122) | 16.8 (21 of 125) |
| Repaired answer lost without the witness / without a placebo passage | 97.3 (71 of 73) / 17.5 (11 of 63) | 95.7 (67 of 70) / 11.1 (7 of 63) |
| Repaired answer lost without the passages that contain the answer string | 94.4 (68 of 72) | 95.5 (63 of 66) |

Sources: `results/summary_<namespace>.json` and `results/summary_controls_<namespace>.json`; the
controls of the primary run cover the first 245 of its 251 failures.

Paired differences of the repair rate within ten calls, Picky minus the other method, in points:
answer-string heuristic −6.8 [−10.4, −3.6] on T1 and −6.0 [−9.1, −3.2] on T6; random-order search
−5.2 [−9.6, −0.8] and −2.8 [−6.7, 0.8]; penalty-ordered blind search +2.8 [−1.6, 7.2] and
+0.8 [−2.8, 4.4]. Four further runs (a second hosted generator, a sparse base pipeline, a 7B local
model and SQuAD) are reported in [docs/EVALUATION.md](docs/EVALUATION.md).

### Pre-specified hypotheses and their outcomes

H1 to H4 were frozen before the held-out runs and are decided on T1; the control that decides H4
was specified before T6 was run and is decided there. H5 to H8 concern the controls,
the triage and judge-based outcomes; they were frozen after the H1 to H4 results were known, but
before any control replay or judge decision existed for a held-out question, and are decided on T6.

| | Claim that was tested | Outcome |
|---|---|---|
| **H1** efficiency | Picky has a higher budget-averaged repair rate (AUC) than penalty-ordered blind search | supported: +0.076 [0.038, 0.115] on T1, +0.101 [0.063, 0.141] on T6. No such advantage over random-order search |
| **H2** operator explanation | when a witness is found, the picky operator agrees with the gold-evidence stage more often than the majority class | supported, conditional on a witness: 87.1% [80.6, 92.7] on T1, 92.8% [88.0, 96.8] on T6 |
| **H3** no-witness verdict | failures without a witness are repaired by the witness-free baselines less often than failures with one | supported: 9.4% vs 75.0% on T1, 7.1% vs 65.6% on T6 |
| **H4** smaller repairs | Picky's repairs have a lower penalty than those of the answer-string heuristic | **not supported**: with a search space of comparable resolution the sign is reversed, +0.055 [0.030, 0.082] on T6 |
| **H5** grounding | at least 90% of the witness sets are context-grounded, and the generator knows the answer closed-book in fewer than 15% of the witness cases | **not supported as specified**: grounded 98.4% on T6, but closed-book 16.8%. Both clauses hold on T1 |
| **H6** attribution | removing the witness loses the repaired answer more often than removing a placebo passage | supported: 95.7% vs 11.1% on T6, 97.3% vs 17.5% on T1 |
| **H7** triage | the triage answer of stable-alternative failures is accepted by both judges more often than the original answer of failures with a witness | supported: 56.6% vs 10.4% on T6 |
| **H8a** first call, judge-based | on judge-confirmed failures Picky repairs more with one call than random-order and blind search | supported: +12.2 and +22.0 points on T6 |
| **H8b** ten calls, judge-based | Picky is not worse than random-order search by more than 5 points | **not supported**: −4.9 [−9.8, 0.0] on T6 |
| **H8c** verdict, judge-based | the share repaired by any method is higher with a witness than without | supported: +44.5 points [31.7, 56.6] on T6 |

The judges are two language models, not people, and no user study was made. Details, corrections
and all negative results are in [docs/EVALUATION.md](docs/EVALUATION.md).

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
docs/                       INSTALL, DEMO, REPRODUCE, EVALUATION, ARCHITECTURE
  images/                   screenshots of the demonstration
  assets/                   logo, diagram and result figures of this page (light and dark)
```

The Python package is called `rag_audit` for historical reasons; renaming it would change the
source hash recorded in the experiment manifests.

## Documentation

| Document | Content |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | requirements, the three installation levels, every environment variable, troubleshooting, removal |
| [docs/DEMO.md](docs/DEMO.md) | the screen, the prepared scenarios, what the recorded calls cover, a five-minute walk-through |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | the pipeline, the why-not engine, controls and triage, cache and budget guard, experiments |
| [docs/EVALUATION.md](docs/EVALUATION.md) | protocol, runs, methods, hypotheses, all outcomes, negative results, corrections |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | the three reproduction levels and the relation of this repository to the evaluated code |
| [results/EXPERIMENT_INDEX.md](results/EXPERIMENT_INDEX.md) | every run of the study, including pilots and the aborted run, with its commands |
| [demo_pack/README.md](demo_pack/README.md) | content and provenance of the demonstration pack |
| [configs/README.md](configs/README.md) | the example configurations |
| [DATA_LICENSES.md](DATA_LICENSES.md) | licences of the datasets, derived files and third-party models |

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
  author  = {Sheikhi, Saeid and Lovén, Lauri},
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
- **Figures:** the text in the figures under `docs/assets/` is set in Inter (SIL Open Font
  License 1.1) and stored as outlines, so that the figures look the same on every system.
- **Authors:** Saeid Sheikhi and Lauri Lovén, Faculty of Information Technology and Electrical
  Engineering, University of Oulu, Finland.
- **Use of AI tools:** an AI coding assistant (Claude Code, Anthropic) was used under the authors'
  direction for the software, the experiments, the analysis and the documentation. The authors
  reviewed the material and are responsible for it.

Questions and bug reports: please open an issue on GitHub.

<div align="center">
<br>
<a href="#top"><img src="docs/assets/logo-mark.svg" width="36" alt="Back to top"></a><br>
<sub><a href="#top">Back to top</a></sub>
</div>
