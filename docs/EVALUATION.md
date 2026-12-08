# Evaluation protocol and outcomes

This document is the condensed public version of Picky's evaluation plan. The plan was written and
frozen (with code, corpus and manifest hashes) before any held-out question was run; later additions
were frozen before the runs they concern. The complete time-stamped plan with its addenda is an
internal project record and is not part of this repository; what matters for interpreting the
results is reproduced here, including every outcome that goes against Picky.

Status: the accompanying demonstration paper is under review. Nothing in this repository implies
that it has been accepted anywhere.

Every number below is taken from a file under `results/`; the file is named next to each group of
numbers. Intervals are 95% percentile-bootstrap intervals. The namespace index with the exact
commands of every run is [`results/EXPERIMENT_INDEX.md`](../results/EXPERIMENT_INDEX.md).

## 1. What is evaluated

**Pipeline under test.** `retrieve(alpha, k) -> rerank -> select(m) -> generate`:

- hybrid retrieval with score `alpha * dense + (1 - alpha) * BM25`, both components normalised per
  query over the whole corpus (dense: `nomic-embed-text` embeddings; sparse: exact BM25), top-`k`;
- optional cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`);
- the first `m` passages form the context;
- the generator answers from the context only (temperature 0, fixed seed, JSON answer).

Bounds: `k <= 100`, `m <= 10`. Base configuration unless stated otherwise: `alpha = 0.5`, `k = 20`,
reranker on, `m = 4`.

**Why-not question.** A *failing query* is a question whose answer under the base configuration
does not match the reference answer. The reference answer plays the role of the answer the user
expected. Gold passage labels are used only for evaluation fields and for the explicitly labelled
oracle method; the engine never reads them otherwise.

**Corpora and splits** (`data/hotpot_meta.json`, `data/squad_meta.json`).

| Workload | Passages | Questions | dev / test / reserve | Role |
|---|---|---|---|---|
| HotpotQA, distractor validation set, all paragraphs pooled into one corpus | 66,581 | 7,405 | 300 / 1,200 / 5,905 | primary (multi-hop) |
| SQuAD v1.1 dev, one passage per paragraph | 2,067 | 10,570 | 300 / 1,200 / 9,070 | secondary (single-hop) |

Splits are fixed by seed 2027: question ids are sorted and shuffled once; the first 300 are the
development split, the next 1,200 the test split, the rest the reserve split. A run takes the first
*n* questions of a split in that order, so no question is hand-picked.

**Budget and penalty.** Every method may issue at most ten *distinct* generator calls per failing
query; calls are counted by a meter that does not depend on the call cache, and Picky's probes count
against its budget. The distance of a configuration `c'` from the base `c` is

    penalty = 1.0 * |alpha' - alpha| + 0.25 * |k' - k| / k + 0.5 * |m' - m| / m + 0.5 * [reranker toggled]

The weights were fixed before the first pilot and never tuned.

**Search spaces of the witness-free baselines.**

- *Evaluation grid* (pre-specified): `alpha` in {0, .25, .5, .75, 1}, `k` in {5, 10, 20, 50, 100},
  `m` in {1, 2, 3, 4, 6, 8, 10}, reranker on/off, `m <= k`, without the base configuration:
  **319** configurations for the default base.
- *Fine space* (added as a control, Section 5, H4): `alpha` in steps of 0.05, `k` in
  {1..10, 12, 15, 20, 25, 30, 40, 50, 75, 100}, every `m` from 1 to 10, reranker on/off, `m <= k`:
  **6,089** configurations for the default base, a superset of the grid.

Picky's refinements are not restricted to either space: they use exact retrieval weights, any depth
and any context size within the bounds.

## 2. Runs

| ID | Namespace under `results/` | Questions | Generator | Base configuration | Role |
|---|---|---|---|---|---|
| T1 | `test_hotpot_4omini_v3` | HotpotQA test, first 600 | `openrouter:openai/gpt-4o-mini` | default | primary; decides H1-H4 |
| T2 | `test_hotpot_mistral_v3` | the same 600 | `openrouter:mistralai/mistral-small-3.2-24b-instruct` | default | replication, second generator family |
| T3 | `test_hotpot_4omini_sparse_v3` | HotpotQA test, first 300 | `openrouter:openai/gpt-4o-mini` | `alpha 0` (BM25 only), `k 10`, no reranker, `m 3` | replication, different base pipeline |
| T4 | `test_hotpot_qwen7b_v3` | HotpotQA test, first 120 | `ollama:qwen2.5:7b` (local) | default | replication, small local model |
| T5 | `test_squad_4omini_v3` | SQuAD test, first 300 | `openrouter:openai/gpt-4o-mini` | default | secondary single-hop workload |
| T6 | `reserve_hotpot_4omini_v3` | HotpotQA reserve, first 600 | `openrouter:openai/gpt-4o-mini` | default | confirmatory run on questions never used before; primary for H5-H8 |
| T7 | `reserve2_hotpot_4omini_v3` | HotpotQA reserve, questions 600-1199 | `openrouter:openai/gpt-4o-mini` | default | **aborted after 188 of 600 questions, not analysed** (Section 8) |

Development namespaces (`dev_*`) are pilots on the development split. They were used to design the
method and are **not** evidence for any claim; the prepared demo examples were hand-picked from
`dev_hotpot_4omini_v3`.

All runs T1-T7 were made with one frozen engine (sha256 over `rag_audit/whynot/*.py` except the
analysis modules `report.py` and `followup.py`: `7e49c66e...`, stored in every manifest). The runner
refuses to run a manifest whose code hash, corpus hash or generator identity differs.

## 3. Methods compared

All methods receive the same question, expected answer, generator, bounds and budget.

| Method | Name in the tables | What it does |
|---|---|---|
| `picky` | Picky | Candidate passages ordered by the pipeline's own rank; speculative replay of the cheapest refinement that brings the top candidate into the context; if that fails, sufficiency probes (candidate prefixes of size 1, 2, 4, 6, then leave-one-out) to find a witness set; one alternative-witness round; exact enumeration of evidence-reaching configurations without generator calls; verification by generator replay in penalty order. |
| `picky_fb` | Picky+F | `picky`; if nothing is verified, the remaining budget goes first to further refinements for the top candidate, then to answer-string-guided grid search. Derived from the same run. |
| `picky_noprobe` | Picky w/o probes | Ablation: the top candidate is taken as the witness without any sufficiency probe. |
| `oracle_gold` | Oracle | Upper-bound reference, not a competitor: the annotated gold passages are given as witnesses. |
| `blind_penalty` | Blind | Witness-free search: grid configurations tried in increasing penalty. |
| `blind_contains` | AnsStr (answer-string heuristic) | Same grid; configurations whose context contains the expected answer string are tried first (penalty order within both groups). |
| `blind_random` | Random | Same grid in seeded random order. |
| `ladder` | Ladder | "Retrieve more, read more": five fixed escalations of `m` and `k` (`engine.ladder`). |

`Blind-fine` and `AnsStr-fine` are `blind_penalty` and `blind_contains` over the fine space
(`rag_audit/whynot/followup.py fairspace`).

## 4. Metrics and statistics

- **Unit of analysis:** a failing query.
- **Answer matching:** one deterministic matcher for all methods and for verification
  (`textutil.answer_match`: normalised equality, bounded containment, token F1 >= 0.8).
- **Repair rate within ten calls:** share of failing queries with a verified refinement.
- **Budget curve and AUC:** a query counts as repaired at budget *b* if its repair was verified by
  the *b*-th distinct generator call (probes included); AUC is the mean repair rate over budgets
  1..10. "First call" is the value at *b* = 1.
- **Calls:** all distinct generator calls spent per failing query.
- **Penalty** of the returned repair; **grounded repair**: all gold passages are in the repaired
  context.
- **Witness** found rate, size, precision and recall against gold passages; **operator agreement**:
  the picky operator equals the stage at which the annotated gold evidence is lost.
- **Uncertainty:** percentile bootstrap over failing queries, 10,000 resamples, seed 2027; paired
  differences resample queries jointly. Repair is a paired binary outcome: exact McNemar test with
  Holm correction over the baselines compared with Picky.
- Confirmatory decisions H1-H4 are taken on T1 only, from the pre-specified statistic; all other
  namespaces report the same statistics as replications. Subgroup numbers are descriptive.

## 5. Hypotheses H1-H4 and their outcomes

Sources: `results/summary_test_hotpot_4omini_v3.json` (T1), `results/summary_reserve_hotpot_4omini_v3.json`
(T6), `results/summary_fairspace_*.json` (fair-space control).

| | Pre-specified test | T1 (decides) | T6 (confirmatory) | Outcome |
|---|---|---|---|---|
| **H1** efficiency | AUC(Picky) - AUC(Blind) > 0, CI excludes 0; secondary: fewer calls | +0.076 [0.038, 0.115]; calls -3.50 [-3.86, -3.12] | +0.101 [0.063, 0.141]; calls -3.94 [-4.28, -3.59] | supported |
| **H2** operator explanation | when a witness is found, agreement of the picky operator with the gold-evidence stage is above the majority-class share (lower CI bound) | 87.1% [80.6, 92.7] vs 38.6% (49.2% among witness cases) | 92.8% [88.0, 96.8] vs 47.2% among witness cases | supported, conditional on a witness |
| **H3** no-witness verdict | failures without a witness are repaired by any of the four witness-free baselines less often than failures with one; CI of the difference excludes 0 | 9.4% vs 75.0%, difference CI [0.56, 0.74] | 7.1% vs 65.6%, CI [0.49, 0.68] | supported |
| **H4** smaller repairs | on failures repaired by both, penalty(Picky) - penalty(AnsStr) < 0 | grid: -0.070 [-0.109, -0.036] on 71 failures | fine space: **+0.055 [0.030, 0.082]** on 66 failures | **not supported** (see below) |

**H1, details.** On T6 the advantage also holds against penalty-ordered search over the fine space:
AUC +0.120 [0.080, 0.162], repair rate +7.1 points [3.2, 11.5]
(`summary_fairspace_reserve_hotpot_4omini_v3.json`, `comparisons.picky_vs_blind_penalty_fine`).
H1 is an efficiency claim against *penalty-ordered* blind search only. Against random order the AUC
difference is +0.006 [-0.034, 0.045] on T1 and +0.007 [-0.030, 0.044] on T6: no budget-averaged
advantage. Most of the saved calls come from stopping early on failures without a witness (T1: 2.5
of the 3.5 calls saved, `posthoc.calls_saved_vs_blind`). The first-call advantage comes from the
speculative replay of the top candidate: the ablation without probes has the same first-call rate
and a higher AUC (T1 -0.025 [-0.043, -0.008], T6 -0.030 [-0.052, -0.011] for Picky minus the
ablation).

**H2, details.** A witness is found for about half of the failures (T1 124 of 251 = 49.4%
[43.0, 55.4]; T6 125 of 252 = 49.6% [43.7, 55.6]). Counting "no witness found" as a miss, the
agreement over all failures is 43.0% [37.1, 49.0] on T1 (majority share 38.6%) and 46.0%
[39.7, 52.4] on T6 (38.1%). The lineage of the unverified top candidate (ablation without probes)
agrees with the gold stage as often as that of the verified witness (T1: 86.9% over all failures,
`witness_picky_noprobe`).

**H3, details.** Without the witnesses that come from a successful speculative replay (those are
repaired by construction): T1 58% vs 9%, CI [0.36, 0.61]; T6 44% vs 7%, CI [0.25, 0.49]
(`posthoc`). The verdict means "none found among the probed candidates": 14 of the 127 no-witness
failures of T1 and 10 of the 127 of T6 are repaired by some method. A trivial predictor does almost
as well: on T1, failures that the answer-string heuristic does not repair within three calls are
repaired by the other baselines in 16% of the cases, the others in 90%
(`posthoc.trivial_predictor_ansstr_within_3_calls`).

**H4, details.** H4 passed its pre-specified test on T1, but the test was confounded: the baselines
searched the coarse grid, which cannot express, for example, `m = 5` or `k < 5`, while Picky's
refinements can. A control with a search space of comparable resolution (the fine space) was
specified before T6 was run and decided there. Its sign is reversed: on the 66 failures repaired by
both, Picky's penalty is higher by 0.055 [0.030, 0.082] (17 lower, 22 equal, 27 higher). The same
control on T1 (post hoc for T1) gives +0.036 [0.020, 0.053] on 70 failures (13 lower, 25 equal,
32 higher). Stratifying the original T1 pairs: where Picky's repair lies on the grid it is never
cheaper than AnsStr's (0 lower, 20 equal, 3 higher); all 35 cases in which Picky was cheaper are
off-grid repairs. For 29 of Picky's 70 repairs on T6 (32 of 73 on T1) a fine-space search verified
a cheaper configuration. **Picky's verified refinement is the cheapest one it verified, not a
minimum.**

## 6. Headline results per run

Repair rates within ten generator calls and with the first call, in percent of the failing queries
(`results/summary_<namespace>.json`, keys `counts`, `methods.<m>.repair_rate`,
`methods.<m>.repair_rate_at_budget[0]`, `methods.picky.mean_calls_all`, `witness_picky.found_rate`).

| Run | Questions | Failures | Witness found | Picky | Picky+F | Blind | AnsStr | Random | Picky calls |
|---|---|---|---|---|---|---|---|---|---|
| T1 | 600 | 251 | 49.4% | 29.1 | 32.3 | 26.3 | 35.9 | 34.3 | 5.02 |
| T2 | 600 | 249 | 53.4% | 33.3 | 36.5 | 29.7 | 40.6 | 38.2 | 4.84 |
| T3 | 300 | 170 | 57.6% | 45.3 | 48.2 | 34.7 | 48.8 | 46.5 | 4.62 |
| T4 | 120 | 72 | 38.9% | 19.4 | 25.0 | 30.6 | 34.7 | 30.6 | 5.42 |
| T5 | 300 | 50 | 58.0% | 54.0 | 54.0 | 44.0 | 48.0 | 50.0 | 4.12 |
| T6 | 600 | 252 | 49.6% | 27.8 | 30.6 | 27.0 | 33.7 | 30.6 | 4.86 |

Repaired with the first generator call:

| Run | Picky | Blind | AnsStr | Random |
|---|---|---|---|---|
| T1 | 19.9 | 4.4 | 21.5 | 9.2 |
| T2 | 23.7 | 4.0 | 24.1 | 11.2 |
| T3 | 34.1 | 5.3 | 33.5 | 25.3 |
| T4 | 9.7 | 4.2 | 8.3 | 13.9 |
| T5 | 24.0 | 12.0 | 22.0 | 16.0 |
| T6 | 19.8 | 2.4 | 20.6 | 9.9 |

All methods on the two main runs (repaired / rate with CI / first call / AUC / mean calls):

| Method | T1 (251 failures) | T6 (252 failures) |
|---|---|---|
| Picky | 73 / 29.1% [23.5, 34.7] / 19.9% / 0.251 / 5.02 | 70 / 27.8% [22.2, 33.3] / 19.8% / 0.248 / 4.86 |
| Picky+F | 81 / 32.3% [26.7, 38.2] / 19.9% / 0.261 / 8.03 | 77 / 30.6% [25.0, 36.5] / 19.8% / 0.260 / 7.94 |
| Picky w/o probes | 76 / 30.3% [24.7, 35.9] / 19.9% / 0.276 / 3.64 | 76 / 30.2% [24.6, 36.1] / 19.8% / 0.278 / 3.63 |
| Oracle (gold witnesses) | 80 / 31.9% [26.3, 37.8] / 26.3% / 0.302 / 3.06 | 81 / 32.1% [26.6, 38.1] / 26.2% / 0.309 / 2.94 |
| Blind | 66 / 26.3% [20.7, 31.9] / 4.4% / 0.175 / 8.51 | 68 / 27.0% [21.8, 32.5] / 2.4% / 0.147 / 8.80 |
| AnsStr | 90 / 35.9% [29.9, 41.8] / 21.5% / 0.312 / 7.24 | 85 / 33.7% [28.2, 39.7] / 20.6% / 0.285 / 7.49 |
| Random | 86 / 34.3% [28.7, 40.2] / 9.2% / 0.245 / 7.89 | 77 / 30.6% [25.0, 36.1] / 9.9% / 0.241 / 7.89 |
| Ladder | 48 / 19.1% [14.3, 23.9] / 13.5% / 0.182 / 2.82 | 43 / 17.1% [12.3, 21.8] / 9.1% / 0.158 / 2.91 |
| Blind-fine | 57 / 22.7% / 5.6% / 0.159 / 8.64 | 52 / 20.6% / 2.8% / 0.128 / 8.92 |
| AnsStr-fine | 88 / 35.1% / 20.3% / 0.294 / 7.41 | 83 / 32.9% / 22.6% / 0.294 / 7.39 |

(The two `-fine` rows are from `summary_fairspace_<namespace>.json`.)

Paired comparisons of the repair rate within ten calls, Picky minus the other method, in points:

| Comparison | T1 | T6 |
|---|---|---|
| Picky - AnsStr | -6.8 [-10.4, -3.6], Holm p < 0.001 | -6.0 [-9.1, -3.2], Holm p < 0.001 |
| Picky - Random | -5.2 [-9.6, -0.8], Holm p = 0.059 | -2.8 [-6.7, 0.8], Holm p = 0.46 |
| Picky - Blind | +2.8 [-1.6, 7.2], p = 0.30 | +0.8 [-2.8, 4.4], p = 0.83 |
| Picky - AnsStr-fine | -6.0 [-9.6, -2.4] | -5.2 [-8.7, -1.6], Holm p = 0.007 |

At the first call AnsStr-fine is also ahead of Picky on T6 (-2.8 points [-5.6, -0.4]).

**Replications.** The AUC advantage over Blind replicates on T2 (+0.090 [0.049, 0.131]), T3 (+0.160
[0.102, 0.219]) and T5 (+0.092 [0.028, 0.166]). It does **not** replicate with the 7B local model
(T4): AUC -0.031 [-0.097, 0.038], and Picky repairs fewer failures than Blind (19.4% vs 30.6%).
Operator agreement when a witness is found: T2 85.7% [79.7, 91.7], T3 82.7% [75.5, 89.8], T4 67.9%
[50.0, 85.7], T5 100% (29 cases; majority share there 82.0%). The no-witness contrast holds in every
run (T2 9.5% vs 73.7%, T3 9.7% vs 83.7%, T4 11.4% vs 75.0%, T5 0.0% vs 86.2%).

**Follow-ups on T1.**

- *Side effects* (`summary_sideeffects_test_hotpot_4omini_v3.json`): the first 40 repairs of each of
  three methods replayed on 30 baseline-correct questions. Mean questions broken per repair: Picky
  1.53 [0.98, 2.25], AnsStr 1.00 [0.55, 1.68], Blind 1.40 [0.73, 2.30]. Penalty and breakage are only
  weakly related (Spearman rho 0.15, p = 0.10, n = 120).
- *Determinism* (`summary_determinism_*.json`): a seeded sample of cached calls re-issued without
  the cache. GPT-4o-mini: 200 calls, one error, same answer in 96.0%, identical text in 94.5%.
  Mistral Small 3.2: 100 calls, same answer in 95%, identical text in 90%.
- *Enumeration time* (`summary_enumeration_test_hotpot_4omini_v3.json`): 124 failures with a witness,
  66,581 passages, no generator call, one CPU thread, embeddings and cross-encoder scores read from
  the local cache: listing the refinements takes 14.5 ms on average (90th percentile 40 ms, maximum
  71 ms); 6.4 refinements on average (median 5, maximum 25).

## 7. Controls, triage and judge-based outcomes (H5-H8)

These mechanisms (`rag_audit/grounding.py`, `rag_audit/controls.py`) were added in a later phase
without changing the engine. Their hypotheses were written and frozen after the H1-H4 results of T1
and T6 were known, but before any control replay, judge decision or triage class existed for a
held-out question. Primary run: T6 (all 252 failures). Secondary: T1, **first 245 of its 251
failures** (Section 9). No multiplicity adjustment is made across H5-H8.

Sources: `results/summary_controls_reserve_hotpot_4omini_v3.json` (T6),
`results/summary_controls_test_hotpot_4omini_v3.json` (T1); keys `H5` to `H8`, `attribution`,
`triage`, `judge`, `judge_sensitivity`.

**Mechanisms.**

1. *Context-free controls* for every failure: the generator is replayed (a) with no passage,
   (b) with four unrelated passages, (c) closed-book under a prompt asking for its own knowledge.
   A witness set is *context-grounded* if it is sufficient on replay and the expected answer appears
   under neither (a) nor (b).
2. *Attribution*: the repaired context is replayed without the witness (leave-witness-out) and
   without an equally large set of other passages (placebo, seeded choice).
3. *Triage* of failures without a witness, from the probe answers and at no extra call: `abstains`
   (all "unknown"), `stable-alternative` (one other answer on at least 75% of the probes),
   `unstable` (otherwise).
4. *Judges*: two models of other families than the generator (`mistral-small3.1`, local, and
   `microsoft/phi-4`) decide whether an answer is equivalent to the reference. A failure is
   judge-confirmed if no judge accepts the original answer; a repair is judge-confirmed if every
   judge accepts the repaired answer.

| | Decision rule | T6 (primary) | T1 (first 245 failures) | Outcome |
|---|---|---|---|---|
| **H5** grounding | at least 90% of the witness sets are context-grounded, **and** the generator knows the answer closed-book for fewer than 15% of the witness cases | grounded 123/125 = 98.4% [96.0, 100]; closed-book 21/125 = 16.8% [10.4, 23.2] | grounded 118/122 = 96.7% [93.4, 99.2]; closed-book 16/122 = 13.1% [7.4, 19.7] | **not supported as specified on T6** (closed-book clause fails); both clauses hold on T1 |
| **H6** attribution | removing the witness loses the repaired answer more often than removing the placebo (paired CI excludes 0), for Picky's repairs and for the pooled repairs of the witness-free methods | Picky: 67/70 = 95.7% [90.0, 100] vs placebo 7/63 = 11.1% [4.8, 19.0], paired difference CI [0.746, 0.921]; pooled: paired difference 0.799 [0.737, 0.860], n = 179 | Picky: 71/73 = 97.3% [93.2, 100] vs 11/63 = 17.5% [7.9, 27.0], CI [0.683, 0.889]; pooled: 0.860 [0.809, 0.910], n = 178 | supported |
| **H7** triage | the triage answer of `stable-alternative` failures is accepted by both judges more often than the original answer of failures with a witness | 56/99 = 56.6% [46.5, 66.7] vs 13/125 = 10.4%; difference +46.2 points [34.9, 57.0] | 41/87 = 47.1% [36.8, 57.5] vs 16/122 = 13.1%; +34.0 [21.9, 46.3] | supported |
| **H8a** first call, judge-based | on judge-confirmed failures Picky repairs more with one call than Random and than Blind | +12.2 [6.1, 18.9] and +22.0 [15.9, 28.7] points | +13.5 [6.4, 20.5] and +21.2 [14.7, 27.6] | supported |
| **H8b** ten calls, judge-based | Picky is not worse than Random by more than 5 points (lower CI bound above -5) | -4.9 [-9.8, 0.0] | -4.5 [-10.3, 1.3] | **not supported** |
| **H8c** verdict, judge-based | share repaired by any method is higher with a witness than without | +44.5 [31.7, 56.6] points | +55.7 [42.2, 68.1] | supported |

Further numbers behind the table:

- Controls on the witness cases of T6: expected answer with no passage 2/125, with unrelated
  passages 0/125.
- Pooled witness-free repairs explained by the witness (the context contains a witness and the
  answer is lost without it): T6 194/215 = 90.2% [86.0, 94.0]; T1 199/219 = 90.9% [86.8, 94.5].
- Triage classes of the failures without a witness: T6 99 stable-alternative, 12 abstains,
  16 unstable; T1 87, 9, 27.
- Judges: Cohen's kappa on the original answers 0.775 (T6) and 0.697 (T1). Both judges accept the
  original answer of 64/252 = 25.4% [20.2, 31.0] of the T6 failures (40.2% without a witness, 10.4%
  with one): a quarter of the "failures" under strict string matching are answers the judges
  consider equivalent.
- Judge-confirmed failures: 164 on T6, 156 on T1. Repaired with one call / within ten calls on T6:
  Picky 25.0% / 31.1%, AnsStr 27.4% / 39.0%, Random 12.8% / 36.0%, Blind 3.0% / 29.9%. On T1: Picky
  25.6% / 37.8%, AnsStr 26.3% / 44.2%, Random 12.2% / 42.3%, Blind 4.5% / 31.4%. Picky minus AnsStr
  within ten calls (no hypothesis): -7.9 points [-12.2, -4.3] on T6, -6.4 [-10.9, -1.9] on T1.
- A check of the two judges on ten development answers is preserved in
  `results/judge_check_dev.json`: Mistral Small 3.1 decided 9 of 10 as labelled, Phi-4 8 of 10.
  **The labels were assigned by an AI assistant, not by a person**; no human-labelled sample exists.

**A comparison that limits what verification buys.** Each repaired context was also replayed without
the passages that contain the expected answer string. That loses the repaired answer as often as
removing the verified witness (T6, Picky's repairs: 63/66 = 95.5% vs 67/70 = 95.7%;
`attribution.<method>.answer_lost_without_answer_string_passages`). On these benchmarks, whose
reference answers are mostly verbatim spans, the cause test therefore does not separate verified
witnesses from answer-string passages. The top candidate alone is sufficient in only 46/202 = 22.8%
(T6) and 47/195 = 24.1% (T1) of the single-passage probes issued after a failed speculative replay,
which is what the generator-tested witness set adds over the unverified candidate.

## 8. Negative results and limitations

Stated plainly, with the place where each can be checked:

1. **Picky does not repair more failures.** Within ten calls the answer-string heuristic repairs
   more failures than Picky in both main runs, on the grid and in the fine space, under string
   matching and under judge-based outcomes; random-order grid search repairs at least as many
   (Section 6, Section 7). Picky has no budget-averaged advantage over random order.
2. **No advantage with the 7B local model** (T4): Picky repairs fewer failures than every
   witness-free baseline and H1 is not replicated. T4 is small (72 failures).
3. **Sufficiency probes do not raise the repair rate.** The ablation without probes repairs as many
   failures with fewer calls and a higher AUC. The measured contribution of the probes is the
   generator-tested witness set and the input of the triage.
4. **Repairs are not smaller** (H4 not supported) and **not safer**: Picky's repairs break as many
   regression questions as those of the baselines, and penalty is a weak predictor of breakage.
5. **Scope of the minimum-penalty property.** If a witness is missing from the base context (retrieve
   or select is the picky operator), the list of refinements contains a minimum-penalty
   evidence-reaching configuration among those *without* reranking (within the bounds). With
   reranking, and whenever the generator is the picky operator, the list is heuristic. Two docstrings
   of the frozen `rag_audit/whynot/engine.py` state the property without this scope, and one speaks
   of a "1-minimal" witness set although minimality is not certified for a non-monotone generator
   (the set is shrunk by one greedy leave-one-out pass). The file is left unedited because its hash
   identifies the code of all reported runs; this document is the correction.
6. **Witness found for about half of the failures only**, and "no witness found" is a statement
   about the probed candidates, not about the corpus (Section 5, H3).
7. **H5 is not supported as specified on the primary run**: for 16.8% of the witness cases the
   generator also knows the expected answer closed-book, so sufficiency of a witness does not show
   that the answer came from it; the attribution control (H6) addresses this per repair.
8. **Heuristic equivalents.** The lineage of the unverified top candidate, a three-call cut-off of the
   answer-string heuristic, and removal of answer-string passages reproduce much of what the
   verified witness provides on these benchmarks (Sections 5 and 7).
9. **Determinism.** Hosted generators are not bit-reproducible at temperature 0 (about 96% identical
   answers on re-issue). Re-running a namespace without the original call cache issues fresh calls
   and can differ in individual cases.
10. **T7 aborted.** A third confirmatory run was stopped by the spending cap of the budget client
    after 188 of 600 questions. It was declared not analysed before any of its outcomes was
    inspected; no summary exists and no number from it is used. Its raw records are kept in
    `results/reserve2_hotpot_4omini_v3/`.
11. **Judges are models**, checked on ten items whose labels were assigned by an AI assistant
    (Section 7). There is no human-labelled sample and no user study.
12. **One corpus family.** Both workloads are English Wikipedia question answering with short
    reference answers that mostly occur verbatim in a passage; one pipeline architecture; three
    generators (two hosted, one local). The answer-string heuristic benefits from verbatim answers; results
    may differ for free-form answers.
13. **Demo examples are illustrations.** The prepared examples of the application were selected by
    hand from the development split and are not evidence for any claim.

## 9. Corrections and deviations that affect interpretation

All of the following were recorded during the project; none changes a reported number unless stated.

1. **Grid size.** The plan first gave 330 grid configurations; the frozen code enumerates 319
   (350 combinations minus 30 with `m > k` minus the base). Only the written number was wrong.
2. **H4 and the fair-space control.** After T1 it became clear that the penalty comparison was
   confounded with the resolution of the baselines' grid. The fine space, its two baselines and the
   decision rule were fixed before run T6; H4 is reported as not supported. The same control on T1
   is post hoc for T1.
3. **Post-hoc descriptive analyses** (key `posthoc` of every summary) were added after the held-out
   results of T1 had been read, because the pre-specified statistics alone flatter Picky. They select
   nothing and decide no hypothesis.
4. **Terminology.** "Minimal verified refinement" became "cheapest verified refinement", and "no
   witness" is reported as "no witness found".
5. **Concurrent start of T2 and T3.** Both were first started at the same time and received rate
   limit errors from the provider's key-check endpoint; they were stopped and completed one after
   another. The errors are in `attempts.jsonl` (168 and 144 attempt errors); no trial is missing and
   no namespace was re-drawn, truncated or extended.
6. **No engine change after the freeze.** Every reported run carries the same engine hash. Analysis
   code (`report.py`, `followup.py`) and the controls (`controls.py`) are outside that hash;
   `controls.py` was changed after its own freeze in ways that do not alter a generator call, a
   control definition, a judge prompt or a decision rule (lock handling, retry of failed cases,
   summary statistics). `grounding.py` is unchanged since its freeze.
7. **T1 controls truncated.** Under a stopping rule fixed in advance and tied to the spending cap,
   the control replays of T1 ended after 245 of its 251 failures in manifest order. All H5-H8
   analyses of T1 use these 245 failures, including the judge-based ones.
8. **Judge models.** Other judge models were tried on development data and replaced for cost
   reasons before any held-out judge call. On development data with the earlier judges, Picky
   looked better against random-order search within ten calls than the held-out runs later showed;
   H8b is reported as not supported.
9. **H5-H8 are secondary analyses** of a later phase: the engine results of T1 and T6 were known
   when they were specified. What was new for the held-out questions were the control replays, the
   judge decisions and the triage classes.

## 10. Recomputing the statistics

All statistics are computed from the raw records under `results/<namespace>/` and need no model and
no network:

```bash
# one namespace: results/summary_<ns>.json from trials.jsonl
python -m rag_audit.whynot.report --namespace test_hotpot_4omini_v3

# fair-space control: results/summary_fairspace_<ns>.json from fairspace.jsonl
python -m rag_audit.whynot.followup fairspace-summary --namespace reserve_hotpot_4omini_v3

# controls, triage and judge-based outcomes: results/summary_controls_<ns>.json
python -m rag_audit.controls summary --namespace reserve_hotpot_4omini_v3

# everything at once, compared with the shipped summaries
python scripts/reproduce_summaries.py
```

Re-running the experiments themselves (corpus and index construction, generator calls, cost) is
described in [`REPRODUCE.md`](REPRODUCE.md). The namespace index, with manifest hashes, record
counts and the command of every run including pilots and the aborted run, is
[`results/EXPERIMENT_INDEX.md`](../results/EXPERIMENT_INDEX.md).
