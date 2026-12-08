# Experiment index

Generated from the files on disk (manifests, trial records, `results/NOTES.json`). One section per namespace, in order of creation; pilots, smoke runs and
negative results are included. A namespace is immutable: its manifest is frozen before the run and the runner refuses to continue if
code, corpus or generator identity change. `split = dev` namespaces are development pilots and are **not** evidence for the paper's claims;
`split = test` namespaces are the held-out runs fixed in the evaluation plan (public version: `docs/EVALUATION.md`).
References to `EVALUATION_PLAN` and its addenda (also in the `purpose` field of the frozen manifests) point to the project's time-stamped evaluation plan;
`docs/EVALUATION.md` is its condensed public version. Two summaries carried the absolute path of an optional figure file; that key was removed for publication.

| Namespace | Split | Dataset | Generator | Base configuration | Questions | Failing | Status |
|---|---|---|---|---|---|---|---|
| `dev_squad_4omini_v0` | dev | squad | `openrouter:openai/gpt-4o-mini` | alpha=0.5, k=20, rerank=on, m=4 | 60/60 | 11 | complete |
| `dev_squad_4omini_v1` | dev | squad | `openrouter:openai/gpt-4o-mini` | alpha=0.5, k=20, rerank=on, m=4 | 60/60 | 11 | complete |
| `dev_hotpot_4omini_v1` | dev | hotpot | `openrouter:openai/gpt-4o-mini` | alpha=0.5, k=20, rerank=on, m=4 | 150/150 | 53 | complete |
| `dev_hotpot_4omini_v2b` | dev | hotpot | `openrouter:openai/gpt-4o-mini` | alpha=0.5, k=20, rerank=on, m=4 | 150/150 | 67 | complete |
| `dev_hotpot_4omini_v3` | dev | hotpot | `openrouter:openai/gpt-4o-mini` | alpha=0.5, k=20, rerank=on, m=4 | 300/300 | 120 | complete |
| `test_hotpot_4omini_v3` | test | hotpot | `openrouter:openai/gpt-4o-mini` | alpha=0.5, k=20, rerank=on, m=4 | 600/600 | 251 | complete |
| `test_hotpot_mistral_v3` | test | hotpot | `openrouter:mistralai/mistral-small-3.2-24b-instruct` | alpha=0.5, k=20, rerank=on, m=4 | 600/600 | 249 | complete |
| `test_hotpot_4omini_sparse_v3` | test | hotpot | `openrouter:openai/gpt-4o-mini` | alpha=0.0, k=10, rerank=off, m=3 | 300/300 | 170 | complete |
| `test_squad_4omini_v3` | test | squad | `openrouter:openai/gpt-4o-mini` | alpha=0.5, k=20, rerank=on, m=4 | 300/300 | 50 | complete |
| `test_hotpot_qwen7b_v3` | test | hotpot | `ollama:qwen2.5:7b` | alpha=0.5, k=20, rerank=on, m=4 | 120/120 | 72 | complete |
| `reserve_hotpot_4omini_v3` | reserve | hotpot | `openrouter:openai/gpt-4o-mini` | alpha=0.5, k=20, rerank=on, m=4 | 600/600 | 252 | complete |
| `reserve2_hotpot_4omini_v3` | reserve | hotpot | `openrouter:openai/gpt-4o-mini` | alpha=0.5, k=20, rerank=on, m=4 | ?/600 | ? | no summary |

## `dev_squad_4omini_v0`

- Purpose: runner smoke test on dev split
- Created (UTC): 2026-12-07T08:22:45+00:00; split **dev** of `squad`, first 60 questions from offset 0; budget 10 generator calls
- Generator: `openrouter:openai/gpt-4o-mini` (identity `openai/gpt-4o-mini`); base configuration: alpha=0.5, k=20, rerank=on, m=4
- Code hash `629c1e6ed376a72c`; corpus hash `2b6333fdaf1cb559`
- Files: `results/dev_squad_4omini_v0/manifest.json` (sha256 `5a1d2213a7b4e806`), `trials.jsonl` (sha256 `9a45eb3863f0db79`, 126 records), `attempts.jsonl`, `results/summary_dev_squad_4omini_v0.json`
- Commands: `python -m rag_audit.whynot.experiment run --namespace dev_squad_4omini_v0`; `python -m rag_audit.whynot.report --namespace dev_squad_4omini_v0`
- Note: First end-to-end pilot (6 methods, before the fallback variant and the answer-string baseline existed). Negative for SQuAD as a workload: 10 of 11 failures already have the gold paragraph in the context (under-specified questions, reference-answer mismatch), so configuration refinements rarely help any method. Picky repaired 1/11, blind search 2/11.
- Outcome: baseline correct 49/60; failing 11 (complete for all methods: 11); attempt errors 0; invalid-JSON baseline outputs 0; gold-evidence stage of failing: {'generate': 10, 'retrieve': 1}

| Method | Repaired | Rate (95% CI) | Mean calls | Median penalty | Grounded repairs |
|---|---|---|---|---|---|
| picky | 1/11 | 9.1% (0.0–27.3) | 4.82 | 0.250 | 1 |
| picky_noprobe | 2/11 | 18.2% (0.0–45.5) | 4.91 | 0.188 | 2 |
| oracle_gold | 2/11 | 18.2% (0.0–45.5) | 4.91 | 0.188 | 2 |
| blind_penalty | 2/11 | 18.2% (0.0–45.5) | 8.45 | 0.188 | 2 |
| blind_random | 2/11 | 18.2% (0.0–45.5) | 8.73 | 1.188 | 2 |
| ladder | 0/11 | 0.0% (0.0–0.0) | 3.09 | — | 0 |

Witnesses (picky): found for 1/11; mean size 1.0; precision vs gold 1.0; recall 1.0; picky-stage agreement when found 1.0 (majority baseline 0.909).

## `dev_squad_4omini_v1`

- Purpose: dev smoke of runner with fallback, answer-string baseline and timings (same 60 dev questions as v0)
- Created (UTC): 2026-12-07T08:42:18+00:00; split **dev** of `squad`, first 60 questions from offset 0; budget 10 generator calls
- Generator: `openrouter:openai/gpt-4o-mini` (identity `openai/gpt-4o-mini`); base configuration: alpha=0.5, k=20, rerank=on, m=4
- Code hash `a71945f13d57c415`; corpus hash `2b6333fdaf1cb559`
- Files: `results/dev_squad_4omini_v1/manifest.json` (sha256 `41075871a700cf87`), `trials.jsonl` (sha256 `b68a961b039d5615`, 137 records), `attempts.jsonl`, `results/summary_dev_squad_4omini_v1.json`
- Commands: `python -m rag_audit.whynot.experiment run --namespace dev_squad_4omini_v1`; `python -m rag_audit.whynot.report --namespace dev_squad_4omini_v1`
- Note: Smoke test of the updated runner (fallback variant picky_fb, answer-string-guided baseline, timings) on the same 60 dev questions. Same negative picture as v0.
- Outcome: baseline correct 49/60; failing 11 (complete for all methods: 11); attempt errors 0; invalid-JSON baseline outputs 0; gold-evidence stage of failing: {'generate': 10, 'retrieve': 1}

| Method | Repaired | Rate (95% CI) | Mean calls | Median penalty | Grounded repairs |
|---|---|---|---|---|---|
| picky | 1/11 | 9.1% (0.0–27.3) | 4.82 | 0.250 | 1 |
| picky_fb | 2/11 | 18.2% (0.0–45.5) | 9.00 | 0.188 | 2 |
| picky_noprobe | 2/11 | 18.2% (0.0–45.5) | 4.91 | 0.188 | 2 |
| oracle_gold | 2/11 | 18.2% (0.0–45.5) | 4.91 | 0.188 | 2 |
| blind_penalty | 2/11 | 18.2% (0.0–45.5) | 8.45 | 0.188 | 2 |
| blind_contains | 2/11 | 18.2% (0.0–45.5) | 8.45 | 0.188 | 2 |
| blind_random | 2/11 | 18.2% (0.0–45.5) | 8.73 | 1.188 | 2 |
| ladder | 0/11 | 0.0% (0.0–0.0) | 3.09 | — | 0 |

Witnesses (picky): found for 1/11; mean size 1.0; precision vs gold 1.0; recall 1.0; picky-stage agreement when found 1.0 (majority baseline 0.909).

## `dev_hotpot_4omini_v1`

- Purpose: dev pilot 1 on HotpotQA (first 150 dev questions): feasibility, pivot criteria, design decisions
- Created (UTC): 2026-12-07T09:14:00+00:00; split **dev** of `hotpot`, first 150 questions from offset 0; budget 10 generator calls
- Generator: `openrouter:openai/gpt-4o-mini` (identity `openai/gpt-4o-mini`); base configuration: alpha=0.5, k=20, rerank=on, m=4
- Code hash `568cbe68c968392c`; corpus hash `eedb812fe7e24254`
- Files: `results/dev_hotpot_4omini_v1/manifest.json` (sha256 `e27b466eaebb4743`), `trials.jsonl` (sha256 `c071fb85dcbc2e07`, 521 records), `attempts.jsonl`, `results/summary_dev_hotpot_4omini_v1.json`
- Commands: `python -m rag_audit.whynot.experiment run --namespace dev_hotpot_4omini_v1`; `python -m rag_audit.whynot.report --namespace dev_hotpot_4omini_v1`
- Note: Development fold A (dev questions 1-150), FIRST discovery design (cross-encoder candidate order, prefixes 1,2,3,4,6, no speculative replay). 53 failures: Picky 15, blind penalty search 13, answer-string heuristic 18. Weak result; led to the redesign of witness discovery (docs/EVALUATION.md). Kept as the record of the superseded design.
- Outcome: baseline correct 97/150; failing 53 (complete for all methods: 53); attempt errors 0; invalid-JSON baseline outputs 0; gold-evidence stage of failing: {'retrieve': 12, 'generate': 21, 'select': 20}

| Method | Repaired | Rate (95% CI) | Mean calls | Median penalty | Grounded repairs |
|---|---|---|---|---|---|
| picky | 15/53 | 28.3% (17.0–41.5) | 4.79 | 0.375 | 10 |
| picky_fb | 17/53 | 32.1% (20.8–45.3) | 8.21 | 0.375 | 11 |
| picky_noprobe | 12/53 | 22.6% (11.3–34.0) | 4.66 | 0.438 | 7 |
| oracle_gold | 17/53 | 32.1% (20.8–45.3) | 2.98 | 0.475 | 17 |
| blind_penalty | 13/53 | 24.5% (13.2–35.8) | 9.21 | 0.375 | 10 |
| blind_contains | 18/53 | 34.0% (20.8–47.2) | 7.49 | 0.500 | 13 |
| blind_random | 14/53 | 26.4% (15.1–39.6) | 7.87 | 1.344 | 12 |
| ladder | 6/53 | 11.3% (3.8–20.8) | 3.04 | 0.750 | 5 |

Witnesses (picky): found for 23/53; mean size 1.3043478260869565; precision vs gold 0.7246376811594202; recall 0.43478260869565216; picky-stage agreement when found 0.9565217391304348 (majority baseline 0.396).

## `dev_hotpot_4omini_v2b`

- Purpose: dev fold B (dev questions 151-300, not used for tuning discovery v2): validation of the redesigned witness discovery before the freeze
- Created (UTC): 2026-12-07T09:31:08+00:00; split **dev** of `hotpot`, first 150 questions from offset 150; budget 10 generator calls
- Generator: `openrouter:openai/gpt-4o-mini` (identity `openai/gpt-4o-mini`); base configuration: alpha=0.5, k=20, rerank=on, m=4
- Code hash `bafa610168eff45f`; corpus hash `eedb812fe7e24254`
- Files: `results/dev_hotpot_4omini_v2b/manifest.json` (sha256 `19f1a8d0bdfec21c`), `trials.jsonl` (sha256 `f99bf244140b4846`, 619 records), `attempts.jsonl`, `results/summary_dev_hotpot_4omini_v2b.json`
- Commands: `python -m rag_audit.whynot.experiment run --namespace dev_hotpot_4omini_v2b`; `python -m rag_audit.whynot.report --namespace dev_hotpot_4omini_v2b`
- Note: Development fold B (dev questions 151-300), redesigned discovery (v2), used to check that the redesign tuned on fold A carries over. 67 failures: Picky 18 (4.78 calls), Picky+F 20, blind penalty 15 (9.16 calls), answer-string heuristic 22.
- Outcome: baseline correct 83/150; failing 67 (complete for all methods: 67); attempt errors 0; invalid-JSON baseline outputs 0; gold-evidence stage of failing: {'select': 24, 'retrieve': 21, 'generate': 22}

| Method | Repaired | Rate (95% CI) | Mean calls | Median penalty | Grounded repairs |
|---|---|---|---|---|---|
| picky | 18/67 | 26.9% (16.4–37.3) | 4.78 | 0.369 | 16 |
| picky_fb | 20/67 | 29.9% (19.4–40.3) | 8.00 | 0.375 | 18 |
| picky_noprobe | 21/67 | 31.3% (20.9–41.8) | 3.78 | 0.375 | 18 |
| oracle_gold | 20/67 | 29.9% (19.4–41.8) | 3.25 | 0.375 | 20 |
| blind_penalty | 15/67 | 22.4% (11.9–32.8) | 9.16 | 0.438 | 10 |
| blind_contains | 22/67 | 32.8% (22.4–44.8) | 7.70 | 0.500 | 20 |
| blind_random | 17/67 | 25.4% (14.9–35.8) | 8.25 | 1.250 | 13 |
| ladder | 10/67 | 14.9% (7.5–23.9) | 3.01 | 0.500 | 10 |

Witnesses (picky): found for 31/67; mean size 1.3225806451612903; precision vs gold 0.8935483870967742; recall 0.532258064516129; picky-stage agreement when found 0.9354838709677419 (majority baseline 0.358).

## `dev_hotpot_4omini_v3`

- Purpose: final dev run of the frozen design on the whole dev split (both folds); source of the demo examples; NOT held-out evidence
- Created (UTC): 2026-12-07T09:40:07+00:00; split **dev** of `hotpot`, first 300 questions from offset 0; budget 10 generator calls
- Generator: `openrouter:openai/gpt-4o-mini` (identity `openai/gpt-4o-mini`); base configuration: alpha=0.5, k=20, rerank=on, m=4
- Code hash `7e49c66e6c268292`; corpus hash `eedb812fe7e24254`
- Files: `results/dev_hotpot_4omini_v3/manifest.json` (sha256 `2fc53bfbccbd911d`), `trials.jsonl` (sha256 `b57a8e11442a6ee8`, 1140 records), `attempts.jsonl`, `results/summary_dev_hotpot_4omini_v3.json`
- Commands: `python -m rag_audit.whynot.experiment run --namespace dev_hotpot_4omini_v3`; `python -m rag_audit.whynot.report --namespace dev_hotpot_4omini_v3`
- Note: All 300 development questions with the FROZEN code (hash 7e49c66e...). 120 failures: Picky 37, Picky+F 41, blind penalty 28, answer-string heuristic 40, random 31, ladder 16. Source of the demo examples (demo/examples.json). Development data: not evidence for the claims. Fair-space pilot (development data, before Addendum C was frozen): fairspace.jsonl, summary_fairspace_dev_hotpot_4omini_v3.json. The ten-item check of the two judges (Addendum E.1 item 4) is preserved in `results/judge_check_dev.json` (rebuilt from the call cache of the study, no model call): Mistral Small 3.1 decided 9 of 10 as labelled (one false reject), Phi-4 8 of 10 (two false accepts); the labels were assigned by the AI assistant, not by a person.
- Outcome: baseline correct 180/300; failing 120 (complete for all methods: 120); attempt errors 0; invalid-JSON baseline outputs 0; gold-evidence stage of failing: {'retrieve': 33, 'generate': 43, 'select': 44}

| Method | Repaired | Rate (95% CI) | Mean calls | Median penalty | Grounded repairs |
|---|---|---|---|---|---|
| picky | 37/120 | 30.8% (22.5–39.2) | 4.81 | 0.375 | 28 |
| picky_fb | 41/120 | 34.2% (25.8–42.5) | 7.92 | 0.375 | 32 |
| picky_noprobe | 39/120 | 32.5% (24.2–40.8) | 3.59 | 0.375 | 30 |
| oracle_gold | 37/120 | 30.8% (22.5–39.2) | 3.13 | 0.375 | 37 |
| blind_penalty | 28/120 | 23.3% (15.8–30.8) | 9.18 | 0.375 | 20 |
| blind_contains | 40/120 | 33.3% (25.0–41.7) | 7.61 | 0.500 | 33 |
| blind_random | 31/120 | 25.8% (18.3–33.3) | 8.08 | 1.250 | 25 |
| ladder | 16/120 | 13.3% (7.5–19.2) | 3.02 | 0.500 | 15 |

Witnesses (picky): found for 56/120; mean size 1.2857142857142858; precision vs gold 0.8696428571428572; recall 0.5089285714285714; picky-stage agreement when found 0.9464285714285714 (majority baseline 0.367).
- Controls (Addendum E of the evaluation plan): `results/dev_hotpot_4omini_v3/controls.jsonl` (sha256 `fd319c5cfbebc5ba`, 120 records, 0 error records), `judge.jsonl` (sha256 `4e484cb80a91db8b`, 120 records), `results/summary_controls_dev_hotpot_4omini_v3.json`. Commands: `python -m rag_audit.controls run --namespace dev_hotpot_4omini_v3 --workers 1 --min-headroom 0.13`; `python -m rag_audit.controls judge --namespace dev_hotpot_4omini_v3`; `python -m rag_audit.controls summary --namespace dev_hotpot_4omini_v3`
  - Controls outcome: 120 of 120 failures with a control record (0 without); 605 generator calls, 0.041 USD; H5 supported: True; H6 supported: True; H7 supported: True; H8a: True, H8b (not worse than Random by 5 points): True, H8c: True
  - Superseded development outputs (other judge models, not used): `judge_gemma27b_mistral-small32_dev.jsonl`, `judge_llama_mistral-large_aborted.jsonl`

## `test_hotpot_4omini_v3`

- Purpose: T1 held-out primary (EVALUATION_PLAN.md section 7)
- Created (UTC): 2026-12-07T09:42:03+00:00; split **test** of `hotpot`, first 600 questions from offset 0; budget 10 generator calls
- Generator: `openrouter:openai/gpt-4o-mini` (identity `openai/gpt-4o-mini`); base configuration: alpha=0.5, k=20, rerank=on, m=4
- Code hash `7e49c66e6c268292`; corpus hash `eedb812fe7e24254`
- Files: `results/test_hotpot_4omini_v3/manifest.json` (sha256 `2f706035a1801f0a`), `trials.jsonl` (sha256 `ca9f81673487dda7`, 2357 records), `attempts.jsonl`, `results/summary_test_hotpot_4omini_v3.json`
- Commands: `python -m rag_audit.whynot.experiment run --namespace test_hotpot_4omini_v3`; `python -m rag_audit.whynot.report --namespace test_hotpot_4omini_v3`
- Note: T1, PRIMARY held-out run; decides H1-H4 (H1-H3 supported; H4 passed its pre-specified test but is reported as NOT supported, because the fair-space control of Addendum C showed the result to be an artefact of the baselines' coarse grid). 600 test questions, 251 failures, all methods complete; 1 transient provider error retried once. Negative descriptive result: Picky repairs fewer failures within 10 calls (29.1%; with fallback 32.3%) than the answer-string heuristic (35.9%) and random grid search (34.3%). Fair-space control (post hoc on this run, EVALUATION_PLAN Addendum C/D): fairspace.jsonl, summary_fairspace_test_hotpot_4omini_v3.json.
- Outcome: baseline correct 349/600; failing 251 (complete for all methods: 251); attempt errors 1; invalid-JSON baseline outputs 0; gold-evidence stage of failing: {'generate': 97, 'retrieve': 62, 'select': 92}

| Method | Repaired | Rate (95% CI) | Mean calls | Median penalty | Grounded repairs |
|---|---|---|---|---|---|
| picky | 73/251 | 29.1% (23.5–34.7) | 5.02 | 0.276 | 58 |
| picky_fb | 81/251 | 32.3% (26.7–38.2) | 8.03 | 0.328 | 63 |
| picky_noprobe | 76/251 | 30.3% (24.7–35.9) | 3.64 | 0.338 | 60 |
| oracle_gold | 80/251 | 31.9% (26.3–37.8) | 3.06 | 0.338 | 80 |
| blind_penalty | 66/251 | 26.3% (20.7–31.9) | 8.51 | 0.250 | 48 |
| blind_contains | 90/251 | 35.9% (29.9–41.8) | 7.24 | 0.375 | 73 |
| blind_random | 86/251 | 34.3% (28.7–40.2) | 7.89 | 1.344 | 65 |
| ladder | 48/251 | 19.1% (14.3–23.9) | 2.82 | 0.500 | 42 |

Witnesses (picky): found for 124/251; mean size 1.2338709677419355; precision vs gold 0.8911290322580645; recall 0.5282258064516129; picky-stage agreement when found 0.8709677419354839 (majority baseline 0.386).
- Controls (Addendum E of the evaluation plan): `results/test_hotpot_4omini_v3/controls.jsonl` (sha256 `2141099e0b4d2d3f`, 245 records, 0 error records), `judge.jsonl` (sha256 `331609705619287e`, 251 records), `results/summary_controls_test_hotpot_4omini_v3.json`. Commands: `python -m rag_audit.controls run --namespace test_hotpot_4omini_v3 --workers 1 --min-headroom 0.13`; `python -m rag_audit.controls judge --namespace test_hotpot_4omini_v3`; `python -m rag_audit.controls summary --namespace test_hotpot_4omini_v3`
  - Controls outcome: 245 of 251 failures with a control record (6 without); 1291 generator calls, 0.091 USD; H5 supported: True; H6 supported: True; H7 supported: True; H8a: True, H8b (not worse than Random by 5 points): False, H8c: True
- Follow-up `determinism`: `results/summary_determinism_test_hotpot_4omini_v3.json`
- Follow-up `sideeffects`: `results/summary_sideeffects_test_hotpot_4omini_v3.json`

## `test_hotpot_mistral_v3`

- Purpose: T2 held-out replication, second generator family
- Created (UTC): 2026-12-07T09:42:03+00:00; split **test** of `hotpot`, first 600 questions from offset 0; budget 10 generator calls
- Generator: `openrouter:mistralai/mistral-small-3.2-24b-instruct` (identity `mistralai/mistral-small-3.2-24b-instruct`); base configuration: alpha=0.5, k=20, rerank=on, m=4
- Code hash `7e49c66e6c268292`; corpus hash `eedb812fe7e24254`
- Files: `results/test_hotpot_mistral_v3/manifest.json` (sha256 `1bab07e3a8b67aeb`), `trials.jsonl` (sha256 `3fa8c55024b345fc`, 2343 records), `attempts.jsonl`, `results/summary_test_hotpot_mistral_v3.json`
- Commands: `python -m rag_audit.whynot.experiment run --namespace test_hotpot_mistral_v3`; `python -m rag_audit.whynot.report --namespace test_hotpot_mistral_v3`
- Note: T2, replication with a second generator family (Mistral Small 3.2) on the same 600 questions. First start overlapped with T3 and hit HTTP 429 on the budget client's key check (errors recorded, no trial lost its second attempt); completed sequentially.
- Outcome: baseline correct 351/600; failing 249 (complete for all methods: 249); attempt errors 168; invalid-JSON baseline outputs 0; gold-evidence stage of failing: {'generate': 100, 'select': 90, 'retrieve': 59}

| Method | Repaired | Rate (95% CI) | Mean calls | Median penalty | Grounded repairs |
|---|---|---|---|---|---|
| picky | 83/249 | 33.3% (27.7–39.4) | 4.84 | 0.312 | 65 |
| picky_fb | 91/249 | 36.5% (30.5–42.6) | 7.63 | 0.312 | 69 |
| picky_noprobe | 84/249 | 33.7% (28.1–39.8) | 3.46 | 0.319 | 65 |
| oracle_gold | 89/249 | 35.7% (29.7–41.8) | 2.86 | 0.362 | 89 |
| blind_penalty | 74/249 | 29.7% (24.1–35.3) | 8.27 | 0.250 | 48 |
| blind_contains | 101/249 | 40.6% (34.5–46.6) | 6.95 | 0.375 | 80 |
| blind_random | 95/249 | 38.2% (32.1–44.2) | 7.51 | 1.375 | 72 |
| ladder | 52/249 | 20.9% (16.1–26.1) | 2.78 | 0.500 | 46 |

Witnesses (picky): found for 133/249; mean size 1.2481203007518797; precision vs gold 0.8671679197994987; recall 0.5075187969924813; picky-stage agreement when found 0.8571428571428571 (majority baseline 0.402).
- Follow-up `determinism`: `results/summary_determinism_test_hotpot_mistral_v3.json`

## `test_hotpot_4omini_sparse_v3`

- Purpose: T3 held-out replication, BM25-only base pipeline without reranking
- Created (UTC): 2026-12-07T09:42:04+00:00; split **test** of `hotpot`, first 300 questions from offset 0; budget 10 generator calls
- Generator: `openrouter:openai/gpt-4o-mini` (identity `openai/gpt-4o-mini`); base configuration: alpha=0.0, k=10, rerank=off, m=3
- Code hash `7e49c66e6c268292`; corpus hash `eedb812fe7e24254`
- Files: `results/test_hotpot_4omini_sparse_v3/manifest.json` (sha256 `fbd0a139100906bc`), `trials.jsonl` (sha256 `f2d16e2f64707288`, 1490 records), `attempts.jsonl`, `results/summary_test_hotpot_4omini_sparse_v3.json`
- Commands: `python -m rag_audit.whynot.experiment run --namespace test_hotpot_4omini_sparse_v3`; `python -m rag_audit.whynot.report --namespace test_hotpot_4omini_sparse_v3`
- Note: T3, replication under a different base pipeline (BM25 only, k 10, no reranker, m 3), first 300 test questions. Same 429 incident as T2 at the first start; completed sequentially.
- Outcome: baseline correct 130/300; failing 170 (complete for all methods: 170); attempt errors 144; invalid-JSON baseline outputs 0; gold-evidence stage of failing: {'generate': 31, 'select': 50, 'retrieve': 89}

| Method | Repaired | Rate (95% CI) | Mean calls | Median penalty | Grounded repairs |
|---|---|---|---|---|---|
| picky | 77/170 | 45.3% (38.2–52.9) | 4.62 | 0.461 | 55 |
| picky_fb | 82/170 | 48.2% (41.2–55.9) | 7.00 | 0.484 | 58 |
| picky_noprobe | 71/170 | 41.8% (34.7–49.4) | 2.62 | 0.500 | 50 |
| oracle_gold | 78/170 | 45.9% (38.2–53.5) | 2.74 | 0.569 | 78 |
| blind_penalty | 59/170 | 34.7% (27.1–41.8) | 8.02 | 0.417 | 35 |
| blind_contains | 83/170 | 48.8% (41.2–56.5) | 6.11 | 0.500 | 57 |
| blind_random | 79/170 | 46.5% (38.8–54.1) | 6.57 | 1.750 | 64 |
| ladder | 44/170 | 25.9% (19.4–32.4) | 1.84 | 0.500 | 29 |

Witnesses (picky): found for 98/170; mean size 1.5; precision vs gold 0.8558066083576288; recall 0.5714285714285714; picky-stage agreement when found 0.826530612244898 (majority baseline 0.524).

## `test_squad_4omini_v3`

- Purpose: T5 held-out secondary single-hop workload
- Created (UTC): 2026-12-07T09:42:04+00:00; split **test** of `squad`, first 300 questions from offset 0; budget 10 generator calls
- Generator: `openrouter:openai/gpt-4o-mini` (identity `openai/gpt-4o-mini`); base configuration: alpha=0.5, k=20, rerank=on, m=4
- Code hash `7e49c66e6c268292`; corpus hash `2b6333fdaf1cb559`
- Files: `results/test_squad_4omini_v3/manifest.json` (sha256 `e51864f8cc43bb14`), `trials.jsonl` (sha256 `412b4411d3609612`, 650 records), `attempts.jsonl`, `results/summary_test_squad_4omini_v3.json`
- Commands: `python -m rag_audit.whynot.experiment run --namespace test_squad_4omini_v3`; `python -m rag_audit.whynot.report --namespace test_squad_4omini_v3`
- Note: T5, secondary single-hop workload (SQuAD, 300 test questions). Planned although the dev pilot was negative; reported whatever the outcome.
- Outcome: baseline correct 250/300; failing 50 (complete for all methods: 50); attempt errors 3; invalid-JSON baseline outputs 0; gold-evidence stage of failing: {'generate': 41, 'retrieve': 4, 'select': 5}

| Method | Repaired | Rate (95% CI) | Mean calls | Median penalty | Grounded repairs |
|---|---|---|---|---|---|
| picky | 27/50 | 54.0% (40.0–68.0) | 4.12 | 0.263 | 27 |
| picky_fb | 27/50 | 54.0% (40.0–68.0) | 6.32 | 0.263 | 27 |
| picky_noprobe | 26/50 | 52.0% (38.0–66.0) | 3.80 | 0.256 | 26 |
| oracle_gold | 27/50 | 54.0% (40.0–68.0) | 3.62 | 0.263 | 27 |
| blind_penalty | 22/50 | 44.0% (30.0–58.0) | 6.90 | 0.188 | 22 |
| blind_contains | 24/50 | 48.0% (34.0–62.0) | 6.40 | 0.219 | 24 |
| blind_random | 25/50 | 50.0% (36.0–64.0) | 6.30 | 1.000 | 24 |
| ladder | 13/50 | 26.0% (14.0–38.0) | 2.76 | 0.500 | 13 |

Witnesses (picky): found for 29/50; mean size 1.0344827586206897; precision vs gold 0.9482758620689655; recall 0.9655172413793104; picky-stage agreement when found 1.0 (majority baseline 0.820).

## `test_hotpot_qwen7b_v3`

- Purpose: T4 held-out replication, small local generator
- Created (UTC): 2026-12-07T09:42:04+00:00; split **test** of `hotpot`, first 120 questions from offset 0; budget 10 generator calls
- Generator: `ollama:qwen2.5:7b` (identity `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b`); base configuration: alpha=0.5, k=20, rerank=on, m=4
- Code hash `7e49c66e6c268292`; corpus hash `eedb812fe7e24254`
- Files: `results/test_hotpot_qwen7b_v3/manifest.json` (sha256 `afad59387f260378`), `trials.jsonl` (sha256 `bc261f01de188c98`, 624 records), `attempts.jsonl`, `results/summary_test_hotpot_qwen7b_v3.json`
- Commands: `python -m rag_audit.whynot.experiment run --namespace test_hotpot_qwen7b_v3`; `python -m rag_audit.whynot.report --namespace test_hotpot_qwen7b_v3`
- Note: T4, replication with a small local model (qwen2.5:7b via the Ollama server, CPU inference, one worker), first 120 test questions.
- Outcome: baseline correct 48/120; failing 72 (complete for all methods: 72); attempt errors 0; invalid-JSON baseline outputs 0; gold-evidence stage of failing: {'generate': 38, 'select': 24, 'retrieve': 10}

| Method | Repaired | Rate (95% CI) | Mean calls | Median penalty | Grounded repairs |
|---|---|---|---|---|---|
| picky | 14/72 | 19.4% (11.1–29.2) | 5.42 | 0.281 | 10 |
| picky_fb | 18/72 | 25.0% (15.3–34.7) | 8.64 | 0.250 | 14 |
| picky_noprobe | 17/72 | 23.6% (13.9–33.3) | 4.04 | 0.250 | 13 |
| oracle_gold | 21/72 | 29.2% (19.4–40.3) | 4.07 | 0.312 | 21 |
| blind_penalty | 22/72 | 30.6% (20.8–41.7) | 8.28 | 0.250 | 19 |
| blind_contains | 25/72 | 34.7% (23.6–45.8) | 7.81 | 0.250 | 22 |
| blind_random | 22/72 | 30.6% (19.4–41.7) | 7.86 | 1.156 | 17 |
| ladder | 11/72 | 15.3% (6.9–23.6) | 2.81 | 0.500 | 11 |

Witnesses (picky): found for 28/72; mean size 2.107142857142857; precision vs gold 0.7255952380952381; recall 0.6428571428571429; picky-stage agreement when found 0.6785714285714286 (majority baseline 0.528).

## `reserve_hotpot_4omini_v3`

- Purpose: T6 confirmatory run on untouched reserve questions (EVALUATION_PLAN Addendum C)
- Created (UTC): 2026-12-07T12:50:12+00:00; split **reserve** of `hotpot`, first 600 questions from offset 0; budget 10 generator calls
- Generator: `openrouter:openai/gpt-4o-mini` (identity `openai/gpt-4o-mini`); base configuration: alpha=0.5, k=20, rerank=on, m=4
- Code hash `7e49c66e6c268292`; corpus hash `eedb812fe7e24254`
- Files: `results/reserve_hotpot_4omini_v3/manifest.json` (sha256 `bddd6b51fe5177f1`), `trials.jsonl` (sha256 `47a40419826cf381`, 2364 records), `attempts.jsonl`, `results/summary_reserve_hotpot_4omini_v3.json`
- Commands: `python -m rag_audit.whynot.experiment run --namespace reserve_hotpot_4omini_v3`; `python -m rag_audit.whynot.report --namespace reserve_hotpot_4omini_v3`
- Note: T6, CONFIRMATORY run added after the primary held-out runs and pre-specified in the evaluation plan, Addendum C (frozen 12:50:12 UTC before the first T6 question): the first 600 questions of the reserve split (never used for any run, pilot, example or demo before), same frozen engine code (hash 7e49c66e...), GPT-4o-mini, default base configuration; 252 failures, all methods complete. Includes the pre-specified fair-space control (witness-free searches over the fine space of 6,089 configurations): fairspace.jsonl, summary_fairspace_reserve_hotpot_4omini_v3.json. Outcome: C-H1, C-H1f, C-H2, C-H3 confirmed; C-H4f REVERSED (Picky's verified refinements have a higher penalty than those of the fine-space answer-string search).
- Outcome: baseline correct 348/600; failing 252 (complete for all methods: 252); attempt errors 2; invalid-JSON baseline outputs 0; gold-evidence stage of failing: {'select': 96, 'retrieve': 76, 'generate': 80}

| Method | Repaired | Rate (95% CI) | Mean calls | Median penalty | Grounded repairs |
|---|---|---|---|---|---|
| picky | 70/252 | 27.8% (22.2–33.3) | 4.86 | 0.359 | 63 |
| picky_fb | 77/252 | 30.6% (25.0–36.5) | 7.94 | 0.375 | 69 |
| picky_noprobe | 76/252 | 30.2% (24.6–36.1) | 3.63 | 0.375 | 66 |
| oracle_gold | 81/252 | 32.1% (26.6–38.1) | 2.94 | 0.352 | 81 |
| blind_penalty | 68/252 | 27.0% (21.8–32.5) | 8.80 | 0.375 | 53 |
| blind_contains | 85/252 | 33.7% (28.2–39.7) | 7.49 | 0.375 | 76 |
| blind_random | 77/252 | 30.6% (25.0–36.1) | 7.89 | 1.375 | 61 |
| ladder | 43/252 | 17.1% (12.3–21.8) | 2.91 | 0.500 | 37 |

Witnesses (picky): found for 125/252; mean size 1.184; precision vs gold 0.9173333333333333; recall 0.52; picky-stage agreement when found 0.928 (majority baseline 0.381).
- Controls (Addendum E of the evaluation plan): `results/reserve_hotpot_4omini_v3/controls.jsonl` (sha256 `b4c1b590756285fb`, 252 records, 0 error records), `judge.jsonl` (sha256 `1e5e0f1e8d471571`, 252 records), `results/summary_controls_reserve_hotpot_4omini_v3.json`. Commands: `python -m rag_audit.controls run --namespace reserve_hotpot_4omini_v3 --workers 1 --min-headroom 0.13`; `python -m rag_audit.controls judge --namespace reserve_hotpot_4omini_v3`; `python -m rag_audit.controls summary --namespace reserve_hotpot_4omini_v3`
  - Controls outcome: 252 of 252 failures with a control record (0 without); 1281 generator calls, 0.088 USD; H5 supported: False; H6 supported: True; H7 supported: True; H8a: True, H8b (not worse than Random by 5 points): False, H8c: True

## `reserve2_hotpot_4omini_v3`

- Purpose: T7 second confirmatory run on untouched reserve questions 600-1199 (EVALUATION_PLAN Addendum E)
- Created (UTC): 2026-12-07T22:00:28+00:00; split **reserve** of `hotpot`, first 600 questions from offset 600; budget 10 generator calls
- Generator: `openrouter:openai/gpt-4o-mini` (identity `openai/gpt-4o-mini`); base configuration: alpha=0.5, k=20, rerank=on, m=4
- Code hash `7e49c66e6c268292`; corpus hash `eedb812fe7e24254`
- Files: `results/reserve2_hotpot_4omini_v3/manifest.json` (sha256 `de1a89b66d8a14f0`), `trials.jsonl` (sha256 `91ac1f7a62229136`, 687 records), `attempts.jsonl`
- Commands: `python -m rag_audit.whynot.experiment run --namespace reserve2_hotpot_4omini_v3`; `python -m rag_audit.whynot.report --namespace reserve2_hotpot_4omini_v3`
- Note: T7 of Addendum E part 1 (planned: 600 further untouched HotpotQA questions, same pipeline). ABORTED at 188 of 600 questions on 2026-12-07: a judge model with a 262k-token context was run concurrently, its failed calls kept worst-case reservations in the budget ledger, and the budget guard then refused the calls of this run (51 attempt errors are guard refusals). Declared not analysed in the evaluation plan (Addendum E.0; see docs/EVALUATION.md), before any of its outcomes were inspected; no summary was computed and no number of this namespace is used anywhere. Raw records are kept as they are.

## All summary files

- `results/summary_controls_dev_hotpot_4omini_v3.json`
- `results/summary_controls_reserve_hotpot_4omini_v3.json`
- `results/summary_controls_test_hotpot_4omini_v3.json`
- `results/summary_determinism_test_hotpot_4omini_v3.json`
- `results/summary_determinism_test_hotpot_mistral_v3.json`
- `results/summary_dev_hotpot_4omini_v1.json`
- `results/summary_dev_hotpot_4omini_v2b.json`
- `results/summary_dev_hotpot_4omini_v3.json`
- `results/summary_dev_squad_4omini_v0.json`
- `results/summary_dev_squad_4omini_v1.json`
- `results/summary_enumeration_dev_hotpot_4omini_v3.json`
- `results/summary_enumeration_test_hotpot_4omini_v3.json`
- `results/summary_fairspace_dev_hotpot_4omini_v3.json`
- `results/summary_fairspace_reserve_hotpot_4omini_v3.json`
- `results/summary_fairspace_test_hotpot_4omini_v3.json`
- `results/summary_reserve_hotpot_4omini_v3.json`
- `results/summary_sideeffects_test_hotpot_4omini_v3.json`
- `results/summary_test_hotpot_4omini_sparse_v3.json`
- `results/summary_test_hotpot_4omini_v3.json`
- `results/summary_test_hotpot_mistral_v3.json`
- `results/summary_test_hotpot_qwen7b_v3.json`
- `results/summary_test_squad_4omini_v3.json`
