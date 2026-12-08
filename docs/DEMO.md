# The demonstration

The demonstration is a Streamlit application (`app.py`). This page describes how to run it, what
each part of the screen shows, and the prepared scenarios that can be replayed without a generator.

## Running it

```bash
python scripts/prepare_demo.py --check     # once: installs demo_pack/, verifies every scenario
bash scripts/demo.sh                       # http://127.0.0.1:8501   (or: python -m streamlit run app.py)
```

`scripts/demo.sh` binds to 127.0.0.1. Export `DEMO_HOST` and `DEMO_PORT` to change that; the
application has no authentication, so do not expose it on an untrusted network.

Without a generator the application is in **cache-only mode** (yellow banner): the generator calls
recorded in `state/llm_cache.sqlite` are replayed, and a step that needs a call that was never
recorded shows an error instead of a result. Captions such as "0 fresh generator call(s), 2 replayed
from the call cache" appear under every result. Times shown next to replayed calls are not model
latencies.

## The screen

1. **Sidebar: pipeline under inspection.** Corpus, generator, the configuration
   `retrieve(alpha, k) → rerank → select(m) → generate`, the penalty weights of a refinement, the
   generator-call budget per why-not question (default 10), and a switch that turns the call cache
   off. The prepared scenarios are recorded for the default settings: `alpha = 0.5`, `k = 20`,
   reranker on, `m = 4`, budget 10, default penalty weights, generator `openrouter:openai/gpt-4o-mini`.
2. **Question.** Choose a prepared example or type your own question, and the answer you expected.
   **① Run pipeline** shows the answer, the context handed to the generator and the stage outputs.
3. **② Why not "…"?** runs the explanation:
   - *Witnesses*: passages from which this generator derives the expected answer, and how they were
     found (speculative replay, sufficiency probes; no relevance labels).
   - *Picky operator and lineage*: the rank of each witness after retrieval and after reranking, and
     the operator that removed it.
   - *Why-not sweep*: the rank of each witness for every retrieval weight `alpha`, computed exactly
     without a generator call; the dashed line is the top-k cut, the grey line the current weight,
     the red line the verified refinement.
   - *Refinement*: the evidence-reaching configurations ordered by penalty, and the cheapest one
     that was verified by replaying the generator.
   - If no witness is found: the probes, the verdict and a triage of the probe answers.
   Optionally you can name a document (passage title) instead of relying on discovery; this
   document-level variant is not part of the recorded scenarios.
4. **④ Run controls.** Six replays: witness alone, no passage, unrelated passages, closed book,
   repaired context without the witness, repaired context without a placebo passage.
5. **④ Side effects.** Replays the first N other questions of the development split under the
   refined configuration and reports which answers break or are fixed.
6. **Compare: witness-free search.** Penalty-ordered blind search and the answer-string heuristic
   with the same call budget, over the fine configuration space (6,089 configurations) or the
   evaluation grid (319).
7. **Manual what-if.** Edit the context and replay only the generator.
8. **Export explanation (JSON)** downloads everything shown for the current question.

## Prepared scenarios

The examples in `demo/examples.json` were selected by hand from the **development split**, after the
development runs, to illustrate the explanation types. They are not evidence for any claim; the
evidence is the held-out evaluation ([EVALUATION.md](EVALUATION.md)).

| # | Corpus | Question | Expected | Pipeline answer | Picky operator | Witnesses | Verified refinement |
|---|---|---|---|---|---|---|---|
| 1 | hotpot | What Irish county are the band that had a concert tour called the In Blue Tour? | County Louth | unknown | retrieve | The Corrs | alpha 0.5->0.871, k 20->5 |
| 2 | hotpot | Maria Curcio taught a classical pianist who is of what South American lineage? | Argentine | unknown | select | Martha Argerich | m 4->5 |
| 3 | hotpot | The composer of the album "Nightbook" received his training at what school? | Conservatorio Verdi | unknown | select | Ludovico Einaudi | alpha 0.5->0.554, k 20->7 |
| 4 | hotpot | Edward Marszewski is the editor-in-chief of Lumpen, who is the editor-in-chief of Saveur? | Colman Andrews | James Oseland | generate | Lumpen (magazine), Saveur | k 20->2, m 4->2 |
| 5 | hotpot | "The Chance of a Lunchtime" is an episode of a BBC sitcom writtem by who? | John Sullivan | unknown | select | The Chance of a Lunchtime, Only Fools and Horses | alpha 0.5->0.65, k 20->5 |
| 6 | hotpot | What is the age range of the league for which the Bobby Smith Trophy is awarded? | 16–21 | unknown | retrieve | Ontario Hockey League | alpha 0.5->0.708, m 4->9 |
| 7 | hotpot | What languages did the son of Sacagawea speak? | French and English | unknown | no-witness | – | – |
| 8 | squad | How much does the services sector contribute to GDP? | 61% | 62% | generate | Kenya | m 4->2 |

What can be replayed without a generator, at the default settings:

| # | Run pipeline, why-not | Controls | Side effects | Witness-free search | Manual what-if, one passage removed (recorded edits) |
|---|---|---|---|---|---|
| 1 | yes | yes | yes (up to 15 questions) | fine, grid | remove *Black & Blue Tour* → unknown; remove *Up All Night Tour* → unknown |
| 2 | yes | yes | yes (up to 15 questions) | fine, grid | remove *Maria Grinberg* → Martha Argerich |
| 3 | yes | yes | no | fine, grid | remove *Elaine Bearer* → unknown |
| 4 | yes | yes | yes (up to 15 questions) | fine, grid | remove *James Oseland* → Colman Andrews; remove *Colman Andrews* → James Oseland; remove *Saveur* → James Oseland |
| 5 | yes | yes | no | fine, grid | remove *I Done It My Way* → unknown; remove *A Losing Streak* → unknown |
| 6 | yes | yes | no | fine, grid | remove *Chris Clifford* → unknown; remove *James P. McCaffrey Trophy* → unknown |
| 7 | yes | – | – | fine, grid | remove *Semitic languages* → unknown |
| 8 | yes | no | no | grid | remove *Kenya* → 62% |

"Recorded edits" are the single-passage removals whose generator call exists in the call cache; any
other edit of the context, any change of the sidebar, and any question of your own needs a
generator. The exact recorded outcomes of every step are in `demo_pack/expected.json`;
`python scripts/check_demo.py` replays all of them through the engine and compares.

### A five-minute walk-through

1. **Scenario 1 (retrieval failure).** Run the pipeline: the answer is "unknown". Ask *why not
   County Louth?* Picky finds the witness *The Corrs*, shows that it has rank 23 after retrieval
   (cut at 20), so `retrieve` is the picky operator, draws the sweep, lists 15 evidence-reaching
   configurations and verifies `alpha 0.5→0.871, k 20→5` with its first generator call. Run the
   controls: witness alone gives "County Louth"; no passage and unrelated passages give "unknown";
   closed-book the model says "Donegal"; without the witness the repaired context gives "unknown",
   without a placebo passage it still gives "County Louth". Run the witness-free search: the
   answer-string heuristic also repairs this question with one call and a slightly smaller penalty.
2. **Scenario 2 (selection failure).** The witness is retrieved, the reranker puts it fifth and the
   context holds four. `m 4→5` repairs the question. Replay the regression suite: it breaks one of
   fifteen other questions.
3. **Scenario 4 (generation failure).** Both witnesses are in the context, the generator follows a
   competing passage. In the manual what-if, remove *James Oseland* and replay: the answer becomes
   "Colman Andrews".
4. **Scenario 7 (no witness).** Picky stops after four probes and proposes no change; the triage
   reports unstable answers. Two probes list the expected languages among others, which strict
   answer matching rejects.

## With a generator

Configure a generator ([INSTALL.md](INSTALL.md)), restart the application and select it in the
sidebar. Prepared examples are still replayed from the cache unless you switch the cache off. For
your own questions the embedding model must be reachable (Ollama, `nomic-embed-text`); on the
HotpotQA corpus the full dense index must be installed ([REPRODUCE.md](REPRODUCE.md)), on the SQuAD
corpus it is part of the demonstration pack. Each why-not question spends at most the budget set in
the sidebar; controls add up to six calls, the regression suite up to two calls per replayed
question, each witness-free search up to the budget.
