"""Wall time of the generator-free part of an explanation (no generator call is made).

    python scripts/bench_enumeration.py NAMESPACE [--max 200]

For every failing query of the namespace for which Picky found a witness set, measures
  sweep_s    exact weight sweep for the witness set (RankCurve construction + required depth over all breakpoints),
  lineage_s  witness lineage through the base configuration,
  propose_s  full refinement enumeration (sweep, candidate configurations, exact stage re-execution),
with the cross-encoder scores of the run available in the local score cache (as in an interactive
session after the first run of a question), and counts corpus size, breakpoints and refinements.
Writes results/summary_enumeration_NAMESPACE.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag_audit.whynot import engine  # noqa: E402
from rag_audit.whynot.corpus import load_questions  # noqa: E402
from rag_audit.whynot.engine import RankCurve, required_depth  # noqa: E402
from rag_audit.whynot.index import get_index  # noqa: E402
from rag_audit.whynot.pipeline import Config, Pipeline  # noqa: E402
from rag_audit.whynot.report import load  # noqa: E402


def pct(x):
    return {"n": len(x), "mean": float(np.mean(x)), "p50": float(np.percentile(x, 50)), "p90": float(np.percentile(x, 90)), "max": float(np.max(x))} if len(x) else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("namespace"); ap.add_argument("--max", type=int, default=200)
    a = ap.parse_args()
    man, trials, _ = load(a.namespace)
    ix = get_index(man["dataset"])
    P = Pipeline(ix, None)
    base = Config(**man["base_config"])
    qs = {q["id"]: q for q in load_questions(man["dataset"], man["split"])}
    cases = [c for c in man["question_ids"] if c in trials and trials[c].get("picky", {}).get("witnesses")][:a.max]
    sweep, lin, prop, nref, nbreak, comp = [], [], [], [], [], []
    for c in cases:
        q, w = qs[c]["question"], trials[c]["picky"]["witnesses"]
        t = time.perf_counter(); b, e = P.components(q); comp.append(time.perf_counter() - t)
        t = time.perf_counter()
        curves = [RankCurve(b, e, ix.pos[p]) for p in w]
        reps, need = required_depth(curves, base.alpha)
        sweep.append(time.perf_counter() - t)
        nbreak.append(int(sum(len(cv.breakpoints()) for cv in curves)))
        t = time.perf_counter(); engine.lineage(P, q, base, w); lin.append(time.perf_counter() - t)
        t = time.perf_counter(); refs = engine.propose(P, q, base, w); prop.append(time.perf_counter() - t)
        nref.append(len(refs))
    out = {"namespace": a.namespace, "corpus_passages": len(ix.ids), "queries": len(cases), "generator_calls": 0,
           "score_vectors_s": pct(comp), "sweep_s": pct(sweep), "lineage_s": pct(lin), "propose_s": pct(prop),
           "refinements": pct(nref), "breakpoints_per_query": pct(nbreak),
           "note": "single CPU thread; cross-encoder scores and query embeddings read from the local cache; score_vectors_s is therefore the cached-embedding path"}
    (ROOT / f"results/summary_enumeration_{a.namespace}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
