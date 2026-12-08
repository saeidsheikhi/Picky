"""The prepared demonstration scenarios, replayed through the engine without a browser.

``run_example`` performs, for one example of ``demo/examples.json``, the same engine calls as the
buttons of ``app.py`` (run pipeline, why-not, controls, regression suite, witness-free search,
manual what-if with one passage removed) and returns a JSON-serialisable record of the outcomes.
It is used to export the demonstration pack (``scripts/build_demo_pack.py``) and to check an
installed pack (``scripts/check_demo.py``, ``tests/test_demo_pack.py``): the record computed on
another machine must equal ``demo_pack/expected.json``.

A step whose generator calls are not all in the call cache is recorded as ``{"available": False}``
when the generator is cache-only; nothing is invented.
"""
import html
import json

from . import grounding
from .config import path
from .whynot import engine
from .whynot import followup as fair
from .whynot.corpus import load_questions
from .whynot.llm import Meter
from .whynot.pipeline import Config, Pipeline
from .whynot.textutil import answer_match

GENERATOR = "openrouter:openai/gpt-4o-mini"
BUDGET = 10
SUITE_DEFAULT, SUITE_MAX = 15, 40


def examples(ds):
    ex = json.loads(path("demo/examples.json").read_text()).get(ds, [])
    qs = {q["id"]: q for q in load_questions(ds, "dev")}
    return [{**qs[e["id"]], "note": e.get("note", "")} for e in ex if e["id"] in qs]


def _missing(e):
    return "cache-only mode" in str(e)


def run_example(ix, llm, ds, ex, base=None, budget=BUDGET, weights=None):
    base = base or Config()
    W = dict(weights or engine.PENALTY)
    question, expected = ex["question"].strip(), ex["answers"][0].strip()
    title = lambda pid: html.unescape(ix.passage(pid)["title"])
    P = Pipeline(ix, llm)
    out = {"corpus": ds, "id": ex["id"], "question": question, "expected": expected, "generator": llm.spec, "base": base.as_dict()}

    # 1. run pipeline
    tr = P.run(question, base)
    out["pipeline"] = {"answer": tr["answer"], "is_expected": bool(answer_match(tr["answer"], [expected])), "context": [title(p) for p in tr["context"]]}

    # 2. why not
    meter = Meter()
    try:
        res = engine.explain(P, question, [expected], base, meter, budget=budget, witnesses=None, weights=W)
    except Exception as e:
        if not _missing(e):
            raise
        out["why_not"] = {"available": False}
        return out
    rep = res["repair"]
    out["why_not"] = {
        "witnesses": [title(w) for w in res["witnesses"]], "picky_operator": res["picky"]["stage"], "detail": res["picky"]["detail"],
        "generator_calls": meter.calls, "repaired_at_call": res.get("repair_at_call"),
        "lineage": [{"witness": html.unescape(r["title"]), "retrieve_rank": r["retrieve_rank"], "in_topk": bool(r["in_topk"]),
                     "rerank_rank": r["rerank_rank"], "in_context": bool(r["in_context"])} for r in res["lineage"]],
        "evidence_reaching_configurations": len(res["refinements"]),
        "refinement": None if rep is None else {"change": rep.delta(base), "penalty": round(rep.penalty, 3), "answer": rep.answer},
        "probes": [{"step": p["step"], "passages": [title(x) for x in p["set"]], "answer": p["answer"], "ok": bool(p["ok"])} for p in res["probes"]]}
    if not res["witnesses"]:
        tri = grounding.triage([p for p in res["probes"] if p.get("step") == "grow" and p.get("round", 1) == 1])
        out["triage"] = {"class": tri["class"], "answer": tri["answer"], "probes": tri["probes"]}

    # 3. controls
    if res["witnesses"]:
        try:
            cm = Meter()
            g = P.generate(question, list(res["witnesses"]), cm, "control")
            cert = grounding.certificate(P, question, [expected], res["witnesses"], list(rep.context) if rep is not None else None, m=base.m, meter=cm)
            c, at = cert["controls"], cert.get("attribution") or {}
            out["controls"] = {"available": True, "generator_calls": cm.calls,
                               "witness_alone": g["answer"], "no_passage": c["empty"]["answer"], "unrelated_passages": c["irrelevant"]["answer"],
                               "closed_book": c["closed_book"]["answer"],
                               "repaired_context_without_witness": at.get("without_w", {}).get("answer"),
                               "repaired_context_without_placebo": at.get("placebo", {}).get("answer"),
                               "context_grounded": bool(answer_match(g["answer"], [expected]) and not c["empty"]["ok"] and not c["irrelevant"]["ok"]),
                               "witness_is_counterfactual_cause": at.get("attributed")}
        except Exception as e:
            if not _missing(e):
                raise
            out["controls"] = {"available": False}

    # 4. side effects of the refinement on other questions of the development split
    if rep is not None:
        rows = []
        for q in [q for q in load_questions(ds, "dev") if q["question"] != question][:SUITE_MAX]:
            try:
                Pq = Pipeline(ix, llm)
                before = Pq.run(q["question"], base)
                ctx = Pq.stages(q["question"], rep.cfg)[2]
                after = before if ctx == before["context"] else Pq.generate(q["question"], ctx)
            except Exception as e:
                if not _missing(e):
                    raise
                break
            rows.append({"ok_before": bool(answer_match(before["answer"], q["answers"])), "ok_after": bool(answer_match(after["answer"], q["answers"])),
                         "changed": ctx != before["context"]})
        n_max = len(rows) // 5 * 5
        side = {"available": n_max >= 5, "largest_suite_in_cache": n_max}
        if n_max >= 5:
            n = min(SUITE_DEFAULT, n_max)
            side.update({"suite": n, "contexts_changed": sum(r["changed"] for r in rows[:n]),
                         "broken": sum(r["ok_before"] and not r["ok_after"] for r in rows[:n]),
                         "additionally_fixed": sum(r["ok_after"] and not r["ok_before"] for r in rows[:n])})
        out["side_effects"] = side

    # 5. witness-free searches with the same call budget
    out["witness_free_search"] = {}
    for space in ("fine", "grid"):
        try:
            cfgs = sorted(fair.fine_space(base) if space == "fine" else engine.grid(base), key=lambda c: (engine.penalty(base, c, W), c.m, c.k, c.alpha, not c.rerank))
            memo, rec = fair._Memo(P), {"available": True}
            for order, name in (("penalty", "blind"), ("contains", "answer_string")):
                bm = Meter()
                o = engine.blind_search(memo, question, [expected], base, bm, budget, order=order, weights=W, configs=list(cfgs))
                r = o["repair"]
                rec[name] = {"generator_calls": bm.calls, "repair": None if r is None else {"change": r.delta(base), "penalty": round(r.penalty, 3)}}
        except Exception as e:
            if not _missing(e):
                raise
            rec = {"available": False}
        out["witness_free_search"][space] = rec

    # 6. manual what-if: the context with one passage removed
    what_if = []
    for pid in tr["context"]:
        try:
            g = P.generate(question, [p for p in tr["context"] if p != pid])
            what_if.append({"removed": title(pid), "answer": g["answer"], "is_expected": bool(answer_match(g["answer"], [expected]))})
        except Exception as e:
            if not _missing(e):
                raise
    out["what_if_one_passage_removed"] = what_if
    return out


def _diff(a, b, where=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += _diff(a.get(k), b.get(k), f"{where}.{k}" if where else k)
        return out
    return [] if a == b else [f"{where}: expected {json.dumps(a, ensure_ascii=False)[:120]}, got {json.dumps(b, ensure_ascii=False)[:120]}"]


def check_pack(verbose=False):
    """Replay every scenario of demo_pack/expected.json with a cache-only generator; return the list of differences."""
    from .demo_index import available, get_index
    from .demo_llm import CacheOnlyLLM
    expected = {(e["corpus"], e["id"]): e for e in json.loads(path("demo_pack/expected.json").read_text())}
    llm, problems, seen = CacheOnlyLLM(GENERATOR, "check"), [], set()
    for ds in sorted({c for c, _ in expected}):
        if not available(ds):
            problems.append(f"{ds}: corpus not prepared; run python scripts/prepare_demo.py")
            continue
        ix = get_index(ds)
        for ex in examples(ds):
            if (ds, ex["id"]) not in expected:
                problems.append(f"{ds} {ex['id']}: listed in demo/examples.json but not recorded in the pack")
                continue
            seen.add((ds, ex["id"]))
            try:
                got = json.loads(json.dumps(run_example(ix, llm, ds, ex)))
            except Exception as e:
                problems.append(f"{ds} {ex['id']}: {type(e).__name__}: {str(e)[:160]}")
                continue
            d = _diff(expected[(ds, ex["id"])], got)
            problems += [f"{ds} {ex['id']}: {x}" for x in d]
            if verbose:
                w = got["why_not"]
                print(f"{'ok  ' if not d else 'DIFF'} {ds:6s} {ex['id']}  answer {got['pipeline']['answer']!r} (expected {got['expected']!r})  "
                      f"picky operator: {w.get('picky_operator')}  refinement: {(w.get('refinement') or {}).get('change')}", flush=True)
    problems += [f"{ds} {i}: recorded in the pack but missing from demo/examples.json" for ds, i in sorted(set(expected) - seen) if available(ds)]
    return problems
