"""Checkpointed why-not experiment runner.

    python -m rag_audit.whynot.experiment freeze --namespace NS --dataset hotpot --split test --n 400 --model ollama:qwen2.5:7b
    python -m rag_audit.whynot.experiment run    --namespace NS [--workers 2]

`freeze` writes an immutable manifest (exact question ids, base configuration, model identity,
budget, penalty weights, code/data hashes). `run` refuses to start if code, data or model identity
differ from the manifest, takes an exclusive lock, appends one JSON line per finished (case, method)
trial and one line per attempt (including errors), and skips finished trials on restart.

Gold evidence ids are used ONLY for evaluation fields (gold stage, witness overlap, grounded repair)
and for the explicitly labelled oracle method; no deployable method reads them.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import providers
from ..config import ROOT, env, path
from . import VERSION, engine
from .corpus import load_meta, load_questions
from .index import RERANKER, embed_model, get_index
from .llm import LLM, Meter
from .pipeline import Config, K_MAX, M_MAX, Pipeline, SYSTEM
from .textutil import answer_match, digest

METHODS = ("picky", "picky_noprobe", "oracle_gold", "blind_penalty", "blind_contains", "blind_random", "ladder")
_write = threading.Lock()


def code_hash():
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        if f.name not in ("report.py", "followup.py"):
            h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()


def stop_requested():
    if path("state/STOP").exists():
        return True
    d = env("WORK_STOP_UTC")
    return bool(d and datetime.datetime.now(datetime.timezone.utc) >= datetime.datetime.fromisoformat(d.replace("Z", "+00:00")))


def ser(r, base):
    return None if r is None else {"cfg": r.cfg.as_dict(), "penalty": r.penalty, "delta": r.delta(base), "context": list(r.context),
                                   "verified": r.verified, "answer": r.answer}


def gold_stage(P, q, base):
    rows = engine.lineage(P, q["question"], base, q["gold_ids"])
    return engine.picky(base, rows)["stage"], rows


def _cost(s):
    return {"calls": s["calls"], "by_purpose": s["by_purpose"], "prompt_tokens": s["prompt_tokens"], "completion_tokens": s["completion_tokens"],
            "compute_s": s["compute_s"], "cost_usd": s["cost_usd"]}


def run_method(P, q, base, method, budget):
    meter, t = Meter(), time.perf_counter()
    question, expected, gold = q["question"], q["answers"], set(q["gold_ids"])
    out = {"method": method}
    if method in ("picky", "picky_noprobe", "oracle_gold"):
        ex = engine.explain(P, question, expected, base, meter, budget=budget, witnesses=list(q["gold_ids"]) if method == "oracle_gold" else None,
                            verify_witnesses=method != "picky_noprobe", fallback="hyp+contains" if method == "picky" else False)
        rep = ex["repair"]
        w = set(ex["witnesses"])
        out.update({"witnesses": ex["witnesses"], "witness_gold": sorted(w & gold), "witness_precision": len(w & gold) / len(w) if w else None,
                    "witness_recall": len(w & gold) / len(gold), "picky": ex["picky"], "lineage": ex["lineage"], "n_feasible": ex["n_feasible"],
                    "probes": [{"n": len(p["set"]), "set": p["set"], "ok": p["ok"], "step": p["step"], "round": p.get("round"), "answer": p["answer"][:80]} for p in ex["probes"]],
                    "speculative": ex["speculative"], "alternatives": ex["alternatives"], "witness_minimal": ex["witness_minimal"],
                    "candidates": ex["candidates"], "timing": ex["timing"],
                    "tried": [ser(r, base) for r in ex["refinements"] if r.verified is not None],
                    "top_refinements": [ser(r, base) for r in ex["refinements"][:8]]})
        out.update({"repaired": rep is not None, "repair": ser(rep, base), "repair_at_call": ex["repair_at_call"], **_cost(ex["summary_guided"]),
                    "grounded": bool(rep is not None and gold <= set(rep.context))})
        if method == "picky":   # the same run also yields the "witness-guided, then witness-free fallback" variant
            rf = rep or ex.get("repair_fallback")
            out["fb"] = {"repaired": rf is not None, "repair": ser(rf, base), **_cost(meter.summary()), "grounded": bool(rf is not None and gold <= set(rf.context)),
                         "repair_at_call": ex["repair_at_call"] if rep is not None else ex.get("fallback_at_call"),
                         "via": None if rf is None else ("guided" if rep is not None else ex.get("fallback_via", "grid")), "hypothesis_tried": ex.get("hypothesis_tried", 0),
                         "fallback_tried": ex.get("fallback_tried", [])}
    else:
        res = engine.blind_search(P, question, expected, base, meter, budget, order={"blind_random": "random", "blind_contains": "contains"}.get(method, "penalty"),
                                  configs=engine.ladder(base) if method == "ladder" else None)
        rep = res["repair"]
        out.update({"tried": res["tried"], "repaired": rep is not None, "repair": ser(rep, base), "repair_at_call": meter.calls if rep is not None else None, **_cost(meter.summary()),
                    "grounded": bool(rep is not None and gold <= set(rep.context))})
    out["wall_s"] = time.perf_counter() - t
    return out


def freeze(a):
    mp = path(f"results/{a.namespace}/manifest.json")
    if mp.exists():
        sys.exit(f"manifest exists: {mp} (use a new namespace; manifests are immutable)")
    qs = [q for q in load_questions(a.dataset, a.split)][a.offset:a.offset + a.n]
    if len(qs) < a.n:
        sys.exit("not enough questions in this split")
    llm = LLM(a.model)
    base = Config(alpha=a.alpha, k=a.k, rerank=not a.no_rerank, m=a.m)
    meta = load_meta(a.dataset)
    man = {"namespace": a.namespace, "version": VERSION, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "dataset": a.dataset, "split": a.split, "offset": a.offset, "n_questions": len(qs), "question_ids": [q["id"] for q in qs],
           "question_ids_sha256": digest([q["id"] for q in qs]), "dataset_meta": meta, "model": {"spec": llm.spec, "identity": llm.identity},
           "embed_model": embed_model(), "reranker": RERANKER, "base_config": base.as_dict(), "budget_calls": a.budget, "methods": list(METHODS),
           "penalty_weights": engine.PENALTY, "grid": {k: list(v) for k, v in engine.GRID.items()}, "bounds": {"K_MAX": K_MAX, "M_MAX": M_MAX},
           "discovery": {"prefixes": list(engine.PREFIXES), "n_aug": engine.N_AUG, "n_lex": engine.N_LEX, "n_cand": engine.N_CAND, "order": engine.ORDER,
                         "speculative": engine.SPECULATIVE, "rounds": engine.ROUNDS, "max_verify_first": engine.MAX_VERIFY_FIRST, "fallback": "hyp+contains"},
           "generator_prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(), "seed": 2027, "code_sha256": code_hash(), "purpose": a.purpose}
    if llm.provider == "openrouter":
        man["model"]["pricing"] = llm.model.get("pricing")
    mp.write_text(json.dumps(man, indent=2) + "\n")
    os.chmod(mp, 0o444)
    print(json.dumps({k: man[k] for k in ("namespace", "dataset", "split", "n_questions", "model", "base_config", "budget_calls", "code_sha256")}, indent=2))


def run(a):
    d = path(f"results/{a.namespace}/x").parent
    man = json.loads((d / "manifest.json").read_text())
    if man["code_sha256"] != code_hash():
        sys.exit("code differs from the frozen manifest: use a new namespace")
    if load_meta(man["dataset"])["corpus_sha256"] != man["dataset_meta"]["corpus_sha256"]:
        sys.exit("corpus differs from the frozen manifest")
    lock = open(path(f"state/experiment_{a.namespace}.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("another runner holds the lock for this namespace")
    llm = LLM(man["model"]["spec"])
    if llm.identity != man["model"]["identity"]:
        sys.exit("model identity differs from the frozen manifest: use a new namespace")
    ix = get_index(man["dataset"])
    base, budget = Config(**man["base_config"]), man["budget_calls"]
    qs = {q["id"]: q for q in load_questions(man["dataset"], man["split"])}
    cases = [qs[i] for i in man["question_ids"]]
    tf, af = d / "trials.jsonl", d / "attempts.jsonl"
    done, attempts = set(), {}
    if tf.exists():
        for line in tf.read_text().splitlines():
            r = json.loads(line)
            done.add((r["case"], r["method"]))
    if af.exists():
        for line in af.read_text().splitlines():
            r = json.loads(line)
            attempts[(r["case"], r["method"])] = attempts.get((r["case"], r["method"]), 0) + 1
    total = len(cases)
    state = {"cases_done": 0, "failing": 0, "errors": 0, "t0": time.time()}
    tls = threading.local()

    def emit(f, rec):
        with _write:
            with f.open("a") as h:
                h.write(json.dumps(rec, ensure_ascii=False) + "\n"); h.flush(); os.fsync(h.fileno())

    def attempt(q, method, fn):
        key = (q["id"], method)
        if key in done:
            return None
        if attempts.get(key, 0) >= 2:
            return "skip"
        try:
            rec = {"case": q["id"], "method": method, **fn()}
            emit(tf, rec)
            emit(af, {"case": q["id"], "method": method, "status": "ok", "ts": time.time()})
            with _write:
                done.add(key)
            return rec
        except Exception as e:  # recorded, never converted into a result
            emit(af, {"case": q["id"], "method": method, "status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}", "ts": time.time()})
            with _write:
                attempts[key] = attempts.get(key, 0) + 1
                state["errors"] += 1
            return "error"

    def work(q):
        if stop_requested():
            return
        P = getattr(tls, "P", None)
        if P is None:
            P = tls.P = Pipeline(ix, llm)

        def baseline():
            tr = P.run(q["question"], base)
            stage, rows = gold_stage(P, q, base)
            return {"answer": tr["answer"], "correct": answer_match(tr["answer"], q["answers"]), "context": tr["context"], "valid_json": tr["valid_json"],
                    "gold_stage": stage, "gold_lineage": rows, "gold_in_context": set(q["gold_ids"]) <= set(tr["context"]),
                    "prompt_tokens": tr["prompt_tokens"], "compute_s": tr["compute_s"], "type": q.get("type"), "level": q.get("level")}
        b = attempt(q, "baseline", baseline)
        if b in ("error", "skip"):
            return
        if b is None:
            b = next(json.loads(l) for l in tf.read_text().splitlines() if json.loads(l)["case"] == q["id"] and json.loads(l)["method"] == "baseline")
        if not b["correct"]:
            with _write:
                state["failing"] += 1
            for mth in man["methods"]:
                if stop_requested():
                    return
                attempt(q, mth, lambda mth=mth: run_method(P, q, base, mth, budget))
        with _write:
            state["cases_done"] += 1
            n = state["cases_done"]
        if n % 5 == 0 or n == total:
            prog = {"namespace": a.namespace, "cases_done": n, "cases_planned": total, "failing": state["failing"], "errors": state["errors"],
                    "elapsed_s": round(time.time() - state["t0"]), "budget": providers.budget() if llm.provider == "openrouter" else None,
                    "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
            with _write:
                path(f"state/progress_{a.namespace}.json").write_text(json.dumps(prog, indent=2))
            print(json.dumps(prog), flush=True)

    # preload baseline lines index once for resume speed
    if a.workers > 1:
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(work, cases))
    else:
        for q in cases:
            work(q)
    print("stopped early (STOP file or work-stop boundary)" if stop_requested() else "run complete", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--namespace", required=True); f.add_argument("--dataset", choices=["hotpot", "squad"], required=True)
    f.add_argument("--split", choices=["dev", "test", "reserve"], required=True); f.add_argument("--n", type=int, required=True)
    f.add_argument("--offset", type=int, default=0); f.add_argument("--model", required=True); f.add_argument("--budget", type=int, default=10)
    f.add_argument("--alpha", type=float, default=0.5); f.add_argument("--k", type=int, default=20); f.add_argument("--m", type=int, default=4)
    f.add_argument("--no-rerank", action="store_true"); f.add_argument("--purpose", default="")
    r = sub.add_parser("run")
    r.add_argument("--namespace", required=True); r.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    assert all(c.isalnum() or c in "-_" for c in a.namespace)
    {"freeze": freeze, "run": run}[a.cmd](a)
