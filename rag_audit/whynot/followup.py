"""Secondary analyses on a finished namespace (both append-only and resumable).

    python -m rag_audit.whynot.followup determinism --namespace NS --n 200
        Re-issues a seeded random sample of the namespace's generator calls WITHOUT the cache and
        reports how often the parsed answer is identical (decoding is temperature 0 with a fixed seed).

    python -m rag_audit.whynot.followup sideeffects --namespace NS --suite 30 --max-repairs 40 [--workers 4]
        Applies each verified repair configuration (found for ONE failing query) to a fixed
        regression suite of other queries that the base configuration answers correctly, and counts
        how many of them break. Relates the refinement penalty to its side effects.

    python -m rag_audit.whynot.followup fairspace --namespace NS [--workers 6]
        Fair-space control (evaluation plan, Addendum C; docs/EVALUATION.md). Re-runs the two witness-free
        searches on every failing query of the namespace over the FINE configuration space FINE
        (a superset of the evaluation grid that contains every context size, small retrieval depths
        and retrieval weights in steps of 0.05), with the frozen engine.blind_search, the same call
        budget and the same call accounting. Writes results/NS/fairspace.jsonl (resumable, errors
        in fairspace_attempts.jsonl) and results/summary_fairspace_NS.json.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import random
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..config import path
from .corpus import load_questions
from .index import get_index
from .llm import LLM, parse_answer
from .pipeline import Config, Pipeline
from . import engine
from .llm import Meter
from .report import boot_ci, holm, load, mcnemar_exact
from .textutil import answer_match, norm


SIDE_METHODS = ("picky", "blind_contains", "blind_penalty")


def determinism(a):
    man, trials, _ = load(a.namespace)
    llm = LLM(man["model"]["spec"])
    db = sqlite3.connect(path("state/llm_cache.sqlite"), timeout=60)
    rows = sorted(db.execute("SELECT key, request, response FROM calls WHERE spec=? AND identity=?", (man["model"]["spec"], man["model"]["identity"])).fetchall())
    random.Random(2027).shuffle(rows)
    out_f = path(f"results/{a.namespace}/determinism.jsonl")
    done = {json.loads(l)["key"] for l in out_f.read_text().splitlines()} if out_f.exists() else set()
    for key, req, resp in rows[:a.n]:
        if key in done:
            continue
        req, old = json.loads(req), json.loads(resp)
        try:
            new = llm._call(req["messages"], req["max_tokens"], req["json"], key)
            rec = {"key": key, "same_text": new["text"] == old["text"], "same_answer": norm(parse_answer(new["text"])[0]) == norm(parse_answer(old["text"])[0]),
                   "old": parse_answer(old["text"])[0][:80], "new": parse_answer(new["text"])[0][:80], "status": "ok"}
        except Exception as e:
            rec = {"key": key, "status": "error", "error": f"{type(e).__name__}: {str(e)[:200]}"}
        with out_f.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    recs = [json.loads(l) for l in out_f.read_text().splitlines()]
    ok = [r for r in recs if r["status"] == "ok"]
    summ = {"namespace": a.namespace, "model": man["model"], "sampled": len(recs), "errors": len(recs) - len(ok),
            "same_answer_rate": float(np.mean([r["same_answer"] for r in ok])) if ok else None, "same_text_rate": float(np.mean([r["same_text"] for r in ok])) if ok else None,
            "note": "fresh re-issue (cache bypassed) of a seeded random sample of all cached generator calls of this model identity"}
    path(f"results/summary_determinism_{a.namespace}.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2))


def sideeffects(a):
    man, trials, _ = load(a.namespace)
    llm = LLM(man["model"]["spec"])
    ix = get_index(man["dataset"])
    base = Config(**man["base_config"])
    qs = {q["id"]: q for q in load_questions(man["dataset"], man["split"])}
    correct = [c for c in man["question_ids"] if c in trials and trials[c].get("baseline", {}).get("correct")]
    suite = correct[:a.suite]
    out_f = path(f"results/{a.namespace}/sideeffects.jsonl")
    done = {(r["case"], r["method"]) for r in map(json.loads, out_f.read_text().splitlines())} if out_f.exists() else set()
    jobs = []
    for method in SIDE_METHODS:
        reps = [(c, trials[c][method]["repair"]) for c in man["question_ids"] if c in trials and trials[c].get(method, {}).get("repaired")][:a.max_repairs]
        jobs += [(c, method, r) for c, r in reps if (c, method) not in done]

    def work(job):
        case, method, rep = job
        P = Pipeline(ix, llm)
        cfg = Config(**rep["cfg"])
        broken, changed_ctx = 0, 0
        for sid in suite:
            q = qs[sid]
            ctx = P.stages(q["question"], cfg)[2]
            if ctx == trials[sid]["baseline"]["context"]:
                continue                      # identical context => identical cached generator call => still correct
            changed_ctx += 1
            g = P.generate(q["question"], ctx)
            broken += not answer_match(g["answer"], q["answers"])
        return {"case": case, "method": method, "cfg": rep["cfg"], "penalty": rep["penalty"], "delta": rep["delta"], "suite": len(suite),
                "contexts_changed": changed_ctx, "broken": broken}

    with ThreadPoolExecutor(a.workers) as ex:
        for rec in ex.map(work, jobs):
            with out_f.open("a") as f:
                f.write(json.dumps(rec) + "\n")
    recs = [json.loads(l) for l in out_f.read_text().splitlines()]
    rng = np.random.default_rng(2027)
    summ = {"namespace": a.namespace, "suite_size": len(suite), "suite_rule": f"first {a.suite} baseline-correct questions in manifest order", "methods": {}}
    for method in SIDE_METHODS:
        r = [x for x in recs if x["method"] == method]
        if r:
            br = np.array([x["broken"] for x in r], dtype=float)
            summ["methods"][method] = {"repairs_tested": len(r), "mean_broken": float(br.mean()), "mean_broken_ci95": boot_ci(br, rng), "share_with_no_regression": float((br == 0).mean()),
                                       "mean_broken_pct_of_suite": float(100 * br.mean() / len(suite)), "mean_penalty": float(np.mean([x["penalty"] for x in r]))}
    if len(recs) >= 5:
        from scipy.stats import spearmanr
        rho, p = spearmanr([x["penalty"] for x in recs], [x["broken"] for x in recs])
        summ["penalty_vs_broken_spearman"] = {"rho": float(rho), "p": float(p), "n": len(recs)}
        cut = float(np.median([x["penalty"] for x in recs]))
        lo, hi = [x["broken"] for x in recs if x["penalty"] <= cut], [x["broken"] for x in recs if x["penalty"] > cut]
        summ["median_split"] = {"penalty_cut": cut, "mean_broken_low_penalty": float(np.mean(lo)) if lo else None, "mean_broken_high_penalty": float(np.mean(hi)) if hi else None,
                                "n_low": len(lo), "n_high": len(hi)}
    path(f"results/summary_sideeffects_{a.namespace}.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2))


# --------------------------------------------------------------------------------------------
# Fair-space control: witness-free searches over a configuration space as fine as Picky's
# --------------------------------------------------------------------------------------------
FINE = {"alpha": tuple(round(i * 0.05, 2) for i in range(21)), "k": (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100),
        "m": tuple(range(1, 11)), "rerank": (True, False)}
FAIR_METHODS = {"blind_penalty_fine": "penalty", "blind_contains_fine": "contains"}


def fine_space(base):
    out = [Config(alpha=a, k=k, rerank=r, m=m) for a in FINE["alpha"] for k in FINE["k"] for r in FINE["rerank"] for m in FINE["m"] if m <= k]
    out = [c for c in out if c != base]
    out.sort(key=lambda c: (engine.penalty(base, c), c.m, c.k, c.alpha, not c.rerank))   # same order key as engine.blind_search
    return out


def on_grid(cfg):
    g = engine.GRID
    return cfg["alpha"] in g["alpha"] and cfg["k"] in g["k"] and cfg["m"] in g["m"]


class _Memo:
    """Pipeline proxy that memoises the deterministic stages (the fine space has thousands of configurations)."""

    def __init__(self, P):
        self.P, self.index, self._m = P, P.index, {}

    def stages(self, question, cfg):
        if cfg not in self._m:
            self._m[cfg] = self.P.stages(question, cfg)
        return self._m[cfg]

    def generate(self, *a, **k):
        return self.P.generate(*a, **k)


def fair_search(P, q, base, method, budget):
    meter, t = Meter(), time.perf_counter()
    res = engine.blind_search(_Memo(P), q["question"], q["answers"], base, meter, budget, order=FAIR_METHODS[method], configs=fine_space(base))
    rep = res["repair"]
    s = meter.summary()
    return {"tried": res["tried"], "repaired": rep is not None, "repair_at_call": meter.calls if rep is not None else None, "calls": s["calls"], "cost_usd": s["cost_usd"],
            "repair": None if rep is None else {"cfg": rep.cfg.as_dict(), "penalty": rep.penalty, "context": list(rep.context), "on_grid": on_grid(rep.cfg.as_dict())},
            "grounded": bool(rep is not None and set(q["gold_ids"]) <= set(rep.context)), "wall_s": time.perf_counter() - t}


def _code_sha():
    return hashlib.sha256(open(__file__, "rb").read()).hexdigest()


def fairspace(a):
    from .experiment import code_hash, stop_requested
    man, trials, _ = load(a.namespace)
    if man["code_sha256"] != code_hash():
        raise SystemExit("frozen engine code differs from the namespace manifest")
    d = path(f"results/{a.namespace}/x").parent
    mf = d / "fairspace_manifest.json"
    base, budget = Config(**man["base_config"]), man["budget_calls"]
    spec = {"namespace": a.namespace, "fine_space": {k: list(v) for k, v in FINE.items()}, "n_configurations": len(fine_space(base)), "methods": FAIR_METHODS,
            "budget_calls": budget, "engine_code_sha256": man["code_sha256"], "followup_sha256": _code_sha(), "model": man["model"]}
    if mf.exists():
        old = json.loads(mf.read_text())
        if {k: old[k] for k in spec} != json.loads(json.dumps(spec)):
            raise SystemExit("fair-space manifest differs (code or space changed): results of different definitions must not be mixed")
    else:
        mf.write_text(json.dumps({**spec, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}, indent=2) + "\n")
        os.chmod(mf, 0o444)
    lock = open(path(f"state/experiment_{a.namespace}_fairspace.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("another runner holds the lock")
    llm = LLM(man["model"]["spec"])
    if llm.identity != man["model"]["identity"]:
        raise SystemExit("model identity differs from the frozen manifest")
    ix = get_index(man["dataset"])
    qs = {q["id"]: q for q in load_questions(man["dataset"], man["split"])}
    fail = [c for c in man["question_ids"] if c in trials and not trials[c]["baseline"]["correct"]]
    out_f, att_f = d / "fairspace.jsonl", d / "fairspace_attempts.jsonl"
    done = {(r["case"], r["method"]) for r in map(json.loads, out_f.read_text().splitlines())} if out_f.exists() else set()
    att = {}
    if att_f.exists():
        for r in map(json.loads, att_f.read_text().splitlines()):
            att[(r["case"], r["method"])] = att.get((r["case"], r["method"]), 0) + 1
    wl, tls, state = threading.Lock(), threading.local(), {"n": 0, "errors": 0, "t0": time.time()}

    def emit(f, rec):
        with wl:
            with f.open("a") as h:
                h.write(json.dumps(rec, ensure_ascii=False) + "\n"); h.flush(); os.fsync(h.fileno())

    def work(c):
        if stop_requested():
            return
        P = getattr(tls, "P", None)
        if P is None:
            P = tls.P = Pipeline(ix, llm)
        for method in FAIR_METHODS:
            if (c, method) in done or att.get((c, method), 0) >= 2:
                continue
            try:
                emit(out_f, {"case": c, "method": method, **fair_search(P, qs[c], base, method, budget)})
                emit(att_f, {"case": c, "method": method, "status": "ok", "ts": time.time()})
            except Exception as e:   # recorded, never converted into a result
                emit(att_f, {"case": c, "method": method, "status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}", "ts": time.time()})
                with wl:
                    state["errors"] += 1
        with wl:
            state["n"] += 1
            if state["n"] % 10 == 0 or state["n"] == len(fail):
                print(json.dumps({"namespace": a.namespace, "fairspace_cases_done": state["n"], "of": len(fail), "errors": state["errors"], "elapsed_s": round(time.time() - state["t0"])}), flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, fail))
    fairspace_summary(a)


def fairspace_summary(a):
    man, trials, _ = load(a.namespace)
    d = path(f"results/{a.namespace}/x").parent
    recs = {}
    for r in map(json.loads, (d / "fairspace.jsonl").read_text().splitlines()):
        recs[(r["case"], r["method"])] = r
    fail = [c for c in man["question_ids"] if c in trials and not trials[c]["baseline"]["correct"]]
    complete = [c for c in fail if all((c, m) in recs for m in FAIR_METHODS) and all(m in trials[c] for m in ("picky", "blind_penalty", "blind_contains"))]
    B = man["budget_calls"]
    rng = np.random.default_rng(2027)

    def get(c, m):
        if m in FAIR_METHODS:
            return recs[(c, m)]
        if m == "picky_fb":
            return trials[c]["picky"]["fb"]
        return trials[c][m]

    def curve(c, m):       # repaired within budget b, b = 1..B
        r = get(c, m)
        at = r.get("repair_at_call") if r.get("repaired") else None
        return np.array([1.0 if at is not None and at <= b else 0.0 for b in range(1, B + 1)])

    methods = ["picky", "picky_fb", "picky_noprobe", "blind_penalty", "blind_contains", "blind_penalty_fine", "blind_contains_fine"]
    cur = {m: np.array([curve(c, m) for c in complete]) for m in methods}
    rep = {m: cur[m][:, -1] for m in methods}
    pen = {m: [get(c, m)["repair"]["penalty"] if get(c, m).get("repaired") else None for c in complete] for m in methods}
    out = {"namespace": a.namespace, "n_failures": len(fail), "n_complete": len(complete), "missing": len(fail) - len(complete), "budget_calls": B,
           "fine_space": {k: list(v) for k, v in FINE.items()}, "n_fine_configurations": len(fine_space(Config(**man["base_config"]))),
           "n_grid_configurations": len(engine.grid(Config(**man["base_config"]))), "methods": {}, "comparisons": {}}
    for m in methods:
        calls = [get(c, m).get("calls") for c in complete]
        p = [x for x in pen[m] if x is not None]
        out["methods"][m] = {"repaired": int(rep[m].sum()), "repair_rate": float(rep[m].mean()), "repair_rate_ci95": boot_ci(rep[m], rng), "at1": float(cur[m][:, 0].mean()),
                             "auc": float(cur[m].mean()), "mean_calls": float(np.mean(calls)), "median_penalty": float(np.median(p)) if p else None,
                             "mean_penalty": float(np.mean(p)) if p else None}
    pairs = [("picky", "blind_penalty_fine"), ("picky", "blind_contains_fine"), ("picky_fb", "blind_penalty_fine"), ("picky_fb", "blind_contains_fine"),
             ("picky", "blind_penalty"), ("picky", "blind_contains"), ("blind_contains_fine", "blind_contains"), ("blind_penalty_fine", "blind_penalty")]
    for x, y in pairs:
        dauc = cur[x].mean(axis=1) - cur[y].mean(axis=1)
        drep = rep[x] - rep[y]
        dcalls = np.array([get(c, x).get("calls") - get(c, y).get("calls") for c in complete], dtype=float)
        both = [i for i in range(len(complete)) if pen[x][i] is not None and pen[y][i] is not None]
        dpen = np.array([pen[x][i] - pen[y][i] for i in both])
        b_, c_ = int(((rep[x] == 1) & (rep[y] == 0)).sum()), int(((rep[x] == 0) & (rep[y] == 1)).sum())
        out["comparisons"][f"{x}_vs_{y}"] = {
            "delta_auc": float(dauc.mean()), "delta_auc_ci95": boot_ci(dauc, rng), "delta_repair_rate": float(drep.mean()), "delta_repair_rate_ci95": boot_ci(drep, rng),
            "delta_at1": float((cur[x][:, 0] - cur[y][:, 0]).mean()), "delta_at1_ci95": boot_ci(cur[x][:, 0] - cur[y][:, 0], rng),
            "delta_calls": float(dcalls.mean()), "delta_calls_ci95": boot_ci(dcalls, rng), "only_first": b_, "only_second": c_, "mcnemar_p": mcnemar_exact(b_, c_),
            "n_both_repaired": len(both), "delta_penalty_both": float(dpen.mean()) if len(both) else None, "delta_penalty_both_ci95": boot_ci(dpen, rng) if len(both) else [None, None],
            "first_lower": int((dpen < -1e-9).sum()), "equal": int((np.abs(dpen) <= 1e-9).sum()), "first_higher": int((dpen > 1e-9).sum())}
    for grp in (("picky_vs_blind_penalty_fine", "picky_vs_blind_contains_fine"), ("picky_fb_vs_blind_penalty_fine", "picky_fb_vs_blind_contains_fine")):
        for k, p in zip(grp, holm([out["comparisons"][k]["mcnemar_p"] for k in grp])):
            out["comparisons"][k]["mcnemar_p_holm"] = p
    # descriptive: how much of the grid-based penalty comparison (H4 as pre-specified) is a matter of grid resolution
    pr = [get(c, "picky")["repair"] for c in complete if get(c, "picky").get("repaired")]
    strat = {"picky_repairs": len(pr), "picky_repairs_on_grid": sum(on_grid(r["cfg"]) for r in pr), "h4_pairs": {}}
    for label, want in (("picky_repair_on_grid", True), ("picky_repair_off_grid", False)):
        lo = eq = hi = 0
        for c in complete:
            p_, a_ = get(c, "picky"), get(c, "blind_contains")
            if p_.get("repaired") and a_.get("repaired") and on_grid(p_["repair"]["cfg"]) == want:
                dp = p_["repair"]["penalty"] - a_["repair"]["penalty"]
                lo += dp < -1e-9; eq += abs(dp) <= 1e-9; hi += dp > 1e-9
        strat["h4_pairs"][label] = {"picky_lower": int(lo), "equal": int(eq), "picky_higher": int(hi)}
    cheaper = sum(1 for i, c in enumerate(complete) if pen["picky"][i] is not None and any(pen[m][i] is not None and pen[m][i] < pen["picky"][i] - 1e-9 for m in FAIR_METHODS))
    strat["picky_repairs_with_cheaper_fine_baseline_repair"] = cheaper
    strat["fine_repairs_on_grid"] = {m: {"repairs": int(rep[m].sum()), "on_grid": sum(1 for c in complete if get(c, m).get("repaired") and get(c, m)["repair"]["on_grid"])} for m in FAIR_METHODS}
    out["grid_resolution"] = strat
    path(f"results/summary_fairspace_{a.namespace}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"namespace": a.namespace, "n_complete": out["n_complete"], "missing": out["missing"],
                      "methods": {m: {k: round(v, 3) if isinstance(v, float) else v for k, v in out["methods"][m].items() if k in ("repaired", "at1", "auc", "mean_calls", "median_penalty")} for m in methods},
                      "picky_vs_fine": {k: {kk: out["comparisons"][k][kk] for kk in ("delta_auc", "delta_auc_ci95", "delta_repair_rate", "mcnemar_p", "n_both_repaired", "delta_penalty_both", "delta_penalty_both_ci95", "first_lower", "equal", "first_higher")}
                                        for k in ("picky_vs_blind_penalty_fine", "picky_vs_blind_contains_fine")}, "grid_resolution": strat}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("determinism"); d.add_argument("--namespace", required=True); d.add_argument("--n", type=int, default=200)
    s = sub.add_parser("sideeffects"); s.add_argument("--namespace", required=True); s.add_argument("--suite", type=int, default=40)
    s.add_argument("--max-repairs", type=int, default=40); s.add_argument("--workers", type=int, default=4)
    fs = sub.add_parser("fairspace"); fs.add_argument("--namespace", required=True); fs.add_argument("--workers", type=int, default=6)
    fss = sub.add_parser("fairspace-summary"); fss.add_argument("--namespace", required=True)
    a = ap.parse_args()
    {"determinism": determinism, "sideeffects": sideeffects, "fairspace": fairspace, "fairspace-summary": fairspace_summary}[a.cmd](a)
