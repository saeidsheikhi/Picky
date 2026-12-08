"""Controls, attribution and judge experiments on the failures of a finished run (EVALUATION_PLAN Addendum E).

    python -m rag_audit.controls run     --namespace NS [--workers 4]     -> results/NS/controls.jsonl
    python -m rag_audit.controls judge   --namespace NS [--workers 4]     -> results/NS/judge.jsonl
    python -m rag_audit.controls summary --namespace NS                   -> results/summary_controls_NS.json

Reads `results/NS/trials.jsonl` (never writes it). One JSON line per failing case, appended as it
finishes; a rerun skips finished cases. All generator calls go through the budget-gated client and
the content-addressed call cache. The judge is a model of another family than the generator.
"""
import argparse
import fcntl
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import grounding, providers
from .config import path
from .whynot.corpus import load_questions
from .whynot.index import get_index
from .whynot.llm import LLM, Meter
from .whynot.pipeline import Pipeline
from .whynot.report import boot_ci
from .whynot.textutil import answer_match, norm

METHODS = ("picky", "blind_contains", "blind_random", "blind_penalty")
JUDGES = ("ollama:mistral-small3.1:latest", "openrouter:microsoft/phi-4")   # two families, neither the generator's
JUDGE_SYSTEM = ("You grade answers to factual questions. You are given a question, one or more reference answers, and a candidate answer. "
                "Decide whether the candidate answer is correct, that is, whether it denotes the same entity, value or yes/no decision as a "
                "reference answer for this question. Accept paraphrases, abbreviations, different name forms, added or missing articles and "
                "units, and a longer or shorter form that still identifies exactly the same answer. Reject a different entity or value, an "
                "answer that is less specific than the reference and thereby loses information the question asks for (a state when the "
                "reference names a county, a category when it names a member), an answer to a different question, a strictly incomplete "
                "list, and \"unknown\". Judge only equivalence to the reference, not what you believe to be true. "
                "Reply with one JSON object: {\"equivalent\": true} or {\"equivalent\": false}.")


def load(ns):
    man = json.loads(path(f"results/{ns}/manifest.json").read_text())
    trials = defaultdict(dict)
    for line in path(f"results/{ns}/trials.jsonl").read_text().splitlines():
        r = json.loads(line)
        trials[r["case"]][r["method"]] = r
    qs = {q["id"]: q for q in load_questions(man["dataset"], man["split"])}
    fails = [c for c in man["question_ids"] if c in trials and "picky" in trials[c]]
    return man, trials, qs, fails


def records(f):
    """Last record per case; an error record is superseded by a later successful one."""
    out = {}
    if f.exists():
        for l in f.read_text().splitlines():
            r = json.loads(l)
            if "error" not in r or r["case"] not in out:
                out[r["case"]] = r
    return out


def done(f):
    return {c for c, r in records(f).items() if "error" not in r}


def pool(a, work, jobs, out_f):
    lock = open(path(f"state/controls_{a.cmd}_{a.namespace}.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("another controls runner holds the lock for this namespace")
    n = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for rec in ex.map(work, jobs):
            if rec is None:
                continue
            with out_f.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            if n % 25 == 0:
                print(f"{n}/{len(jobs)}", flush=True)
    print("complete", n, "of", len(jobs), flush=True)


def run(a):
    man, trials, qs, fails = load(a.namespace)
    P = Pipeline(get_index(man["dataset"]), LLM(man["model"]["spec"]))
    out_f = path(f"results/{a.namespace}/controls.jsonl")
    jobs = [c for c in fails if c not in done(out_f)]
    m = man["base_config"]["m"]

    stopped = []

    def work(case):
        try:
            if stopped or (a.min_headroom and providers.budget()["cap_usd"] - providers.budget()["accounted_usd"] < a.min_headroom):
                stopped.append(case)
                return None                         # not attempted: the remote budget guard leaves too little headroom
            q, t = qs[case], trials[case]
            question, expected, w = q["question"], q["answers"], t["picky"]["witnesses"]
            meter = Meter()
            rec = {"case": case, "witnesses": w, "base_answer": t["baseline"]["answer"], "controls": grounding.controls(P, question, expected, m, meter, exclude=w)}
            if w:
                g = P.generate(question, w, meter, "control")
                rec["w_alone"] = {"answer": g["answer"], "ok": answer_match(g["answer"], expected)}
            else:
                rec["triage"] = grounding.triage([p for p in t["picky"]["probes"] if p.get("step") == "grow"])
            rec["repairs"] = {}
            for method in METHODS:
                rep = t.get(method, {}).get("repair")
                if not rep:
                    continue
                ctx = rep["context"]
                r = {"answer": rep["answer"], "penalty": rep["penalty"], "context_size": len(ctx)}
                if w:
                    r.update(grounding.attribution(P, question, expected, ctx, w, key=case + method, meter=meter))
                s = grounding.answer_string_passages(P, ctx, expected)
                r["answer_string_passages"] = len(s)
                if s:
                    g = P.generate(question, [p for p in ctx if p not in set(s)], meter, "control")
                    r["without_s"] = {"answer": g["answer"], "ok": answer_match(g["answer"], expected)}
                    r["s_equals_w"] = set(s) == set(w) & set(ctx) if w else False
                rec["repairs"][method] = r
            rec["calls"] = meter.calls
            rec["cost_usd"] = meter.summary()["cost_usd"]
            return rec
        except Exception as e:                      # explicit failure record; a rerun does not retry it silently
            return {"case": case, "error": f"{type(e).__name__}: {str(e)[:200]}"}

    pool(a, work, jobs, out_f)
    if stopped:
        print(f"stopped before {len(stopped)} cases: headroom under the budget guard below {a.min_headroom} USD; first not attempted: {stopped[0]}", flush=True)


def judge_calls(Js, question, refs, cand):
    """Decisions of all judges: a list of True / False / None (unparsed)."""
    return [judge_call(J, question, refs, cand) for J in Js]


def _quiet(f, *args):
    try:
        return f(*args)
    except Exception:
        return None


def all_true(v):
    return isinstance(v, list) and all(x is True for x in v)


def none_true(v):
    """A failure is judge-confirmed only if no judge accepts the answer (unparsed decisions exclude the case)."""
    return isinstance(v, list) and all(x is False for x in v)


def judge_call(J, question, refs, cand):
    if not norm(cand or "") or norm(cand) == "unknown":
        return False
    msg = [{"role": "system", "content": JUDGE_SYSTEM},
           {"role": "user", "content": f"Question: {question}\nReference answer(s): {json.dumps(refs, ensure_ascii=False)}\nCandidate answer: {cand}"}]
    text = J.chat(msg, max_tokens=24, purpose="judge")["text"]
    t = text.lower().replace(" ", "")
    if '"equivalent":true' in t:
        return True
    if '"equivalent":false' in t:
        return False
    return None


def judge(a):
    man, trials, qs, fails = load(a.namespace)
    J = [LLM(j) for j in JUDGES]
    out_f = path(f"results/{a.namespace}/judge.jsonl")
    jobs = [c for c in fails if c not in done(out_f)]

    def items(case):
        q, t = qs[case], trials[case]
        cands = [t["baseline"]["answer"]] + [t[m]["repair"]["answer"] for m in METHODS if t.get(m, {}).get("repair")]
        if not t["picky"]["witnesses"]:
            tr = grounding.triage([p for p in t["picky"]["probes"] if p.get("step") == "grow"])
            cands += [tr["answer"]] if tr["answer"] is not None else []
        return [(q["question"], q["answers"], c) for c in dict.fromkeys(cands)]

    for j in J:                                     # fill the call cache judge by judge; failures surface in `work`
        todo = [x for case in jobs for x in items(case)]
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(lambda x: _quiet(judge_call, j, *x), todo))
        print("judge pass done:", j.spec, len(todo), flush=True)

    def work(case):
        try:
            q, t = qs[case], trials[case]
            rec = {"case": case, "judges": list(JUDGES), "judge_identities": [j.identity for j in J], "base_answer": t["baseline"]["answer"], "base_equivalent": judge_calls(J, q["question"], q["answers"], t["baseline"]["answer"]), "repairs": {}}
            seen = {}
            for method in METHODS:
                rep = t.get(method, {}).get("repair")
                if rep:
                    if rep["answer"] not in seen:
                        seen[rep["answer"]] = judge_calls(J, q["question"], q["answers"], rep["answer"])
                    rec["repairs"][method] = {"answer": rep["answer"], "equivalent": seen[rep["answer"]]}
            if not t["picky"]["witnesses"]:
                tr = grounding.triage([p for p in t["picky"]["probes"] if p.get("step") == "grow"])
                rec["triage"] = tr
                if tr["answer"] is not None:
                    rec["triage_answer_equivalent"] = judge_calls(J, q["question"], q["answers"], tr["answer"])
            return rec
        except Exception as e:
            return {"case": case, "error": f"{type(e).__name__}: {str(e)[:200]}"}

    pool(a, work, jobs, out_f)


def rate(xs, rng):
    xs = [bool(x) for x in xs]
    return {"n": len(xs), "k": int(sum(xs)), "rate": float(np.mean(xs)) if xs else None, "ci95": boot_ci(np.array(xs, dtype=float), rng) if xs else [None, None]}


def diff_indep(x, y, rng, n_boot=10000):
    """Difference of two independent proportions with a percentile bootstrap CI."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not len(x) or not len(y):
        return {"diff": None, "ci95": [None, None], "n": [len(x), len(y)]}
    d = np.sort(x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1) - y[rng.integers(0, len(y), (n_boot, len(y)))].mean(1))
    return {"diff": float(x.mean() - y.mean()), "ci95": [float(d[int(0.025 * n_boot)]), float(d[int(0.975 * n_boot) - 1])], "n": [len(x), len(y)]}


def paired(d, rng):
    d = np.asarray(d, dtype=float)
    return {"n": len(d), "diff": float(d.mean()) if len(d) else None, "ci95": boot_ci(d, rng) if len(d) else [None, None]}


def summary(a):
    man, trials, qs, fails = load(a.namespace)
    rng = np.random.default_rng(2027)
    C = records(path(f"results/{a.namespace}/controls.jsonl"))
    Jd = records(path(f"results/{a.namespace}/judge.jsonl"))
    errs = [c for c in fails if c not in C or "error" in C[c]]
    ok = [c for c in fails if c in C and "error" not in C[c]]
    wit = [c for c in ok if C[c]["witnesses"]]
    now = [c for c in ok if not C[c]["witnesses"]]
    S = {"namespace": a.namespace, "failures": len(fails), "controls_done": len(ok), "controls_errors": len(errs), "witness_cases": len(wit), "no_witness_cases": len(now)}
    # ---- context-free controls
    for name, cases in (("witness", wit), ("no_witness", now), ("all", ok)):
        S[f"controls_{name}"] = {k: rate([C[c]["controls"][k]["ok"] for c in cases], rng) for k in ("empty", "irrelevant", "closed_book")}
    S["witness_sufficient_on_replay"] = rate([C[c]["w_alone"]["ok"] for c in wit], rng)
    S["witness_context_grounded"] = rate([C[c]["w_alone"]["ok"] and not C[c]["controls"]["empty"]["ok"] and not C[c]["controls"]["irrelevant"]["ok"] for c in wit], rng)
    # ---- unverified candidates (from the engine's records, no new call)
    top_gold, top_suff, has_as, as_and_wit, wit_no_as = [], [], [], [], []
    for c in ok:
        p, gold = trials[c]["picky"], set(qs[c].get("gold_ids", []))
        cands = p.get("candidates") or []
        has_as.append(any(x.get("has_answer") for x in cands))
        if cands:
            top_gold.append(cands[0]["pid"] in gold)
        p1 = [x for x in p.get("probes") or [] if x.get("step") == "grow" and x.get("round", 1) == 1 and len(x["set"]) == 1]
        if p1:
            top_suff.append(p1[0]["ok"])
        if p["witnesses"]:
            pid_as = {x["pid"] for x in cands if x.get("has_answer")}
            wit_no_as.append(not (set(p["witnesses"]) & pid_as))
    S["unverified"] = {"failures_with_answer_string_candidate": rate(has_as, rng), "top_candidate_is_gold": rate(top_gold, rng),
                       "top_candidate_alone_sufficient_when_probed": rate(top_suff, rng), "witness_sets_without_answer_string_passage": rate(wit_no_as, rng),
                       "witness_sets_larger_than_one": rate([len(C[c]["witnesses"]) > 1 for c in wit], rng)}
    # ---- repairability by witness status (H3 restated) against existence of an answer-string candidate
    anyrep = lambda c: any(trials[c].get(m, {}).get("repaired") for m in METHODS + ("ladder",))
    S["repaired_by_any_method"] = {"witness": rate([anyrep(c) for c in wit], rng), "no_witness": rate([anyrep(c) for c in now], rng),
                                   "answer_string_candidate": rate([anyrep(c) for c, h in zip(ok, has_as) if h], rng),
                                   "no_answer_string_candidate": rate([anyrep(c) for c, h in zip(ok, has_as) if not h], rng)}
    # ---- attribution of repairs
    S["attribution"] = {}
    for method in METHODS:
        reps = [(c, C[c]["repairs"][method]) for c in wit if method in C[c]["repairs"]]
        inside = [(c, r) for c, r in reps if r.get("witnesses_in_context")]
        pl = [(c, r) for c, r in inside if "placebo" in r]
        ws = [(c, r) for c, r in reps if "without_s" in r]
        S["attribution"][method] = {
            "repairs_in_witness_cases": len(reps), "repair_context_contains_all_witnesses": rate([r.get("contains_all") for c, r in reps], rng),
            "repair_context_contains_some_witness": rate([bool(r.get("witnesses_in_context")) for c, r in reps], rng),
            "answer_lost_without_witness": rate([r["attributed"] for c, r in inside], rng),
            "answer_lost_without_placebo": rate([not r["placebo"]["ok"] for c, r in pl], rng),
            "paired_with_placebo": {"n": len(pl), "lost_without_witness": int(sum(r["attributed"] for c, r in pl)), "lost_without_placebo": int(sum(not r["placebo"]["ok"] for c, r in pl)),
                                    "diff_ci95": boot_ci(np.array([float(r["attributed"]) - float(not r["placebo"]["ok"]) for c, r in pl]), rng) if pl else [None, None]},
            "answer_lost_without_answer_string_passages": rate([not r["without_s"]["ok"] for c, r in ws], rng),
            "repairs_with_answer_string_passage": rate(["without_s" in r for c, r in reps], rng),
            "repairs_in_no_witness_cases": sum(1 for c in now if method in C[c]["repairs"])}
    allrep = [(c, m, C[c]["repairs"][m]) for c in wit for m in METHODS if m != "picky" and m in C[c]["repairs"]]
    plp = [r for c, m, r in allrep if "placebo" in r]
    S["attribution"]["witness_free_methods_pooled"] = {"repairs": len(allrep), "contains_some_witness": rate([bool(r.get("witnesses_in_context")) for c, m, r in allrep], rng),
                                                       "explained_by_witness": rate([bool(r.get("attributed")) for c, m, r in allrep], rng),
                                                       "answer_lost_without_witness": rate([r["attributed"] for c, m, r in allrep if r.get("witnesses_in_context")], rng),
                                                       "answer_lost_without_placebo": rate([not r["placebo"]["ok"] for r in plp], rng),
                                                       "paired_with_placebo": paired([float(r["attributed"]) - float(not r["placebo"]["ok"]) for r in plp], rng)}
    S["H5"] = {"context_grounded": S["witness_context_grounded"], "closed_book_known_witness_cases": S["controls_witness"]["closed_book"],
               "supported": bool(wit) and S["witness_context_grounded"]["ci95"][0] is not None and S["witness_context_grounded"]["rate"] >= 0.90 and S["controls_witness"]["closed_book"]["rate"] < 0.15}
    pk = S["attribution"]["picky"]["paired_with_placebo"]
    S["H6"] = {"picky": pk, "witness_free_pooled": S["attribution"]["witness_free_methods_pooled"]["paired_with_placebo"],
               "supported": bool(pk["diff_ci95"][0] is not None and pk["diff_ci95"][0] > 0 and S["attribution"]["witness_free_methods_pooled"]["paired_with_placebo"]["ci95"][0] is not None
                                 and S["attribution"]["witness_free_methods_pooled"]["paired_with_placebo"]["ci95"][0] > 0)}
    # ---- triage of no-witness failures
    tri = Counter(C[c]["triage"]["class"] for c in now)
    S["triage"] = {"classes": dict(tri)}
    for cls in tri:
        cs = [c for c in now if C[c]["triage"]["class"] == cls]
        S["triage"][cls] = {"n": len(cs), "repaired_by_any_method": rate([anyrep(c) for c in cs], rng), "closed_book_ok": rate([C[c]["controls"]["closed_book"]["ok"] for c in cs], rng)}
        if Jd:
            cj = [c for c in cs if c in Jd and "error" not in Jd[c]]
            S["triage"][cls]["base_answer_judged_equivalent"] = rate([all_true(Jd[c]["base_equivalent"]) for c in cj], rng)
            S["triage"][cls]["triage_answer_judged_equivalent"] = rate([all_true(Jd[c].get("triage_answer_equivalent")) for c in cj if Jd[c].get("triage", {}).get("answer") is not None], rng)
    # ---- judge-based sensitivity analysis
    if Jd:
        jok = [c for c in ok if c in Jd and "error" not in Jd[c]]
        be = {c: Jd[c]["base_equivalent"] for c in jok}
        pairs = [(be[c][0], be[c][1]) for c in jok if None not in be[c]]
        po = float(np.mean([x == y for x, y in pairs])) if pairs else None
        pa, pb = (float(np.mean([x for x, _ in pairs])), float(np.mean([y for _, y in pairs]))) if pairs else (None, None)
        pe = pa * pb + (1 - pa) * (1 - pb) if pairs else None
        S["judge"] = {"models": list(JUDGES), "judged": len(jok), "errors": len([c for c in fails if c in Jd and "error" in Jd[c]]),
                      "unparsed": sum(None in be[c] for c in jok),
                      "rule": "confirmed failure: no judge accepts the base answer; confirmed repair: every judge accepts the repaired answer",
                      "agreement_on_base_answers": {"n": len(pairs), "observed": po, "cohen_kappa": (po - pe) / (1 - pe) if pairs and pe < 1 else None,
                                                    "accepted_by_judge_1": pa, "accepted_by_judge_2": pb},
                      "base_answer_accepted_by_some_judge": rate([any(x is True for x in be[c]) for c in jok], rng),
                      "base_answer_accepted_by_all_judges": rate([all_true(be[c]) for c in jok], rng),
                      "base_accepted_by_all_witness": rate([all_true(be[c]) for c in jok if C[c]["witnesses"]], rng),
                      "base_accepted_by_all_no_witness": rate([all_true(be[c]) for c in jok if not C[c]["witnesses"]], rng)}
        if a.agreement:
            S["judge"]["note"] = a.agreement
        genuine = [c for c in jok if none_true(Jd[c]["base_equivalent"])]
        sens = {"judge_confirmed_failures": len(genuine), "witness_found": rate([bool(C[c]["witnesses"]) for c in genuine], rng), "methods": {}}
        for method in METHODS:
            def jrep(c, at=None):
                t = trials[c][method]
                good = bool(t.get("repaired")) and all_true(Jd[c]["repairs"].get(method, {}).get("equivalent")) is True
                return good and (at is None or (t.get("repair_at_call") or 99) <= at)
            sens["methods"][method] = {"repair_at_1": rate([jrep(c, 1) for c in genuine], rng), "repair_at_10": rate([jrep(c) for c in genuine], rng),
                                       "repairs_judged_equivalent": rate([all_true(Jd[c]["repairs"][method]["equivalent"]) for c in jok if method in Jd[c]["repairs"]], rng)}
        for other in ("blind_contains", "blind_random", "blind_penalty"):
            d = np.array([float(bool(trials[c]["picky"].get("repaired")) and all_true(Jd[c]["repairs"].get("picky", {}).get("equivalent")))
                          - float(bool(trials[c][other].get("repaired")) and all_true(Jd[c]["repairs"].get(other, {}).get("equivalent"))) for c in genuine])
            sens[f"picky_minus_{other}_repair_at_10"] = {"diff": float(d.mean()) if len(d) else None, "ci95": boot_ci(d, rng)}
        anyj = lambda c: any(trials[c].get(m, {}).get("repaired") and all_true(Jd[c]["repairs"].get(m, {}).get("equivalent")) for m in METHODS)
        sens["repaired_by_any_method"] = {"witness": rate([anyj(c) for c in genuine if C[c]["witnesses"]], rng), "no_witness": rate([anyj(c) for c in genuine if not C[c]["witnesses"]], rng)}
        for other in ("blind_random", "blind_penalty", "blind_contains"):
            sens[f"picky_minus_{other}_repair_at_1"] = paired([float(bool(trials[c]["picky"].get("repaired")) and all_true(Jd[c]["repairs"].get("picky", {}).get("equivalent")) and (trials[c]["picky"].get("repair_at_call") or 99) <= 1)
                                                               - float(bool(trials[c][other].get("repaired")) and all_true(Jd[c]["repairs"].get(other, {}).get("equivalent")) and (trials[c][other].get("repair_at_call") or 99) <= 1)
                                                               for c in genuine], rng)
        sens["witness_minus_no_witness_repaired_by_any"] = diff_indep([anyj(c) for c in genuine if C[c]["witnesses"]], [anyj(c) for c in genuine if not C[c]["witnesses"]], rng)
        S["judge_sensitivity"] = sens
        stab = [c for c in jok if not C[c]["witnesses"] and C[c]["triage"]["class"] == "stable-alternative" and Jd[c].get("triage", {}).get("answer") is not None]
        S["H7"] = {"stable_alternative_triage_answer_accepted": rate([all_true(Jd[c].get("triage_answer_equivalent")) for c in stab], rng),
                   "witness_cases_base_answer_accepted": S["judge"]["base_accepted_by_all_witness"],
                   "difference": diff_indep([all_true(Jd[c].get("triage_answer_equivalent")) for c in stab], [all_true(be[c]) for c in jok if C[c]["witnesses"]], rng)}
        S["H7"]["supported"] = bool(S["H7"]["difference"]["ci95"][0] is not None and S["H7"]["difference"]["ci95"][0] > 0)
        a1r, a1b, b10 = sens["picky_minus_blind_random_repair_at_1"], sens["picky_minus_blind_penalty_repair_at_1"], sens["picky_minus_blind_random_repair_at_10"]
        wn = sens["witness_minus_no_witness_repaired_by_any"]
        S["H8"] = {"a_supported": bool(a1r["ci95"][0] is not None and a1r["ci95"][0] > 0 and a1b["ci95"][0] > 0),
                   "b_not_worse_than_random_by_5_points": bool(b10["ci95"][0] is not None and b10["ci95"][0] > -0.05),
                   "b_superior_to_random": bool(b10["ci95"][0] is not None and b10["ci95"][0] > 0),
                   "c_supported": bool(wn["ci95"][0] is not None and wn["ci95"][0] > 0)}
    S["calls"] = int(sum(C[c].get("calls", 0) for c in ok))
    S["cost_usd"] = float(sum(C[c].get("cost_usd", 0.0) for c in ok))
    path(f"results/summary_controls_{a.namespace}.json").write_text(json.dumps(S, indent=2) + "\n")
    print(json.dumps(S, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "judge", "summary"):
        s = sub.add_parser(name)
        s.add_argument("--namespace", required=True)
        s.add_argument("--workers", type=int, default=4)
        s.add_argument("--agreement", default="")
        s.add_argument("--min-headroom", type=float, default=0.0)
    a = ap.parse_args()
    assert all(c.isalnum() or c in "-_" for c in a.namespace)
    {"run": run, "judge": judge, "summary": summary}[a.cmd](a)
