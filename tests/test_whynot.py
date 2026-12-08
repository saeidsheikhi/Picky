"""Mechanism tests for the why-not engine. No network, no real model: deterministic fakes only."""
import hashlib
import json

import numpy as np
import pytest

from rag_audit.whynot import engine
from rag_audit.whynot.engine import RankCurve, required_depth, nearest_alphas, penalty
from rag_audit.whynot.index import Index
from rag_audit.whynot.llm import Meter, parse_answer
from rag_audit.whynot.pipeline import Config, Pipeline, K_MAX, M_MAX
from rag_audit.whynot.textutil import answer_match, contains_answer, tokens


# ----------------------------------------------------------------------------- sweep exactness
def brute_rank(b, e, pos, alpha):
    s = alpha * e + (1 - alpha) * b
    return 1 + int(np.count_nonzero(s > s[pos]))


@pytest.mark.parametrize("seed", range(5))
def test_rank_curve_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = 400
    b = rng.random(n) * (rng.random(n) < 0.3)   # sparse lexical component with many exact zeros
    e = rng.random(n)
    for pos in rng.choice(n, 8, replace=False):
        c = RankCurve(b.copy(), e.copy(), int(pos))
        for alpha in rng.random(40):            # generic alphas: no exact score ties
            assert int(c.rank(alpha)) == brute_rank(b, e, int(pos), alpha)
        assert int(c.rank(1.0)) == brute_rank(b, e, int(pos), 1.0)


def test_required_depth_is_exact_and_nearest_alpha_is_minimal():
    rng = np.random.default_rng(7)
    n, a0 = 300, 0.5
    b, e = rng.random(n) * (rng.random(n) < 0.4), rng.random(n)
    w = [3, 77]
    curves = [RankCurve(b.copy(), e.copy(), p) for p in w]
    reps, need = required_depth(curves, a0)
    for a, k in zip(reps[::17], need[::17]):
        assert k == max(brute_rank(b, e, p, a) for p in w)
    k0 = int(max(brute_rank(b, e, p, a0) for p in w))
    best = int(need.min())
    if best < k0:
        (a,) = nearest_alphas(reps, need, a0, [best])
        assert max(brute_rank(b, e, p, a) for p in w) <= best
        # no alpha strictly closer to a0 reaches that depth (dense scan)
        closer = [x for x in np.linspace(0, 1, 20001) if abs(x - a0) < abs(a - a0) - 2e-3]
        assert all(max(brute_rank(b, e, p, x) for p in w) > best for x in closer)


# ----------------------------------------------------------------------------- fakes
def fake_embed(texts):
    out = []
    for t in texts:
        v = np.zeros(64, dtype=np.float32)
        for tok in tokens(t.split(": ", 1)[-1]):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 64] += 1.0
        out.append(v / max(np.linalg.norm(v), 1e-9))
    return np.asarray(out, dtype=np.float32)


def fake_rerank(query, docs):
    q = set(tokens(query))
    return [len(q & set(tokens(d))) + 0.01 * (i % 3) for i, d in enumerate(docs)]


class FakeLLM:
    """Answers 'Zorblat' iff every required passage title is in the prompt and no blocker title is."""
    spec, identity = "fake:test", "fake"

    def __init__(self, required, blockers=()):
        self.required, self.blockers, self.n = required, blockers, 0

    def chat(self, messages, max_tokens=96, meter=None, purpose="generate", json_mode=True):
        body = messages[-1]["content"]
        ok = all(f"] {t}:" in body for t in self.required) and not any(f"] {t}:" in body for t in self.blockers)
        rec = {"text": json.dumps({"answer": "Zorblat" if ok else "unknown", "citations": [1]}), "key": hashlib.sha1(body.encode()).hexdigest(),
               "cached": False, "compute_s": 1.0, "prompt_tokens": 10, "completion_tokens": 2}
        self.n += 1
        if meter is not None:
            meter.add(purpose, rec)
        return rec


def make_pipeline(tmp_path, required, blockers=(), n_noise=150):
    rng = np.random.default_rng(1)
    words = [f"w{i}" for i in range(60)]
    passages = [{"id": f"n{i}", "title": f"Noise{i}", "text": " ".join(rng.choice(words, 12)) + " capital planet moon"} for i in range(n_noise)]
    passages += [{"id": "A", "title": "Alpha", "text": "The capital of the planet Quux is Zorblat."},
                 {"id": "B", "title": "Beta", "text": "Quux is the planet whose moon is Vesh."},
                 {"id": "D", "title": "Decoy", "text": "capital planet moon Quux Vesh capital planet moon Quux Vesh capital of moon"}]
    ix = Index(passages=passages, workdir=tmp_path, embedder=fake_embed, reranker=fake_rerank)
    return Pipeline(ix, FakeLLM(required, blockers))


Q = "What is the capital of the planet whose moon is Vesh?"


# ----------------------------------------------------------------------------- engine invariants
def test_discover_finds_one_minimal_witness_set(tmp_path):
    p = make_pipeline(tmp_path, required=("Alpha", "Beta"))
    m = Meter()
    w, cands, log = engine.discover(p, Q, ["Zorblat"], m)
    assert set(w) == {"A", "B"}
    # a shrink trial that repeats an earlier probe is one logical call, not two
    assert all(step["step"] in ("grow", "shrink") for step in log) and m.calls == len({tuple(s["set"]) for s in log})
    for drop in w:                                  # 1-minimality: removing any single witness breaks sufficiency
        assert not answer_match(p.generate(Q, [x for x in w if x != drop])["answer"], ["Zorblat"])


def test_no_witness_when_corpus_cannot_support(tmp_path):
    p = make_pipeline(tmp_path, required=("Missing",))
    m = Meter()
    ex = engine.explain(p, Q, ["Zorblat"], Config(k=5, m=2), m, budget=20)
    assert ex["witnesses"] == [] and ex["picky"]["stage"] == "no-witness" and ex["repair"] is None


def test_refinements_reach_witnesses_are_sorted_and_verified(tmp_path):
    p = make_pipeline(tmp_path, required=("Alpha", "Beta"))
    base = Config(alpha=0.5, k=3, rerank=True, m=1)
    assert not answer_match(p.run(Q, base)["answer"], ["Zorblat"])
    m = Meter()
    ex = engine.explain(p, Q, ["Zorblat"], base, m, budget=40, witnesses=["A", "B"])   # document-level why-not
    refs = ex["refinements"]
    assert refs and [r.penalty for r in refs] == sorted(r.penalty for r in refs)
    for r in refs:
        _, _, ctx = p.stages(Q, r.cfg)
        assert tuple(ctx) == r.context and {"A", "B"} <= set(ctx) and r.cfg != base
        assert r.cfg.k <= K_MAX and r.cfg.m <= M_MAX
    assert len({r.context for r in refs}) == len(refs)          # one refinement per distinct context
    rep = ex["repair"]
    assert rep is refs[0] and rep.verified and m.calls == 1     # minimum-penalty refinement, one generator call
    assert ex["picky"]["stage"] in ("retrieve", "select")


def test_verification_rejects_refinements_the_generator_does_not_accept(tmp_path):
    # the decoy passage outranks everything and blocks the generator: evidence reaches the context,
    # yet no refinement is verified -- reaching the generator is necessary, not sufficient.
    p = make_pipeline(tmp_path, required=("Alpha", "Beta"), blockers=("Decoy",))
    base = Config(alpha=0.5, k=3, rerank=True, m=1)
    m = Meter()
    ex = engine.explain(p, Q, ["Zorblat"], base, m, budget=5, witnesses=["A", "B"])
    assert ex["refinements"] and ex["repair"] is None and m.calls <= 5
    tried = [r for r in ex["refinements"] if r.verified is not None]
    assert tried and all(r.verified is False for r in tried) and tried == ex["refinements"][:len(tried)]


def test_picky_stage_rules():
    cfg = Config(k=20, m=4)
    row = lambda rr, topk, rk, ctx: {"pid": "x", "title": "t", "retrieve_rank": rr, "in_topk": topk, "rerank_rank": rk, "in_context": ctx}
    assert engine.picky(cfg, [])["stage"] == "no-witness"
    assert engine.picky(cfg, [row(57, False, None, False)])["stage"] == "retrieve"
    assert engine.picky(cfg, [row(2, True, 9, False)])["stage"] == "select"
    assert "demoted" in engine.picky(cfg, [row(2, True, 9, False)])["detail"]
    assert "context cut" in engine.picky(cfg, [row(12, True, 9, False)])["detail"]
    assert engine.picky(cfg, [row(2, True, 1, True)])["stage"] == "generate"
    assert engine.picky(cfg, [row(2, True, 1, True), row(40, False, None, False)])["stage"] == "retrieve"


def test_blind_search_same_space_and_budget(tmp_path):
    p = make_pipeline(tmp_path, required=("Alpha", "Beta"), blockers=("Decoy",))
    base = Config(alpha=0.5, k=3, rerank=True, m=1)
    m = Meter()
    out = engine.blind_search(p, Q, ["Zorblat"], base, m, budget=6)
    assert m.calls <= 6 and len(out["tried"]) == m.calls
    assert all(1 <= c.k <= K_MAX and 1 <= c.m <= M_MAX for c in engine.grid(base)) and base not in engine.grid(base)
    assert all(c != base for c in engine.ladder(base))


def test_penalty_is_zero_only_at_base_and_monotone():
    base = Config()
    assert penalty(base, base) == 0
    assert penalty(base, Config(k=40)) < penalty(base, Config(k=80))
    assert penalty(base, Config(m=6)) < penalty(base, Config(m=10))
    assert penalty(base, Config(alpha=0.6)) < penalty(base, Config(alpha=0.9))


def test_meter_counts_distinct_logical_calls():
    m = Meter()
    assert m.add("probe", {"key": "a", "prompt_tokens": 5}) and not m.add("verify", {"key": "a"}) and m.add("verify", {"key": "b"})
    assert m.calls == 2 and m.summary()["by_purpose"] == {"probe": 1, "verify": 1}


def test_answer_matching_and_parsing():
    assert answer_match("Paris", ["paris"]) and answer_match("the city of Paris", ["Paris"]) and not answer_match("unknown", ["Paris"])
    assert answer_match("yes", ["yes"]) and not answer_match("yes, it was not", ["no"]) and not answer_match("He said yes to the offer in 1999", ["yes"])
    assert not answer_match("Paris " * 30, ["Paris"])                    # long dumps do not count
    assert contains_answer("It is in New York City.", ["New York"]) and not contains_answer("Newark", ["New York"])
    assert parse_answer('```json\n{"answer": "a", "citations": [1, "2"]}\n```') == ("a", [1, 2], True)
    assert parse_answer("not json")[2] is False


def test_config_validation():
    with pytest.raises(ValueError):
        Config(k=3, m=5)
    with pytest.raises(ValueError):
        Config(alpha=1.5)


def test_fallback_spends_only_remaining_budget_and_is_reported_separately(tmp_path):
    # generator needs Alpha but is blocked by Beta; the (user-given) witness set {A, B} can therefore never be verified
    p = make_pipeline(tmp_path, required=("Alpha",), blockers=("Beta",))
    base = Config(alpha=0.5, k=3, rerank=True, m=1)
    m = Meter()
    ex = engine.explain(p, Q, ["Zorblat"], base, m, budget=12, witnesses=["A", "B"], fallback=True)
    assert ex["repair"] is None and m.calls <= 12
    guided = ex["summary_guided"]["calls"]
    assert guided == len([r for r in ex["refinements"] if r.verified is not None])
    fb = ex.get("repair_fallback")
    if fb is not None:
        assert "A" in fb.context and "B" not in fb.context and fb.verified
    tried_guided = {r.context for r in ex["refinements"] if r.verified is not None}
    assert len(ex["fallback_tried"]) == m.calls - guided and tried_guided       # fallback never re-pays for a tried context


def test_experiment_code_hash_is_stable():
    from rag_audit.whynot.experiment import code_hash
    assert code_hash() == code_hash() and len(code_hash()) == 64


def test_answer_string_guided_search_tries_answer_bearing_contexts_first(tmp_path):
    p = make_pipeline(tmp_path, required=("NoSuchTitle",))       # generator never succeeds: the whole budget is spent
    base = Config(alpha=1.0, k=3, rerank=False, m=1)
    m = Meter()
    res = engine.blind_search(p, Q, ["Zorblat"], base, m, budget=6, order="contains")
    assert m.calls == 6 and res["repair"] is None
    flags = [any("zorblat" in p.index.passage(x)["text"].lower() for x in p.stages(Q, Config(**t["cfg"]))[2]) for t in res["tried"]]
    assert flags == sorted(flags, reverse=True)      # no answer-free context is tried before an answer-bearing one


EVAL_ONLY = {"witness_gold", "witness_precision", "witness_recall", "grounded", "wall_s", "timing"}


def _strip(rec):
    out = {k: v for k, v in rec.items() if k not in EVAL_ONLY}
    if "fb" in out:
        out["fb"] = {k: v for k, v in out["fb"].items() if k not in EVAL_ONLY}
    return json.loads(json.dumps(out, default=str))


@pytest.mark.parametrize("method", ["picky", "picky_noprobe", "blind_penalty", "blind_contains", "blind_random", "ladder"])
def test_gold_labels_do_not_influence_any_deployable_method(tmp_path, method):
    """Non-interference: changing the gold passage ids changes evaluation fields only."""
    from rag_audit.whynot.experiment import run_method
    base = Config(alpha=0.5, k=3, rerank=True, m=1)
    outs = []
    for gold in (["A", "B"], ["n1", "n2"]):
        d = tmp_path / "-".join(gold)
        d.mkdir()
        p = make_pipeline(d, required=("Alpha", "Beta"))
        q = {"question": Q, "answers": ["Zorblat"], "gold_ids": gold}
        outs.append(_strip(run_method(p, q, base, method, 10)))
    assert outs[0] == outs[1]


def test_oracle_is_the_only_method_that_reads_gold(tmp_path):
    from rag_audit.whynot.experiment import run_method
    base = Config(alpha=0.5, k=3, rerank=True, m=1)
    p = make_pipeline(tmp_path, required=("Alpha", "Beta"))
    out = run_method(p, {"question": Q, "answers": ["Zorblat"], "gold_ids": ["A", "B"]}, base, "oracle_gold", 10)
    assert set(out["witnesses"]) == {"A", "B"} and out["by_purpose"].get("probe", 0) == 0


@pytest.mark.parametrize("m0,alpha0", [(1, 0.5), (2, 0.0), (4, 1.0), (3, 0.3), (8, 0.5), (5, 0.75), (10, 0.0), (6, 0.1)])
def test_without_reranking_the_family_contains_a_minimum_penalty_refinement_when_a_witness_is_missing(tmp_path, m0, alpha0):
    """Scope of the guarantee (paper, Sec. III): a witness is missing from the base context (retrieve or select
    is picky). Brute force over a fine alpha grid x all context sizes: no evidence-reaching configuration without
    reranking is cheaper than the cheapest listed one. Every such configuration changes the context."""
    p = make_pipeline(tmp_path, required=("Alpha", "Beta"))
    base = Config(alpha=alpha0, k=20, rerank=False, m=m0)
    W = ["A", "B"]
    base_ctx = tuple(p.stages(Q, base)[2])
    assert not all(w in base_ctx for w in W), "this test must exercise a base context that lacks a witness"
    refs = [r for r in engine.propose(p, Q, base, W) if not r.cfg.rerank]
    assert all(r.context != base_ctx for r in refs)
    best = min((r.penalty for r in refs), default=None)
    brute = None
    for a in np.linspace(0, 1, 2001):
        order = [p.index.ids[i] for i in p.order(Q, float(a))[:M_MAX]]
        need = max(order.index(w) + 1 for w in W) if all(w in order for w in W) else None
        if need is not None:
            for m in range(need, M_MAX + 1):
                assert tuple(order[:m]) != base_ctx           # evidence-reaching implies a changed context here
                pen = penalty(base, Config(alpha=float(a), k=20, rerank=False, m=m))
                brute = pen if brute is None else min(brute, pen)
    assert (best is None) == (brute is None)
    if best is not None:
        assert best <= brute + 1.5e-3      # tolerance: representative alpha sits 1e-3 inside its interval


def test_the_minimum_penalty_guarantee_does_not_cover_witnesses_that_already_reach_the_generator(tmp_path):
    """Documents a limit of the enumeration: when all witnesses are already in the context (generate is
    picky), the family lists shrinking contexts and nearest admissible weights only. It does not list a larger m
    at the current weight, so it is a heuristic family there, with or without reranking (see docs/EVALUATION.md)."""
    p = make_pipeline(tmp_path, required=("Alpha", "Beta"), blockers=("Decoy",))
    W = ["A", "B"]
    order = [p.index.ids[i] for i in p.order(Q, 0.5)[:M_MAX]]
    m0 = max(order.index(w) + 1 for w in W)                    # smallest context that holds both witnesses
    assert m0 < M_MAX
    base = Config(alpha=0.5, k=20, rerank=False, m=m0)
    base_ctx = tuple(p.stages(Q, base)[2])
    assert all(w in base_ctx for w in W)                       # generate is picky
    wider = Config(alpha=0.5, k=20, rerank=False, m=m0 + 1)    # evidence-reaching, changes the context, cheap
    wider_ctx = tuple(p.stages(Q, wider)[2])
    assert all(w in wider_ctx for w in W) and wider_ctx != base_ctx
    listed = [r for r in engine.propose(p, Q, base, W) if not r.cfg.rerank]
    assert all(r.context != wider_ctx for r in listed)
    assert all(r.penalty > penalty(base, wider) for r in listed)


# ----------------------------------------------------------------------------- runner: freeze / run / resume / report
def _fake_world(tmp_path, monkeypatch):
    from rag_audit.whynot import experiment, report
    pipe = make_pipeline(tmp_path, required=("Alpha", "Beta"))
    pipe.llm.provider = "fake"
    qs = [{"id": "q1", "question": Q, "answers": ["Zorblat"], "gold_ids": ["A", "B"], "type": "bridge", "level": "easy"},
          {"id": "q2", "question": "Which planet has the moon Vesh?", "answers": ["Xyzzy"], "gold_ids": ["B"], "type": "bridge", "level": "easy"}]

    def fake_path(p):
        f = tmp_path / "root" / p
        f.parent.mkdir(parents=True, exist_ok=True)
        return f
    for mod in (experiment, report):
        monkeypatch.setattr(mod, "path", fake_path)
    monkeypatch.setattr(experiment, "LLM", lambda spec: pipe.llm)
    monkeypatch.setattr(experiment, "get_index", lambda name: pipe.index)
    monkeypatch.setattr(experiment, "load_questions", lambda name, split: qs)
    monkeypatch.setattr(experiment, "load_meta", lambda name: {"corpus_sha256": "fake"})
    monkeypatch.setattr(experiment, "embed_model", lambda: "fake-embed")
    monkeypatch.setattr(experiment, "stop_requested", lambda: False)
    return experiment, report, fake_path


def _args(**kw):
    import argparse
    return argparse.Namespace(**kw)


def test_runner_freezes_checkpoints_resumes_and_reports(tmp_path, monkeypatch):
    experiment, report, fake_path = _fake_world(tmp_path, monkeypatch)
    experiment.freeze(_args(namespace="t", dataset="hotpot", split="dev", offset=0, n=2, model="fake:test", alpha=0.5, k=3, no_rerank=False, m=1, budget=10, purpose="test"))
    man = json.loads(fake_path("results/t/manifest.json").read_text())
    assert man["question_ids"] == ["q1", "q2"] and man["code_sha256"] == experiment.code_hash()
    with pytest.raises(SystemExit):                 # manifests are immutable
        experiment.freeze(_args(namespace="t", dataset="hotpot", split="dev", offset=0, n=2, model="fake:test", alpha=0.5, k=3, no_rerank=False, m=1, budget=10, purpose="x"))
    experiment.run(_args(namespace="t", workers=1))
    lines = fake_path("results/t/trials.jsonl").read_text().splitlines()
    recs = [json.loads(l) for l in lines]
    assert {(r["case"], r["method"]) for r in recs} == {(c, m) for c in ("q1", "q2") for m in ("baseline",) + experiment.METHODS}
    experiment.run(_args(namespace="t", workers=1))  # resume: nothing is recomputed or duplicated
    assert fake_path("results/t/trials.jsonl").read_text().splitlines() == lines
    out, _, _, complete = report.summarise("t")
    assert out["status"] == "complete" and out["counts"]["failing"] == 2 and len(complete) == 2
    assert out["methods"]["oracle_gold"]["repaired"] >= 1 and out["methods"]["picky"]["repaired"] >= 1     # q1 is repairable, q2 has no witness
    assert out["witness_picky"]["found"] == 1 and all(v["mean_calls_all"] <= 10 for v in out["methods"].values())


def test_runner_refuses_changed_code(tmp_path, monkeypatch):
    experiment, _, fake_path = _fake_world(tmp_path, monkeypatch)
    experiment.freeze(_args(namespace="t2", dataset="hotpot", split="dev", offset=0, n=1, model="fake:test", alpha=0.5, k=3, no_rerank=False, m=1, budget=10, purpose="test"))
    monkeypatch.setattr(experiment, "code_hash", lambda: "different")
    with pytest.raises(SystemExit):
        experiment.run(_args(namespace="t2", workers=1))


# ----------------------------------------------------------------------------- discovery v2: speculative replay, alternative witnesses
def test_speculative_replay_repairs_with_the_first_call_and_minimises_the_verified_context(tmp_path):
    p = make_pipeline(tmp_path, required=("Alpha",))
    base = Config(alpha=1.0, k=3, rerank=False, m=1)
    assert "A" not in p.stages(Q, base)[2]
    m = Meter()
    ex = engine.explain(p, Q, ["Zorblat"], base, m, budget=10)
    assert ex["speculative"]["ok"] and ex["repair_at_call"] == 1 and ex["repair"].verified
    assert ex["witnesses"] == ["A"] and ex["witness_minimal"] and "A" in ex["repair"].context
    assert m.calls <= 1 + len(ex["repair"].context)             # one replay plus the minimisation probes


def test_without_speculation_probes_come_first(tmp_path):
    p = make_pipeline(tmp_path, required=("Alpha",))
    base = Config(alpha=1.0, k=3, rerank=False, m=1)
    m = Meter()
    ex = engine.explain(p, Q, ["Zorblat"], base, m, budget=10, speculative=False)
    assert ex["speculative"] is None and ex["witnesses"] == ["A"] and ex["repair_at_call"] == 2 and ex["probes"][0]["step"] == "grow"


def test_candidates_put_the_nearest_answer_bearing_passage_first_and_interleave_support(tmp_path):
    p = make_pipeline(tmp_path, required=("Alpha",))
    c = engine.candidates(p, Q, ["Zorblat"], alpha=0.5)
    assert c[0]["pid"] == "A" and c[0]["has_answer"] and not c[1]["has_answer"] and c[0]["retrievable"]
    assert all(not x["has_answer"] for x in engine.candidates(p, Q, ["yes"], alpha=0.5))      # yes/no: no answer-string signal


def test_alternative_witness_round_when_the_first_witness_cannot_be_refined(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    words = [f"w{i}" for i in range(60)]
    passages = [{"id": f"n{i}", "title": f"Noise{i}", "text": " ".join(rng.choice(words, 12)) + " capital planet moon"} for i in range(80)]
    passages += [{"id": "P", "title": "Parrot", "text": "What is the capital of the planet whose moon is Vesh? Some say Zorblat."},
                 {"id": "A", "title": "Alpha", "text": "Quux, the planet whose moon is Vesh, has the capital Zorblat. " + " ".join(f"filler{i}" for i in range(25))},
                 {"id": "E", "title": "Echo", "text": Q + " " + Q}]
    ix = Index(passages=passages, workdir=tmp_path, embedder=fake_embed, reranker=fake_rerank)

    class EitherLLM(FakeLLM):
        def chat(self, messages, max_tokens=96, meter=None, purpose="generate", json_mode=True):
            body = messages[-1]["content"]
            rec = {"text": json.dumps({"answer": "Zorblat" if ("] Parrot:" in body or "] Alpha:" in body) else "unknown", "citations": [1]}),
                   "key": hashlib.sha1(body.encode()).hexdigest(), "cached": False, "compute_s": 1.0, "prompt_tokens": 10, "completion_tokens": 2}
            if meter is not None:
                meter.add(purpose, rec)
            return rec
    p = Pipeline(ix, EitherLLM(()))
    base = Config(alpha=0.0, k=3, rerank=False, m=1)
    real = engine.propose
    monkeypatch.setattr(engine, "propose", lambda pl, q, b, w, weights=engine.PENALTY: [] if "P" in w else real(pl, q, b, w, weights))   # simulate: no configuration carries the parrot
    if "P" in p.stages(Q, base)[2] or "A" in p.stages(Q, base)[2]:
        pytest.skip("fixture does not fail under the base configuration")
    m = Meter()
    ex = engine.explain(p, Q, ["Zorblat"], base, m, budget=10)
    assert engine.candidates(p, Q, ["Zorblat"], alpha=0.0)[0]["pid"] == "P"                    # the parrot is the nearest answer-bearing passage
    assert ex["witnesses"] == ["A"] and ex["repair"] is not None and ex["repair"].verified
    assert ex["alternatives"] and ex["alternatives"][0]["witnesses"] == ["P"] and ex["alternatives"][0]["n_feasible"] == 0
    assert any(pr.get("round") == 2 for pr in ex["probes"]) and m.calls <= 10
