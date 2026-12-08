"""Why-not provenance for a retrieve -> rerank -> select -> generate cascade.

Given a question q, the answer the user expected (a*), and a configuration c under which the pipeline
does NOT return a*, the engine produces the three classical kinds of why-not explanation:

  instance-based   WITNESSES: a 1-minimal set W of corpus passages from which the pipeline's own
                   generator derives a* (discovered in the corpus, no gold labels).
  operator-based   PICKY OPERATOR: the first stage of the cascade that drops a witness
                   (retrieve / select / generate), from the lineage of every witness.
  refinement-based REFINEMENTS: configurations c' ordered by a penalty ||c' - c|| under which every
                   witness provably reaches the generator, computed WITHOUT generator calls (exact
                   sweep over the hybrid weight, exact rerank ranks), then VERIFIED by replaying the
                   generator in penalty order until the answer becomes a*.

Blind configuration search and a retrieve-more ladder are implemented as baselines.
"""
import random
import time
from dataclasses import dataclass

import numpy as np

from .pipeline import Config, K_MAX, M_MAX
from .textutil import answer_match, contains_answer, digest, norm, tokens

PENALTY = {"alpha": 1.0, "k": 0.25, "m": 0.5, "rerank": 0.5}
PREFIXES = (1, 2, 4, 6)
N_AUG, N_LEX, N_CAND = 20, 20, 6
ANSWER_BONUS = 2.0
ORDER = "pipeline"        # candidate ordering ("score" = v1, "interleave" = v2a; kept for the dev comparison)
ROUNDS = 2                # witness sets tried before giving up (the second excludes the first)
MAX_VERIFY_FIRST = 3      # verifications spent on the first witness set while another round is possible
SPECULATIVE = True        # replay the cheapest refinement for the top candidate before probing
GRID = {"alpha": (0.0, 0.25, 0.5, 0.75, 1.0), "k": (5, 10, 20, 50, 100), "m": (1, 2, 3, 4, 6, 8, 10), "rerank": (True, False)}


def penalty(base, cfg, w=PENALTY):
    return (w["alpha"] * abs(cfg.alpha - base.alpha) + w["k"] * abs(cfg.k - base.k) / base.k
            + w["m"] * abs(cfg.m - base.m) / base.m + w["rerank"] * float(cfg.rerank != base.rerank))


# --------------------------------------------------------------------------------------------
# Exact why-not weight sweep for a two-component linear score (2-D special case of top-k why-not)
# --------------------------------------------------------------------------------------------
class RankCurve:
    """rank_alpha(w) for s_alpha = alpha*e + (1-alpha)*b as an exact step function of alpha.

    A passage d outranks w iff f_d(alpha) = db + alpha*(de - db) > 0 with db = b_d - b_w, de = e_d - e_w.
    f_d is linear, so every d is always above, never above, or crosses w exactly once at
    alpha* = db / (db - de). Sorting the crossing points gives the rank at any alpha in O(log n).
    (Exact score ties are resolved by corpus position in the pipeline; callers re-check candidates.)
    """

    def __init__(self, b, e, pos):
        db, de = b - b[pos], e - e[pos]
        db[pos] = de[pos] = 0.0
        self.base = int(np.count_nonzero((db > 0) & (de > 0)))
        leave = (db > 0) & (de <= 0)   # above w for alpha < alpha*
        enter = (db <= 0) & (de > 0)   # above w for alpha > alpha*
        with np.errstate(divide="ignore", invalid="ignore"):
            self.leave = np.sort(db[leave] / (db[leave] - de[leave]))
            self.enter = np.sort(db[enter] / (db[enter] - de[enter]))

    def rank(self, alpha):
        a = np.asarray(alpha, dtype=np.float64)
        return 1 + self.base + (len(self.leave) - np.searchsorted(self.leave, a, side="right")) + np.searchsorted(self.enter, a, side="left")

    def breakpoints(self):
        return np.concatenate([self.leave, self.enter])


def required_depth(curves, alpha0):
    """Representative alphas (one per constant interval, as close to alpha0 as possible) and K(alpha) = max_w rank."""
    pts = np.unique(np.clip(np.concatenate([c.breakpoints() for c in curves] + [np.array([0.0, 1.0])]), 0.0, 1.0))
    lo, hi = pts[:-1], pts[1:]
    width = hi - lo
    delta = np.where(width < 2e-3, width / 2, 1e-3)
    reps = np.clip(alpha0, lo + delta, hi - delta)
    reps = np.concatenate([reps, [0.0, 1.0, alpha0]])
    need = np.max(np.stack([c.rank(reps) for c in curves]), axis=0)
    return reps, need


def nearest_alphas(reps, need, alpha0, thresholds):
    """For each depth threshold t: the alpha closest to alpha0 with K(alpha) <= t."""
    out = []
    dist = np.abs(reps - alpha0)
    for t in thresholds:
        ok = np.flatnonzero(need <= t)
        if len(ok):
            a = float(reps[ok[np.argmin(dist[ok])]])
            if all(abs(a - x) > 1e-12 for x in out):
                out.append(a)
    return out


# --------------------------------------------------------------------------------------------
# Instance-based explanation: witness discovery
# --------------------------------------------------------------------------------------------
def candidates(pipeline, question, expected, n_cand=N_CAND, order=None, alpha=0.5):
    """Answer-aware candidate evidence: hybrid search with the expected answer appended, plus
    passages that literally contain the answer, ordered by an answer-aware cross-encoder score."""
    ix = pipeline.index
    order = order or ORDER
    exp = [expected] if isinstance(expected, str) else list(expected)
    a = exp[0]
    yn = norm(a) in ("yes", "no")
    aug = question if yn else f"{question} {a}"
    b, e = pipeline.components(aug)
    s = 0.5 * b + 0.5 * e
    top = list(np.argsort(-s, kind="stable")[:N_AUG])
    lex = []
    if not yn:
        cols = [ix.vocab[t] for t in set(tokens(a)) if t in ix.vocab]
        if cols:
            rows = None
            for c in cols:
                r = set(ix.M.indices[ix.M.indptr[c]:ix.M.indptr[c + 1]].tolist())
                rows = r if rows is None else rows & r
            hits = [i for i in sorted(rows, key=lambda i: -s[i])[:400] if contains_answer(ix.passages[i]["title"] + " " + ix.passages[i]["text"], exp)]
            lex = hits[:N_LEX]
    pool = list(dict.fromkeys(top + lex))
    pids = [ix.ids[i] for i in pool]
    ce = ix.rerank_scores(aug, pids)
    has = [(not yn) and contains_answer(ix.passages[i]["title"] + " " + ix.passages[i]["text"], exp) for i in pool]
    if order == "score":     # v1 (kept for the dev comparison): cross-encoder score plus a bonus for answer-bearing passages
        idx = sorted(range(len(pool)), key=lambda j: (-(ce[j] + ANSWER_BONUS * has[j]), j))
        return [{"pid": pids[j], "has_answer": bool(has[j]), "score": float(ce[j]), "retrievable": None} for j in idx[:n_cand]]
    # v2: (i) passages the pipeline can retrieve at SOME weight within the depth bound come first -- an
    # unreachable witness explains but cannot be repaired; (ii) answer-bearing passages and supporting
    # (bridge) passages are interleaved, so that prefix 1 is the best answer passage and prefix 2 adds
    # its best supporting passage.
    by_ce = sorted(range(len(pool)), key=lambda j: (-ce[j], j))
    short = [j for j in by_ce if has[j]][:2 * n_cand] + [j for j in by_ce if not has[j]][:2 * n_cand]
    b0, e0 = pipeline.components(question)
    retr = {}
    for j in short:
        _, need = required_depth([RankCurve(b0, e0, pool[j])], 0.5)
        retr[j] = bool(need.min() <= K_MAX)
    if order == "pipeline":
        # answer-bearing passages by the pipeline's own hybrid rank for the question at the current weight:
        # the nearest answer-bearing passage is the cheapest one to carry into the context
        s0 = alpha * e0 + (1 - alpha) * b0
        near = {j: int(np.count_nonzero(s0 > s0[pool[j]])) for j in range(len(pool)) if has[j]}
        A = sorted(near, key=lambda j: (near[j], j))[:2 * n_cand]
        for j in A:
            if j not in retr:
                _, need = required_depth([RankCurve(b0, e0, pool[j])], alpha)
                retr[j] = bool(need.min() <= K_MAX)
    else:
        A = sorted([j for j in short if has[j]], key=lambda j: (not retr[j], -ce[j], j))
    N = sorted([j for j in short if not has[j]], key=lambda j: ((not retr[j]) if order != "pipeline" else False, -ce[j], j))
    idx = []
    for i in range(max(len(A), len(N))):
        idx += A[i:i + 1] + N[i:i + 1]
    return [{"pid": pids[j], "has_answer": bool(has[j]), "score": float(ce[j]), "retrievable": retr[j]} for j in idx[:n_cand]]


def discover(pipeline, question, expected, meter, budget=None, verify=True, cands=None, sizes=None):
    """Return (witness pids, candidate list, probe log).

    verify=True: grow candidate prefixes until the generator derives the expected answer from the
    prefix alone, then drop every passage whose removal keeps the answer (1-minimal witness set).
    verify=False (ablation A0): take the top answer-aware candidate without any generator call.
    """
    if cands is None:
        cands = candidates(pipeline, question, expected)
    if not cands:
        return [], cands, []
    if not verify:
        return [cands[0]["pid"]], cands, []
    log, found = [], None
    left = lambda: budget is None or meter.calls < budget
    pref = tuple(sizes or PREFIXES)
    sizes = [n for n in pref if n <= len(cands)]
    if len(cands) < pref[-1] and len(cands) not in sizes:
        sizes.append(len(cands))
    for n in sizes:
        if not left():
            break
        w = [c["pid"] for c in cands[:n]]
        g = pipeline.generate(question, w, meter, "probe")
        ok = answer_match(g["answer"], expected)
        log.append({"set": w, "answer": g["answer"], "ok": ok, "step": "grow"})
        if ok:
            found = w
            break
    if found is None:
        return [], cands, log
    w = list(found)
    for p in list(reversed(found)):
        if len(w) == 1 or not left():
            break
        trial = [x for x in w if x != p]
        g = pipeline.generate(question, trial, meter, "probe")
        ok = answer_match(g["answer"], expected)
        log.append({"set": trial, "answer": g["answer"], "ok": ok, "step": "shrink"})
        if ok:
            w = trial
    return w, cands, log


# --------------------------------------------------------------------------------------------
# Operator-based explanation: witness lineage and the picky operator
# --------------------------------------------------------------------------------------------
def lineage(pipeline, question, cfg, witnesses, stages=None):
    ix = pipeline.index
    retrieved, ranked, context = stages or pipeline.stages(question, cfg)
    order = pipeline.order(question, cfg.alpha)
    inv = {int(p): r for r, p in enumerate(order[:max(K_MAX * 5, 1000)], 1)}
    rows = []
    for w in witnesses:
        pos = ix.pos[w]
        r = inv.get(pos) or int(np.flatnonzero(order == pos)[0]) + 1
        rows.append({"pid": w, "title": ix.passage(w)["title"], "retrieve_rank": r, "in_topk": w in retrieved,
                     "rerank_rank": ranked.index(w) + 1 if w in ranked else None, "in_context": w in context})
    return rows


def picky(cfg, rows):
    """First stage at which a witness disappears; 'generate' if all witnesses reach the generator."""
    if not rows:
        return {"stage": "no-witness", "detail": "no sufficient evidence found in the corpus for this generator"}
    if any(not r["in_topk"] for r in rows):
        lost = [r for r in rows if not r["in_topk"]]
        return {"stage": "retrieve", "detail": f"top-k cut at k={cfg.k}: witness rank(s) {[r['retrieve_rank'] for r in lost]}"}
    if any(not r["in_context"] for r in rows):
        lost = [r for r in rows if not r["in_context"]]
        demoted = cfg.rerank and all(r["retrieve_rank"] <= cfg.m for r in lost)
        return {"stage": "select", "detail": ("reranker demoted witness below the context cut" if demoted else f"context cut at m={cfg.m}")
                + f": rank(s) after {'rerank' if cfg.rerank else 'retrieval'} {[r['rerank_rank'] for r in lost]}"}
    return {"stage": "generate", "detail": "all witnesses reach the generator; the surrounding context changes its answer"}


# --------------------------------------------------------------------------------------------
# Refinement-based explanation
# --------------------------------------------------------------------------------------------
@dataclass
class Refinement:
    cfg: Config
    penalty: float
    context: tuple
    witness_ranks: dict
    verified: object = None
    answer: str = None

    def delta(self, base):
        d = []
        if abs(self.cfg.alpha - base.alpha) > 1e-12:
            d.append(f"alpha {base.alpha:g}->{self.cfg.alpha:.3f}".rstrip("0").rstrip("."))
        if self.cfg.k != base.k:
            d.append(f"k {base.k}->{self.cfg.k}")
        if self.cfg.rerank != base.rerank:
            d.append(f"rerank {'on' if base.rerank else 'off'}->{'on' if self.cfg.rerank else 'off'}")
        if self.cfg.m != base.m:
            d.append(f"m {base.m}->{self.cfg.m}")
        return ", ".join(d)


def propose(pipeline, question, base, witnesses, weights=PENALTY):
    """Penalty-ranked refinements under which every witness reaches the generator. No generator calls.

    For each depth threshold t the weight closest to the current one with K_W(alpha) <= t is taken
    (exact up to the 1e-3 offset from a breakpoint used in required_depth). Without reranking the
    family contains a minimum-penalty evidence-reaching configuration. With reranking the context also
    depends on the competitors admitted by (alpha, k), so the family (tightest k and unchanged k per
    weight) is a bounded heuristic; every member is checked exactly by executing the stages."""
    ix = pipeline.index
    b, e = pipeline.components(question)
    wpos = [ix.pos[w] for w in witnesses]
    curves = [RankCurve(b, e, p) for p in wpos]
    reps, need = required_depth(curves, base.alpha)
    # every context size 1..M_MAX is a threshold: for rerank=off the family below then contains a
    # minimum-penalty evidence-reaching configuration (the constraint depends on alpha only via K_W)
    thresholds = sorted(set(range(1, M_MAX + 1)) | {base.k, min(2 * base.k, K_MAX), 50, K_MAX})
    alphas = [base.alpha] + [a for a in nearest_alphas(reps, need, base.alpha, thresholds) if abs(a - base.alpha) > 1e-12]
    base_ctx = tuple(pipeline.stages(question, base)[2])
    out, seen_cfg = {}, set()

    def add(cfg):
        if cfg == base or cfg in seen_cfg:
            return
        seen_cfg.add(cfg)
        retrieved, ranked, context = pipeline.stages(question, cfg)
        if not all(w in context for w in witnesses):   # exact re-check (ties, rounding)
            return
        ctx = tuple(context)
        if ctx == base_ctx:
            return
        r = Refinement(cfg, penalty(base, cfg, weights), ctx, {w: ranked.index(w) + 1 for w in witnesses})
        if ctx not in out or (r.penalty, cfg.m) < (out[ctx].penalty, out[ctx].cfg.m):
            out[ctx] = r

    for a in alphas:
        order = pipeline.order(question, a)
        inv = {int(p): r for r, p in enumerate(order[:K_MAX], 1)}
        if any(p not in inv for p in wpos):
            continue
        depth = max(inv[p] for p in wpos)
        # rerank off: the context is the hybrid top-m
        if depth <= M_MAX:
            for m in range(depth, max(depth, base.m) + 1):
                add(Config(alpha=a, k=max(base.k, m), rerank=False, m=m))
        # rerank on: tightest k and (if possible) unchanged k
        for k in {depth, max(depth, base.k)}:
            top = [ix.ids[i] for i in order[:k]]
            ranked = pipeline.rerank(question, top)
            m_need = max(ranked.index(w) + 1 for w in witnesses)
            if m_need > M_MAX:
                continue
            for m in range(m_need, max(m_need, base.m) + 1):
                if m <= k:
                    add(Config(alpha=a, k=k, rerank=True, m=m))
    return sorted(out.values(), key=lambda r: (r.penalty, r.cfg.m, r.cfg.k, r.cfg.alpha))


def verify(pipeline, question, expected, refinements, meter, budget=None, max_verify=None, stop_at_first=True):
    """Replay refinements in penalty order; only the generator runs (retrieval/rerank are cached)."""
    best, n = None, 0
    for r in refinements:
        if (budget is not None and meter.calls >= budget) or (max_verify is not None and n >= max_verify):
            break
        g = pipeline.generate(question, list(r.context), meter, "verify")
        n += 1
        r.answer, r.verified = g["answer"], answer_match(g["answer"], expected)
        if r.verified and best is None:
            best = r
            if stop_at_first:
                break
    return best


def minimise(pipeline, question, expected, context, first, meter, budget=None):
    """1-minimal sufficient subset of a context from which the generator already derived the answer.

    Tries the hypothesis `first` alone, then leave-one-out (lowest-ranked passage first). Returns
    (witnesses, probe log, minimal?) -- minimal is False if the budget ran out before every removal was tried."""
    log = []
    left = lambda: budget is None or meter.calls < budget
    if left() and list(first) != list(context):
        g = pipeline.generate(question, list(first), meter, "probe")
        ok = answer_match(g["answer"], expected)
        log.append({"set": list(first), "answer": g["answer"], "ok": ok, "step": "isolate"})
        if ok:
            context = list(first)
    w, done = list(context), True
    for p in list(reversed(w)):
        if len(w) == 1:
            break
        if not left():
            done = False
            break
        trial = [x for x in w if x != p]
        g = pipeline.generate(question, trial, meter, "probe")
        ok = answer_match(g["answer"], expected)
        log.append({"set": trial, "answer": g["answer"], "ok": ok, "step": "shrink"})
        if ok:
            w = trial
    return w, log, done


def explain(pipeline, question, expected, base, meter, budget=None, witnesses=None, verify_witnesses=True, weights=PENALTY, max_verify=None, fallback=False,
            speculative=None, sizes=None, order=None, rounds=None, max_verify_first=None):
    """Full why-not explanation. `witnesses` may be given (document-level why-not, or gold oracle).

    Witness discovery (when witnesses are not given and verify_witnesses is set):
      1. speculative replay: the cheapest refinement that carries the top candidate into the context is
         executed first. If the generator now returns the expected answer, the failure is repaired with one
         call and the witness set is obtained by minimising that verified context.
      2. otherwise sufficiency probes on candidate prefixes (grow, then leave-one-out shrink).
      3. if the witness set admits no verified refinement, one more round looks for an alternative
         witness set among the remaining candidates (a sufficient passage may be unreachable or may only
         parrot the answer in isolation).
    fallback=True: if no witness-guided refinement is verified, the remaining generator-call budget
    is spent on witness-free penalty-ordered search (contexts already tried are skipped). The
    witness-guided outcome is kept separately in `repair`; the fallback outcome in `repair_fallback`."""
    t0 = time.perf_counter()
    speculative = SPECULATIVE if speculative is None else speculative
    rounds = ROUNDS if rounds is None else rounds
    max_verify_first = MAX_VERIFY_FIRST if max_verify_first is None else max_verify_first
    left = lambda: budget is None or meter.calls < budget
    stages = pipeline.stages(question, base)
    cands, probes, best, refs, spec, at, minimal, alternatives = [], [], None, None, None, None, True, []
    tp = tv = 0.0
    if witnesses is None:
        cands = candidates(pipeline, question, expected, order=order, alpha=base.alpha)
        if not verify_witnesses:                      # ablation: top candidate, no generator probes
            witnesses = [cands[0]["pid"]] if cands else []
        elif cands and speculative:
            h = [cands[0]["pid"]]
            refs_h = propose(pipeline, question, base, h, weights)
            if refs_h:
                best = verify(pipeline, question, expected, refs_h, meter, budget, max_verify=1)
                spec = {"hypothesis": h, "delta": refs_h[0].delta(base), "context": list(refs_h[0].context), "answer": refs_h[0].answer, "ok": best is not None}
                if best is not None:
                    at = meter.calls
                    witnesses, probes, minimal = minimise(pipeline, question, expected, list(best.context), h, meter, budget)
                    refs = refs_h if witnesses == h else [best]
        if witnesses is None:
            excluded, witnesses = set(), []
            for rnd in range(max(1, rounds)):
                w, _, log = discover(pipeline, question, expected, meter, budget, True, cands=[c for c in cands if c["pid"] not in excluded], sizes=sizes)
                probes += [{**p, "round": rnd + 1} for p in log]
                if not w:
                    break
                t = time.perf_counter()
                r = propose(pipeline, question, base, w, weights)
                tp += time.perf_counter() - t
                t = time.perf_counter()
                more = rnd + 1 < rounds and len(cands) - len(excluded) - len(w) > 0
                b = verify(pipeline, question, expected, r, meter, budget, max_verify_first if more else max_verify) if r else None
                tv += time.perf_counter() - t
                if b is not None or not witnesses:
                    if witnesses:                     # an earlier witness set is superseded by a repairable one
                        alternatives.append({"witnesses": witnesses, "n_feasible": len(refs), "tried": sum(x.verified is not None for x in refs)})
                    witnesses, refs = w, r
                else:
                    alternatives.append({"witnesses": w, "n_feasible": len(r), "tried": sum(x.verified is not None for x in r)})
                if b is not None:
                    best, at = b, meter.calls
                    break
                excluded |= set(w)
                if not left():
                    break
            if best is None and refs and left():      # no alternative helped: spend what is left on the first witness set
                t = time.perf_counter()
                best = verify(pipeline, question, expected, [x for x in refs if x.verified is None], meter, budget, max_verify)
                at = meter.calls if best is not None else None
                tv += time.perf_counter() - t
    t1 = time.perf_counter()
    rows = lineage(pipeline, question, base, witnesses, stages)
    pk = picky(base, rows)
    if refs is None:
        refs = propose(pipeline, question, base, witnesses, weights) if witnesses else []
        tp += time.perf_counter() - t1
        t = time.perf_counter()
        if refs:
            best = verify(pipeline, question, expected, refs, meter, budget, max_verify)
            at = meter.calls if best is not None else None
        tv += time.perf_counter() - t
    out = {"witnesses": list(witnesses), "candidates": cands, "probes": probes, "lineage": rows, "picky": pk, "refinements": refs, "speculative": spec,
           "alternatives": alternatives, "witness_minimal": minimal, "repair": best, "repair_at_call": at, "n_feasible": len(refs), "calls": meter.calls,
           "summary_guided": meter.summary(), "timing": {"total_s": time.perf_counter() - t0, "propose_s": tp, "verify_s": tv}}
    if fallback and best is None and budget is not None and meter.calls < budget:
        tried = {r.context for r in refs if r.verified is not None} | ({tuple(spec["context"])} if spec else set())
        if isinstance(fallback, str) and fallback.startswith("hyp+") and cands and verify_witnesses:
            # (a) unverified hypothesis: keep replaying refinements that carry the top candidate into the context
            fallback = fallback[4:]
            hyp = [r for r in propose(pipeline, question, base, [cands[0]["pid"]], weights) if r.context not in tried]
            hb = verify(pipeline, question, expected, hyp, meter, budget)
            tried |= {r.context for r in hyp if r.verified is not None}
            out["hypothesis_tried"] = sum(r.verified is not None for r in hyp)
            if hb is not None:
                out["repair_fallback"], out["fallback_tried"], out["fallback_at_call"], out["fallback_via"] = hb, [], meter.calls, "hypothesis"
                return out
        fb = blind_search(pipeline, question, expected, base, meter, budget, order=fallback if isinstance(fallback, str) else "penalty", weights=weights, skip=tried)
        out["repair_fallback"], out["fallback_tried"], out["fallback_at_call"] = fb["repair"], fb["tried"], (meter.calls if fb["repair"] is not None else None)
    return out


# --------------------------------------------------------------------------------------------
# Baselines: witness-free search over the same configuration space
# --------------------------------------------------------------------------------------------
def grid(base):
    out = [Config(alpha=a, k=k, rerank=r, m=m) for a in GRID["alpha"] for k in GRID["k"] for r in GRID["rerank"] for m in GRID["m"] if m <= k]
    return [c for c in out if c != base]


def ladder(base):
    """Folk 'retrieve more / read more' escalation."""
    steps = [(base.k, min(2 * base.m, M_MAX)), (min(2 * base.k, K_MAX), min(2 * base.m, M_MAX)), (min(2 * base.k, K_MAX), M_MAX),
             (min(4 * base.k, K_MAX), M_MAX), (K_MAX, M_MAX)]
    out = []
    for k, m in steps:
        c = Config(alpha=base.alpha, k=max(k, m), rerank=base.rerank, m=m)
        if c != base and c not in out:
            out.append(c)
    return out


def blind_search(pipeline, question, expected, base, meter, budget, order="penalty", weights=PENALTY, configs=None, skip=()):
    """Try configurations and call the generator for each new context until the answer matches.

    order='penalty': increasing penalty (finds the minimum-penalty repair on the grid if the budget
    allows); order='random': seeded shuffle; order='contains': penalty order, but contexts that contain
    the expected answer string first; configs: explicit list (ladder). Contexts already seen
    are skipped at no cost, so the baseline also benefits from stage-level reuse."""
    cands = list(configs) if configs is not None else grid(base)
    if configs is None:
        if order in ("penalty", "contains"):
            cands.sort(key=lambda c: (penalty(base, c, weights), c.m, c.k, c.alpha, not c.rerank))
        else:
            random.Random(digest([question, "blind-random"])).shuffle(cands)
    if order == "contains":
        # answer-string heuristic: configurations whose context literally contains the expected answer
        # come first (penalty order inside both groups). Needs no generator call and no witness.
        cands.sort(key=lambda c: (penalty(base, c, weights), c.m, c.k, c.alpha, not c.rerank))
        hit = {c: any(contains_answer(pipeline.index.passage(pid)["text"], expected) for pid in pipeline.stages(question, c)[2]) for c in cands}
        cands.sort(key=lambda c: not hit[c])
    seen = {tuple(pipeline.stages(question, base)[2])} | set(skip)
    tried = []
    for cfg in cands:
        if meter.calls >= budget:
            break
        ctx = tuple(pipeline.stages(question, cfg)[2])
        if ctx in seen:
            continue
        seen.add(ctx)
        g = pipeline.generate(question, list(ctx), meter, "search")
        ok = answer_match(g["answer"], expected)
        tried.append({"cfg": cfg.as_dict(), "answer": g["answer"], "ok": ok})
        if ok:
            return {"repair": Refinement(cfg, penalty(base, cfg, weights), ctx, {}, True, g["answer"]), "tried": tried, "calls": meter.calls}
    return {"repair": None, "tried": tried, "calls": meter.calls}
