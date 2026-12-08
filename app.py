"""Picky -- interactive why-not debugging of a RAG pipeline (Streamlit demo).

    bash scripts/demo.sh        # binds 127.0.0.1 only

Every generator call is real. Calls answered from the local call cache are labelled "replayed";
nothing in this app is mocked.
"""
import hashlib
import html
import json
import re
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from rag_audit.config import env, path
from rag_audit.demo_index import available as corpus_available, get_index
from rag_audit.demo_llm import connect, is_cache_only
from rag_audit import grounding
from rag_audit.whynot import engine
from rag_audit.whynot import followup as fair
from rag_audit.whynot.corpus import load_questions
from rag_audit.whynot.engine import RankCurve
from rag_audit.whynot.llm import LLM, Meter
from rag_audit.whynot.pipeline import Config, K_MAX, M_MAX, Pipeline
from rag_audit.whynot.textutil import answer_match, contains_answer, norm

st.set_page_config(page_title="Picky: why-not debugging for RAG", layout="wide",
                   initial_sidebar_state="collapsed" if st.query_params.get("sidebar") == "0" else "expanded")
STAGE_NAME = {"retrieve": "RETRIEVE (hybrid top-k)", "select": "SELECT (rerank + context cut)", "generate": "GENERATE", "no-witness": "none: no witness found"}


# ------------------------------------------------------------------ resources
@st.cache_resource(show_spinner="Loading index ...")
def index(name):
    return get_index(name)


@st.cache_resource(show_spinner="Connecting to generator ...", ttl=120)
def side_workers():
    """Parallel replays only when the budget guard has room for several worst-case reservations at once."""
    if spec.startswith("ollama:"):
        return 1
    try:
        from rag_audit import providers
        b = providers.budget()
        return 6 if float(b["cap_usd"]) - float(b["accounted_usd"]) >= 1.0 else 1
    except Exception:
        return 1


def llm(spec):
    return connect(spec)   # a CacheOnlyLLM if the provider catalogue or the model server is unreachable


def cached_specs():
    from rag_audit.whynot.llm import _db
    return [r[0] for r in _db().execute("SELECT spec FROM calls GROUP BY spec ORDER BY COUNT(*) DESC LIMIT 4")]


@st.cache_data(ttl=300)
def generators():
    out = []
    try:
        import requests
        tags = requests.get(env("OLLAMA_BASE_URL").rstrip("/") + "/api/tags", timeout=8).json()["models"]
        local = {m["name"] for m in tags if m.get("details", {}).get("format") == "gguf" and "embed" not in m["name"]}
        out += ["ollama:" + n for n in ("qwen2.5:7b", "qwen2.5:14b", "gemma3:12b", "llama3.1:latest", "mistral-small3.1:latest") if n in local]
    except Exception:
        pass
    if env("OPENROUTER_API_KEY") and env("OPENROUTER_ENABLED", "1") == "1":
        out += ["openrouter:" + m for m in (env("DEMO_REMOTE_MODELS") or "openai/gpt-4o-mini").split(",")]
    return out


@st.cache_data
def examples(ds):
    f = path("demo/examples.json")
    ex = json.loads(f.read_text()).get(ds, []) if f.exists() else []
    qs = {q["id"]: q for q in load_questions(ds, "dev")}
    return [{**qs[e["id"]], "note": e.get("note", "")} for e in ex if e["id"] in qs]


def esc(text, answers=()):
    t = re.sub(r"([\\`*_{}\[\]<>#|$~])", r"\\\1", text)
    for a in answers:
        if a and norm(a) not in ("yes", "no"):
            t = re.sub(f"({re.escape(a)})", r"**:red[\1]**", t, flags=re.I)
    return t


def badge(rec):
    return "replayed from call cache" if rec.get("cached") else "fresh generator call"


class FreshLLM:
    """The same generator with the persistent call cache switched off: every distinct call of this
    browser session is sent to the model (identical calls inside the session are issued once)."""

    def __init__(self, inner, store):
        self.inner, self.store = inner, store
        self.spec, self.provider, self.name, self.identity = inner.spec, inner.provider, inner.name, inner.identity
        self.last_reused = False

    def chat(self, messages, max_tokens=96, meter=None, purpose="generate", json_mode=True):
        key = "fresh-" + hashlib.sha256(json.dumps([self.spec, messages, max_tokens, json_mode], ensure_ascii=False).encode()).hexdigest()
        self.last_reused = key in self.store
        if self.last_reused:
            rec = dict(self.store[key], cached=False)
        else:
            rec = self.inner._call(messages, max_tokens, json_mode, key)
            rec["key"] = key
            self.store[key] = dict(rec)
            rec["cached"] = False
        if meter is not None:
            rec["new_for_meter"] = meter.add(purpose, rec)
        return rec


class DemoPipeline(Pipeline):
    """Pipeline that tallies fresh and replayed generator calls and their time for display."""

    def __init__(self, ix_, llm_):
        super().__init__(ix_, llm_)
        self.tally = {"fresh": 0, "replayed": 0, "session": 0, "seconds": 0.0, "keys": set()}

    def generate(self, question, pids, meter=None, purpose="generate"):
        t = time.perf_counter()
        g = super().generate(question, pids, meter, purpose)
        if g["key"] not in self.tally["keys"]:
            self.tally["keys"].add(g["key"])
            self.tally["replayed" if g["cached"] else "session" if getattr(self.llm, "last_reused", False) else "fresh"] += 1
            self.tally["seconds"] += time.perf_counter() - t
        return g

    def snapshot(self):
        self.tally["keys"] = set()     # distinct calls are counted per measured segment
        return {k: self.tally[k] for k in ("fresh", "replayed", "session", "seconds")}


def calls_note(before, after):
    f, r, sec = after["fresh"] - before["fresh"], after["replayed"] - before["replayed"], after["seconds"] - before["seconds"]
    ses = after["session"] - before["session"]
    return f"{f} fresh generator call(s), {r} replayed from the call cache" + (f", {ses} already issued in this session" if ses else "") + f" · generator time {sec:.1f} s"


def title(pid):
    return html.unescape(ix.passage(pid)["title"])


# ------------------------------------------------------------------ sidebar
QP = st.query_params


def qp(name, default, cast=float):
    try:
        return cast(QP[name]) if name in QP else default
    except (ValueError, TypeError):
        return default


datasets = [d for d in ("hotpot", "squad") if corpus_available(d)]   # dense index, or the stored scores of the demonstration pack
if not datasets:
    st.error("No corpus is prepared. Run `python scripts/prepare_demo.py` for the prepared demonstration, or build a corpus and its index (docs/REPRODUCE.md).")
    st.stop()
with st.sidebar:
    st.header("Pipeline under inspection")
    ds = st.selectbox("Corpus", datasets, index=datasets.index(QP["corpus"]) if QP.get("corpus") in datasets else 0,
                      format_func=lambda d: {"hotpot": "HotpotQA pooled Wikipedia paragraphs", "squad": "SQuAD v1.1 paragraphs"}[d])
    gens = generators()
    gens += [g for g in cached_specs() if g not in gens]   # generators known only from the call cache can still be replayed
    if not gens:
        st.error("No generator reachable and the call cache is empty. Check OLLAMA_BASE_URL in .env.")
        st.stop()
    spec = st.selectbox("Generator", gens, index=gens.index(QP["gen"]) if QP.get("gen") in gens else 0)
    st.caption("retrieve(alpha, k) → rerank → select(m) → generate")
    alpha = st.slider("alpha  (0 = BM25 only, 1 = dense only)", 0.0, 1.0, min(1.0, max(0.0, qp("alpha", 0.5))), 0.05)
    k = st.slider("k  retrieval depth", 1, K_MAX, min(K_MAX, max(1, qp("k", 20, int))))
    rerank = st.toggle("cross-encoder rerank", qp("rerank", 1, int) == 1)
    m = st.slider("m  passages in context", 1, M_MAX, min(M_MAX, max(1, qp("m", 4, int))))
    with st.expander("Penalty of a refinement"):
        st.caption("penalty = w_alpha·|Δalpha| + w_k·|Δk|/k + w_m·|Δm|/m + w_rerank·[toggled]")
        W = {"alpha": st.slider("w_alpha", 0.0, 2.0, engine.PENALTY["alpha"], 0.05), "k": st.slider("w_k", 0.0, 2.0, engine.PENALTY["k"], 0.05),
             "m": st.slider("w_m", 0.0, 2.0, engine.PENALTY["m"], 0.05), "rerank": st.slider("w_rerank", 0.0, 2.0, engine.PENALTY["rerank"], 0.05)}
    budget = st.slider("Generator-call budget per why-not question", 2, 20, 10)
    use_cache = st.toggle("replay known generator calls from the call cache", qp("cache", 1, int) == 1,
                          help="Off: every generator call of this session is sent to the model, also for the prepared examples.")

ix = index(ds)
if "fresh_store" not in st.session_state:
    st.session_state["fresh_store"] = {}
G = llm(spec)
OFFLINE = is_cache_only(G)   # an attribute, not isinstance: this script is re-executed for every session
if OFFLINE:
    st.warning(f"**Cache-only mode.** The generator `{spec}` could not be reached ({G.reason}). Generator calls recorded earlier are replayed from the "
               "local call cache, so the prepared examples work; any new generator call fails with a message. The connection is retried every two minutes.")
P = DemoPipeline(ix, G if (use_cache or OFFLINE) else FreshLLM(G, st.session_state["fresh_store"]))
try:
    base = Config(alpha=alpha, k=max(k, m), rerank=rerank, m=m)
except ValueError as e:
    st.error(str(e)); st.stop()

st.title("Picky: ask your RAG pipeline *why not?*")
st.caption(f"{len(ix.ids):,} passages · generator {spec} · configuration: {base.label()}")

# ------------------------------------------------------------------ question
ex = examples(ds)
c1, c2 = st.columns([3, 2])
with c1:
    pick = st.selectbox("Example from the development split (selected for illustration) or type your own below", [None] + ex,
                        format_func=lambda e: "— your own question —" if e is None else e["question"] + (f"   [{e['note']}]" if e["note"] else ""))
    question = st.text_input("Question", pick["question"] if pick else "", key=f"q_{pick['id'] if pick else 'own'}")
with c2:
    st.write("")
    st.write("")
    expected = st.text_input("Answer you expected (for the why-not question)", pick["answers"][0] if pick else "", key=f"a_{pick['id'] if pick else 'own'}")
if not question.strip():
    st.info("Pick an example or type a question to run the pipeline.")
    st.stop()
question, expected = question.strip(), expected.strip()
key = json.dumps([ds, spec, base.as_dict(), question, use_cache])

if st.button("① Run pipeline", type="primary") or st.session_state.get("run_key") == key:
    if st.session_state.get("run_key") != key:
        with st.spinner("Running retrieve → rerank → select → generate ..."):
            try:
                trace = P.run(question, base)
            except Exception as e:   # never invent a result: say what is missing
                if "demonstration pack" in str(e):
                    st.error("This question is not part of the demonstration pack, and the full dense index of this corpus is not installed. The prepared examples "
                             "work without it; for your own questions build the index first (docs/REPRODUCE.md). No result is shown.")
                elif "embedding" in str(e).lower():
                    st.error("This question is new, and its embedding could not be computed because the embedding server is unreachable "
                             f"({str(e)[:120]}). Questions that were asked before, including the prepared examples, do not need it.")
                else:
                    st.error(("This run needs a generator call that is not in the call cache, and the generator is unreachable "
                              "(cache-only mode). No result is shown.") if "cache-only mode" in str(e) else
                             f"The pipeline could not be run ({type(e).__name__}: {str(e)[:200]}). No result is shown.")
                st.stop()
            st.session_state.update(run_key=key, trace=trace, why=None, why_key=None, blind=None, manual=None)
tr = st.session_state.get("trace") if st.session_state.get("run_key") == key else None
if not tr:
    st.stop()

ok = bool(expected) and answer_match(tr["answer"], [expected])
a, b = st.columns([2, 3])
with a:
    st.subheader("Pipeline answer")
    (st.success if ok else st.error)(f"**{tr['answer']}**" + (f"   (expected: {expected})" if expected and not ok else ""))
    st.caption(badge(tr) + f" · {tr.get('prompt_tokens')} prompt tokens")
with b:
    st.subheader("Context handed to the generator")
    for i, pid in enumerate(tr["context"], 1):
        p = ix.passage(pid)
        st.markdown(f"**[{i}] {esc(title(pid))}** — {esc(p['text'][:230], [expected])}{'…' if len(p['text']) > 230 else ''}")
with st.expander(f"Stage outputs: retrieved top-{base.k} and reranked order"):
    bq, eq = P.components(question)
    rows = [{"retrieve rank": r, "rerank rank": tr["ranked"].index(pid) + 1, "in context": pid in tr["context"], "title": title(pid),
             "bm25 (norm)": round(float(bq[ix.pos[pid]]), 3), "dense (norm)": round(float(eq[ix.pos[pid]]), 3),
             "hybrid": round(float(base.alpha * eq[ix.pos[pid]] + (1 - base.alpha) * bq[ix.pos[pid]]), 3)} for r, pid in enumerate(tr["retrieved"], 1)]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=240)

# ------------------------------------------------------------------ why-not
st.divider()
if not expected:
    st.info("Enter the answer you expected to ask a why-not question.")
    st.stop()
if ok:
    st.success("The pipeline already returns the expected answer: nothing to explain. Change the configuration or the expected answer to pose a why-not question.")
    st.stop()

wkey = json.dumps([key, expected, W, budget])
col_a, col_b = st.columns([2, 3])
with col_a:
    go = st.button(f"② Why not “{expected}”?", type="primary")
with col_b:
    cand_doc = st.text_input("…or ask about a document: title of a passage you expected in the context (optional)", "", key="doc_" + key)
if go:
    wit = None
    if cand_doc.strip():
        hits = [p["id"] for p in ix.passages if norm(html.unescape(p["title"])) == norm(cand_doc)]
        if not hits:
            st.warning("No passage with that exact title; using answer-based witness discovery instead.")
        wit = hits[:1] or None
    with st.spinner("Discovering witnesses, tracing lineage, computing and verifying refinements ..."):
        meter = Meter()
        t0, snap = time.perf_counter(), P.snapshot()
        try:
            res = engine.explain(P, question, [expected], base, meter, budget=budget, witnesses=wit, weights=W)
        except Exception as e:   # provider or budget-guard failure: show it, never invent a result
            st.error(f"The explanation could not be completed ({type(e).__name__}: {str(e)[:200]}). No result is shown; switch to the local generator or retry.")
            st.stop()
        res["user_witness"] = bool(wit)
        res["calls_note"] = calls_note(snap, P.snapshot()) + f" · explanation computed in {time.perf_counter() - t0:.1f} s"
        st.session_state.update(why=res, why_key=wkey, why_meter=meter.summary(), blind=None, side=None)
res = st.session_state.get("why") if st.session_state.get("why_key") == wkey else None
if not res:
    st.stop()
ms = st.session_state["why_meter"]
pk = res["picky"]

st.subheader("Why-not explanation")
x1, x2, x3 = st.columns(3)
x1.metric("① Witnesses", len(res["witnesses"]))
x2.metric("② Picky operator", pk["stage"].upper())
x3.metric("Generator calls used", f"{ms['calls']} / {budget}", help=f"probes {ms['by_purpose'].get('probe', 0)}, replays of refinements {ms['by_purpose'].get('verify', 0)}",
          delta=f"repaired at call {res['repair_at_call']}" if res.get("repair_at_call") else None, delta_color="off")
st.caption(res.get("calls_note", ""))

if not res["witnesses"]:
    st.warning("**No witness found.** None of the probed candidate sets lets this generator derive the expected answer "
               f"({len(res['probes'])} sufficiency probes over the best {len(res['candidates'])} candidate passages failed). In our held-out runs, "
               "configuration search rarely repaired such failures: the corpus may lack the evidence, the expected answer may be worded "
               "differently from what the evidence supports, or the generator cannot use the evidence.")
    st.table(pd.DataFrame([{"step": pr["step"], "passages given to the generator alone": ", ".join(title(x) for x in pr["set"]), "generator answer": pr["answer"],
                            "derives expected answer": "yes" if pr["ok"] else "no"} for pr in res["probes"]]).set_index("step"))
    tri = grounding.triage([pr for pr in res["probes"] if pr.get("step") == "grow" and pr.get("round", 1) == 1])
    if tri["class"] == "stable-alternative":
        st.info(f"**Triage: stable alternative answer.** On {round(tri['share'] * tri['probes'])} of {tri['probes']} probes the generator read **{esc(tri['answer'])}** from the evidence, "
                f"not “{esc(expected)}”. Check the expected answer first: it may be another wording of this answer, or the corpus may not support it. "
                "No change of k, alpha or m is proposed.")
    elif tri["class"] == "abstains":
        st.info("**Triage: the generator abstains.** It answered “unknown” on every probe: no candidate passage carries usable evidence for the expected answer "
                "(a gap in the corpus, or evidence that the candidate search does not reach).")
    elif tri["class"] == "unstable":
        st.info("**Triage: unstable answers.** The generator's answer changes from probe to probe and never becomes the expected one: the candidates are related but inconclusive.")
    with st.expander("Candidate passages that were probed"):
        for c in res["candidates"]:
            p = ix.passage(c["pid"])
            st.markdown(f"- **{esc(title(c['pid']))}** {'(contains the answer string) ' if c['has_answer'] else ''}— {esc(p['text'][:200], [expected])}…")
rep = None
if res["witnesses"]:

    left, right = st.columns([5, 4])
    with left:
        st.markdown("**① Evidence — document named by the user** (assumed to carry the answer; not verified by probes)" if res.get("user_witness")
                    else "**① Evidence — witnesses:** passages from which this generator derives the expected answer")
        for w in res["witnesses"]:
            p = ix.passage(w)
            st.markdown(f"**{esc(title(w))}** — {esc(p['text'][:90], [expected])}{'…' if len(p['text']) > 90 else ''}")
        st.markdown("**② Operator — lineage of the witnesses**")
        (st.error if pk["stage"] != "generate" else st.warning)(f"**Picky operator: {STAGE_NAME[pk['stage']]}** — {pk['detail']}")
        lin = pd.DataFrame([{"witness": html.unescape(r["title"]), f"rank after retrieve (k={base.k})": str(r["retrieve_rank"]) + ("" if r["in_topk"] else "  ✂"),
                             f"rank after rerank (m={base.m})": (str(r["rerank_rank"]) + ("" if r["in_context"] else "  ✂")) if r["rerank_rank"] else "—",
                             "in context": "yes" if r["in_context"] else "NO"} for r in res["lineage"]])
        st.dataframe(lin, hide_index=True, width="stretch")
    with right:
        bq, eq = P.components(question)
        grid = np.round(np.linspace(0, 1, 201), 4)
        curve = pd.concat([pd.DataFrame({"alpha": grid, "rank": RankCurve(bq.copy(), eq.copy(), ix.pos[w]).rank(grid), "witness": title(w)}) for w in res["witnesses"]])
        curve["rank"] = curve["rank"].clip(upper=3000)
        lines = alt.Chart(curve).mark_line(interpolate="step-after", strokeWidth=2).encode(
            x=alt.X("alpha:Q", title="hybrid weight alpha  (0 = BM25 only, 1 = dense only)"), y=alt.Y("rank:Q", scale=alt.Scale(type="log"), title="witness rank (log scale)"),
            color=alt.Color("witness:N", legend=alt.Legend(orient="top", title=None)))
        cut = alt.Chart(pd.DataFrame({"y": [base.k]})).mark_rule(color="black", strokeDash=[4, 3]).encode(y="y:Q")
        cur = alt.Chart(pd.DataFrame({"x": [base.alpha]})).mark_rule(color="gray", strokeWidth=2).encode(x="x:Q")
        layers = [lines, cut, cur]
        if res["repair"] is not None and abs(res["repair"].cfg.alpha - base.alpha) > 1e-9:
            layers.append(alt.Chart(pd.DataFrame({"x": [res["repair"].cfg.alpha]})).mark_rule(color="#c0392b", strokeWidth=2).encode(x="x:Q"))
        st.markdown("**Why-not sweep (exact, no generator call):** witness rank as a step function of the retrieval weight")
        st.altair_chart(alt.layer(*layers).properties(height=215), width="stretch")
        st.caption(f"Grey: current alpha · dashed: top-k cut (k={base.k}) · red: verified refinement")
    refs = res["refinements"]
    rep = res["repair"]
    st.markdown(f"**③ Refinement — {len(refs)} evidence-reaching configuration(s), computed with 0 generator calls; verified by replaying only the generator, cheapest first**")
    if rep is not None:
        st.success(f"**Cheapest verified refinement: {rep.delta(base)}**  (penalty {rep.penalty:.3f})  →  answer **{rep.answer}**")
    elif refs:
        st.warning("No refinement was verified within the budget: the evidence reaches the generator, but its answer does not become the expected one.")
    else:
        st.warning(f"No configuration within the bounds (k ≤ {K_MAX}, m ≤ {M_MAX}) lets every witness reach the generator.")
    if refs:
        table = pd.DataFrame([{"change to configuration": r.delta(base), "penalty": round(r.penalty, 3), "context size": r.cfg.m,
                               "witness position": ", ".join(str(r.context.index(w) + 1) for w in res["witnesses"] if w in r.context),
                               "verified by replay": {True: "✅ yes", False: "❌ no", None: "· not run"}[r.verified], "generator answer": r.answer or ""} for r in refs])
        shown = max(3, max((i + 1 for i, r in enumerate(refs[:8]) if r.verified is not None), default=0))
        st.dataframe(table.head(shown), hide_index=True, width="stretch")
        if len(refs) > shown:
            with st.expander(f"All {len(refs)} evidence-reaching configurations, by penalty"):
                st.dataframe(table, hide_index=True, width="stretch")
    # ---- controls: is the witness the reason for the answer?
    ckey = json.dumps([wkey, "controls", None if rep is None else list(rep.context)])
    n_ctrl = 4 + (2 if rep is not None else 0)
    st.markdown("**④ Controls — is the witness the reason for the answer?** Replays without the witness"
                + (", and of the repaired context with the witness taken out" if rep is not None else ""))
    if st.button(f"④ Run controls (up to {n_ctrl} generator calls)"):
        with st.spinner("Replaying the generator without the witness ..."):
            cm = Meter()
            try:
                g = P.generate(question, list(res["witnesses"]), cm, "control")
                cert = grounding.certificate(P, question, [expected], res["witnesses"], list(rep.context) if rep is not None else None, m=base.m, meter=cm)
            except Exception as e:   # provider, budget-guard or cache-only refusal: show it, never invent a result
                st.error(("The controls need generator calls that are not in the call cache, and the generator is unreachable (cache-only mode). No result is shown.")
                         if "cache-only mode" in str(e) else f"The controls could not be completed ({type(e).__name__}: {str(e)[:200]}). No result is shown.")
                st.stop()
            cert["alone"] = {"answer": g["answer"], "ok": answer_match(g["answer"], [expected])}
            cert["calls"] = cm.calls
            st.session_state.update(cert=cert, cert_key=ckey)
    cert = st.session_state.get("cert") if st.session_state.get("cert_key") == ckey else None
    if cert:
        yn = lambda o: "yes" if o else "no"
        c_ = cert["controls"]
        rows = [("witness alone", ", ".join(title(w) for w in res["witnesses"]), cert["alone"]),
                ("no passage", "—", c_["empty"]),
                (f"{len(c_['irrelevant']['context'])} unrelated passages", ", ".join(title(x) for x in c_["irrelevant"]["context"]), c_["irrelevant"]),
                ("closed book (own knowledge)", "—", c_["closed_book"])]
        at = cert.get("attribution") or {}
        if "without_w" in at:
            rows.append(("repaired context without the witness", f"the other {len(rep.context) - at['witnesses_in_context']} of its {len(rep.context)} passages", at["without_w"]))
        if "placebo" in at:
            rows.append(("repaired context without a placebo passage", "removed: " + ", ".join(title(x) for x in at["placebo"]["removed"]), at["placebo"]))
        st.table(pd.DataFrame([{"replay": a_, "passages given to the generator": b_, "generator answer": c["answer"], "expected?": yn(c["ok"])} for a_, b_, c in rows]).set_index("replay"))
        grounded = cert["alone"]["ok"] and not c_["empty"]["ok"] and not c_["irrelevant"]["ok"]
        msg = [("**Context-grounded:** the expected answer appears with the witness and under neither context-free control."
                if grounded else "**Not context-grounded:** " + ("the witness alone does not yield the expected answer."
                                                                 if not cert["alone"]["ok"] else "the generator returns the expected answer without the witness."))]
        if c_["closed_book"]["ok"]:
            msg.append("Asked for its own knowledge, the generator also knows this answer: the witness is sufficient, but the answer may be parametric.")
        if "without_w" in at:
            msg.append(f"**The witness is a counterfactual cause of the repair:** without it, the repaired context yields “{esc(at['without_w']['answer'])}”."
                       if at["attributed"] else "The repaired context yields the expected answer even without the witness: other passages carry it as well.")
        (st.success if grounded and at.get("attributed", True) else st.warning)(" ".join(msg))
        st.caption(f"{cert['calls']} distinct generator call(s) for the controls")
    specul = res.get("speculative")
    if specul or res["probes"]:
        n_probe = len(res["probes"])
        with st.expander(f"How the witnesses were found: {'speculative replay' if specul else ''}{' + ' if specul and n_probe else ''}{f'{n_probe} sufficiency probe(s)' if n_probe else ''}; no gold labels used"):
            if specul:
                st.markdown(f"**Speculative replay** — cheapest refinement that carries the top candidate *{esc(title(specul['hypothesis'][0]))}* into the context "
                            f"(`{specul['delta']}`): generator answered **{esc(specul['answer'] or '')}** → {'expected answer: repaired with this call; the verified context was then minimised' if specul['ok'] else 'not the expected answer; falling back to sufficiency probes'}.")
            if n_probe:
                st.dataframe(pd.DataFrame([{"step": pr["step"] + (f" (witness round {pr['round']})" if pr.get("round", 1) and pr.get("round", 1) > 1 else ""),
                                            "passages given to the generator alone": ", ".join(title(x) for x in pr["set"]), "generator answer": pr["answer"],
                                            "derives expected answer": "yes" if pr["ok"] else "no"} for pr in res["probes"]]), hide_index=True, width="stretch")
            for alt_w in res.get("alternatives") or []:
                st.caption("Another sufficient passage set, " + ", ".join(title(x) for x in alt_w["witnesses"]) + f", was also examined: {alt_w['n_feasible']} evidence-reaching configuration(s), "
                           f"{alt_w['tried']} replayed, none verified.")
    elif res["witnesses"]:
        st.caption("Document named by the user (document-level why-not): no probes were run, so the document is not a verified witness.")
    if rep is not None:
        with st.expander("Before / after context", expanded=False):
            l, r_ = st.columns(2)
            with l:
                st.markdown(f"**Before** `{base.label()}` · answer: :red[{esc(tr['answer'])}]")
                for pid in tr["context"]:
                    st.markdown(("- " if pid in rep.context else "- ~~") + esc(title(pid)) + ("" if pid in rep.context else "~~"))
            with r_:
                st.markdown(f"**After** `{rep.cfg.label()}` · answer: :green[{esc(rep.answer)}]")
                for pid in rep.context:
                    tag = " ⬅ witness" if pid in res["witnesses"] else (" (new)" if pid not in tr["context"] else "")
                    st.markdown(f"- {esc(title(pid))}{tag}")
    st.download_button("Export explanation (JSON)", json.dumps({
        "question": question, "expected": expected, "generator": spec, "base_config": base.as_dict(), "baseline_answer": tr["answer"],
        "witnesses": res["witnesses"], "probes": res["probes"], "lineage": res["lineage"], "picky": pk,
        "controls": st.session_state.get("cert") if st.session_state.get("cert_key") == json.dumps([wkey, "controls", None if rep is None else list(rep.context)]) else None, "calls": ms, "calls_note": res.get("calls_note"),
        "refinements": [{"config": r.cfg.as_dict(), "delta": r.delta(base), "penalty": r.penalty, "verified": r.verified, "answer": r.answer} for r in refs]},
        indent=2), file_name="picky_explanation.json", mime="application/json")

# ------------------------------------------------------------------ side effects of the refinement
if rep is not None:
    st.markdown("##### ④ Side effects: does this refinement break other questions?")
    n_suite = st.slider("Regression suite: first N questions of the development split (other than this one)", 5, 40, 15, 5)
    if st.button("Replay the regression suite under the refined configuration"):
        from concurrent.futures import ThreadPoolExecutor
        suite = [q for q in load_questions(ds, "dev") if q["question"] != question][:n_suite]

        def one(q):
            Pq = Pipeline(ix, P.llm)   # shares the generator (and the cache setting) of this session
            before = Pq.run(q["question"], base)
            ctx = Pq.stages(q["question"], rep.cfg)[2]
            after = before if ctx == before["context"] else Pq.generate(q["question"], ctx)
            return {"question": q["question"], "reference": q["answers"][0], "before": before["answer"], "after": after["answer"],
                    "context changed": ctx != before["context"], "ok_before": answer_match(before["answer"], q["answers"]), "ok_after": answer_match(after["answer"], q["answers"])}
        with st.spinner(f"Replaying {len(suite)} questions under both configurations ..."):
            try:
                with ThreadPoolExecutor(side_workers()) as pool:
                    st.session_state["side"] = (wkey, list(pool.map(one, suite)))
            except Exception as e:
                st.error(f"The regression suite could not be replayed ({type(e).__name__}: {str(e)[:200]}).")
    sd = st.session_state.get("side")
    if sd and sd[0] == wkey:
        rows = sd[1]
        broke, fixed = sum(r["ok_before"] and not r["ok_after"] for r in rows), sum(r["ok_after"] and not r["ok_before"] for r in rows)
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Questions replayed", len(rows)); s2.metric("Contexts changed", sum(r["context changed"] for r in rows))
        s3.metric("Broken by the refinement", broke); s4.metric("Additionally fixed", fixed)
        (st.success if broke == 0 else st.warning)(f"`{rep.delta(base)}` " + ("breaks none of the replayed questions." if broke == 0 else f"repairs this question but breaks {broke} other(s). A small penalty does not guarantee few side effects: check before adopting a refinement."))
        show = [r for r in rows if r["ok_before"] != r["ok_after"]]
        if show:
            st.dataframe(pd.DataFrame([{"question": r["question"], "reference": r["reference"], "before": r["before"], "after": r["after"],
                                        "effect": "BROKEN" if r["ok_before"] else "fixed"} for r in show]), hide_index=True, width="stretch")

# ------------------------------------------------------------------ comparison and manual what-if
st.divider()
g1, g2 = st.columns(2)
with g1:
    st.subheader("Compare: witness-free search")
    space = st.radio("Search space of the witness-free searches", ("fine", "grid"), horizontal=True,
                     format_func=lambda v: {"fine": f"fine space ({len(fair.fine_space(base)):,} configurations)", "grid": f"evaluation grid ({len(engine.grid(base))} configurations)"}[v])
    st.caption("Same call budget, no witnesses. **Blind** tries configurations in penalty order; **AnsStr** tries first those whose context contains the expected answer string. "
               + ("Fine space: alpha in steps of 0.05, every context size m ≤ 10, depths k from 1 to 100." if space == "fine" else
                  "Evaluation grid: alpha ∈ {0, .25, .5, .75, 1}, k ∈ {5, 10, 20, 50, 100}, m ∈ {1, 2, 3, 4, 6, 8, 10}; it cannot express, e.g., m = 5 or k < 5, which Picky can propose.")
               + " Picky's refinements use exact weights, any k and any m.")
    if st.button("Run witness-free search"):
        with st.spinner("Searching ..."):
            try:
                outb = []
                cfgs = sorted(fair.fine_space(base) if space == "fine" else engine.grid(base), key=lambda c: (engine.penalty(base, c, W), c.m, c.k, c.alpha, not c.rerank))
                memo = fair._Memo(P)
                for order in ("penalty", "contains"):
                    bm, snap = Meter(), P.snapshot()
                    outb.append((engine.blind_search(memo, question, [expected], base, bm, budget, order=order, weights=W, configs=list(cfgs)), bm.summary(), calls_note(snap, P.snapshot())))
                st.session_state["blind"] = (wkey, outb, space)
            except Exception as e:
                st.error(f"Search could not be completed ({type(e).__name__}: {str(e)[:200]}).")
    bl = st.session_state.get("blind")
    if bl and bl[0] == wkey:
        st.caption("Searched: " + ("fine space" if bl[2] == "fine" else "evaluation grid"))
        for name, (o, summ, note) in zip(("Blind (penalty order)", "AnsStr (answer string first)"), bl[1]):
            r = o["repair"]
            st.write(f"{name}: **{summ['calls']} generator calls**, " + (f"repair `{r.delta(base)}` (penalty {r.penalty:.3f})" if r else "**no repair within budget**"))
            st.caption(note)
        rp = res["repair"]
        st.write(f"Picky: **{ms['calls']} generator calls**, " + (f"repair `{rp.delta(base)}` (penalty {rp.penalty:.3f})" + (f" at call {res['repair_at_call']}" if res.get("repair_at_call") else "") if rp else "no verified repair")
                 + (", plus the explanation (witnesses, picky operator)." if res["witnesses"] else "; verdict *no witness found*: it stopped instead of searching."))
with g2:
    st.subheader("Manual what-if (intervention)")
    st.caption("Edit the context yourself and replay only the generator.")
    pool = list(dict.fromkeys(tr["context"] + res["witnesses"] + [c["pid"] for c in res["candidates"][:4]]))
    chosen = st.multiselect("Passages handed to the generator", pool, default=tr["context"], format_func=lambda pid: title(pid) + (" ⬅ witness" if pid in res["witnesses"] else ""))
    if st.button("Replay generator on this context") and chosen:
        with st.spinner("Generating ..."):
            try:
                st.session_state["manual"] = (wkey, P.generate(question, chosen), [title(x) for x in chosen])
            except Exception as e:
                st.error(f"The generator call failed ({type(e).__name__}: {str(e)[:200]}).")
    mn = st.session_state.get("manual")
    if mn and mn[0] == wkey:
        good = answer_match(mn[1]["answer"], [expected])
        (st.success if good else st.error)(f"Answer on the edited context ({len(mn[2])} passage(s): {', '.join(mn[2])}): **{mn[1]['answer']}** · {badge(mn[1])}")
