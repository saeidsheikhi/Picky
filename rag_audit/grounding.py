"""Grounding certificate for why-not witnesses, and triage of failures without a witness.

Added in the improvement phase after the round-5 baseline. The search engine in
`rag_audit/whynot/` is frozen and is not changed; this module only replays the generator on
contexts that the engine never issues, and reads the engine's probe log.

Certificate. A witness set W of a why-not question (q, expected) is *sufficient* by construction:
the generator returns the expected answer from W alone. Sufficiency does not show that W is the
reason for the answer: a generator may know the answer without any passage. The certificate adds
three replays, all through the same content-addressed call cache:

  empty       generate(q, [])                 pipeline prompt, no passage
  irrelevant  generate(q, I)                  pipeline prompt, |I| = m passages far down the ranking
  closed-book the question alone under a prompt that asks for the model's own knowledge

and, for a verified repair with context C that contains W,

  without-W   generate(q, C \\ W)             leave-witness-out: is W a counterfactual cause of the
                                              repaired answer in the sense of Meliou et al. (2010)?
  placebo     generate(q, C \\ P)             P: as many non-witness passages of C, chosen by a seeded
                                              shuffle; controls for "any removal breaks the answer"

W is *context-grounded* if the expected answer appears under neither `empty` nor `irrelevant`.
A repair is *attributed to W* if the expected answer disappears under `without-W`.

Triage. When no witness is found, the probe log still carries information at no extra call:
  abstains            every probe answer is "unknown" (the generator found nothing usable)
  stable-alternative  one answer other than "unknown" is returned on at least three quarters of
                      the probes: the generator consistently reads a different answer from the
                      evidence, so the expected answer may be a paraphrase of it or may be wrong
  unstable            anything else
"""
import random
from collections import Counter

from .whynot.textutil import answer_match, contains_answer, digest, norm

IRRELEVANT_RANK = 20000          # passages at ranks 20000.. of the hybrid order (alpha 0.5) serve as irrelevant context
STABLE_SHARE = 0.75
CLOSED_BOOK = ("Answer the question from your own knowledge; no documents are provided. Reply with one JSON object: "
               "{\"answer\": \"<the shortest exact answer: a name, date, number, short phrase, or yes/no>\"}. "
               "If you do not know the answer, reply {\"answer\": \"unknown\"}.")


def irrelevant(pipeline, question, n, exclude=()):
    order = pipeline.order(question, 0.5)
    out, i = [], min(IRRELEVANT_RANK, max(0, len(order) - n - len(exclude) - 1))
    while len(out) < n and i < len(order):
        pid = pipeline.index.ids[order[i]]
        if pid not in exclude:
            out.append(pid)
        i += 1
    return out


def closed_book(pipeline, question, meter=None):
    from .whynot.llm import parse_answer
    rec = pipeline.llm.chat([{"role": "system", "content": CLOSED_BOOK}, {"role": "user", "content": f"Question: {question}"}], meter=meter, purpose="control")
    return parse_answer(rec["text"])[0]


def controls(pipeline, question, expected, m=4, meter=None, exclude=()):
    """The three context-free replays. Returns {name: {"answer", "ok"}}."""
    e = pipeline.generate(question, [], meter, "control")["answer"]
    irr = irrelevant(pipeline, question, m, exclude)
    i = pipeline.generate(question, irr, meter, "control")["answer"]
    c = closed_book(pipeline, question, meter)
    return {"empty": {"answer": e, "ok": answer_match(e, expected)}, "irrelevant": {"answer": i, "ok": answer_match(i, expected), "context": irr},
            "closed_book": {"answer": c, "ok": answer_match(c, expected)}}


def placebo_set(context, witnesses, key):
    """As many non-witness passages of the context as there are witnesses in it (seeded), or None."""
    inside = [p for p in context if p in set(witnesses)]
    rest = [p for p in context if p not in set(witnesses)]
    if not inside or len(rest) < len(inside):
        return None
    random.Random(int(digest(key)[:12], 16)).shuffle(rest)
    return sorted(rest[:len(inside)], key=context.index)


def attribution(pipeline, question, expected, context, witnesses, key="", meter=None):
    """Leave-witness-out and placebo replay of a verified repair context."""
    context, w = list(context), set(witnesses)
    inside = [p for p in context if p in w]
    out = {"witnesses_in_context": len(inside), "witnesses": len(w), "contains_all": len(inside) == len(w) and bool(w)}
    if not inside:
        return out
    a = pipeline.generate(question, [p for p in context if p not in w], meter, "control")["answer"]
    out["without_w"] = {"answer": a, "ok": answer_match(a, expected)}
    out["attributed"] = not out["without_w"]["ok"]
    pl = placebo_set(context, witnesses, key)
    if pl is not None:
        a = pipeline.generate(question, [p for p in context if p not in set(pl)], meter, "control")["answer"]
        out["placebo"] = {"answer": a, "ok": answer_match(a, expected), "removed": pl}
    return out


def answer_string_passages(pipeline, context, expected):
    return [p for p in context if contains_answer(pipeline.index.passage(p)["title"] + " " + pipeline.index.passage(p)["text"], expected)]


def certificate(pipeline, question, expected, witnesses, repair_context=None, m=4, meter=None):
    """Everything the demo shows for one explanation. Costs three calls, plus up to two per repair."""
    c = controls(pipeline, question, expected, m, meter, exclude=witnesses)
    out = {"controls": c, "context_grounded": bool(witnesses) and not c["empty"]["ok"] and not c["irrelevant"]["ok"], "known_closed_book": c["closed_book"]["ok"]}
    if repair_context is not None and witnesses:
        out["attribution"] = attribution(pipeline, question, expected, repair_context, witnesses, key=question, meter=meter)
    return out


def triage(probes):
    """Classify a failure for which no witness was found, from the answers of its sufficiency probes."""
    answers = [norm(p.get("answer") or "") for p in probes]
    if not answers:
        return {"class": "no-candidates", "answer": None, "share": None, "probes": 0}
    real = [a for a in answers if a and a != "unknown"]
    if not real:
        return {"class": "abstains", "answer": None, "share": 1.0, "probes": len(answers)}
    top, n = Counter(real).most_common(1)[0]
    share = n / len(answers)
    raw = next(p["answer"] for p in probes if norm(p.get("answer") or "") == top)
    return {"class": "stable-alternative" if share >= STABLE_SHARE else "unstable", "answer": raw, "share": share, "probes": len(answers)}
