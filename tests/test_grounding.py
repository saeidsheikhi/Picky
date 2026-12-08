"""Grounding certificate, attribution and no-witness triage (rag_audit/grounding.py)."""
import hashlib
import json

from rag_audit import grounding
from rag_audit.whynot import engine
from rag_audit.whynot.llm import Meter
from rag_audit.whynot.pipeline import Config

from test_whynot import Q, FakeLLM, make_pipeline


class KnowingLLM(FakeLLM):
    """A generator that also knows the answer without any passage (parametric knowledge)."""

    def chat(self, messages, max_tokens=96, meter=None, purpose="generate", json_mode=True):
        if "own knowledge" in messages[0]["content"] or messages[-1]["content"].rstrip().endswith("Passages:"):
            rec = {"text": json.dumps({"answer": "Zorblat"}), "key": hashlib.sha1(json.dumps(messages).encode()).hexdigest(), "cached": False}
            if meter is not None:
                meter.add(purpose, rec)
            return rec
        return super().chat(messages, max_tokens, meter, purpose, json_mode)


def test_controls_are_negative_for_a_generator_that_needs_the_witness(tmp_path):
    p = make_pipeline(tmp_path, required=("Alpha",))
    m = Meter()
    c = grounding.certificate(p, Q, ["Zorblat"], ["A"], meter=m)
    assert c["context_grounded"] and not c["known_closed_book"]
    assert not c["controls"]["empty"]["ok"] and not c["controls"]["irrelevant"]["ok"] and not c["controls"]["closed_book"]["ok"]
    assert len(c["controls"]["irrelevant"]["context"]) == 4 and "A" not in c["controls"]["irrelevant"]["context"]
    assert m.calls == 3 and m.summary()["by_purpose"] == {"control": 3}


def test_a_witness_is_not_grounded_when_the_generator_answers_without_any_passage(tmp_path):
    p = make_pipeline(tmp_path, required=("Alpha",))
    p.llm = KnowingLLM(("Alpha",))
    c = grounding.certificate(p, Q, ["Zorblat"], ["A"])
    assert c["controls"]["empty"]["ok"] and c["known_closed_book"] and not c["context_grounded"]


def test_irrelevant_passages_are_deterministic_and_exclude_the_witness(tmp_path):
    p = make_pipeline(tmp_path, required=("Alpha",))
    a, b = grounding.irrelevant(p, Q, 4, exclude=["A"]), grounding.irrelevant(p, Q, 4, exclude=["A"])
    assert a == b and len(set(a)) == 4 and "A" not in a
    top = set(p.retrieve(Q, 0.5, 20))
    assert not top & set(a)                       # far down the ranking, never among the retrieved passages


def test_leave_witness_out_attributes_a_repair_and_the_placebo_does_not(tmp_path):
    p = make_pipeline(tmp_path, required=("Alpha", "Beta"))
    res = engine.explain(p, Q, ["Zorblat"], Config(alpha=0.5, k=5, rerank=False, m=1), Meter(), budget=20)
    assert res["repair"] is not None and set(res["witnesses"]) == {"A", "B"}
    ctx = list(res["repair"].context) + [x for x in p.retrieve(Q, 0.5, 30) if x not in res["repair"].context and x not in ("A", "B", "D")][:3]
    at = grounding.attribution(p, Q, ["Zorblat"], ctx, res["witnesses"], key="k")
    assert at["contains_all"] and at["attributed"] and not at["without_w"]["ok"]
    assert at["placebo"]["ok"] and len(at["placebo"]["removed"]) == 2 and not set(at["placebo"]["removed"]) & {"A", "B"}
    assert at["placebo"]["removed"] == grounding.attribution(p, Q, ["Zorblat"], ctx, res["witnesses"], key="k")["placebo"]["removed"]   # seeded


def test_no_placebo_when_the_context_has_too_few_other_passages(tmp_path):
    p = make_pipeline(tmp_path, required=("Alpha", "Beta"))
    at = grounding.attribution(p, Q, ["Zorblat"], ["A", "B", "n1"], ["A", "B"], key="k")
    assert at["attributed"] and "placebo" not in at
    assert grounding.attribution(p, Q, ["Zorblat"], ["n1", "n2"], ["A"], key="k") == {"witnesses_in_context": 0, "witnesses": 1, "contains_all": False}


def test_triage_classes():
    pr = lambda *answers: [{"answer": a} for a in answers]
    assert grounding.triage(pr("unknown", "Unknown", "unknown.", ""))["class"] == "abstains"
    t = grounding.triage(pr("Yunho", "yunho", "Yunho", "unknown"))
    assert t["class"] == "stable-alternative" and t["answer"] == "Yunho" and t["share"] == 0.75
    assert grounding.triage(pr("a", "b", "a", "unknown"))["class"] == "unstable"
    assert grounding.triage([])["class"] == "no-candidates"


def test_engine_code_hash_is_untouched_by_the_grounding_module():
    from rag_audit.whynot import experiment
    assert experiment.code_hash() == "7e49c66e6c2682924d09e7354ec46930df275fd6bd53ad767bbc941ca4a3d1b5"
