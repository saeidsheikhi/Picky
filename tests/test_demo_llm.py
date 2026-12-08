"""Cache-only fallback of the demo application (rag_audit/demo_llm.py)."""
import importlib
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    from rag_audit.whynot import llm
    monkeypatch.setattr(llm, "path", lambda rel: tmp_path / pathlib.Path(rel).name)
    monkeypatch.setattr(llm, "_local", type("L", (), {})())      # fresh connection to the temporary cache
    return llm


def _boom(spec):
    raise ConnectionError("provider unreachable")


def test_connect_returns_the_real_generator_when_it_can_be_constructed():
    from rag_audit import demo_llm
    sentinel = object()
    g = demo_llm.connect("openrouter:some/model", factory=lambda spec: sentinel)
    assert g is sentinel and not demo_llm.is_cache_only(g)


def test_connect_falls_back_to_cache_only_and_records_the_reason(cache):
    from rag_audit import demo_llm
    g = demo_llm.connect("openrouter:some/model", factory=_boom)
    assert demo_llm.is_cache_only(g) and g.reason == "ConnectionError"
    assert (g.spec, g.provider, g.name, g.identity) == ("openrouter:some/model", "openrouter", "some/model", "some/model")


def test_cache_only_replays_a_recorded_call_and_refuses_an_unrecorded_one(cache):
    from rag_audit import demo_llm

    class Recorder(cache.LLM):            # a reachable generator that records one call into the cache
        def __init__(self, spec):
            self.spec, self.identity, self.model = spec, "some/model", None
            self.provider, self.name = spec.split(":", 1)

        def _call(self, messages, max_tokens, json_mode, key):
            return {"text": json.dumps({"answer": "County Louth"}), "prompt_tokens": 7, "completion_tokens": 3, "seconds": 0.1}

    spec = "openrouter:some/model"
    asked = [{"role": "user", "content": "recorded question"}]
    first = Recorder(spec).chat(asked)
    assert first["cached"] is False

    g = demo_llm.connect(spec, factory=_boom)
    again = g.chat(asked)
    assert again["cached"] is True and again["text"] == first["text"]
    with pytest.raises(RuntimeError, match="cache-only mode"):
        g.chat([{"role": "user", "content": "a question nobody asked before"}])


def test_local_model_identity_is_taken_from_recorded_calls(cache):
    from rag_audit import demo_llm
    c = cache._db()
    c.execute("INSERT INTO calls VALUES(?,?,?,?,?,?)", ("k1", "ollama:tiny", "tiny@sha256:abc", "{}", "{}", 1.0))
    c.commit()
    assert demo_llm.connect("ollama:tiny", factory=_boom).identity == "tiny@sha256:abc"
    assert demo_llm.connect("ollama:never-used", factory=_boom).identity == "unknown"


def test_mode_survives_a_re_execution_of_the_defining_code(cache):
    """Regression: Streamlit re-executes app.py per session, and the instance is cached across
    sessions. The mode must therefore not be tested with isinstance against a class the script defines."""
    from rag_audit import demo_llm
    g = demo_llm.connect("openrouter:some/model", factory=_boom)
    reloaded = importlib.reload(demo_llm)                    # the class object is now a different one
    assert not isinstance(g, reloaded.CacheOnlyLLM)          # what the old check relied on
    assert reloaded.is_cache_only(g)                         # what the application uses
    src = (ROOT / "app.py").read_text()
    assert "class CacheOnlyLLM" not in src and "isinstance(G" not in src and "is_cache_only(G)" in src


def test_hosted_generator_without_a_key_is_cache_only_and_contacts_nobody(cache, monkeypatch):
    from rag_audit import demo_llm, providers
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(providers, "catalog", lambda: (_ for _ in ()).throw(AssertionError("the provider must not be contacted")))
    g = demo_llm.connect("openrouter:openai/gpt-4o-mini")
    assert demo_llm.is_cache_only(g) and "key" in g.reason
    with pytest.raises(RuntimeError, match="cache-only mode"):
        g.chat([{"role": "user", "content": "a call that was never recorded"}])
