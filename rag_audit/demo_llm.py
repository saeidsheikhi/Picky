"""Generator stand-in for the demo application when the generator cannot be reached.

Kept outside ``rag_audit/whynot`` (the evaluated engine, whose code hash is frozen) and outside ``app.py``:
Streamlit re-executes ``app.py`` for every browser session and every interaction, so a class defined there is
a new object on each run, and an instance cached across runs fails ``isinstance`` against it. (That defect hid
the cache-only banner for every session after the first.) Code that needs to know
the mode must read the ``cache_only`` attribute.
"""
from .config import env
from .whynot.llm import LLM, _db


class CacheOnlyLLM(LLM):
    """Answers only from the local call cache: the prepared scenarios and anything asked before can be
    replayed; a call that is not in the cache raises, and the interface shows that error instead of a result."""

    cache_only = True

    def __init__(self, spec, reason):
        self.spec, self.reason, self.model = spec, reason, None
        self.provider, self.name = spec.split(":", 1)
        self.identity = self.name
        if self.provider == "ollama":   # the identity of a local model is its digest: take it from the calls recorded earlier
            row = _db().execute("SELECT identity FROM calls WHERE spec=? ORDER BY ts DESC LIMIT 1", (spec,)).fetchone()
            self.identity = row[0] if row else "unknown"

    def _call(self, messages, max_tokens, json_mode, key):
        raise RuntimeError("the generator is unreachable and this call is not in the call cache (cache-only mode)")


def connect(spec, factory=LLM):
    """The generator for ``spec``; if it cannot be constructed (provider catalogue or model server unreachable),
    a :class:`CacheOnlyLLM` that records the reason. A hosted generator without a configured key is cache-only
    from the start: no paid call is possible, and the provider is not contacted at all."""
    try:
        if factory is LLM and spec.startswith("openrouter:") and not (env("OPENROUTER_API_KEY") and env("OPENROUTER_ENABLED", "1") == "1"):
            return CacheOnlyLLM(spec, "no OpenRouter key is configured")
        return factory(spec)
    except Exception as e:
        return CacheOnlyLLM(spec, type(e).__name__)


def is_cache_only(llm):
    return bool(getattr(llm, "cache_only", False))
