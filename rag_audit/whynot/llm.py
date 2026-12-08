"""Generator access with a content-addressed call cache and cache-independent cost metering.

Local models go to Ollama /api/chat. Remote (paid) models go ONLY through the budget-gated client
rag_audit.providers.generate_remote. Every distinct call (model identity + messages + decoding
parameters) is stored once; a Meter counts the distinct *logical* calls a method needs, so the
reported cost of a method does not depend on what another method happened to cache earlier.
"""
import json
import re
import sqlite3
import threading
import time

import requests

from ..config import env, path
from .textutil import digest

SEED = 2027
NUM_CTX = 8192
_local = threading.local()
_catalog = {}
_catalog_lock = threading.Lock()


def _db():
    c = getattr(_local, "db", None)
    if c is None:
        c = sqlite3.connect(path("state/llm_cache.sqlite"), timeout=120)
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("CREATE TABLE IF NOT EXISTS calls(key TEXT PRIMARY KEY, spec TEXT, identity TEXT, request TEXT, response TEXT, ts REAL)")
        c.execute("CREATE TABLE IF NOT EXISTS failures(id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT, spec TEXT, error TEXT, ts REAL)")
        _local.db = c
    return c


def ollama_identity(name):
    r = requests.get(env("OLLAMA_BASE_URL").rstrip("/") + "/api/tags", timeout=15)
    r.raise_for_status()
    for m in r.json()["models"]:
        if m["name"] == name:
            if not m.get("details", {}).get("format"):
                raise RuntimeError(f"{name} is not a locally stored model (cloud-backed); refusing unaccounted use")
            return m["digest"]
    raise RuntimeError(f"Ollama model not found: {name}")


def openrouter_model(model_id):
    from .. import providers
    with _catalog_lock:
        if not _catalog:
            _catalog.update({m["id"]: m for m in providers.catalog()})
    if model_id not in _catalog:
        raise RuntimeError(f"OpenRouter model not in current catalog: {model_id}")
    providers.prices(_catalog[model_id])
    return _catalog[model_id]


class Meter:
    """Counts distinct logical generator calls per purpose (cache-independent)."""

    def __init__(self):
        self.seen = {}
        self.order = []

    def add(self, purpose, rec):
        if rec["key"] in self.seen:
            return False
        self.seen[rec["key"]] = purpose
        self.order.append({"purpose": purpose, "key": rec["key"], "prompt_tokens": rec.get("prompt_tokens") or 0,
                           "completion_tokens": rec.get("completion_tokens") or 0, "compute_s": rec.get("compute_s") or 0.0,
                           "cost_usd": rec.get("cost_usd") or 0.0})
        return True

    @property
    def calls(self):
        return len(self.order)

    def summary(self):
        out = {"calls": len(self.order), "prompt_tokens": sum(o["prompt_tokens"] for o in self.order),
               "completion_tokens": sum(o["completion_tokens"] for o in self.order),
               "compute_s": sum(o["compute_s"] for o in self.order), "cost_usd": sum(o["cost_usd"] for o in self.order), "by_purpose": {}}
        for o in self.order:
            out["by_purpose"][o["purpose"]] = out["by_purpose"].get(o["purpose"], 0) + 1
        return out


class LLM:
    def __init__(self, spec):
        """spec: 'ollama:<name>' or 'openrouter:<model id>'."""
        self.spec = spec
        self.provider, self.name = spec.split(":", 1)
        if self.provider == "ollama":
            self.identity = ollama_identity(self.name)
        elif self.provider == "openrouter":
            self.model = openrouter_model(self.name)
            self.identity = self.name
        else:
            raise ValueError(spec)

    def chat(self, messages, max_tokens=96, meter=None, purpose="generate", json_mode=True):
        req = {"spec": self.spec, "identity": self.identity, "messages": messages, "max_tokens": max_tokens, "seed": SEED,
               "temperature": 0, "json": json_mode, "num_ctx": NUM_CTX if self.provider == "ollama" else None}
        key = digest(req)
        c = _db()
        row = c.execute("SELECT response FROM calls WHERE key=?", (key,)).fetchone()
        if row:
            rec = json.loads(row[0])
            rec["cached"] = True
        else:
            rec = self._call(messages, max_tokens, json_mode, key)
            rec["key"] = key
            c.execute("INSERT OR IGNORE INTO calls VALUES(?,?,?,?,?,?)", (key, self.spec, self.identity, json.dumps(req, ensure_ascii=False), json.dumps(rec, ensure_ascii=False), time.time()))
            c.commit()
            rec["cached"] = False
        if meter is not None:
            rec["new_for_meter"] = meter.add(purpose, rec)
        return rec

    def _call(self, messages, max_tokens, json_mode, key):
        t = time.perf_counter()
        try:
            if self.provider == "ollama":
                body = {"model": self.name, "messages": messages, "stream": False, "keep_alive": "60m",
                        "options": {"temperature": 0, "seed": SEED, "num_predict": max_tokens, "num_ctx": NUM_CTX}}
                if json_mode:
                    body["format"] = "json"
                last = None
                for attempt in range(3):
                    try:
                        r = requests.post(env("OLLAMA_BASE_URL").rstrip("/") + "/api/chat", json=body, timeout=(10, int(env("OLLAMA_TIMEOUT", "240"))))
                        r.raise_for_status()
                        j = r.json()
                        return {"text": j["message"]["content"], "compute_s": time.perf_counter() - t, "prompt_tokens": j.get("prompt_eval_count"),
                                "completion_tokens": j.get("eval_count"), "done_reason": j.get("done_reason"), "cost_usd": 0.0, "attempts": attempt + 1}
                    except (requests.RequestException, KeyError, ValueError) as e:
                        last = type(e).__name__
                        time.sleep(2 ** attempt)
                raise RuntimeError(f"Ollama chat failed: {last}")
            from .. import providers
            r = providers.generate_remote(self.model, messages, max_tokens=max_tokens, seed=SEED)
            u = r.get("usage") or {}
            return {"text": r["text"], "compute_s": time.perf_counter() - t, "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                    "done_reason": r.get("finish_reason"), "cost_usd": float(u.get("cost") or 0.0), "request_id": r.get("request_id"), "attempts": 1}
        except Exception as e:
            c = _db()
            c.execute("INSERT INTO failures(key,spec,error,ts) VALUES(?,?,?,?)", (key, self.spec, f"{type(e).__name__}: {str(e)[:300]}", time.time()))
            c.commit()
            raise


_ANS = re.compile(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"')


def parse_answer(text):
    """Return (answer, citations, valid_json). Tolerates code fences and trailing prose."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.I)
    try:
        j = json.loads(t)
        a = j.get("answer", "")
        a = a if isinstance(a, str) else json.dumps(a)
        c = j.get("citations", [])
        c = [int(x) for x in c if isinstance(x, (int, float)) or (isinstance(x, str) and x.strip("[] ").isdigit() and not isinstance(x, bool))] if isinstance(c, list) else []
        return a.strip(), c, True
    except (ValueError, AttributeError, TypeError):
        m = _ANS.search(t)
        return (m.group(1) if m else t[:200]).strip(), [], False
