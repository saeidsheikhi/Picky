"""Hybrid passage index: exact BM25 (sparse matrix) + dense embeddings (Ollama) + cross-encoder reranker.

Hybrid score for query q and passage d (both components normalised per query over the FULL corpus,
so the score is linear in alpha and independent of the retrieval depth k):

    s_alpha(d) = alpha * e(d) + (1 - alpha) * b(d)
    b(d) = bm25(q, d) / max_d' bm25(q, d')          in [0, 1]
    e(d) = (cos(q, d) - min) / (max - min)           in [0, 1]

    python -m rag_audit.whynot.index hotpot      # builds and caches the index under state/index/
"""
import argparse
import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import scipy.sparse as sp

from ..config import env, path, ROOT
from .corpus import load_meta, load_passages
from .textutil import digest, tokens

K1, B = 1.2, 0.75
EMBED_DOC_PREFIX, EMBED_QUERY_PREFIX = "search_document: ", "search_query: "
RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/hf"))
_local = threading.local()


def embed_model():
    return env("OLLAMA_EMBED_MODEL") or "nomic-embed-text:latest"


def ollama_embed(texts, model=None):
    url = env("OLLAMA_BASE_URL").rstrip("/") + "/api/embed"
    last = None
    for attempt in range(4):
        try:
            r = requests.post(url, json={"model": model or embed_model(), "input": texts, "truncate": True}, timeout=(10, 300))
            r.raise_for_status()
            v = np.asarray(r.json()["embeddings"], dtype=np.float32)
            if v.shape[0] != len(texts):
                raise ValueError("embedding count mismatch")
            return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        except (requests.RequestException, KeyError, ValueError) as e:
            last = type(e).__name__
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Ollama embedding failed: {last}")


class Index:
    def __init__(self, name=None, passages=None, workdir=None, embedder=None, reranker=None):
        """Index(name) loads a built corpus from data/. For tests, pass `passages`, a `workdir`, and
        deterministic `embedder(texts)->array` / `reranker(query, texts)->scores` callables."""
        self.name = name
        if passages is None:
            self.meta = load_meta(name)
            self.passages = load_passages(name)
            self.dir = path(f"state/index/{name}_{self.meta['corpus_sha256'][:12]}/x").parent
        else:
            self.meta = {"name": name or "adhoc", "n_passages": len(passages)}
            self.passages = list(passages)
            self.dir = workdir
        self._embedder, self._reranker = embedder, reranker
        self.ids = [p["id"] for p in self.passages]
        self.pos = {pid: i for i, pid in enumerate(self.ids)}
        self._build_bm25()
        self._load_dense()
        self._qdb_path = self.dir / "query_cache.sqlite"
        self._ce = None
        self._ce_lock = threading.Lock()

    # ---------- sparse ----------
    def _build_bm25(self):
        f = self.dir / "bm25.npz"
        vf = self.dir / "vocab.json"
        if f.exists() and vf.exists():
            self.M = sp.load_npz(f)
            self.vocab = json.loads(vf.read_text())
            return
        vocab, rows, cols, vals, lens = {}, [], [], [], []
        for i, p in enumerate(self.passages):
            toks = tokens(p["title"] + " " + p["text"])
            lens.append(len(toks))
            tf = {}
            for t in toks:
                j = vocab.setdefault(t, len(vocab))
                tf[j] = tf.get(j, 0) + 1
            for j, c in tf.items():
                rows.append(i); cols.append(j); vals.append(c)
        n, avg = len(self.passages), float(np.mean(lens))
        tfm = sp.csc_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)), shape=(n, len(vocab)))
        df = np.diff(tfm.indptr)
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        coo = tfm.tocoo()
        dl = np.asarray(lens, dtype=np.float32)[coo.row]
        w = idf[coo.col] * coo.data * (K1 + 1) / (coo.data + K1 * (1 - B + B * dl / avg))
        self.M = sp.csc_matrix((w.astype(np.float32), (coo.row, coo.col)), shape=tfm.shape)
        self.vocab = vocab
        sp.save_npz(f, self.M)
        vf.write_text(json.dumps(vocab))

    def bm25(self, query):
        cols = sorted({self.vocab[t] for t in tokens(query) if t in self.vocab})
        if not cols:
            return np.zeros(len(self.ids), dtype=np.float32)
        return np.asarray(self.M[:, cols].sum(axis=1)).ravel().astype(np.float32)

    # ---------- dense ----------
    def _load_dense(self):
        f = self.dir / "dense.npy"
        if self._embedder is not None and not f.exists():
            np.save(f, self._embedder([EMBED_DOC_PREFIX + p["title"] + "\n" + p["text"] for p in self.passages]))
        self.E = np.load(f) if f.exists() else None
        if self.E is not None and self.E.shape[0] != len(self.ids):
            raise RuntimeError("dense index size mismatch; rebuild")

    def build_dense(self, batch=64, workers=3):
        f = self.dir / "dense.npy"
        if f.exists():
            return
        texts = [EMBED_DOC_PREFIX + (p["title"] + "\n" + p["text"])[:4000] for p in self.passages]
        part = self.dir / "dense_partial.npy"
        prog = self.dir / "dense_progress.json"
        n = len(texts)
        out = np.lib.format.open_memmap(part, mode="r+" if part.exists() and prog.exists() else "w+", dtype=np.float32, shape=(n, 768))
        done = set(json.loads(prog.read_text())) if prog.exists() else set()
        starts = [s for s in range(0, n, batch) if s not in done]
        t0 = time.time()

        def work(s):
            out[s:s + batch] = ollama_embed(texts[s:s + batch])
            return s
        with ThreadPoolExecutor(workers) as ex:
            for i, s in enumerate(ex.map(work, starts)):
                done.add(s)
                if i % 20 == 0:
                    out.flush(); prog.write_text(json.dumps(sorted(done)))
                    print(f"embedded {len(done) * batch}/{n} in {time.time() - t0:.0f}s", flush=True)
        out.flush()
        np.save(f, np.asarray(out))
        (self.dir / "dense_meta.json").write_text(json.dumps({"model": embed_model(), "n": n, "dim": 768, "doc_prefix": EMBED_DOC_PREFIX, "built_s": time.time() - t0}))
        part.unlink(); prog.unlink(missing_ok=True)
        self.E = np.load(f)

    def _qdb(self):
        c = getattr(_local, "qdb", None)
        if c is None or getattr(_local, "qdb_path", None) != str(self._qdb_path):
            c = sqlite3.connect(self._qdb_path, timeout=60)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("CREATE TABLE IF NOT EXISTS q(key TEXT PRIMARY KEY, v BLOB)")
            c.execute("CREATE TABLE IF NOT EXISTS ce(key TEXT PRIMARY KEY, v REAL)")
            _local.qdb, _local.qdb_path = c, str(self._qdb_path)
        return c

    def embed_query(self, query):
        key = digest([embed_model(), query])
        c = self._qdb()
        row = c.execute("SELECT v FROM q WHERE key=?", (key,)).fetchone()
        if row:
            return np.frombuffer(row[0], dtype=np.float32)
        v = (self._embedder or ollama_embed)([EMBED_QUERY_PREFIX + query])[0]
        c.execute("INSERT OR IGNORE INTO q VALUES(?,?)", (key, v.tobytes())); c.commit()
        return v

    def dense(self, query):
        if self.E is None:
            raise RuntimeError("dense index missing: run python -m rag_audit.whynot.index " + self.name)
        return self.E @ self.embed_query(query)

    # ---------- hybrid components ----------
    def components(self, query):
        """Per-query normalised (b, e) arrays over the full corpus."""
        b = self.bm25(query)
        bmax = float(b.max())
        b = b / bmax if bmax > 0 else b
        e = self.dense(query)
        lo, hi = float(e.min()), float(e.max())
        e = (e - lo) / (hi - lo) if hi > lo else np.zeros_like(e)
        return b.astype(np.float64), e.astype(np.float64)

    # ---------- reranker ----------
    def rerank_scores(self, query, pids):
        """Cross-encoder relevance logits for (query, passage) pairs, cached."""
        c = self._qdb()
        keys = [digest([RERANKER, query, pid]) for pid in pids]
        got = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            got.update(c.execute(f"SELECT key,v FROM ce WHERE key IN ({','.join('?' * len(chunk))})", chunk).fetchall())
        missing = [(k, pid) for k, pid in zip(keys, pids) if k not in got]
        if missing:
            docs = [(self.passages[self.pos[pid]]["title"] + ". " + self.passages[self.pos[pid]]["text"])[:2000] for _, pid in missing]
            with self._ce_lock:
                if self._reranker is not None:
                    scores = [float(x) for x in self._reranker(query, docs)]
                elif self._ce is None:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder
                    self._ce = TextCrossEncoder(RERANKER, cache_dir=str(ROOT / ".cache/fastembed"))
                if self._reranker is None:
                    scores = [float(x) for x in self._ce.rerank(query, docs, batch_size=32)]
            c.executemany("INSERT OR IGNORE INTO ce VALUES(?,?)", [(k, s) for (k, _), s in zip(missing, scores)]); c.commit()
            got.update({k: s for (k, _), s in zip(missing, scores)})
        return [got[k] for k in keys]

    def passage(self, pid):
        return self.passages[self.pos[pid]]


_INDEXES = {}


def get_index(name):
    if name not in _INDEXES:
        _INDEXES[name] = Index(name)
    return _INDEXES[name]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["hotpot", "squad"])
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    ix = Index(a.dataset)
    print("bm25", ix.M.shape, flush=True)
    ix.build_dense(workers=a.workers)
    print("dense", ix.E.shape)
