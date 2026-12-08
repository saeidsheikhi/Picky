"""Export the demonstration pack from a full installation (maintainers only; kept for provenance).

    python scripts/build_demo_pack.py            # needs data/*_passages.jsonl, state/index/*/dense.npy, state/llm_cache.sqlite

Replays every example of demo/examples.json through ``rag_audit.demo_scenarios.run_example`` with a
generator that can only answer from the local call cache (no model is contacted, nothing is paid),
records which generator calls, which query score vectors and which cross-encoder scores were used,
and writes exactly those to demo_pack/:

    <corpus>_passages.jsonl.xz      the passage corpus (CC BY-SA 4.0, see DATA_LICENSES.md)
    <corpus>/dense_scores.npz       cosine scores of each prepared question against every passage
    <corpus>/query_cache.sqlite     query embeddings and cross-encoder scores used by the scenarios
    squad/dense.npy                 the complete dense index of the small SQuAD corpus
    llm_cache.sqlite                the recorded generator calls of the scenarios
    expected.json                   the outcome of every scenario (checked by scripts/check_demo.py)
    MANIFEST.json                   checksums and provenance
"""
import hashlib
import json
import lzma
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag_audit import demo_scenarios as S  # noqa: E402
from rag_audit.config import path  # noqa: E402
from rag_audit.demo_index import SCORES, score_key  # noqa: E402
from rag_audit.demo_llm import CacheOnlyLLM  # noqa: E402
from rag_audit.whynot.index import RERANKER, Index, embed_model  # noqa: E402
from rag_audit.whynot.textutil import digest  # noqa: E402

PACK = ROOT / "demo_pack"
KEYS = set()


class RecordingLLM(CacheOnlyLLM):
    def chat(self, *a, **k):
        rec = super().chat(*a, **k)
        KEYS.add(rec["key"])
        return rec


class RecordingIndex(Index):
    def __init__(self, name):
        super().__init__(name)
        self.queries, self.pairs = {}, set()

    def dense(self, query):
        v = super().dense(query)
        self.queries[query] = np.asarray(v, dtype=np.float32)
        return v

    def rerank_scores(self, query, pids):
        self.pairs.update((query, p) for p in pids)
        return super().rerank_scores(query, pids)


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def subset(src, dst, table, cols, keys):
    keys = sorted(keys)
    for i in range(0, len(keys), 500):
        chunk = keys[i:i + 500]
        rows = src.execute(f"SELECT {cols} FROM {table} WHERE key IN ({','.join('?' * len(chunk))})", chunk).fetchall()
        dst.executemany(f"INSERT OR IGNORE INTO {table} VALUES({','.join('?' * len(cols.split(',')))})", rows)
    dst.commit()
    return dst.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def main():
    PACK.mkdir(exist_ok=True)
    llm = RecordingLLM(S.GENERATOR, "export")
    expected, info = [], {}
    for ds in ("hotpot", "squad"):
        ix = RecordingIndex(ds)
        if ix.E is None:
            sys.exit(f"dense index of {ds} missing: this script needs a full installation")
        t0 = time.time()
        for ex in S.examples(ds):
            rec = S.run_example(ix, llm, ds, ex)
            expected.append(rec)
            print(ds, ex["id"], rec["pipeline"]["answer"], "->", rec["why_not"]["picky_operator"], f"{time.time() - t0:.0f}s", flush=True)
        d = PACK / ds
        d.mkdir(exist_ok=True)
        np.savez_compressed(d / SCORES, **{score_key(q): v for q, v in ix.queries.items()})
        qc = d / "query_cache.sqlite"
        qc.unlink(missing_ok=True)
        dst = sqlite3.connect(qc)
        dst.execute("CREATE TABLE q(key TEXT PRIMARY KEY, v BLOB)")
        dst.execute("CREATE TABLE ce(key TEXT PRIMARY KEY, v REAL)")
        src = sqlite3.connect(f"file:{ix.dir / 'query_cache.sqlite'}?mode=ro", uri=True)
        nq = subset(src, dst, "q", "key,v", {digest([embed_model(), q]) for q in ix.queries})
        nce = subset(src, dst, "ce", "key,v", {digest([RERANKER, q, p]) for q, p in ix.pairs})
        dst.execute("VACUUM"); dst.close(); src.close()
        if nce != len(ix.pairs):
            sys.exit(f"{ds}: {len(ix.pairs) - nce} cross-encoder scores were not in the source cache")
        if ds == "squad":
            shutil.copy2(ix.dir / "dense.npy", d / "dense.npy")
            shutil.copy2(ix.dir / "dense_meta.json", d / "dense_meta.json")
        with lzma.open(PACK / f"{ds}_passages.jsonl.xz", "wb", preset=6) as fh:
            fh.write(path(f"data/{ds}_passages.jsonl").read_bytes())
        info[ds] = {"corpus_sha256": ix.meta["corpus_sha256"], "passages": len(ix.ids), "index_dir": ix.dir.name, "score_vectors": len(ix.queries),
                    "query_embeddings": nq, "cross_encoder_scores": nce, "embedding_model": json.loads((ix.dir / "dense_meta.json").read_text())["model"]}
    lc = PACK / "llm_cache.sqlite"
    lc.unlink(missing_ok=True)
    dst = sqlite3.connect(lc)
    dst.execute("CREATE TABLE calls(key TEXT PRIMARY KEY, spec TEXT, identity TEXT, request TEXT, response TEXT, ts REAL)")
    dst.execute("CREATE TABLE failures(id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT, spec TEXT, error TEXT, ts REAL)")
    src = sqlite3.connect(f"file:{path('state/llm_cache.sqlite')}?mode=ro", uri=True)
    n = subset(src, dst, "calls", "key,spec,identity,request,response,ts", KEYS)
    dst.execute("VACUUM"); dst.close(); src.close()
    if n != len(KEYS):
        sys.exit("some recorded generator calls were not found in the source cache")
    (PACK / "expected.json").write_text(json.dumps(expected, indent=1, ensure_ascii=False) + "\n")
    files = {f.relative_to(PACK).as_posix(): {"bytes": f.stat().st_size, "sha256": sha(f)}
             for f in sorted(PACK.rglob("*")) if f.is_file() and f.name not in ("MANIFEST.json", "README.md")}
    (PACK / "MANIFEST.json").write_text(json.dumps({
        "generator": S.GENERATOR, "generator_calls": n, "reranker": RERANKER, "call_budget": S.BUDGET, "scenarios": len(expected),
        "corpora": info, "files": files}, indent=1) + "\n")
    print(json.dumps({"generator_calls": n, "corpora": info, "bytes": sum(v["bytes"] for v in files.values())}, indent=1))


if __name__ == "__main__":
    main()
