"""The index loader of the demonstration: stored scores for prepared questions, the evaluated path otherwise."""
import numpy as np
import pytest

from rag_audit.demo_index import SCORES, PackedIndex, score_key
from rag_audit.whynot.index import Index

from test_whynot import fake_embed, fake_rerank

PASSAGES = [{"id": f"p{i}", "title": f"Title {i}", "text": f"passage number {i} about topic {i % 7} and river {i % 5}"} for i in range(60)]
Q = "which passage is about topic 3 and river 2"


def test_without_stored_scores_it_is_the_evaluated_index(tmp_path):
    a = Index(passages=PASSAGES, workdir=tmp_path, embedder=fake_embed, reranker=fake_rerank)
    b = PackedIndex(passages=PASSAGES, workdir=tmp_path, embedder=fake_embed, reranker=fake_rerank)
    assert np.array_equal(a.dense(Q), b.dense(Q))
    for x, y in zip(a.components(Q), b.components(Q)):
        assert np.array_equal(x, y)


def test_stored_scores_reproduce_the_components_without_the_dense_index(tmp_path):
    full = Index(passages=PASSAGES, workdir=tmp_path, embedder=fake_embed, reranker=fake_rerank)
    b0, e0 = full.components(Q)
    np.savez_compressed(tmp_path / SCORES, **{score_key(Q): np.asarray(full.dense(Q), dtype=np.float32)})
    (tmp_path / "dense.npy").unlink()                      # as in a fresh clone: no dense index, no embedding model
    packed = PackedIndex(passages=PASSAGES, workdir=tmp_path)
    assert packed.E is None
    b1, e1 = packed.components(Q)
    assert np.array_equal(b0, b1) and np.array_equal(e0, e1)
    with pytest.raises(RuntimeError, match="demonstration pack"):
        packed.dense("a question that was never prepared")


def test_stored_scores_of_another_corpus_are_refused(tmp_path):
    np.savez_compressed(tmp_path / SCORES, **{score_key(Q): np.zeros(7, dtype=np.float32)})
    packed = PackedIndex(passages=PASSAGES, workdir=tmp_path)
    with pytest.raises(RuntimeError, match="do not match"):
        packed.dense(Q)
