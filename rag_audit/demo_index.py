"""Index loader of the demonstration: the evaluated index plus stored scores for prepared questions.

The evaluated index (``rag_audit/whynot/index.py``, unchanged) scores a query against the embeddings
of all passages (``state/index/<corpus>/dense.npy``; about 205 MB for the HotpotQA corpus, built
with an embedding model served by Ollama). That file is too large for the repository, and building
it takes about an hour. The demonstration pack therefore ships, for the prepared questions only,
the *result* of that step: the vector of cosine scores of the question against every passage,
computed once with the evaluated index (``scripts/build_demo_pack.py``). Everything downstream of
that vector (normalisation, hybrid score, ranks, the exact weight sweep, reranking, selection) is
computed by the unchanged engine.

* A question of the pack is answered from its stored score vector.
* Any other question is scored against the dense index if it is installed
  (``python -m rag_audit.whynot.index <corpus>``), exactly as in the evaluated code.
* Otherwise an error says that the question is outside the pack. No score is ever approximated.

Kept outside ``rag_audit/whynot`` because the source hash of that package is part of every
experiment manifest.
"""
import numpy as np

from .config import path
from .whynot.corpus import load_meta
from .whynot.index import Index
from .whynot.textutil import digest

SCORES = "dense_scores.npz"
NOT_PACKED = ("this question is not part of the demonstration pack and the full dense index is not installed; "
              "build it with `python -m rag_audit.whynot.index <corpus>` (see docs/REPRODUCE.md)")


def score_key(query):
    return "q" + digest(["dense-scores", query])[:40]


def index_dir(name):
    return path(f"state/index/{name}_{load_meta(name)['corpus_sha256'][:12]}/x").parent


def available(name):
    """True if the corpus can be loaded: passages present and either the dense index or stored scores."""
    if not (path(f"data/{name}_meta.json").exists() and path(f"data/{name}_passages.jsonl").exists()):
        return False
    d = index_dir(name)
    return (d / "dense.npy").exists() or (d / SCORES).exists()


class PackedIndex(Index):
    def __init__(self, name=None, **kw):
        super().__init__(name, **kw)
        f = self.dir / SCORES
        self.stored = {}
        if f.exists():
            with np.load(f) as z:     # read everything once: the regression suite scores questions from several threads
                self.stored = {k: z[k] for k in z.files}

    def dense(self, query):
        v = self.stored.get(score_key(query))
        if v is not None:
            if v.shape[0] != len(self.ids):
                raise RuntimeError("the stored scores of the demonstration pack do not match this corpus")
            return v
        if self.E is None:
            raise RuntimeError(NOT_PACKED)
        return super().dense(query)


_INDEXES = {}


def get_index(name):
    if name not in _INDEXES:
        _INDEXES[name] = PackedIndex(name)
    return _INDEXES[name]
