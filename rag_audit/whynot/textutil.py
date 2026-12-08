"""Text normalisation, tokenisation and deterministic answer matching."""
import hashlib
import json
import re
import string
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)
_WORD = re.compile(r"[a-z0-9]+")
STOP = frozenset(
    "a an the of in on at to for from by with and or is are was were be been being this that these those it its as "
    "what which who whom whose when where why how did do does has have had not no".split()
)


def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def norm(s):
    """SQuAD/HotpotQA-style answer normalisation."""
    s = s.lower().translate(_PUNCT)
    return " ".join(_ARTICLES.sub(" ", s).split())


def tokens(s):
    """Index/query tokens: lowercase alphanumerics, stopwords kept out of the BM25 vocabulary."""
    return [t for t in _WORD.findall(s.lower()) if t not in STOP]


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return float(p == g)
    n = sum((Counter(p) & Counter(g)).values())
    return 0.0 if n == 0 else 2 * n / (len(p) + len(g))


def answer_match(pred, golds):
    """Deterministic correctness criterion used everywhere (verification and evaluation).

    A prediction matches if, after normalisation, it equals a reference, or it contains a
    reference as a whole-token span and is short (at most 3x the reference length + 4 tokens), or
    token F1 >= 0.8. Yes/no references require exact equality of the leading token so that
    "yes" is never matched by containment in an unrelated sentence.
    """
    if isinstance(golds, str):
        golds = [golds]
    p = norm(pred or "")
    if not p:
        return False
    pt = p.split()
    for g in golds:
        g = norm(g)
        if not g:
            continue
        gt = g.split()
        if p == g:
            return True
        if g in ("yes", "no"):
            if pt[0] == g and len(pt) <= 3:
                return True
            continue
        if len(pt) <= 3 * len(gt) + 4 and any(pt[i:i + len(gt)] == gt for i in range(len(pt) - len(gt) + 1)):
            return True
        if f1(p, g) >= 0.8:
            return True
    return False


def contains_answer(text, golds):
    """Whole-token containment of a (non yes/no) reference answer in a passage."""
    if isinstance(golds, str):
        golds = [golds]
    t = norm(text).split()
    for g in golds:
        gt = norm(g).split()
        if not gt or gt in (["yes"], ["no"]):
            continue
        n = len(gt)
        if any(t[i:i + n] == gt for i in range(len(t) - n + 1)):
            return True
    return False
