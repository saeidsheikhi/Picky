"""Corpus and workload construction from public QA datasets.

HotpotQA (distractor dev, CC BY-SA 4.0): every paragraph of every dev question is pooled into one
passage corpus (deduplicated by title); questions are deterministically shuffled and partitioned
into disjoint dev (pilot) / test (held-out) / reserve pools.
SQuAD v1.1 dev (CC BY-SA 4.0): every paragraph is one passage; questions partitioned the same way.

    python -m rag_audit.whynot.corpus hotpot
    python -m rag_audit.whynot.corpus squad
"""
import argparse
import hashlib
import json
import random

from ..config import path
from .textutil import digest

SEED = 2027
SPLITS = {"hotpot": (300, 1200), "squad": (300, 1200)}  # (dev pool, test pool); remainder = reserve


def _pid(prefix, key):
    return prefix + hashlib.sha1(key.encode()).hexdigest()[:12]


def _split(items, name):
    items = sorted(items, key=lambda q: q["id"])
    random.Random(SEED).shuffle(items)
    ndev, ntest = SPLITS[name]
    for i, q in enumerate(items):
        q["split"] = "dev" if i < ndev else "test" if i < ndev + ntest else "reserve"
        q["order"] = i
    return items


def build_hotpot():
    raw = path("data/raw/hotpot_dev_distractor_hf.json")
    if not raw.exists():
        from datasets import load_dataset
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        rows = [{"_id": x["id"], "question": x["question"], "answer": x["answer"], "type": x["type"], "level": x["level"],
                 "context": [[t, s] for t, s in zip(x["context"]["title"], x["context"]["sentences"])],
                 "supporting_facts": [[t, i] for t, i in zip(x["supporting_facts"]["title"], x["supporting_facts"]["sent_id"])]}
                for x in ds]
        raw.write_text(json.dumps(rows, ensure_ascii=False))
    src = hashlib.sha256(raw.read_bytes()).hexdigest()
    rows = json.loads(raw.read_text())
    passages, variants, questions = {}, 0, []
    for x in rows:
        for title, sents in x["context"]:
            pid = _pid("hp", title)
            text = "".join(sents).strip()
            if pid not in passages:
                passages[pid] = {"id": pid, "title": title, "text": text}
            elif passages[pid]["text"] != text:
                variants += 1
        gold = sorted({_pid("hp", t) for t, _ in x["supporting_facts"]})
        questions.append({"id": x["_id"], "question": x["question"], "answers": [x["answer"]], "gold_ids": gold,
                          "type": x["type"], "level": x["level"]})
    return list(passages.values()), _split(questions, "hotpot"), {
        "source": "HotpotQA distractor validation (hotpotqa/hotpot_qa via Hugging Face datasets)", "license": "CC BY-SA 4.0",
        "raw_sha256": src, "title_text_variants_ignored": variants}


def build_squad():
    raw = path("data/raw/squad_dev_v1.1.json")
    if not raw.exists():
        import requests
        r = requests.get("https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json", timeout=(15, 120))
        r.raise_for_status()
        raw.write_bytes(r.content)
    src = hashlib.sha256(raw.read_bytes()).hexdigest()
    passages, questions = {}, []
    for art in json.loads(raw.read_text())["data"]:
        for par in art["paragraphs"]:
            pid = _pid("sq", par["context"])
            passages[pid] = {"id": pid, "title": art["title"].replace("_", " "), "text": par["context"].strip()}
            for qa in par["qas"]:
                answers = sorted({a["text"] for a in qa["answers"]})
                questions.append({"id": qa["id"], "question": qa["question"].strip(), "answers": answers, "gold_ids": [pid],
                                  "type": "single-hop", "level": "n/a"})
    return list(passages.values()), _split(questions, "squad"), {
        "source": "SQuAD v1.1 dev (rajpurkar.github.io/SQuAD-explorer)", "license": "CC BY-SA 4.0", "raw_sha256": src}


def save(name):
    passages, questions, meta = {"hotpot": build_hotpot, "squad": build_squad}[name]()
    passages.sort(key=lambda p: p["id"])
    pp, qp = path(f"data/{name}_passages.jsonl"), path(f"data/{name}_questions.jsonl")
    pp.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in passages))
    qp.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions))
    meta.update({"name": name, "seed": SEED, "n_passages": len(passages), "n_questions": len(questions),
                 "splits": {s: sum(q["split"] == s for q in questions) for s in ("dev", "test", "reserve")},
                 "corpus_sha256": hashlib.sha256(pp.read_bytes()).hexdigest(),
                 "questions_sha256": hashlib.sha256(qp.read_bytes()).hexdigest(),
                 "split_rule": f"sort by id, random.Random({SEED}).shuffle, first {SPLITS[name][0]} dev, next {SPLITS[name][1]} test, rest reserve"})
    path(f"data/{name}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


def load_passages(name):
    return [json.loads(l) for l in path(f"data/{name}_passages.jsonl").read_text().splitlines() if l.strip()]


def load_questions(name, split=None):
    qs = [json.loads(l) for l in path(f"data/{name}_questions.jsonl").read_text().splitlines() if l.strip()]
    return [q for q in qs if split is None or q["split"] == split]


def load_meta(name):
    return json.loads(path(f"data/{name}_meta.json").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["hotpot", "squad"])
    save(ap.parse_args().dataset)
