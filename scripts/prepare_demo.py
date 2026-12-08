"""Install the demonstration pack: after this, the prepared scenarios run without any model or key.

    python scripts/prepare_demo.py            # idempotent; about a minute, no network access
    python scripts/prepare_demo.py --check    # additionally replay every scenario and compare the outcomes

What it does
  1. verifies the checksums of demo_pack/ (MANIFEST.json);
  2. unpacks the passage corpora to data/<corpus>_passages.jsonl and verifies them against data/<corpus>_meta.json;
  3. installs the stored query scores, the reranker scores and (SQuAD only) the dense index under state/index/;
  4. merges the recorded generator calls into state/llm_cache.sqlite (existing entries are kept);
  5. builds the BM25 index of each corpus (deterministic, cached under state/index/).
Nothing outside this repository is read or written. See demo_pack/README.md for the content of the pack.
"""
import hashlib
import json
import lzma
import shutil
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PACK = ROOT / "demo_pack"


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merge(src, dst, tables):
    """Copy the pack database, or add its rows to an existing one (rows already present are kept)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copyfile(src, dst)
        return
    c = sqlite3.connect(dst, timeout=60)
    c.execute("ATTACH DATABASE ? AS pack", (str(src),))
    for t in tables:
        c.execute(f"INSERT OR IGNORE INTO {t} SELECT * FROM pack.{t}")
    c.commit()
    c.execute("DETACH DATABASE pack")
    c.close()


def main():
    man = json.loads((PACK / "MANIFEST.json").read_text())
    for rel, info in man["files"].items():
        f = PACK / rel
        if not f.exists() or sha(f) != info["sha256"]:
            sys.exit(f"demo_pack/{rel} is missing or damaged (checksum differs from MANIFEST.json); fetch the repository again")
    print(f"demo pack verified: {len(man['files'])} files")
    for ds, info in man["corpora"].items():
        meta = json.loads((ROOT / f"data/{ds}_meta.json").read_text())
        if meta["corpus_sha256"] != info["corpus_sha256"]:
            sys.exit(f"data/{ds}_meta.json does not describe the corpus of the pack")
        target = ROOT / f"data/{ds}_passages.jsonl"
        if not (target.exists() and sha(target) == meta["corpus_sha256"]):
            with lzma.open(PACK / f"{ds}_passages.jsonl.xz") as fh:
                target.write_bytes(fh.read())
            if sha(target) != meta["corpus_sha256"]:
                sys.exit(f"{target.name}: checksum differs from data/{ds}_meta.json")
        print(f"{ds}: {info['passages']:,} passages in data/{target.name} (checksum ok)")
        d = ROOT / "state/index" / info["index_dir"]
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PACK / ds / "dense_scores.npz", d / "dense_scores.npz")
        for name in ("dense.npy", "dense_meta.json"):
            if (PACK / ds / name).exists() and not (d / name).exists():
                shutil.copyfile(PACK / ds / name, d / name)
        merge(PACK / ds / "query_cache.sqlite", d / "query_cache.sqlite", ("q", "ce"))
    merge(PACK / "llm_cache.sqlite", ROOT / "state/llm_cache.sqlite", ("calls",))
    print(f"call cache: {man['generator_calls']} recorded calls of {man['generator']} installed in state/llm_cache.sqlite")
    from rag_audit.demo_index import get_index
    for ds in man["corpora"]:
        t = time.time()
        ix = get_index(ds)
        print(f"{ds}: BM25 index ready ({ix.M.shape[0]:,} passages x {ix.M.shape[1]:,} terms, {time.time() - t:.0f} s)")
    if "--check" in sys.argv:
        from rag_audit.demo_scenarios import check_pack
        problems = check_pack(verbose=True)
        if problems:
            sys.exit("the prepared scenarios do NOT reproduce:\n  " + "\n  ".join(problems))
        print("all prepared scenarios reproduce the recorded outcomes")
    print("\nReady. Start the demonstration with:  bash scripts/demo.sh   (or: python -m streamlit run app.py)")


if __name__ == "__main__":
    main()
