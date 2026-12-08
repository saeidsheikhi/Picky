"""The released engine is the evaluated engine, and the released records are the ones the manifests describe."""
import hashlib
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORTED = ("test_hotpot_4omini_v3", "test_hotpot_mistral_v3", "test_hotpot_4omini_sparse_v3", "test_hotpot_qwen7b_v3",
            "test_squad_4omini_v3", "reserve_hotpot_4omini_v3", "dev_hotpot_4omini_v3")


def test_engine_source_hash_equals_the_hash_frozen_in_the_manifests():
    from rag_audit.whynot.experiment import code_hash
    current = code_hash()
    for ns in REPORTED:
        man = json.loads((ROOT / "results" / ns / "manifest.json").read_text())
        assert man["code_sha256"] == current, ns


def test_question_files_match_their_metadata():
    for ds in ("hotpot", "squad"):
        meta = json.loads((ROOT / f"data/{ds}_meta.json").read_text())
        assert hashlib.sha256((ROOT / f"data/{ds}_questions.jsonl").read_bytes()).hexdigest() == meta["questions_sha256"]


def test_manifest_questions_are_the_first_questions_of_their_split():
    for ns in REPORTED:
        man = json.loads((ROOT / "results" / ns / "manifest.json").read_text())
        qs = [json.loads(l) for l in (ROOT / f"data/{man['dataset']}_questions.jsonl").read_text().splitlines() if l.strip()]
        ids = [q["id"] for q in sorted((q for q in qs if q["split"] == man["split"]), key=lambda q: q["order"])]
        off = man.get("offset", 0)
        assert man["question_ids"] == ids[off:off + man["n_questions"]], ns
