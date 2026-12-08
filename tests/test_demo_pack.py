"""The prepared scenarios replay from the installed demonstration pack and give the recorded outcomes.

Skipped until the pack is installed (python scripts/prepare_demo.py). No model is contacted.
"""
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _installed():
    from rag_audit.demo_index import available
    return (ROOT / "state/llm_cache.sqlite").exists() and available("hotpot") and available("squad")


def test_manifest_lists_every_file_of_the_pack():
    import hashlib
    man = json.loads((ROOT / "demo_pack/MANIFEST.json").read_text())
    on_disk = {f.relative_to(ROOT / "demo_pack").as_posix() for f in (ROOT / "demo_pack").rglob("*") if f.is_file()} - {"MANIFEST.json", "README.md"}
    assert on_disk == set(man["files"])
    for rel, info in man["files"].items():
        assert hashlib.sha256((ROOT / "demo_pack" / rel).read_bytes()).hexdigest() == info["sha256"], rel


def test_every_listed_example_has_a_recorded_outcome():
    listed = {(ds, e["id"]) for ds, v in json.loads((ROOT / "demo/examples.json").read_text()).items() if isinstance(v, list) for e in v}
    recorded = {(e["corpus"], e["id"]) for e in json.loads((ROOT / "demo_pack/expected.json").read_text())}
    assert listed == recorded


@pytest.mark.skipif(not _installed(), reason="demonstration pack not installed: run python scripts/prepare_demo.py")
def test_prepared_scenarios_reproduce_without_a_generator():
    from rag_audit.demo_scenarios import check_pack
    assert check_pack() == []
