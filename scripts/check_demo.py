"""Replay every prepared scenario without a generator and compare with demo_pack/expected.json.

    python scripts/check_demo.py          # after scripts/prepare_demo.py

The generator is cache-only: no model is contacted and nothing is paid, whatever .env contains.
Exit status 0 means that every scenario reproduces the recorded outcome on this machine.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag_audit.demo_scenarios import check_pack  # noqa: E402

problems = check_pack(verbose=True)
if problems:
    print("\nDIFFERENCES:\n  " + "\n  ".join(problems))
    sys.exit(1)
print("\nall prepared scenarios reproduce the recorded outcomes")
