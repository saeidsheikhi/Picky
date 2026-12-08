"""Report what this installation can do. Prints no secret and contacts no paid endpoint.

    python scripts/preflight.py
"""
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag_audit.config import env  # noqa: E402

report = {"python": sys.version.split()[0], "packages": {}, "demonstration_pack_installed": False, "corpora": {}, "ollama": {}, "openrouter": {}}
for mod in ("numpy", "scipy", "pandas", "streamlit", "altair", "fastembed", "requests", "dotenv", "pytest", "datasets", "matplotlib"):
    try:
        m = importlib.import_module(mod)
        report["packages"][mod] = getattr(m, "__version__", "installed")
    except Exception:
        report["packages"][mod] = "MISSING" + (" (only needed for rebuilding corpora and figures)" if mod in ("datasets", "matplotlib") else "")
try:
    from rag_audit.demo_index import available, index_dir
    for ds in ("hotpot", "squad"):
        if (ROOT / f"data/{ds}_meta.json").exists():
            d = index_dir(ds)
            report["corpora"][ds] = {"passages_file": (ROOT / f"data/{ds}_passages.jsonl").exists(), "full_dense_index": (d / "dense.npy").exists(),
                                     "stored_scores_of_demo_pack": (d / "dense_scores.npz").exists(), "usable": available(ds)}
    report["demonstration_pack_installed"] = (ROOT / "state/llm_cache.sqlite").exists() and all(v["usable"] for v in report["corpora"].values())
except Exception as e:
    report["corpora"]["error"] = type(e).__name__
try:
    import requests
    tags = requests.get(env("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/tags", timeout=5).json()["models"]
    names = sorted(m["name"] for m in tags)
    report["ollama"] = {"reachable": True, "models": names, "embedding_model_present": (env("OLLAMA_EMBED_MODEL") or "nomic-embed-text:latest") in names}
except Exception as e:
    report["ollama"] = {"reachable": False, "reason": type(e).__name__}
report["openrouter"] = {"key_configured": bool(env("OPENROUTER_API_KEY")), "enabled": env("OPENROUTER_ENABLED", "1") == "1", "cap_usd": env("OPENROUTER_MAX_USD", "10")}
if report["openrouter"]["key_configured"]:
    try:
        from rag_audit import providers
        b = providers.budget()
        report["openrouter"]["accounted_usd"] = round(b["accounted_usd"], 4)
    except Exception as e:
        report["openrouter"]["ledger"] = type(e).__name__
print(json.dumps(report, indent=2))
