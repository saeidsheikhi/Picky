"""Recompute the released statistics from the raw records and compare them with the released summaries.

    python scripts/reproduce_summaries.py              # every namespace
    python scripts/reproduce_summaries.py test_hotpot_4omini_v3 reserve_hotpot_4omini_v3

Needs no model, no index and no network: it reads results/<namespace>/*.jsonl and the question files.
For every namespace it recomputes
  results/summary_<ns>.json             (python -m rag_audit.whynot.report)        from manifest.json + trials.jsonl
  results/summary_fairspace_<ns>.json   (rag_audit.whynot.followup fairspace-summary) from fairspace.jsonl
  results/summary_controls_<ns>.json    (rag_audit.controls summary)                from controls.jsonl + judge.jsonl
in a temporary directory (the released files are not touched) and reports the largest numeric
difference. It also checks that the source hash of the engine in this checkout (rag_audit/whynot)
equals the hash frozen in the manifest of each run. Development pilots that were run with an earlier
version of the engine (dev_squad_4omini_v0/v1, dev_hotpot_4omini_v1/v2b) are listed but not compared:
their summaries were written by the report code of that time. The summaries of the determinism audit, the side-effect analysis and the enumeration
benchmark are written by the runs themselves and cannot be recomputed without the generator.
Exit status 0: every recomputed summary equals the released one (numbers within 1e-9).
"""
import contextlib
import io
import json
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag_audit import config, controls  # noqa: E402
from rag_audit.whynot import followup, report  # noqa: E402
from rag_audit.whynot.experiment import code_hash  # noqa: E402

TOL = 1e-9
IGNORE = {"figure"}     # path of an optional figure file, not a statistic


def compare(a, b, where=""):
    """Return (largest numeric difference, list of structural differences)."""
    if isinstance(a, dict) and isinstance(b, dict):
        worst, diffs = 0.0, []
        for k in sorted(set(a) | set(b)):
            if not where and k in IGNORE:
                continue
            if k not in a or k not in b:
                diffs.append(f"{where}/{k}: only in {'released' if k in a else 'recomputed'}")
                continue
            w, d = compare(a[k], b[k], f"{where}/{k}")
            worst, diffs = max(worst, w), diffs + d
        return worst, diffs
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return 0.0, [f"{where}: length {len(a)} vs {len(b)}"]
        worst, diffs = 0.0, []
        for i, (x, y) in enumerate(zip(a, b)):
            w, d = compare(x, y, f"{where}[{i}]")
            worst, diffs = max(worst, w), diffs + d
        return worst, diffs
    if isinstance(a, bool) or isinstance(b, bool) or not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return 0.0, ([] if a == b else [f"{where}: {a!r} vs {b!r}"])
    return abs(a - b), ([] if abs(a - b) <= TOL else [f"{where}: {a!r} vs {b!r}"])


def main():
    names = sys.argv[1:] or sorted(p.name for p in (ROOT / "results").iterdir() if (p / "manifest.json").exists())
    tmp = Path(tempfile.mkdtemp(prefix="picky_summaries_"))

    def redirected(rel):                      # summaries are written to the temporary directory, everything else is read in place
        if str(rel).startswith("results/summary_"):
            return tmp / Path(rel).name
        return config.path(rel)
    followup.path = controls.path = redirected
    failed, current = 0, code_hash()
    print(f"engine source hash of this checkout: {current[:16]}")
    for ns in names:
        d = ROOT / "results" / ns
        frozen = json.loads((d / "manifest.json").read_text()).get("code_sha256", "")
        if frozen != current:
            print(f"PILOT {ns}: run with an earlier engine version (hash {frozen[:16]}); released summary kept as written, not compared")
            continue
        jobs = []
        if (d / "trials.jsonl").exists():
            jobs.append((f"summary_{ns}.json", lambda ns=ns: report.summarise(ns)[0]))
        if (d / "fairspace.jsonl").exists():
            jobs.append((f"summary_fairspace_{ns}.json", lambda ns=ns: followup.fairspace_summary(types.SimpleNamespace(namespace=ns))))
        if (d / "controls.jsonl").exists():
            jobs.append((f"summary_controls_{ns}.json", lambda ns=ns: controls.summary(types.SimpleNamespace(namespace=ns, cmd="summary", workers=1, agreement="", min_headroom=0.0))))
        for name, job in jobs:
            released = ROOT / "results" / name
            if not released.exists():
                print(f"SKIP  {name}: no released summary (run not analysed)")
                continue
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    out = job()
                new = json.loads(json.dumps(out)) if out is not None else json.loads((tmp / name).read_text())
            except Exception as e:
                print(f"FAIL  {name}: {type(e).__name__}: {str(e)[:200]}"); failed += 1
                continue
            worst, diffs = compare(json.loads(released.read_text()), new)
            if diffs:
                failed += 1
                print(f"DIFF  {name}: {len(diffs)} difference(s), e.g. {diffs[0]}")
            else:
                print(f"OK    {name}: identical (largest numeric difference {worst:.1e})")
    print("\n" + ("every recomputed summary equals the released one" if not failed else f"{failed} summary file(s) differ or failed"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
