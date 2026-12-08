"""Compact console view of results/summary_<namespace>.json.   python scripts/show_summary.py NS"""
import json
import sys
from pathlib import Path

s = json.loads((Path(__file__).resolve().parents[1] / f"results/summary_{sys.argv[1]}.json").read_text())
print(s["namespace"], s["status"], s["counts"], s["gold_stage_of_failing"])
for m, v in s["methods"].items():
    print(f"{m:15s} rep {v['repaired']:3d}/{v['n']} {100 * v['repair_rate']:5.1f}% [{100 * v['repair_rate_ci95'][0]:.0f},{100 * v['repair_rate_ci95'][1]:.0f}] calls {v['mean_calls_all']:.2f} "
          f"toRep {v['mean_calls_to_repair'] or 0:.2f} medpen {v['median_penalty']} grounded {v['grounded_repairs']} auc {v.get('auc_budget', 0):.3f} curve {[round(100 * x) for x in v['repair_rate_at_budget']]}")
for ref in ("picky_vs", "picky_fb_vs"):
    for m, v in s.get(ref, {}).items():
        print(f"{ref:12s}{m:15s} d={100 * v['delta_repair_rate']:+.1f} [{100 * v['delta_repair_rate_ci95'][0]:+.1f},{100 * v['delta_repair_rate_ci95'][1]:+.1f}] p={v.get('mcnemar_p_holm', v['mcnemar_p']):.3f} "
              f"only {v.get('ref_only', v.get('picky_only'))}/{v['other_only']} dcalls {v['delta_calls_all']:+.2f} dAUC {v.get('delta_auc_budget', 0):+.3f} {[round(x, 3) for x in v.get('delta_auc_budget_ci95', [0, 0])]} "
              f"dpen {v['delta_penalty_both_repaired']} lower/eq/higher {v.get('ref_lower_penalty', v.get('picky_lower_penalty'))}/{v['equal_penalty']}/{v['other_lower_penalty']}")
w = s.get("witness_picky")
if w:
    print({k: (round(w[k], 3) if isinstance(w[k], float) else w[k]) for k in ("found", "found_rate", "mean_size", "mean_precision_vs_gold", "mean_recall_vs_gold", "all_witnesses_gold", "mean_probe_calls",
                                                                             "stage_agreement_when_found", "majority_class_baseline")})
    print(w["confusion_gold_by_pred"]); print(w["repair_rate_by_pred_stage"])
