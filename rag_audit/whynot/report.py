"""Statistics and figures computed from raw trial records only.

    python -m rag_audit.whynot.report --namespace NS [--figures]

Writes results/summary_NS.json (+ results/NS/*.csv, paper/figures/*_NS.pdf with --figures).
Unit of analysis: a failing query. Uncertainty: percentile bootstrap over queries (10,000 resamples,
seed 2027); paired comparisons resample queries jointly. Repair is a paired binary outcome, so the
exact McNemar test is reported with Holm correction over the baselines compared with Picky.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict

import numpy as np

from ..config import path

STAGES = ("retrieve", "select", "generate")
BASELINES = ("blind_penalty", "blind_contains", "blind_random", "ladder")
ALL = ("picky", "picky_fb", "picky_noprobe", "oracle_gold") + BASELINES
RNG_SEED, N_BOOT = 2027, 10000


def boot_ci(x, rng, stat=np.mean):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [None, None]
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    s = np.sort(stat(x[idx], axis=1))
    return [float(s[int(0.025 * N_BOOT)]), float(s[int(0.975 * N_BOOT) - 1])]


def mcnemar_exact(b, c):
    """Two-sided exact binomial test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def load(ns):
    d = path(f"results/{ns}/x").parent
    man = json.loads((d / "manifest.json").read_text())
    trials = defaultdict(dict)
    for line in (d / "trials.jsonl").read_text().splitlines():
        r = json.loads(line)
        trials[r["case"]][r["method"]] = r
        if r["method"] == "picky" and "fb" in r:   # virtual method: witness-guided search, then witness-free fallback (same run)
            trials[r["case"]]["picky_fb"] = {"case": r["case"], "method": "picky_fb", **r["fb"]}
    attempts = [json.loads(l) for l in (d / "attempts.jsonl").read_text().splitlines()] if (d / "attempts.jsonl").exists() else []
    return man, trials, attempts


def summarise(ns):
    man, trials, attempts = load(ns)
    rng = np.random.default_rng(RNG_SEED)
    B = man["budget_calls"]
    base = {c: t["baseline"] for c, t in trials.items() if "baseline" in t}
    failing = [c for c in man["question_ids"] if c in base and not base[c]["correct"]]
    has_fb = any("picky_fb" in t for t in trials.values())      # namespaces older than the fallback variant do not have it
    methods = [m for m in ALL if m in man["methods"] or (m == "picky_fb" and has_fb)]
    complete = [c for c in failing if all(m in trials[c] for m in methods)]
    out = {"namespace": ns, "status": "complete" if len(base) == man["n_questions"] and len(complete) == len(failing) else "partial",
           "manifest": {k: man[k] for k in ("dataset", "split", "n_questions", "model", "base_config", "budget_calls", "code_sha256", "created_utc", "penalty_weights")},
           "counts": {"questions_planned": man["n_questions"], "baseline_done": len(base), "baseline_correct": sum(b["correct"] for b in base.values()),
                      "failing": len(failing), "failing_with_all_methods": len(complete),
                      "attempt_errors": sum(a["status"] == "error" for a in attempts),
                      "baseline_invalid_json": sum(not b.get("valid_json", True) for b in base.values())},
           "baseline_accuracy": sum(b["correct"] for b in base.values()) / max(1, len(base)),
           "gold_stage_of_failing": dict(Counter(base[c]["gold_stage"] for c in complete))}
    n = len(complete)
    if n == 0:
        return out, man, trials, complete
    R = {m: [trials[c][m] for c in complete] for m in methods}
    rep = {m: np.array([r["repaired"] for r in R[m]], dtype=float) for m in methods}
    calls = {m: np.array([r["calls"] for r in R[m]], dtype=float) for m in methods}                 # all calls, including explanation
    at = {m: np.array([(r.get("repair_at_call") or r["calls"]) if r["repaired"] else np.inf for r in R[m]]) for m in methods}   # call at which the repair was verified
    out["methods"] = {}
    for m in methods:
        ok = rep[m] == 1
        pen = [r["repair"]["penalty"] for r in R[m] if r["repaired"]]
        out["methods"][m] = {
            "n": n, "repaired": int(ok.sum()), "repair_rate": float(ok.mean()), "repair_rate_ci95": boot_ci(rep[m], rng),
            "mean_calls_all": float(calls[m].mean()), "mean_calls_all_ci95": boot_ci(calls[m], rng),
            "mean_calls_to_repair": float(at[m][ok].mean()) if ok.any() else None, "median_calls_to_repair": float(np.median(at[m][ok])) if ok.any() else None,
            "median_penalty": float(np.median(pen)) if pen else None, "mean_penalty": float(np.mean(pen)) if pen else None,
            "grounded_repairs": int(sum(r["grounded"] for r in R[m])), "grounded_share_of_repairs": float(sum(r["grounded"] for r in R[m]) / ok.sum()) if ok.any() else None,
            "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in R[m]])), "mean_compute_s": float(np.mean([r["compute_s"] for r in R[m]])),
            "total_cost_usd": float(sum(r.get("cost_usd") or 0 for r in R[m])),
            "repair_rate_at_budget": [float(np.mean(at[m] <= b)) for b in range(1, B + 1)]}
        out["methods"][m]["auc_budget"] = float(np.mean(out["methods"][m]["repair_rate_at_budget"]))
    # paired comparisons of the witness-guided search (picky) and of its variant with fallback (picky_fb) against every other method
    for ref in [x for x in ("picky", "picky_fb") if x in methods]:
        comp = {}
        for m in [x for x in methods if x != ref]:
            d = rep[ref] - rep[m]
            b_, c_ = int(((rep[ref] == 1) & (rep[m] == 0)).sum()), int(((rep[ref] == 0) & (rep[m] == 1)).sum())
            both = (rep[ref] == 1) & (rep[m] == 1)
            dc = at[ref][both] - at[m][both]
            dp = np.array([a["repair"]["penalty"] - b["repair"]["penalty"] for a, b in zip(R[ref], R[m]) if a["repaired"] and b["repaired"]])
            dall = calls[ref] - calls[m]
            dauc = np.array([[float(x <= bb) for bb in range(1, B + 1)] for x in at[ref]]).mean(axis=1) - np.array([[float(x <= bb) for bb in range(1, B + 1)] for x in at[m]]).mean(axis=1)
            comp[m] = {"delta_repair_rate": float(d.mean()), "delta_repair_rate_ci95": boot_ci(d, rng), "ref_only": b_, "other_only": c_,
                       "mcnemar_p": mcnemar_exact(b_, c_), "n_both_repaired": int(both.sum()),
                       "delta_calls_to_repair_both_repaired": float(dc.mean()) if both.any() else None, "delta_calls_to_repair_both_repaired_ci95": boot_ci(dc, rng),
                       "delta_calls_all": float(dall.mean()), "delta_calls_all_ci95": boot_ci(dall, rng),
                       "delta_auc_budget": float(dauc.mean()), "delta_auc_budget_ci95": boot_ci(dauc, rng),
                       "delta_penalty_both_repaired": float(dp.mean()) if len(dp) else None, "delta_penalty_both_repaired_ci95": boot_ci(dp, rng),
                       "ref_lower_penalty": int((dp < -1e-9).sum()), "equal_penalty": int((np.abs(dp) <= 1e-9).sum()), "other_lower_penalty": int((dp > 1e-9).sum())}
        bl = [m for m in BASELINES if m in comp]
        for m, p in zip(bl, holm([comp[m]["mcnemar_p"] for m in bl])):
            comp[m]["mcnemar_p_holm"] = p
        out[f"{ref}_vs"] = comp
    # witnesses and picky operator
    for m in [x for x in ("picky", "picky_noprobe") if x in methods]:
        found = [r for r in R[m] if r["witnesses"]]
        pred = [r["picky"]["stage"] for r in R[m]]
        gold = [base[c]["gold_stage"] for c in complete]
        conf = Counter(zip(gold, pred))
        agree = np.array([p == g for p, g in zip(pred, gold)], dtype=float)
        agree_found = np.array([p == g for p, g in zip(pred, gold) if p != "no-witness"], dtype=float)
        out[f"witness_{m}"] = {
            "found": len(found), "found_rate": len(found) / n, "found_rate_ci95": boot_ci([bool(r["witnesses"]) for r in R[m]], rng),
            "mean_size": float(np.mean([len(r["witnesses"]) for r in found])) if found else None,
            "mean_precision_vs_gold": float(np.mean([r["witness_precision"] for r in found])) if found else None,
            "mean_recall_vs_gold": float(np.mean([r["witness_recall"] for r in found])) if found else None,
            "all_witnesses_gold": int(sum(r["witness_precision"] == 1.0 for r in found)), "exactly_gold_set": int(sum(r["witness_precision"] == 1.0 and r["witness_recall"] == 1.0 for r in found)),
            "mean_probe_calls": float(np.mean([r["by_purpose"].get("probe", 0) for r in R[m]])),
            "stage_agreement_all": float(agree.mean()), "stage_agreement_all_ci95": boot_ci(agree, rng),
            "stage_agreement_when_found": float(agree_found.mean()) if len(agree_found) else None, "stage_agreement_when_found_ci95": boot_ci(agree_found, rng),
            "majority_class_baseline": max(Counter(gold).values()) / n,
            "confusion_gold_by_pred": {g: {p: conf.get((g, p), 0) for p in STAGES + ("no-witness",)} for g in STAGES},
            "repair_rate_by_pred_stage": {s: (float(np.mean([r["repaired"] for r in R[m] if r["picky"]["stage"] == s])) if any(r["picky"]["stage"] == s for r in R[m]) else None)
                                          for s in STAGES + ("no-witness",)}}
    # the no-witness verdict as a prediction: are failures without a witness repairable by ANY witness-free search?
    if "picky" in methods:
        bl = [m for m in BASELINES if m in methods]
        nw = np.array([not r["witnesses"] for r in R["picky"]])
        anyb = np.array([any(trials[c][m]["repaired"] for m in bl) for c in complete], dtype=float)
        orc = rep["oracle_gold"] if "oracle_gold" in methods else None
        gstage = np.array([base[c]["gold_stage"] for c in complete])
        up = np.isin(gstage, ("retrieve", "select"))          # gold-evidence localisation blames retrieval or selection

        def diff_ci(x, mask):
            idx = rng.integers(0, n, size=(N_BOOT, n))
            xs, ms = x[idx], mask[idx]
            with np.errstate(invalid="ignore", divide="ignore"):
                d = np.sort((xs * ms).sum(1) / ms.sum(1) - (xs * ~ms).sum(1) / (~ms).sum(1))
            d = d[~np.isnan(d)]
            return [float(d[int(0.025 * len(d))]), float(d[int(0.975 * len(d)) - 1])] if len(d) else [None, None]
        out["no_witness_verdict"] = {
            "baselines_pooled": bl, "n_no_witness": int(nw.sum()), "n_witness": int((~nw).sum()),
            "any_baseline_repair_rate_no_witness": float(anyb[nw].mean()) if nw.any() else None,
            "any_baseline_repair_rate_witness": float(anyb[~nw].mean()) if (~nw).any() else None,
            "difference_ci95": diff_ci(anyb, ~nw) if nw.any() and (~nw).any() else [None, None],
            "oracle_repair_rate_no_witness": float(orc[nw].mean()) if orc is not None and nw.any() else None,
            "oracle_repair_rate_witness": float(orc[~nw].mean()) if orc is not None and (~nw).any() else None,
            "picky_mean_calls_no_witness": float(calls["picky"][nw].mean()) if nw.any() else None,
            "blind_penalty_mean_calls_no_witness": float(calls["blind_penalty"][nw].mean()) if "blind_penalty" in methods and nw.any() else None,
            "gold_stage_retrieve_or_select": {"n": int(up.sum()), "flagged_no_witness": int((up & nw).sum()),
                                              "oracle_repair_rate_if_flagged": float(orc[up & nw].mean()) if orc is not None and (up & nw).any() else None,
                                              "oracle_repair_rate_if_witness": float(orc[up & ~nw].mean()) if orc is not None and (up & ~nw).any() else None}}
        # ---- post-hoc descriptive analyses (added after the held-out runs were read; not pre-specified) ----
        P = R["picky"]
        spec_ok = np.array([bool((r.get("speculative") or {}).get("ok")) for r in P])
        wit = ~nw
        probe_wit = wit & ~spec_ok                      # witness obtained by sufficiency probes, not by a successful speculative replay
        pick_rep = np.array([bool(r["repaired"]) for r in P])
        gold_w = [base[c]["gold_stage"] for c, w in zip(complete, wit) if w]
        others = [m for m in methods if m != "picky"]
        any_other_ctx = np.array([any(trials[c][m]["repaired"] for m in others) for c in complete])
        cheaper = 0
        for c, r in zip(complete, P):
            if r["repaired"]:
                if any(trials[c][m]["repaired"] and trials[c][m]["repair"]["penalty"] < r["repair"]["penalty"] - 1e-9 for m in bl):
                    cheaper += 1
        post = {"note": "post-hoc, descriptive; defined after reading the held-out results",
                "witness_by_speculative_replay": int((wit & spec_ok).sum()), "witness_by_probes": int(probe_wit.sum()),
                "any_baseline_repair_rate_probe_witness": float(anyb[probe_wit].mean()) if probe_wit.any() else None,
                "any_baseline_repair_rate_probe_witness_picky_unrepaired": float(anyb[probe_wit & ~pick_rep].mean()) if (probe_wit & ~pick_rep).any() else None,
                "n_probe_witness_picky_unrepaired": int((probe_wit & ~pick_rep).sum()),
                "difference_probe_witness_vs_no_witness_ci95": None,
                "no_witness_but_repaired_by_some_method": int((nw & any_other_ctx).sum()),
                "any_baseline_repair_rate_all": float(anyb.mean()),
                "majority_class_baseline_on_witness_cases": (max(Counter(gold_w).values()) / len(gold_w)) if gold_w else None,
                "picky_repairs_with_cheaper_baseline_repair": cheaper, "picky_repairs": int(pick_rep.sum())}
        sub = nw | probe_wit
        if nw.any() and probe_wit.any():
            idx = rng.integers(0, n, size=(N_BOOT, n))
            a_, pw_, nw_ = anyb[idx], probe_wit[idx], nw[idx]
            with np.errstate(invalid="ignore", divide="ignore"):
                d = np.sort((a_ * pw_).sum(1) / pw_.sum(1) - (a_ * nw_).sum(1) / nw_.sum(1))
            d = d[~np.isnan(d)]
            post["difference_probe_witness_vs_no_witness_ci95"] = [float(d[int(0.025 * len(d))]), float(d[int(0.975 * len(d)) - 1])]
        if "blind_contains" in methods:   # a trivial predictor of repairability, for comparison with the no-witness verdict
            ob = [m for m in bl if m != "blind_contains"]
            fast = np.array([bool(trials[c]["blind_contains"]["repaired"] and (trials[c]["blind_contains"].get("repair_at_call") or 99) <= 3) for c in complete])
            anyo = np.array([any(trials[c][m]["repaired"] for m in ob) for c in complete], dtype=float)
            post["trivial_predictor_ansstr_within_3_calls"] = {"n_positive": int(fast.sum()), "other_baselines_repair_rate_if_positive": float(anyo[fast].mean()) if fast.any() else None,
                                                               "other_baselines_repair_rate_if_negative": float(anyo[~fast].mean()) if (~fast).any() else None,
                                                               "calls_spent_if_negative": 3}
            anyo_nw = anyo  # same reference set for the verdict: baselines other than AnsStr
            post["no_witness_verdict_same_reference"] = {"other_baselines_repair_rate_no_witness": float(anyo_nw[nw].mean()) if nw.any() else None,
                                                         "other_baselines_repair_rate_witness": float(anyo_nw[wit].mean()) if wit.any() else None}
        # post-hoc description: how often the witness is not certified minimal, how much of the saved calls is early stopping,
        # and the agreement of the operator among the probe-found witnesses and over all failures
        pc = np.array([r["calls"] for r in P], dtype=float) if "calls" in P[0] else calls["picky"]
        post["witness_not_certified_minimal"] = int(sum(1 for r, w in zip(P, wit) if w and not r.get("witness_minimal", True)))
        post["witness_sets_with_two_or_more_passages"] = int(sum(1 for r, w in zip(P, wit) if w and len(r["witnesses"]) >= 2))
        if "blind_penalty" in methods:
            dcall = calls["picky"] - calls["blind_penalty"]
            post["calls_saved_vs_blind"] = {"total_mean": float(dcall.mean()), "part_from_no_witness_cases": float(dcall[nw].sum() / n), "part_from_witness_cases": float(dcall[wit].sum() / n)}
        post["gold_generate_failures"] = int(sum(base[c]["gold_stage"] == "generate" for c in complete))
        post["gold_generate_failures_without_witness"] = int(sum(base[c]["gold_stage"] == "generate" and w_ for c, w_ in zip(complete, nw)))
        out["posthoc"] = post
        out["by_type"] = {t: {"n": int(sum(base[c].get("type") == t for c in complete)),
                              **{m: float(np.mean([trials[c][m]["repaired"] for c in complete if base[c].get("type") == t])) for m in methods}}
                          for t in sorted({base[c].get("type") or "?" for c in complete})}
    return out, man, trials, complete


def figures(ns, out, man):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    B = man["budget_calls"]
    style = {"picky": ("Picky", "#c0392b", "-", "o"), "picky_fb": ("Picky+F", "#8e44ad", "-", "*"),
             "blind_penalty": ("Blind", "#2c3e50", "-", "D"), "blind_random": ("Random", "#2980b9", "--", "v"),
             "blind_contains": ("AnsStr", "#16a085", "-", "P"), "ladder": ("Ladder", "#27ae60", "-.", "x"),
             "picky_noprobe": ("w/o probes", "#e67e22", ":", "s"), "oracle_gold": ("Oracle", "#7f8c8d", ":", "^")}
    fig, ax = plt.subplots(figsize=(3.45, 1.5))
    for m in style:   # fixed order = order of Table I
        v = out.get("methods", {}).get(m)
        if v is None:
            continue
        lab, col, ls, mk = style[m]
        ax.plot(range(1, B + 1), [100 * x for x in v["repair_rate_at_budget"]], label=lab, color=col, ls=ls, marker=mk, ms=2.6,
                lw=1.6 if m == "picky" else 1.0)
    # fair-space control (EVALUATION_PLAN Addendum C): witness-free searches over the fine configuration space, if run
    ff = path(f"results/{ns}/fairspace.jsonl")
    if ff.exists():
        recs = [json.loads(l) for l in ff.read_text().splitlines()]
        n_fail = out["counts"]["failing_with_all_methods"]
        for m, (lab, col, mk) in {"blind_penalty_fine": ("Blind-fine", "#2c3e50", "d"), "blind_contains_fine": ("AnsStr-fine", "#16a085", "p")}.items():
            at = [r["repair_at_call"] for r in recs if r["method"] == m and r["repaired"]]
            if sum(r["method"] == m for r in recs) == n_fail:
                ax.plot(range(1, B + 1), [100 * sum(a <= b for a in at) / n_fail for b in range(1, B + 1)], label=lab, color=col, ls="--", marker=mk, ms=2.6, lw=1.0, mfc="white")
    ax.set_xlabel("generator calls (budget)", fontsize=7.5, labelpad=1.5); ax.set_ylabel("failures repaired (%)", fontsize=7.5, labelpad=1.5)
    ax.tick_params(labelsize=6.5, pad=1.5); ax.set_xticks(range(1, B + 1)); ax.set_ylim(bottom=0); ax.grid(alpha=0.3, lw=0.4)
    ax.legend(fontsize=6.2, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=2.2, labelspacing=0.35, borderaxespad=0.3)
    fig.tight_layout(pad=0.25)
    p = path(f"paper/figures/budget_curve_{ns}.pdf")
    fig.savefig(p); fig.savefig(p.with_suffix(".png"), dpi=200); plt.close(fig)
    return str(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", required=True); ap.add_argument("--figures", action="store_true")
    a = ap.parse_args()
    out, man, trials, complete = summarise(a.namespace)
    if a.figures and out.get("methods"):
        out["figure"] = figures(a.namespace, out, man)
    path(f"results/summary_{a.namespace}.json").write_text(json.dumps(out, indent=2) + "\n")
    if out.get("methods"):
        with path(f"results/{a.namespace}/methods.csv").open("w", newline="") as f:
            cols = ["method", "n", "repaired", "repair_rate", "mean_calls_all", "mean_calls_to_repair", "median_penalty", "grounded_repairs", "mean_prompt_tokens", "mean_compute_s"]
            w = csv.writer(f); w.writerow(cols)
            for m, v in out["methods"].items():
                w.writerow([m] + [v[c] for c in cols[1:]])
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
