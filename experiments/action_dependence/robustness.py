"""Robustness/sensitivity summaries for the formal action-control result.

The pre-registered primary analysis is the episode-level mean Delta with a paired
bootstrap CI (reported in summary.json). This script adds clearly-labelled exploratory
robustness checks (median, trimmed mean, sign test, outlier sensitivity, per-window
distribution, prediction-difference summaries) and the outlier window details.
Does not change the primary result or perform any exclusion.
"""
import argparse, csv, json, math
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=r"D:\DSH\JEPA\CryptoJEPA\experiments\action_dependence\formal")
ap.add_argument("--summary", default=None)
ap.add_argument("--config", default=None)
args = ap.parse_args()
d = Path(args.dir)
summary = json.load(open(args.summary or (d / "summary.json")))
eps = list(csv.DictReader(open(d / "per_episode_metrics.csv")))
for r in eps:
    for k in list(r):
        if k not in ("episode_index", "reset_seed", "num_frames", "n_windows"):
            r[k] = float(r[k])
n = len(eps)
delta = np.array([r["delta"] for r in eps])
mse_A = np.array([r["mse_A"] for r in eps])
mse_B = np.array([r["mse_B"] for r in eps])
copy = np.array([r["mse_copy"] for r in eps])
predAB = np.array([r["pred_AB_mse"] for r in eps])
predAB_l2 = np.array([r["pred_AB_l2"] for r in eps])
predAB_cos = np.array([r["pred_AB_cosine"] for r in eps])
fracA = np.array([r["frac_windows_A_better"] for r in eps])

boot_seed = int(summary["seeds"]["bootstrap_seed"])
n_boot = int(summary["seeds"]["bootstrap_resamples"])
rng = np.random.default_rng(boot_seed)
idx = rng.integers(0, n, size=(n_boot, n))


def ci(a, stat=np.mean):
    b = np.array([stat(a[i]) for i in idx])
    return {"estimate": float(stat(a)), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "se": float(b.std(ddof=1))}


def trimmed_mean(a, frac):
    k = int(np.floor(frac * len(a)))
    s = np.sort(a)
    return float(s[k:len(a) - k].mean()) if k else float(s.mean())


def winsorized_mean(a, frac):
    k = max(1, int(np.floor(frac * len(a))))
    s = np.sort(a)
    lo, hi = s[k], s[len(a) - 1 - k]
    return float(np.clip(a, lo, hi).mean())


# sign test (exact binomial, two-sided)
k_pos = int((delta > 0).sum())
if k_pos >= n / 2:
    tail = sum(math.comb(n, k) for k in range(k_pos, n + 1))
else:
    tail = sum(math.comb(n, k) for k in range(0, k_pos + 1))
p_sign = min(1.0, 2.0 * tail / (2 ** n))
wi = np.argsort(delta)
worst = int(wi[0])
best = int(wi[-1])
mask = np.ones(n, dtype=bool); mask[worst] = False
# bootstrap excluding worst episode (using same indices mapped)
eps2 = [r for j, r in enumerate(eps) if j != worst]
d2 = delta[mask]
rng2 = np.random.default_rng(boot_seed + 3)
idx2 = rng2.integers(0, len(d2), size=(n_boot, len(d2)))
b2 = d2[idx2].mean(axis=1)
wins = list(csv.DictReader(open(d / "per_window_metrics.csv")))
for r in wins:
    for k in list(r):
        if k not in ("window_index", "episode_index", "reset_seed", "t0", "x0_frame", "x1_frame", "x2_frame", "a1_action_row", "n_perms"):
            r[k] = float(r[k])
w_delta = np.array([r["delta_mean"] for r in wins])
w_mseA = np.array([r["mse_A"] for r in wins])
w_mseB = np.array([r["mse_B_mean"] for r in wins])
w_predAB = np.array([r["pred_AB_mse_mean"] for r in wins])
w_in_A_better = np.array([r["mse_A"] < r["mse_B_min"] for r in wins])
# worst window details
w_idx = int(np.argmin(w_delta))
win_best = int(np.argmax(w_delta))
# per-window delta distribution quantiles
qs = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]
out = {
    "primary_note": "Primary = pre-registered episode-level mean Delta with paired bootstrap CI (summary.json). The items below are exploratory robustness summaries; no episode is excluded from the primary result.",
    "n_episodes": n,
    "primary": {
        "delta_episode_mean": float(delta.mean()),
        "delta_episode_mean_ci95": summary["metrics"]["delta"]["ci95_low"], "delta_episode_mean_ci95_high": summary["metrics"]["delta"]["ci95_high"],
        "episode_std": float(delta.std(ddof=1)), "episode_median": float(np.median(delta)),
        "frac_episodes_delta_positive": float((delta > 0).mean()), "n_positive": k_pos,
        "sign_test_two_sided_p": p_sign,
        "pareto": "one episode accounts for the negative mean; see outlier_sensitivity",
    },
    "robustness": {
        "median_delta": ci(delta, np.median),
        "trimmed_mean_5pct": {"estimate": trimmed_mean(delta, 0.05), **{k: v for k, v in ci(delta, lambda a: trimmed_mean(a, 0.05)).items() if k != "estimate"}},
        "trimmed_mean_10pct": {"estimate": trimmed_mean(delta, 0.10), **{k: v for k, v in ci(delta, lambda a: trimmed_mean(a, 0.10)).items() if k != "estimate"}},
        "winsorized_mean_5pct": {"estimate": winsorized_mean(delta, 0.05), **{k: v for k, v in ci(delta, lambda a: winsorized_mean(a, 0.05)).items() if k != "estimate"}},
        "frac_windows_A_better_mean": float(fracA.mean()),
        "frac_windows_A_better_median": float(np.median(fracA)),
    },
    "outlier_sensitivity": {
        "most_negative_episode": {"episode_index": eps[worst]["episode_index"], "reset_seed": eps[worst]["reset_seed"],
                                  "delta": float(delta[worst]), "mse_A": float(mse_A[worst]), "mse_B": float(mse_B[worst]),
                                  "mse_copy": float(copy[worst]), "pred_AB_mse": float(predAB[worst]),
                                  "frac_windows_A_better": float(fracA[worst])},
        "mean_delta_excluding_worst_episode": float(d2.mean()),
        "mean_delta_excluding_worst_episode_ci95": [float(np.percentile(b2, 2.5)), float(np.percentile(b2, 97.5))],
        "n_episodes_excluding_worst": int(len(d2)),
        "share_of_total_delta_mass_from_worst_episode": float(delta[worst] / delta.sum()),
        "most_positive_episode": {"episode_index": eps[best]["episode_index"], "reset_seed": eps[best]["reset_seed"],
                                  "delta": float(delta[best]), "mse_A": float(mse_A[best]), "mse_B": float(mse_B[best])},
        "most_negative_window": {"window_index": wins[w_idx]["window_index"], "episode_index": wins[w_idx]["episode_index"],
                                 "reset_seed": wins[w_idx]["reset_seed"], "t0": wins[w_idx]["t0"],
                                 "mse_A": float(w_mseA[w_idx]), "mse_B_mean": float(w_mseB[w_idx]), "delta_mean": float(w_delta[w_idx]),
                                 "mse_copy": float(wins[w_idx]["mse_copy"]), "pred_AB_mse_mean": float(w_predAB[w_idx])},
        "most_positive_window": {"window_index": wins[win_best]["window_index"], "episode_index": wins[win_best]["episode_index"],
                                 "reset_seed": wins[win_best]["reset_seed"], "t0": wins[win_best]["t0"],
                                 "mse_A": float(w_mseA[win_best]), "mse_B_mean": float(w_mseB[win_best]), "delta_mean": float(w_delta[win_best])},
    },
    "per_window_delta_quantiles": {str(q): float(np.percentile(w_delta, q)) for q in qs},
    "per_window_summary": {
        "n_windows": len(wins),
        "mse_A_mean": float(w_mseA.mean()), "mse_B_mean": float(w_mseB.mean()),
        "delta_mean_window_level": float(w_delta.mean()),
        "n_windows_mse_A_gt_2": int((w_mseA > 2).sum()),
        "n_windows_mse_A_gt_5": int((w_mseA > 5).sum()),
        "frac_windows_A_better_than_B_mean": float((w_mseA < w_mseB).mean()),
    },
    "prediction_difference": {
        "mean": {k: float(v.mean()) for k, v in [("pred_AB_mse", predAB), ("pred_AB_l2", predAB_l2), ("pred_AB_cosine", predAB_cos)]},
        "median": {k: float(np.median(v)) for k, v in [("pred_AB_mse", predAB), ("pred_AB_l2", predAB_l2), ("pred_AB_cosine", predAB_cos)]},
        "excluding_worst_episode_mean": {k: float(v[mask].mean()) for k, v in [("pred_AB_mse", predAB), ("pred_AB_l2", predAB_l2), ("pred_AB_cosine", predAB_cos)]},
        "ratio_predAB_mse_to_mse_A": float(predAB.mean() / mse_A.mean()),
        "ratio_predAB_mse_to_mse_A_median_episode": float(np.median(predAB / mse_A)),
        "corr_episode_predAB_mse_vs_delta": float(np.corrcoef(predAB, delta)[0, 1]),
    },
    "accuracy_reference": {
        "mse_A": {"mean": float(mse_A.mean()), "median": float(np.median(mse_A))},
        "mse_B": {"mean": float(mse_B.mean()), "median": float(np.median(mse_B))},
        "mse_copy": {"mean": float(copy.mean()), "median": float(np.median(copy))},
        "mse_A_minus_copy": {"mean": float((mse_A - copy).mean()), "ci95": summary["metrics"]["mse_A_minus_copy"]["ci95_low"], "ci95_high": summary["metrics"]["mse_A_minus_copy"]["ci95_high"]},
        "frac_episodes_A_better_than_copy": float((mse_A < copy).mean()),
        "frac_windows_A_better_than_copy": float(np.mean(w_mseA < np.array([r["mse_copy"] for r in wins], dtype=float))),
    },
    "teacher_positive_control": summary.get("teacher_baseline"),
    "target_rms": {k: v for k, v in summary["test_set_diagnostics"].items() if k.startswith("target_rms") or k == "per_episode_target_rms_mean"},
}
json.dump(out, open(d / "robustness.json", "w"), indent=2)
print(json.dumps(out, indent=2))
