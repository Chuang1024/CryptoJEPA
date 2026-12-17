"""Write compact human-readable summary tables and episode lists for pilot/formal runs."""
import csv, json
from pathlib import Path

HERE = Path(__file__).resolve().parent

for name in ("pilot", "formal"):
    d = HERE / name
    s = json.load(open(d / "summary.json"))
    m = s["metrics"]
    lines = []
    lines.append(f"# {name} summary table\n")
    lines.append(f"Test: {s['counts']['episodes_included']} episodes, {s['counts']['windows']} windows, "
                 f"{s['counts']['permutations']} donor permutations. Seed base {s['seeds']['test_base_seed']}, "
                 f"policy {s['seeds']['policy_seed']}, bootstrap seed {s['seeds']['bootstrap_seed']} "
                 f"({s['seeds']['bootstrap_resamples']} resamples).\n")
    lines.append("| Metric (episode-level mean) | Mean | 95% CI low | 95% CI high | Episode SD | Min | Max |")
    lines.append("|---|---|---|---|---|---|---|")
    labels = {
        "delta": "Delta = MSE(B) - MSE(A)",
        "mse_A": "MSE(A), recorded action",
        "mse_B": "MSE(B), donor action",
        "mse_copy": "MSE(context copy)",
        "pred_AB_mse": "MSE(pred_A, pred_B)",
        "pred_AB_l2": "L2(pred_A, pred_B)",
        "pred_AB_cosine": "cosine(pred_A, pred_B)",
        "frac_windows_A_better": "Fraction windows A better than B mean",
        "mse_A_minus_copy": "MSE(A) - MSE(copy)",
    }
    for k, lab in labels.items():
        v = m[k]
        lines.append(f"| {lab} | {v['episode_mean']:.6f} | {v['ci95_low']:.6f} | {v['ci95_high']:.6f} | "
                     f"{v['episode_std']:.6f} | {v['episode_min']:.6f} | {v['episode_max']:.6f} |")
    lines.append("")
    lines.append(f"Episodes with Delta>0: {m['delta'].get('frac_episodes_positive', float('nan')):.4f} "
                 f"({int(round(m['delta'].get('frac_episodes_positive', 0) * s['counts']['episodes_included']))}/"
                 f"{s['counts']['episodes_included']}); CI excludes zero: {m['delta'].get('ci_excludes_zero')}; "
                 f"CI above zero: {m['delta'].get('ci_above_zero')}.\n")
    if s.get("teacher_baseline"):
        tb = s["teacher_baseline"]
        lines.append(f"Teacher positive control: Delta={tb['delta_teacher']:.6f} "
                     f"95% CI [{tb['delta_teacher_ci95'][0]:.6f}, {tb['delta_teacher_ci95'][1]:.6f}], "
                     f"A={tb['mse_A_teacher_predictor']:.6f}, B={tb['mse_B_teacher_predictor']:.6f}, "
                     f"episodes positive {tb['frac_episodes_teacher_delta_positive']:.3f}.\n")
    lines.append("Claim: " + ("positive and CI above zero" if m["delta"].get("ci_above_zero") else
                             "NOT established (CI includes zero or mean <= 0); do not claim reliable next-action benefit") + ".\n")
    (d / "summary_table.md").write_text("\n".join(lines), encoding="utf-8")
    # episode list CSV
    man = json.load(open(d / "episode_manifest.json"))
    with open(d / "episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode_index", "reset_seed", "num_frames", "num_actions", "success", "truncated",
                    "nan_actions", "nan_states", "frames_sha256", "actions_sha256"])
        for e in man["episodes"]:
            w.writerow([e["episode_index"], e["reset_seed"], e["num_frames"], e["num_actions"],
                        e["success"], e["truncated"], e["nan_actions"], e["nan_states"],
                        e["frames_sha256"], e["actions_sha256"]])
    print("wrote", d / "summary_table.md", d / "episodes.csv")
