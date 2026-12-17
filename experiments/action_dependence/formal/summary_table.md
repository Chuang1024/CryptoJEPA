# formal summary table

Test: 80 episodes, 1600 windows, 10 donor permutations. Seed base 10000, policy 424242, bootstrap seed 20261217 (20000 resamples).

| Metric (episode-level mean) | Mean | 95% CI low | 95% CI high | Episode SD | Min | Max |
|---|---|---|---|---|---|---|
| Delta = MSE(B) - MSE(A) | -0.000432 | -0.006624 | 0.003044 | 0.025656 | -0.224614 | 0.023192 |
| MSE(A), recorded action | 0.386562 | 0.349377 | 0.426124 | 0.176332 | 0.093912 | 1.115677 |
| MSE(B), donor action | 0.386130 | 0.350741 | 0.423054 | 0.166257 | 0.092868 | 0.891062 |
| MSE(context copy) | 0.492218 | 0.455665 | 0.530382 | 0.172401 | 0.173719 | 1.022657 |
| MSE(pred_A, pred_B) | 0.004899 | 0.002908 | 0.008512 | 0.014670 | 0.001570 | 0.131906 |
| L2(pred_A, pred_B) | 0.404287 | 0.389389 | 0.425676 | 0.085847 | 0.293785 | 1.078314 |
| cosine(pred_A, pred_B) | 0.996256 | 0.995693 | 0.996777 | 0.002490 | 0.986226 | 0.999130 |
| Fraction windows A better than B mean | 0.587500 | 0.560000 | 0.615000 | 0.125663 | 0.350000 | 0.850000 |
| MSE(A) - MSE(copy) | -0.105657 | -0.116315 | -0.094600 | 0.050158 | -0.231132 | 0.093019 |

Episodes with Delta>0: 0.7625 (61/80); CI excludes zero: False; CI above zero: False.

Teacher positive control: Delta=0.071118 95% CI [0.061849, 0.080629], A=0.095910, B=0.167028, episodes positive 1.000.

Claim: NOT established (CI includes zero or mean <= 0); do not claim reliable next-action benefit.
