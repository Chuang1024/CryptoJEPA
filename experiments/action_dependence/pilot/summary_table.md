# pilot summary table

Test: 8 episodes, 160 windows, 10 donor permutations. Seed base 9900, policy 424242, bootstrap seed 20261217 (20000 resamples).

| Metric (episode-level mean) | Mean | 95% CI low | 95% CI high | Episode SD | Min | Max |
|---|---|---|---|---|---|---|
| Delta = MSE(B) - MSE(A) | 0.000514 | -0.003352 | 0.004110 | 0.005836 | -0.008323 | 0.006814 |
| MSE(A), recorded action | 0.475270 | 0.415155 | 0.536072 | 0.093974 | 0.359061 | 0.624944 |
| MSE(B), donor action | 0.475784 | 0.418317 | 0.533767 | 0.090244 | 0.365876 | 0.617616 |
| MSE(context copy) | 0.581847 | 0.516534 | 0.648447 | 0.101135 | 0.445622 | 0.743989 |
| MSE(pred_A, pred_B) | 0.003046 | 0.002628 | 0.003536 | 0.000712 | 0.002375 | 0.004359 |
| L2(pred_A, pred_B) | 0.405163 | 0.379945 | 0.434494 | 0.042587 | 0.365631 | 0.476628 |
| cosine(pred_A, pred_B) | 0.996783 | 0.995845 | 0.997496 | 0.001313 | 0.993952 | 0.997932 |
| Fraction windows A better than B mean | 0.550000 | 0.462500 | 0.631250 | 0.130931 | 0.350000 | 0.700000 |
| MSE(A) - MSE(copy) | -0.106577 | -0.133957 | -0.081019 | 0.041147 | -0.172394 | -0.052945 |

Episodes with Delta>0: 0.6250 (5/8); CI excludes zero: False; CI above zero: False.

Teacher positive control: Delta=0.085780 95% CI [0.068006, 0.103840], A=0.147721, B=0.233501, episodes positive 1.000.

Claim: NOT established (CI includes zero or mean <= 0); do not claim reliable next-action benefit.
