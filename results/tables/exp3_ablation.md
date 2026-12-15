# Experiment 3 — Naive / Reuse / Packed ablation over B in {1,2,4,8,16,32}

| recipe | B | source | encoder_s | action_s | predictor_s | eval_total_s | e2e_s | upload_bytes | download_bytes | output_cts | rel_l2 | cosine |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Naive | 1 | measured* | 125.083 | 19.587 | 40.581 | 185.251 | n/a | 60828838 | 1051099 | 1 | 1.394e-05 | 1.000 |
| Reuse | 1 | derived | 125.083 | 19.587 | 40.581 | 185.251 | 185.921 | 60828838 | 1051099 | 1 | n/a | n/a |
| Packed | 1 | measured | 128.524 | 19.836 | 39.148 | 187.508 | 188.213 | 60828838 | 1051099 | 1 | 3.874e-05 | 1.000 |
| Naive | 2 | measured | 256.077 | 40.085 | 80.540 | 376.701 | 377.766 | 91243257 | 2102198 | 2 | 3.994e-05 | 1.000 |
| Reuse | 2 | measured | 128.478 | 39.725 | 78.249 | 246.452 | 247.606 | 91243257 | 2102198 | 2 | 3.669e-05 | 1.000 |
| Packed | 2 | measured | 125.314 | 19.417 | 38.066 | 182.797 | 183.445 | 60828838 | 1051099 | 1 | 3.088e-05 | 1.000 |
| Naive | 4 | derived | n/a | n/a | n/a | 741.005 | 741.675 | 152072095 | 4204396 | 4 | n/a | n/a |
| Reuse | 4 | measured | 126.274 | 77.504 | 154.288 | 358.066 | 359.885 | 152072095 | 4204396 | 4 | 3.498e-05 | 1.000 |
| Packed | 4 | measured | 126.366 | 19.718 | 39.065 | 185.149 | 185.888 | 60828838 | 1051099 | 1 | 2.227e-05 | 1.000 |
| Naive | 8 | derived | n/a | n/a | n/a | 1482.010 | 1482.680 | 273729771 | 8408792 | 8 | n/a | n/a |
| Reuse | 8 | derived | 125.083 | 156.693 | 324.650 | 606.426 | 607.096 | 273729771 | 8408792 | 8 | n/a | n/a |
| Packed | 8 | measured | 124.029 | 19.355 | 38.654 | 182.039 | 182.696 | 60828838 | 1051099 | 1 | 2.445e-05 | 1.000 |
| Naive | 16 | derived | n/a | n/a | n/a | 2964.020 | 2964.690 | 517045123 | 16817584 | 16 | n/a | n/a |
| Reuse | 16 | derived | 125.083 | 313.385 | 649.301 | 1087.770 | 1088.440 | 517045123 | 16817584 | 16 | n/a | n/a |
| Packed | 16 | measured | 130.023 | 20.507 | 39.761 | 190.290 | 190.975 | 60828838 | 1051099 | 1 | 2.306e-05 | 1.000 |
| Naive | 32 | derived | n/a | n/a | n/a | 5928.039 | 5928.709 | 1003675827 | 33635168 | 32 | n/a | n/a |
| Reuse | 32 | derived | 125.083 | 626.771 | 1298.602 | 2050.456 | 2051.126 | 1003675827 | 33635168 | 32 | n/a | n/a |
| Packed | 32 | measured | 125.102 | 19.856 | 40.105 | 185.063 | 185.712 | 60828838 | 1051099 | 1 | 2.427e-05 | 1.000 |

Measured rows come from real client/server runs (results/raw/exp3); * B=1 single-candidate reference is the clean OMP_NUM_THREADS=16 run (results/raw/fhe_smoke_clean_omp16.json). Derived rows use the measured components: Naive(B)=B*T_single, Reuse(B)=T_enc+B*(T_act+T_pred), E2E = eval + 0.67 s per-request client overhead, upload = 60,828,838 + (B-1)*30,414,419 B, download = B*1,051,099 B; linearity is validated by the directly measured Naive B=2 and Reuse B=2,4 rows. Packed is measured directly at every B. Upload: Naive/Reuse send 1 x ct + B action cts; Packed sends 1 x ct + 1 packed action ct; outputs B vs 1 cts.
