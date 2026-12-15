# Experiment 2 — End-to-end system performance (single candidate, trained weights)

| threads | eval_keys_GB | eval_key_load_s | graph_build_s | encrypt_x_s | encrypt_a_s | encoder_s | action_s | predictor_s | eval_total_s | wall_s | enc_level | act_level | pred_level | max_abs | rel_l2 | cosine | upload_bytes | download_bytes | decrypt_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default threading | 6.053 | 12.120 | 41.120 | 0.220 | 0.376 | 228.670 | 36.100 | 55.520 | 320.300 | 362.820 | 14 | 3 | 28 | 1.339e-05 | 1.600e-05 | 1.000 | 60828838 | 1051099 | 0.006 |
| OMP_NUM_THREADS=8 | 6.053 | 12.410 | 32.060 | 0.147 | 0.141 | 134.930 | 20.490 | 40.890 | 196.310 | 229.270 | 14 | 3 | 28 | 1.359e-05 | 1.577e-05 | 1.000 | 60828838 | 1051099 | 0.006 |
| OMP_NUM_THREADS=16 | 6.053 | 15.150 | 31.380 | 0.138 | 0.131 | 125.080 | 19.590 | 40.580 | 185.250 | 217.500 | 14 | 3 | 28 | 1.134e-05 | 1.394e-05 | 1.000 | 60828838 | 1051099 | 0.006 |

Clean single-candidate runs on the 16-vCPU cgroup host (separate client/server processes, serialized ciphertexts). Columns: eval-key size, key load, graph build, client encryption, server stage times, total eval, wall, measured CKKS levels, FHE-vs-sim error, upload/download bytes and decrypt time. Default threading oversubscribes the 16-vCPU quota; OMP_NUM_THREADS=8/16 is the tuned configuration. Key material sizes/timing in exp2_keygen.md; raw logs: results/raw/fhe_smoke_clean*.json, keygen.json.
