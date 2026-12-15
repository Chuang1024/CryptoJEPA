# Official LeWorldModel reproduction (18,034,478 params) on 128 PushT 224x224 samples

| method | MSE | rel L2 | cosine | max abs |
|---|---|---|---|---|
| LeWM predictor vs target | 0.094 | 0.269 | 0.948 | 2.593 |
| copy current frame | 0.166 | 0.352 | 0.910 | 3.324 |
| mean latent | 0.763 | 0.885 | 0.451 | 4.208 |

Latency 9.75 ms/sample (H20, batch 8). Raw: results/raw/lewm_repro.json.
