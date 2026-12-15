# CryptoJEPA-Tiny latent prediction on 3,000 PushT validation windows (64-d unit-RMS target space)

| method | MSE | rel L2 | cosine | max abs |
|---|---|---|---|---|
| CryptoJEPA-Tiny predictor | 0.443 | 0.645 | 0.697 | 5.075 |
| context-copy baseline (z_t) | 0.547 | 0.727 | 0.634 | 4.851 |
| teacher latent copy (frame t) | 0.190 | 0.372 | 0.896 | 4.031 |
| LeWM predictor (teacher) | 0.114 | 0.290 | 0.937 | 3.697 |
| mean latent baseline | 0.862 | 0.934 | 0.351 | 4.129 |
