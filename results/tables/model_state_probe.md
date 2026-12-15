# State probe (5-fold-CV ridge latent -> 7-d PushT state), 3,000 validation windows

| method | MSE | L2 (raw state units) |
|---|---|---|
| CryptoJEPA-Tiny predictor | 12317.846 | 277.972 |
| context-copy baseline | 13188.043 | 288.241 |
| teacher latent copy | 11681.699 | 268.929 |
| LeWM predictor (teacher) | 11289.360 | 263.806 |
| teacher target latent (oracle) | 11033.508 | 260.246 |
| true previous state (state-keeping) | 20931.219 | 344.596 |

Probe fitted on teacher target latents (train split); evaluated on predicted latents.
