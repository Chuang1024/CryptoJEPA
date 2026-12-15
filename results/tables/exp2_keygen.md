# Experiment 2 — Key generation and material sizes (CKKS, depth 28, 51 rotations)

| item | bytes | MB_or_GB | note |
|---|---|---|---|
| key pair generation | n/a | n/a | 0.16 s |
| eval mult key generation | n/a | n/a | 0.28 s |
| eval rotation key generation (51 keys) | n/a | n/a | 2.66 s |
| key generation total (client) | n/a | n/a | 3.10 s |
| key serialisation (client) | n/a | n/a | 13.74 s |
| server bundle export + total wall | n/a | n/a | 20.19 s (incl. generation, serialisation, bundle copy) |
| secret key | 15207406 | 15.210 | MB; client only, never uploaded |
| public key | 30412743 | 30.410 | MB; server bundle |
| eval mult key | 116403661 | 116.400 | MB; server bundle |
| eval rotation key | 5936376569 | 5936.380 | MB; 51 rotation indices |
| eval keys total | 6052780230 | 6.053 | GB; server bundle |
| context | 2005 | 2.000 | KB |
