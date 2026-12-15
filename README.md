# CryptoJEPA

**The First End-to-End Fully Homomorphic Inference System for Joint-Embedding Predictive Architectures**

> **Status: Work in Progress (v0.1.0 development).** The FHE prototype, model
> training, experiments and paper are under active development. Claims below
> describe the project's target contribution and are only asserted once the
> experiments and the final novelty audit are complete.

CryptoJEPA enables privacy-preserving JEPA inference directly over encrypted visual
observations and actions. Unlike conventional private inference systems primarily
designed for classification or autoregressive language generation, CryptoJEPA
supports encrypted latent-state prediction without exposing private inputs or
intermediate representations to the computation server.

## What is being built

A two-party, semi-honest, CKKS-based system where

- the **client** holds private observations `x` and actions `a`, owns the FHE secret
  key, encrypts inputs and decrypts the predicted latent state;
- the **server** holds the public JEPA weights and evaluation keys and evaluates
  the full visual encoder, action encoder and latent predictor over ciphertexts.

```
Client                                           Server
------                                           ------
Enc(x)   ------------------------------------->   Enc(z)      = FHE.Eval(Encoder, Enc(x))
Enc(a)   ------------------------------------->   Enc(a_emb)  = FHE.Eval(ActionEncoder, Enc(a))
                                                  Enc(z_pred) = FHE.Eval(Predictor, Enc(z), Enc(a_emb))
z_pred   <-------------------------------------   Enc(z_pred)
                  (serialized ciphertexts, no secret key on the server)
```

## Repository layout

See [`AGENTS.md`](AGENTS.md) for the full operating manual and
[`docs/design.md`](docs/design.md) for the technical design.

```
configs/      model, FHE and server configuration
models/       CryptoJEPA-Tiny (PyTorch) and the LeWorldModel reproduction
src/fhe/      OpenFHE CKKS engine, slot layout, BSGS matmuls, attention
src/packing/  shared latent-state reuse and multi-action ciphertext packing
src/client/   client process (keygen, encrypt, decrypt)
src/server/   server process (evaluation only)
tests/        unit, correctness and integration tests
benchmarks/   plaintext / encrypted / ablation drivers
scripts/      setup, data, training, demo and reproduction scripts
research/     novelty audit, related work, references, model/FHE analysis
results/      raw logs, tables and figures
paper/        (separate Overleaf checkout) LaTeX source of the paper
```

## Milestones and current status

| Milestone | Content | Status |
|---|---|---|
| M0 | Repositories, scaffolding, preliminary novelty audit | in progress |
| M1 | Official LeWM plaintext reproduction; CryptoJEPA-Tiny trained | TODO |
| M2 | First real end-to-end FHE JEPA inference | TODO |
| M3 | Latent-state reuse + multi-action packing + ablations | TODO |
| M4 | Paper draft, security analysis, final audit, v0.1.0 release | TODO |

## Security model (target)

Strict two-party semi-honest security. The server never receives the secret key
and never decrypts; all model computations run homomorphically under CKKS with at
least 128-bit classical security. Model weights are public. See
`docs/design.md` and the paper's security analysis section.

## License

MIT (see [`LICENSE`](LICENSE)). Upstream assets:
LeWorldModel code and PushT data are MIT-licensed; OpenFHE is BSD-2-Clause.

## Citation

See [`CITATION.cff`](CITATION.cff) (placeholder until the paper is released).
