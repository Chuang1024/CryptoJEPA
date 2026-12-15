# AGENTS.md — CryptoJEPA

This file is the operating manual for humans and AI agents working in this repository.

## Mission

Build, evaluate and publish **CryptoJEPA**, the first end-to-end fully homomorphic
inference system for Joint-Embedding Predictive Architectures (JEPAs): encrypted
visual encoding and encrypted action-conditioned latent-state prediction under CKKS,
with a strict two-party semi-honest threat model.

Priority order (do not trade a higher priority for a lower one):

1. Novelty / first-work integrity (never overclaim; keep the novelty audit current).
2. Cryptographic security (128-bit classic security, real FHE, no plaintext shortcuts).
3. End-to-end runnability (a real client/server split, real serialization).
4. Completing the paper and open-source release.
5. Reproducibility (raw logs, configs, seeds, commits).
6. Performance optimisation (welcome, but never blocks v0.1).

## Hard rules (security and integrity)

- **Never commit credentials.** SSH keys/passwords, GitHub/Overleaf tokens, FHE secret
  keys, decrypted private data and server credentials must stay outside the repository.
  The operator keeps them in `../.private/` (outside this repo) or in environment
  variables. `configs/server.example.env` contains placeholders only.
- **No fake FHE.** Formal experiments must use real OpenFHE CKKS ciphertexts. A
  plaintext simulator may only be used as a correctness reference and must be labelled
  as such.
- **No plaintext shortcuts** in the measured pipeline: the client may resize,
  normalise, patch-rearrange and CKKS-encode inputs, but the encoder, action encoder
  and predictor run on the server under encryption. The server never sees the secret
  key and never decrypts.
- **No fabricated results, references or performance numbers.** Every number in the
  paper must be traceable to a raw log under `results/raw/`. Unfinished items are
  marked `TODO`, never guessed.
- Do not rewrite git history or force-push.

## Architecture summary (as implemented in v0.1)

- `models/tiny.py` — **CryptoJEPA-Tiny**, the FHE-friendly JEPA (PyTorch reference:
  quadratic attention, square activation, additive action conditioning, polynomial
  RMSNorm; 82,368 student params).
- `models/train_distill.py`, `scripts/build_targets.py` — training with a **frozen
  official LeWorldModel target encoder** (offline only; 192-d → 64-d fixed projection,
  unit-RMS targets) and latent prediction + alignment losses.
- `models/lewm_repro.py` — official LeWorldModel (LeWM) reconstruction used for the
  plaintext reference experiments (M1; 18.03M params).
- `src/fhe/` — OpenFHE CKKS engine: parameters, slot layouts, BSGS matrix-vector
  products, block-sum quadratic attention, polynomial RMSNorm, serialization.
- `src/client/`, `src/server/`, `src/fhe/protocol.py` — separate-process client/server
  protocol (client holds sk; server has public bundle only).
- `src/packing/` — implemented inside `src/fhe/model_fhe.py` + recipes in
  `src/server/server.py` / `src/client/client.py` (Naive / Reuse / Packed).
- `benchmarks/` — correctness, end-to-end performance and ablation drivers.
- `research/` — novelty audit, related work, verified references, model analysis,
  operator profile and FHE feasibility.
- `results/` — raw logs (JSON/CSV) and generated tables/figures. Large binaries are
  not committed.
- `../paper/` — the Overleaf LaTeX repository (separate git remote). The paper is
  written in English and updated alongside the experiments.

## Environment

- Development checkout: `CryptoJEPA/` (this repository).
- GPU compute host: NVIDIA H20 (96 GB), 128 vCPU, 1.2 TB RAM, Ubuntu 22.04, CUDA 12.8,
  PyTorch 2.8 (`/root/miniconda3/bin/python`).
- FHE runtime: OpenFHE 1.6.1 Python bindings in the `fhe` conda env (Python 3.10):
  `/root/miniconda3/envs/fhe/bin/python`.
- The operator scripts that talk to the GPU host live outside the repository in
  `../.private/` and are never committed.

## Conventions

- Python 3.10+; deterministic seeds; JSON logs for every measurement.
- All CKKS experiments record: ring dimension, modulus chain (first modulus, scaling
  modulus, multiplicative depth), security level, slot count, key sizes, serialized
  ciphertext byte counts.
- Every FHE result is reported next to its plaintext reference and the FHE-friendly
  plaintext model (three-way error decomposition: original-model error, adaptation
  error, CKKS noise error).
- Citations must be verified in `research/references.bib`; no invented references.

## Milestones

- M0: repositories + scaffolding + preliminary novelty audit.
- M1: plaintext models (official LeWM reproduction; CryptoJEPA-Tiny trained).
- M2: first real end-to-end FHE JEPA inference (client/server split, serialization).
- M3: shared latent-state reuse + multi-action packing + ablations/benchmarks.
- M4: paper draft, security analysis, final novelty audit, v0.1.0 release, arXiv package.
