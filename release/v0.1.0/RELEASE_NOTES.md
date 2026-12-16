# CryptoJEPA v0.1.0 — release notes

**Paper title:** CryptoJEPA: First End-to-End FHE Inference for Action-Conditioned JEPA World Models
**Date:** 2026-12-15
**Tag:** `v0.1.0`
**Repository:** https://github.com/Chuang1024/CryptoJEPA
**Paper:** `../paper` (Overleaf) / `release/arxiv/` (arXiv source) — 36 pp after the 2026-12-16 pass

## What this release is

CryptoJEPA v0.1.0 is the first public pre-release of a **fully homomorphic (CKKS)
inference system for a Joint-Embedding Predictive Architecture (JEPA)**: a client
encrypts visual context frames and action chunks; a server evaluates the context
encoder, action encoder and action-conditioned latent predictor **on ciphertexts**,
holding no secret key and never decrypting; the client decrypts the predicted latent.
To the best of our knowledge (after a systematic audit of 49 verified references; see
`research/novelty_audit.md`), this is the first end-to-end FHE JEPA inference system.
We aim to be first, not necessarily fastest.

## Highlights

1. **Real, end-to-end FHE JEPA inference** with a strict two-party semi-honest
   protocol: separate client/server OS processes, TCP transport, serialized CKKS
   ciphertexts, public server bundle only (no sk), no plaintext fallback/encoder, no
   TEE/MPC/OT.
2. **CryptoJEPA-Tiny** (82,368 student params): FHE-friendly JEPA with causal quadratic
   attention (`a_ij = s_ij²`, no softmax/divisions), square activation, additive action
   conditioning, and a **degree-2 polynomial RMSNorm** evaluated identically in PyTorch
   and CKKS. It is trained with latent prediction + latent alignment losses against a
   **frozen official LeWorldModel target encoder** (offline only; 18.03M params),
   which anchors the latent space and prevents collapse. On PushT validation it lowers
   next-latent MSE by **19.0%** vs a context-copy baseline (0.4433 vs 0.5474; cosine
   0.697 vs 0.634), and by 48.6% vs a mean-latent baseline.
3. **LeWorldModel plaintext reproduction** (M1): 18,034,478 params; latent prediction
   MSE 0.0944 / cosine 0.9482 vs copy 0.1657 / 0.9103 on 128 PushT 224×224 samples;
   operator profile included. The official 13.1 GB PushT HDF5 did not fit the 50 GB
   disk; PushT was regenerated with the official `stable-worldmodel` env + `WeakPolicy`
   (600 episodes, seed 3072) and validated with the pretrained LeWM checkpoint.
4. **CKKS engine** (OpenFHE 1.6.1): N=65,536, 32,768 slots, first modulus 60 b, scaling
   40 b, depth 28, `HEStd_128_classic`, `FIXEDMANUAL`, no bootstrapping, 51 rotation
   keys (6.0528 GB eval keys; 30.4 MB per fresh ciphertext). Duplicated-state cyclic
   BSGS layout, two-sided BSGS patch embedding, block-sum quadratic attention, CLS
   gather, latent replication, polynomial RMSNorm; measured levels 14 / 3 / 28.
5. **Shared latent-state reuse + multi-action ciphertext packing** (Naive / Reuse /
   Packed): B ≤ 32 candidate actions are evaluated against one encrypted context in a
   single predictor pass; Packed uses 507 rotations vs 16,064 for a naive per-candidate
   recipe (derived from measured component counts). Client upload: 60.83 MB (Packed) vs
   (1+B)·30.4 MB (Naive/Reuse); download 1.05 MB vs B·1.05 MB.
6. **Experiments**:
   - Exp 1: 12 held-out real samples, client/server split; FHE vs plaintext reference
     max abs ~1e-5, cosine 1.000000 (per-sample table in `results/tables/`).
   - Exp 2: single-candidate tuned (OMP_NUM_THREADS=16) encoder 125.1 s + action 20.6 s
     + predictor 40.6 s = **185.3 s** eval, wall 217.5 s; default threading 320.3 s;
     setup/keygen/memory/communication in `results/tables/exp2_*.md`.
   - Exp 3: B ∈ {1,2,4,8,16,32} × {Naive, Reuse, Packed}; Packed measured directly at
     all B and flat at **182.0–190.3 s** evaluation; at B=32: **185.1 s** vs Naive
     5928.7 s / Reuse 2051.1 s derived E2E (**31.9× / 11.0×** speedups), **507** vs
     16,064 / 6,144 rotations, 60.8 MB vs ~1.00 GB upload, 1 vs 32 output cts; all
     packed candidates rel L2 ≤3.87e-5, cosine ≥0.999999999. Reuse direct at B=2,4 and
     Naive direct at B=2 confirm the component model (376.7 s vs 370.5 s predicted;
     358.1 s vs 365.8 s predicted). Raw: `results/raw/exp3`; tables:
     `results/tables/exp3_*`.
   - Exp 4 (multi-step rollout): **not run**; not claimed.
7. **Paper**: full English manuscript with threat model, FHE design, security analysis,
   experiments, limitations, reproducibility appendix (`release/arxiv/`).

## What is NOT in this release / not claimed

- No FHE inference at LeWM scale (18M params, 224×224, 12 layers); Tiny is a first
  feasibility student.
- No encrypted multi-step rollout/planning, encrypted training, or encrypted planning.
- No malicious-server security, no formal leakage/timing mitigation, no TEE/MPC/hybrid.
- The official PushT `.h5` is not redistributed; scripts regenerate the data with the
  official environment/policy.
- No claim of speed competitiveness vs plaintext (LeWM 5–10 ms/sample): "first, not
  fastest".
- Target encoder (LeWM) and its projection are **offline only**; the FHE graph is
  context encoder + action encoder + predictor.

## Known limitations

- Teacher–student gap: Tiny MSE 0.4433 vs LeWM predictor 0.1135 (3.9× worse; cosine
  0.697 vs 0.937).
- Quadratic-activation training is stable only for short schedules (best epoch 60 of a
  240-epoch budget; later epochs diverge). Weight normalisation / bounded activations
  are future work.
- Depth 28 is a hard ceiling without bootstrapping; B ≤ 32, one context per packed ct.
- CPU-only OpenFHE (~185 s single candidate on a 16-vCPU cgroup host).
- Semi-honest two-party only; ciphertext size, timing and candidate count leak.
- One training run (seed 3072) for the reported model; no error bars over training
  seeds; eval is a single 3,000-window validation split.

## Reproducing the release

See README §Reproducing. Raw logs: `results/raw/`; generated tables:
`results/tables/`; final model artifacts: `runs/tiny/`; paper: `../paper`.

## Verification checklist (filled in `release/CHECKLIST.md`)

- [x] No credentials, tokens, SSH keys, FHE secret keys or private data committed.
- [x] All paper numbers traceable to `results/raw/` / `research/` / `runs/tiny/`.
- [x] LeWM reproduction + operator profile raw logs present.
- [x] FHE correctness on ≥10 real samples (12).
- [x] Real CKKS only in formal experiments (simulator labelled as reference).
- [x] Client/server process split, serialization, no sk on server.
- [x] Final novelty audit updated; no direct prior FHE-JEPA work found.
- [x] Paper placeholders resolved (no `PENDING` markers in final 36-page PDF); pushed to
      Overleaf (commit `f9a6de7`); arXiv source + PDF in `release/arxiv/` and
      `release/cryptojepa-v0.1.0-arxiv.zip`.
- [x] README, CHANGELOG, CITATION, LICENSE, release notes, checklist, arXiv package.
- [x] GitHub `main` updated and tag `v0.1.0` pushed. (`gh` CLI is not installed on the
      authoring host; the GitHub Release page can be created from the tag using
      `release/v0.1.0/RELEASE_NOTES.md` as the body.)

## Post-release update (2026-12-16)

A formatting/consistency pass and an independent reference-authenticity audit were
completed after the v0.1.0 tag. **No technical content, experiment numbers, conclusions,
figure graphics or citation numbering changed.**

- 49/49 references re-verified (arXiv API, Crossref, PMLR, IACR ePrint, NeurIPS/ICLR
  pages, GitHub/HF): 49 real, 0 fabricated, 0 deletions recommended. All editorial
  `note` fields were removed from the bibliography; metadata fixes: MPCViT year/author,
  BOLT author, CryptoNets author order (PMLR; [16] unchanged), VL-JEPA diacritic. Flags
  for the author: Riad first-name convention, VL-JEPA camera-ready author list, LeWM
  OpenReview ID, WiFi-JEPA LNCS claim, YXlh PDF caveat. Details:
  `research/reference_audit.md`.
- Paper rebuilt at 36 pp (was 35): 1 in margins, running header/page numbers, American
  English, rebuilt/cleaned tables, unified math delimiters, reproducibility appendix
  updated to the commands actually run (`exp3_jobs.json`, `scripts/make_tables.py`).
  Change list: `research/formatting_changes.md`.
- Figures 1–2 were reviewed but **not modified** (`research/figure_review.md` +
  rendered page images); the author will apply the suggested layout fixes manually.
- `exp3_jobs.json` added to the repository root; `research/references.bib` synced.
- Git tag `v0.1.0` remains at the 2026-12-15 release commit `9386bd2`; the 2026-12-16
  commits are on `main` after it (re-tag decision left to the maintainer).
