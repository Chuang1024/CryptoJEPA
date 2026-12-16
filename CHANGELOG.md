# Changelog

All notable changes to CryptoJEPA are documented here. Format follows Keep a Changelog;
versions use semantic versioning.

## [Unreleased] — 2026-12-16

Formatting, reference-audit and figure-review pass over the paper; no experiment numbers,
technical claims or citation numbering changed.

### Added
- `research/reference_audit.md`: independent per-reference authenticity audit of all 49
  references (arXiv API, Crossref, PMLR, IACR ePrint, NeurIPS/ICLR pages, OpenReview IDs,
  GitHub/HF; titles, authors, years, venues, IDs). Result: 49/49 real, 0 fabricated,
  0 deletions recommended; metadata corrections and author flags recorded.
- `research/figure_review.md` (+ `figure_review_fig1_page7.png`,
  `figure_review_fig2_page14.png`): issue list and suggestions for Figures 1–2. Figures
  were **not** edited.
- `research/formatting_changes.md`: complete change list for the formatting pass.
- `exp3_jobs.json`: explicit 9-job Experiment 3 list, matching the commands in the paper
  appendix and README (previously referenced but not committed).

### Changed
- Paper (36 pp): 1 in margins, running header/page numbers, American English throughout,
  repaired tables (Table 1 layout, Table 2 full width, Tables 5/7/8/9/11 widths/headers/
  numeric consistency, Tables 14–18 placement, Table 16 G4 actual Exp1 result), unified
  norm/notation macros, DOI/URL and arXiv formatting in the bibliography, all 49 editorial
  `note` fields removed, stale `pending`/reproducibility text and commands replaced with
  the actual Exp1/Exp3 commands and `scripts/make_tables.py` reference.
- Bibliography metadata: `zeng2023mpcvit` year 2022→2023 and `Tan Jin`→`Jin Tan`;
  `pang2024bolt` `Thomas H. Schneider`→`Thomas Schneider`; `dowlin2016cryptonets` author
  order set to PMLR order (Gilad-Bachrach first; reference [16] unchanged);
  `chen2026vljepa` `Théo`→`Theo`. `research/references.bib` synced to `paper/references.bib`.
- Release docs updated for the 36-page paper and the audit/figure-review artifacts.

### Verified
- 49/49 citation keys = 49 bib keys, all cited; 0 undefined refs/cites; reference order
  [1]–[49] unchanged; 0 underfull boxes; only two 0.687 pt overfull boxes in Table 1
  (not visible).

## [0.1.0] — 2026-12-15

First public pre-release: **CryptoJEPA**, a first end-to-end fully homomorphic (CKKS)
inference system for Joint-Embedding Predictive Architectures.

### Added
- **Novelty audit & literature**: `research/novelty_audit.md`, `related_work.md`,
  `references.bib` (49 verified references), `refs_verified.csv`, `search_log.*`
  (324 logged queries). Verdict: no direct prior FHE-JEPA work found; closest works are
  generic FHE transformer/vision inference, encrypted MPC/RL, and non-FHE JEPA variants.
- **Plaintext models**:
  - Official **LeWorldModel** reproduction (`models/lewm_repro.py`): 18,034,478 params,
    ViT-tiny 12×192 + 6-layer AdaLN predictor + action embedder; latent prediction
    MSE 0.0944 / cos 0.9482 vs copy 0.1657 / 0.9103 on 128 PushT 224×224 samples;
    operator profile (`research/operator_profile_lewm.csv`, 35 modules).
  - **CryptoJEPA-Tiny** (`models/tiny.py`, `models/train_distill.py`): 82,368 student
    params, 1 encoder + 1 predictor block, causal quadratic attention (`a_ij=s_ij²`),
    square activation, additive action conditioning, FHE-friendly polynomial RMSNorm,
    frozen LeWM target encoder (offline-only) with latent prediction + alignment losses.
    Val: MSE 0.4433 / cos 0.6969 vs context-copy 0.5474 / 0.6336, teacher 0.1135 / 0.937.
  - PushT data provenance: regenerated with the official `stable-worldmodel` env +
    `WeakPolicy` (600 episodes, seed 3072) after the official 13.1 GB h5 exceeded the
    50 GB disk; validated with pretrained LeWM (`research/data_provenance/`).
- **FHE engine** (`src/fhe/`): OpenFHE 1.6.1 CKKS, N=65536, 32768 slots, first mod 60 b,
  scaling 40 b, depth 28, `HEStd_128_classic`, `FIXEDMANUAL`, no bootstrapping, 51
  rotation indices, eval keys 6.0528 GB, fresh ct 30.4 MB. Slot layout with duplicated
  token state, cyclic/two-sided BSGS linear layers, block-sum quadratic attention,
  CLS gather, latent replication, polynomial RMSNorm (4/5 levels), quadratic/causal
  masking-free padding. Measured levels 14/3/28. Simulator↔PyTorch max abs 3.05e-7.
- **Client/server split** (`src/client/client.py`, `src/server/server.py`,
  `src/fhe/protocol.py`): separate OS processes, TCP, length-prefixed JSON + serialized
  CKKS ciphertexts; server holds public bundle only and never decrypts; client holds sk.
- **Optimisation**: Shared Latent-State Reuse and Multi-Action Ciphertext Packing
  (Naive / Reuse / Packed, B ≤ 32 candidates in one ciphertext).
- **Experiments**:
  - Exp1 correctness on 12 held-out real samples (client/server split): FHE vs plaintext
    max abs 1.13e-5 / rel L2 1.39e-5 / cos 1.000000 (clean smoke; per-sample table in
    `results/tables/exp1_correctness.md`).
  - Exp2 system performance: tuned single-candidate eval 185.3 s (enc 125.1, act 20.6,
    pred 40.6), wall 217.5 s; default threading 320.3 s; keygen/serialization/load,
    memory, communication (`results/tables/exp2_*.md`).
  - Exp3 ablation B∈{1,2,4,8,16,32}: Packed measured directly at every B (eval
    182.0–190.3 s, flat); at B=32: 185.1 s vs Naive 5928.7 s / Reuse 2051.1 s derived
    E2E (31.9× / 11.0× speedups), 507 vs 16,064 / 6,144 rotations, 60.8 MB vs ~1.00 GB
    upload, 1 vs 32 output cts, packaged candidates rel L2 ≤3.87e-5 (cos ≥0.999999999);
    direct Naive B=2 and Reuse B=2,4 confirm the component model (raw:
    `results/raw/exp3`, tables: `results/tables/exp3_*`).
  - Exp4 multi-step rollout: not run (optional; not claimed).
- **Paper** (English LaTeX, Overleaf repo): full manuscript with threat model, design,
  security analysis, experiments, limitations; arXiv package in `release/arxiv/`.
- **Docs & release**: README, `docs/design.md`, `PROGRESS.md`, `TODO.md`, `RESEARCH_LOG.md`,
  `CITATION.cff`, `CHANGELOG.md`, `release/v0.1.0/RELEASE_NOTES.md`, GitHub v0.1.0 tag.

### Known limitations (see paper §Limitations)
- Teacher–student gap (82k vs 18M params; MSE 0.443 vs 0.114).
- Quadratic-activation training stable to best epoch 60; longer schedules diverge.
- Depth 28 hard ceiling (no bootstrapping); B≤32, one context per packed ciphertext.
- CPU-only runtime (185 s single candidate) — "first, not fastest".
- Semi-honest two-party security only; ciphertext-size/timing leakage not mitigated.

### Not included / not claimed
- FHE inference at LeWM scale (18M params, 224×224, 12 layers).
- Encrypted multi-step rollout/planning or encrypted training.
- Malicious-server security, formal leakage bounds, TEE/MPC/hybrid protocols.
- Official PushT `.h5` release itself (regenerated via official env + policy).
