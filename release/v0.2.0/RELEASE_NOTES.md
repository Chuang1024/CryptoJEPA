# CryptoJEPA v0.2.0 release notes

**Release date:** 2026-12-18
**Tag:** `v0.2.0` (base: `v0.1.0`, 2026-12-15)
**Paper:** *CryptoJEPA: Single-Step End-to-End FHE Latent Prediction for Action-Conditioned JEPA World Models* (39 pages; 23 pages main text + references + appendices)

## Highlight

v0.2.0 adds the **independent next-action control (Experiment 5)** and publishes the **arXiv style revision (v4)** of the paper. It does not change the model, FHE engine, or Experiments 1–3 artifacts from v0.1.0.

### Experiment 5 — independent next-action control (plaintext)

Question: does the recorded next-action chunk specifically improve one-step latent prediction? A new PushT test set (80 episodes; reset seeds 10000–10079; policy seed 424242; 200 steps; 1,600 non-overlapping windows; 10 pre-registered donor permutations; 16,000 donor chunks, 0 same-episode violations, 0 identical chunks) replaces only the next-action chunk: A = recorded, B = donor chunk from another episode. The metric is Δ = MSE(B) − MSE(A), averaged over permutations/windows and bootstrapped over 80 episodes (20,000 resamples, seed 20261217).

- **Primary result:** Δ = **−0.00043** (95% CI **[−0.00662, +0.00304]**, standard error 0.00283), indistinguishable from zero.
- MSE(A) 0.3866 [0.3494, 0.4261]; MSE(B) 0.3861 [0.3507, 0.4231]; context copy 0.4922 [0.4557, 0.5304]; A−copy = −0.1057 [−0.1163, −0.0946] (21.5%; better in 79/80 episodes, 88.6% of windows).
- Distribution is heavy-tailed: 61/80 episodes have Δ > 0, median +0.00212; one window in one episode (reset seed 10044, t0 = 80) has MSE(A) 8.84 vs donor mean 4.14. Excluding that episode: +0.00241 [0.00163, 0.00329]; 5% trimmed mean +0.00212 [0.00139, 0.00283].
- Action path is active but not aligned with the future on average: MSE(pred_A, pred_B) = 0.00490, cosine 0.9963 (1.27% of MSE(A)).
- **Positive control:** frozen LeWM predictor under the identical protocol gives Δ = **+0.0711** [0.0618, 0.0806] (MSE 0.0959 vs 0.1670; positive in 80/80 episodes). A separate 8-episode pilot (seeds 9900–9907) is consistent (student +0.00051 [−0.00335, +0.00411]; teacher +0.0858).
- **Conclusion:** we do **not** claim reliable next-action utilisation, action ranking, or counterfactual prediction. The gain over context copy is not attributable to the exact next action in this control. B is not a counterfactual future.
- **Provenance caveat:** the original 600-episode corpus left `WeakPolicy` unseeded and did not store per-episode reset seeds (3072–3671 is the allocator range); the independent test fixes both reset seeds and the policy seed.

Artifacts: `experiments/action_dependence/` (scripts, configs, formal/pilot results, logs, README) and the paper's Experiment 5 section/Figure 3/Appendices B and D.

### Paper v4 — arXiv style revision

- Structure: 10 main sections (Introduction; Related Work; Background; Threat Model and Security Analysis; CryptoJEPA-Tiny; Encrypted Inference Engine; Multi-Action Packing; Encrypted Inference experiments; Limitations and Future Work; Conclusion); **6 main tables, 3 figures**; appendices A–D (reproducibility, tables, FHE operators/training/data, protocols/robustness/extended limitations).
- Style: narrative modeled on **LeWorldModel** (Maes et al., arXiv:2603.19312): short abstract and funnel introduction, claim-first contribution bullets, thematic related work with a boundary table, merged threat/security section, question-led experiments, compact limitations/conclusion. Prose mean sentence length **20.7 words** (6 sentences >45, 2 >60); main text 23 pages.
- Figures: redesigned **Fig. 1** (system overview; "standardize", action chunks, `a_t^emb`, offline teacher lane) and **Fig. 2** (slot layout; chunk terminology; no overlapping labels; 96 addressed blocks = 64 token-bearing + 32 zero pads); new **Fig. 3** (Experiment 5 per-episode Δ histogram + MSE bars with teacher positive control).
- Claims: title and firstness claim scoped to **single-step end-to-end FHE latent prediction for an action-conditioned JEPA** (first, not necessarily fastest); FHE explicitly leveled CKKS without bootstrapping; all 49 verified references retained and cited; 0 "candidate" words in the main text.
- Fact-check corrections (selected): 3.85×10^39 → 3.85×10^10 latent std; context-copy rel L2/cosine → 0.7275/0.6341; direct versus-Reuse speedups 1.35× (B=2) and 1.94× (B=4), with 11.0× at B=32 against an extrapolated Reuse baseline; 12.5% unique token slots; server setup 32.06 s includes 12.41 s key load; synthetic single-chunk benchmark inputs; positive-control interpretation; "more than four orders" → "roughly four orders (4.1 on the mean; 3.9–4.4 across samples)"; 96 addressed blocks; original WeakPolicy/reset-seed caveat; v0.1.0 scope (Experiments 1–3).
- Appendices: A reproducibility/artifact map; B tables in four groups (model/data; FHE/accuracy; experiments/cost; security); C operator derivations, training/data details, data statistics; D protocols/derived cells, Experiment 5 donor design/robustness, extended limitations/threats.
- Release wording: Experiment 5 supplement and revision source are provided as arXiv ancillary files / in this release package; v0.1.0 covers Experiments 1–3.

## Repository and release assets

- `release/arxiv/` — v0.2 paper source (`main.tex`, `sections/`, `references.bib`, `main.bbl`, `Makefile`) + `main.pdf` (39 pp) + release README.
- `release/cryptojepa-v0.2.0-arxiv.zip` — arXiv source package (`main.tex`, `sections/`, `references.bib`, `main.bbl`, `Makefile`, release README; the compiled PDF is provided separately as `cryptojepa-v0.2.0-paper.pdf`).
- `release/cryptojepa-v0.2.0-paper.pdf` — compiled 39-page paper.
- `release/cryptojepa-v0.2.0-revision-package.zip` — paper source/PDF + Experiment 5 supplement + reports/figures; intended as arXiv ancillary file / GitHub release asset.
- `experiments/action_dependence/` — Experiment 5 supplement in-tree.
- `release/v0.2.0/RELEASE_NOTES.md`, `release/v0.2.0/CHECKLIST.md`.
- v0.1.0 assets remain in `release/` and the `v0.1.0` tag.

## Verification

- Clean-room build from the arXiv source: **39 pages**, no warnings, no undefined references, no overfull boxes.
- 49/49 references cited; 0 missing/uncited; citation keys unchanged.
- Adversarial fact-check and independent editorial review: responses in the paper's revision package (`FACT_CHECK_FINAL.md`, `V4_EDITORIAL_NOTES.md`); all must-fix items except author-supplied affiliation were addressed.
- No model/engine changes relative to v0.1.0; Experiments 1–3 values are unchanged (only corrected reporting where noted above).
- No secrets, keys, or raw frames committed; Experiment 5 raw frames are regenerated by `collect_test_set.py` and gitignored.

## Known limitations

Unchanged from v0.1.0 plus the action-control finding: 82k-student vs 18M-teacher gap (MSE 0.4433 vs 0.1135; cosine 0.6969 vs 0.9372), 28-level depth ceiling, CPU-only 196.31 s single-chunk reference runtime (OMP=8; 185.25 s OMP=16), B ≤ 32, one context, no encrypted planning/multi-step/training, semi-honest security only, and no reliable next-action utilisation.

## Not included / left to the author

- Author affiliation/contact information is still a placeholder on the title page and Acknowledgements (required before arXiv submission).
- arXiv upload and ancillary-file upload are left to the author; the reviewer-facing package is ready.
- GitHub Release page metadata may be created from the `v0.2.0` tag; the tag and artifacts are pushed.
