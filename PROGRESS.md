# PROGRESS — CryptoJEPA

## 2026-12-15 (v0.1 final state)

### Milestone status
- **M0 (setup/scaffolding/novelty audit) — DONE.** Repos, AGENTS.md, design doc, configs;
  independent novelty audit: no direct prior FHE-JEPA work, 49 verified references, 324
  logged queries (`research/novelty_audit.md`, `related_work.md`, `references.bib`, `search_log.*`).
- **M1 (plaintext models) — DONE.**
  - Official LeWorldModel reproduction on regenerated PushT (18,034,478 params): latent
    prediction MSE 0.0944 / cos 0.9482 vs copy 0.1657 / 0.9103 on 128 native-224 samples;
    operator profile `research/operator_profile_lewm.csv`.
  - CryptoJEPA-Tiny (82,368 student params; frozen LeWM target encoder offline, 192→64
    fixed projection; 1 encoder + 1 predictor block; quadratic attention; poly RMSNorm;
    additive action conditioning) trained on 30k PushT windows, best epoch 60:
    Tiny pred MSE 0.4433 / cos 0.6969 vs context-copy 0.5474 / 0.6336, teacher-copy
    0.1904 / 0.896, teacher-predictor 0.1135 / 0.937, mean 0.8618 / 0.351.
- **M2 (real FHE end-to-end) — DONE.** Real OpenFHE CKKS client/server split; trained
  weights; 16 held-out samples exported; correctness suite run (see `results/raw/exp1`).
  FHE vs slot simulator: max abs 1.13e-5, rel L2 1.39e-5, cos 1.000000. Levels 14/3/28.
- **M3 (reuse/packing + experiments) — DONE for Experiments 1-3** (raw logs
  `results/raw/exp1`, `exp3`, `fhe_smoke_clean_omp16.json`, keygen; tables
  `results/tables/`). Experiment 4 (multi-step rollout) **not run** (optional; not claimed).
- **M4 (paper/release) — IN PROGRESS / DONE at hand-off:** full paper in `../paper`
  (Overleaf repo), README, release notes, v0.1.0 tag; final novelty audit updated.

### Key design decisions (final)
- **Frozen LeWM teacher instead of EMA/SIGReg**: EMA-target + SIGReg and shared-target
  training were tried first and proved unstable/collapsing with quadratic activations
  (see `research/model_analysis.md` §Training attempts and `RESEARCH_LOG.md`). The final
  student predicts fixed, non-degenerate LeWM target latents and is trained with latent
  prediction + latent alignment losses; the target encoder is offline only.
- **FHE-friendly polynomial RMSNorm**: a wide-range degree-2 polynomial
  (`q(r)=0.618797577−0.028625668r+0.000450330r²`, `r=mean(x²)`) is evaluated identically
  in PyTorch and CKKS. Narrow-range fits diverged for outlier tokens; the wide plateau
  `[0.1,40]` keeps the quadratic network stable and bounded. Costs 4 levels (encoder) /
  5 levels (predictor, with mask trick).
- **Depth 28 exact**: patch 1 + enc block 7 + gather 1 + proj 1 + norm 4 + pred input 1 +
  pred block 7 + norm 5 + out 1 = 28; measured levels 14/3/28. No bootstrapping.
- **Threading**: container cgroup quota is 16 vCPU (despite `nproc`=128); default OpenFHE
  threading oversubscribes. `OMP_NUM_THREADS=16` clean single-candidate run: encoder
  125.1 s, action 20.6 s, predictor 40.6 s, eval 185.3 s, wall 217.5 s (default threading
  320.3 s; OMP=8 196.3 s).
- **Packing**: Naive = B×(enc+act+pred); Reuse = 1×enc + B×(act+pred); Packed = 1×enc +
  1×act + 1×pred (B≤32 candidates in one ciphertext). Client upload: Naive/Reuse 1 x ct +
  B action cts; Packed 1 x ct + 1 packed action ct; download B vs 1 output cts.

### What happened during the session (brief)
- 13.1 GB official PushT h5 decompressed to >40 GB and filled the 50 GB disk → pivoted to
  regenerating PushT with the official `stable-worldmodel` env + `WeakPolicy` (600 eps,
  seed 3072; 290 s); validated with pretrained LeWM.
- FHE engine redesigned from FLEXIBLEAUTO to FIXEDMANUAL, then extended with polynomial
  RMSNorm; slot layout v2; 51 rotation keys; total 28 levels.
- Training instability with quadratic activations diagnosed via per-step diagnostics
  (outlier feedback through squared activations; SIGReg/variance pressure caused scale
  explosion; polynomial RMSNorm range runaway). Solved by frozen teacher targets + latent
  alignment + wide-range RMSNorm + lr 1e-4; stopping at best epoch 60.
- LeWM target latents: 30k train / 3k val windows × 3 frames projected 192→64, unit RMS
  (α=0.9912); teacher predictor also projected for baselines.

### Artifacts (local + server)
- `runs/tiny/` — final model (`best.pt`, `fhe_weights.npz`, `fhe_eval_samples.npz`,
  `fhe_ablation.npz`, `metrics.json`, `probe.npz`, `train_log.jsonl`, `train.log`).
- `results/raw/` — `lewm_repro.json`, `keygen.json`, `fhe_smoke_clean.json` (default
  threads), `fhe_smoke_clean_omp8.json`, `fhe_smoke_clean_omp16.json`, `fhe_smoke_norm.json`
  (contention), `exp1/` (12-sample correctness), `exp3/` (ablation).
- Server: `/root/autodl-tmp/CryptoJEPA/` (repo, data, hf/weights.pt, stable-worldmodel);
  `/root/fhe_keys/tiny_fixed` (client material incl. sk, NOT committed) and
  `/root/fhe_keys/tiny_fixed_server` (public bundle: context/pk/eval keys).
- Not committed: `.private/` operator scripts, server credentials, `fhe_keys`, data
  binaries, checkpoints larger than 1 MB.

### Open items for v0.2
- Weight normalisation / bounded activations for long stable training and deeper students.
- Larger student (2 encoder blocks) via lower depth or bootstrapping; LeWM-scale encrypted
  inference.
- Encrypted multi-step rollout/planning; batched contexts in one ciphertext; malicious
  security; timing/size leakage mitigation; GPU CKKS.
