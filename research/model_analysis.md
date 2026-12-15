# CryptoJEPA Model Analysis: Data Provenance, LeWorldModel Reproduction, and CryptoJEPA-Tiny

**Version:** 2026-12-15 (Asia/Shanghai), final-design snapshot (~18:00 CST; FHE smoke update 18:08 CST; Exp1/Exp2/keygen results and tables 18:31 CST; Exp3 final results and tables 18:50 CST)  
**Scope:** This document analyses the data, the plaintext LeWorldModel (LeWM) reference, and the FHE-friendly CryptoJEPA-Tiny model that is evaluated under CKKS in v0.1. It is the model-side companion to [`fhe_feasibility.md`](fhe_feasibility.md); the literature/novelty boundary is in [`novelty_audit.md`](novelty_audit.md) and [`related_work.md`](related_work.md).  
**Traceability:** Every number below is taken from the repository artefacts listed in §10 or from the project's verified-facts snapshot (2026-12-15 ~18:00 CST), plus the clean FHE smoke JSONs, `results/raw/exp1/summary.json`, `results/raw/exp3/summary.json`, `results/raw/keygen.json`, and `results/tables/exp1_*`, `exp2_*`, `exp3_*`. Derived quantities (ratios, percentages, differences) are explicitly marked as derived. Values that are not yet measured are marked **PENDING** and are not guessed.

> **Reconciliation note.** Some in-repository working notes predate the final model and describe an earlier design (e.g., `docs/design.md` lists two predictor blocks, an EMA target encoder and SIGReg, depth 26; `runs/tiny/config.yaml` and the `config` block of `runs/tiny/metrics.json` carry legacy EMA/SIGReg fields). The final configuration used for all numbers here is the one reflected in `configs/tiny.yaml`, `models/tiny.py`, `models/train_distill.py`, the top-level fields and logs of `runs/tiny/`, the exported weights `runs/tiny/fhe_weights.npz` (one encoder block, one predictor block), and the final measured FHE levels (14/3/28). Where an older note disagrees, the final artefacts and verified-facts snapshot govern. The older snapshots are kept in the repository for history only.

---

## 1. Executive summary

1. **Data.** The official PushT HDF5 release (13.1 GB compressed, >40 GB expanded) did not fit the 50 GB disk, so PushT was regenerated with the official `stable-worldmodel` environment `swm/PushT-v1` and the same collection policy, `WeakPolicy(dist_constraint=100)` (seed 3072, 600 episodes, 201 frames each, frameskip 5, 290 s wall time). All frames are 32×32 for Tiny; every 15th episode also yields 224×224 frames for the LeWM evaluation set. The regenerated data were validated by the pretrained LeWM checkpoint: on 128 native-224 samples, LeWM latent prediction reaches MSE 0.0944 and cosine 0.9482 vs target (copy baseline 0.1657 / 0.9103; mean baseline 0.7625 / 0.451), and a ridge state probe from LeWM latents reaches L2 1.754 in standardised state units vs a target-oracle 1.760 and a true-state-keeping 1.988.
2. **LeWM reproduction (M1).** The official LeWM checkpoint (18,034,478 parameters: 12-layer ViT-tiny at 224×224 + 6-layer AdaLN predictor + action embedder + projector/pred_proj) was reproduced in plaintext. Latency was 4.86 ms/sample in the first H20 run (batch 8) and 9.75 ms/sample in the run recorded in `results/raw/lewm_repro.json` (later runs under load/profiling: 5.2–9.7 ms/sample).
3. **CryptoJEPA-Tiny (final).** An FHE-friendly JEPA with 82,368 student parameters, 1 encoder block and 1 predictor block (d = 64, 1 head, 17-token frame sequences, 2-frame history, 10-d actions), quadratic attention `a_ij = s_ij^2`, square activations, additive action conditioning `u_t = W_z z_t + W_a a_emb_t + b_u`, and a degree-2 polynomial RMSNorm shared exactly by PyTorch and FHE. The official LeWM encoder is used **offline only** as a frozen target encoder (32×32 frames upsampled to 224, 192-d latent → fixed random 64-d projection with seed 2026 → scalar α = 0.9912 → unit-RMS targets); it is not in the FHE graph.
4. **Final validation metrics** (3,000 val windows, target space unit-RMS 64-d): Tiny prediction MSE 0.4433, rel L2 0.6446, cosine 0.6969; context-copy 0.5474 / 0.7275 / 0.6341; teacher latent copy 0.1904 / 0.3716 / 0.8960; teacher LeWM predictor 0.1135 / 0.2897 / 0.9372; mean baseline 0.8618 / 0.9339 / 0.3512. Tiny improves over context-copy by **19.0 % MSE** and **+0.063 cosine** (derived), and over the mean baseline by **48.6 % MSE** (derived), but remains **3.91× worse MSE than the teacher predictor** (derived).
5. **Stability is a real limitation.** The final run had a 240-epoch budget; its best validation MSE occurred at epoch 60 (0.4433). From epoch 62 the quadratic network diverged (validation MSE 1.48×10²¹, first non-finite at epoch 66, NaN from epoch 77; 169/240 epochs non-finite). EMA-target + SIGReg and shared-target variants collapsed/diverged and were abandoned; `lr ≥ 1.5e-4` or align weight ≥ 2 diverged earlier. The reported model is a best-checkpoint snapshot, not evidence of stable long-horizon training of unbounded quadratic networks.
6. **FHE status (18:50 CST).** Exp1 (12 held-out samples, client/server split, two OMP=8 shards) is **DONE**: FHE vs plaintext Tiny rel L2 2.75×10⁻⁵–9.15×10⁻⁵ (mean 4.62×10⁻⁵), MSE mean 1.66×10⁻⁹, cosine 1.000000 on all 12, max abs ≤1.947×10⁻⁴; server evaluation mean 182.80 s, client e2e mean 183.47 s, total wall 1143.3 s. Exp2 and keygen are **DONE** (tuned clean reference OMP=8: 196.31 s eval / 229.27 s wall; OMP=16: 185.25 s / 217.50 s; default: 320.30 s / 362.82 s; keygen 3.10 s compute, 13.74 s serialisation, 20.19 s total wall including bundle export; key load 12.41 s, graph build 32.06 s at OMP=8; peak RSS observed via `ps` ≈29.1 GB/server, ≈0.5 GB/client). **Exp3 is DONE** (one context + B candidates, client/server split, two concurrent OMP=8 servers, wall 1136.4 s): Packed measured at B=1,2,4,8,16,32 with flat eval 187.5/182.8/185.1/182.0/190.3/185.1 s (E2E 188.2/183.4/185.9/182.7/191.0/185.7 s), 507 rotations at every B, 60.83 MB upload / 1.05 MB download; direct Reuse B=2 246.5 s, B=4 358.1 s; direct Naive B=2 376.7 s; derived B=32 E2E: Naive 5928.7 s, Reuse 2051.1 s, Packed 185.7 s → **31.9× / 11.0×**; accuracy packed rel L2 2.23×10⁻⁵–3.87×10⁻⁵, cosine ≥0.999999999. Exp4 (multi-step) is not run. See [`fhe_feasibility.md`](fhe_feasibility.md) §7–§8.

---

## 2. Data provenance and validation

### 2.1 Why PushT was regenerated

The official PushT release is a 13.1 GB compressed HDF5 file that expands to more than 40 GB, which is infeasible on the 50 GB disk of the compute host. The dataset is itself generated by `stable-worldmodel`'s `swm/PushT-v1` environment with the built-in `WeakPolicy(dist_constraint=100)` (the upstream "weak expert" collection policy). `scripts/collect_pusht.py` therefore runs that same environment and policy through `swm.World.collect` with fixed seeds and writes compact arrays. Upstream provenance recorded in the script: `stable-worldmodel` at commit `7b4c…` (cloned 2026-12-15) and LeWM at commit `8edfeb3`; the pretrained LeWM PushT checkpoint is `quentinll/lewm-pusht` (per `PROGRESS.md`; local path `/root/autodl-tmp/CryptoJEPA/hf/weights.pt`).

This is a **regenerated** PushT corpus, not the official HDF5 file. It follows the same environment and collection policy, and it is validated against the pretrained LeWM (§2.4), but it is smaller (600 episodes) and may differ from the official corpus in sampling variance. This limitation is carried into §8. Working-tree copies of the collection log and statistics are preserved under `research/data_provenance/` (`collect.log`, `pusht_stats.json`) because `data/` is gitignored.

### 2.2 Collection protocol and splits

| Property | Value | Source |
|---|---|---|
| Environment | `swm/PushT-v1` (stable-worldmodel) | `scripts/collect_pusht.py`, `data/collect.log` |
| Collection policy | `WeakPolicy(dist_constraint=100)` | `scripts/collect_pusht.py` |
| Seed / episodes | seed 3072; 600 episodes | `data/collect.log` |
| Episode length | 201 frames (max_episode_steps = 200), frameskip 5 | `scripts/collect_pusht.py`, `data/collect.log` |
| Frames kept | 32×32 for all episodes (bilinear downsample); 224×224 for every 15th episode | `scripts/collect_pusht.py` |
| Episode split | 500 train / 60 val (`episode idx % 10 == 3`) / 40 LeWM-eval (`idx % 15 == 0`); disjoint | `data/collect.log`, `scripts/collect_pusht.py` |
| Tiny windows | 30,000 train / 3,000 val; each = 3 frames (stride 5) + 2 action chunks of 10 + 3 states (+ proprio) | `data/collect.log`, `scripts/collect_pusht.py` |
| LeWM eval set | 128 samples; 4 frames @224×224 + 3 action chunks of 10 + 4 states (+ goal, goal_state) | `data/collect.log`, `scripts/collect_pusht.py` |
| Collection wall time | 290.3 s | `data/collect.log` |

Each Tiny window consists of frames at `t0, t0+5, t0+10`; each transition's action chunk concatenates the 5 per-step 2-d actions, i.e. 10 values. `train` and `val` windows are drawn only from their respective episode sets (and the LeWM-eval episodes are excluded from both); the train/val caps (30,000 / 3,000) are reached by subsampling; the 128 LeWM-eval samples are drawn from the 40 held-out 224×224 episodes. The `fhe_eval_samples.npz` used by the FHE experiments contains 16 held-out validation windows selected with seed 42; `fhe_ablation.npz` contains one context and B = 32 candidate next-action chunks (candidate 0 = true action, candidates 1…31 = true action + Gaussian noise σ = 0.5), with `ref_pred` = plaintext Tiny predictions.

### 2.3 Statistics (float64, Tiny train split)

| Quantity | Values |
|---|---|
| Pixel mean (RGB, [0,1] scale) | [0.9637, 0.9756, 0.9693] |
| Pixel std | [0.1065, 0.0728, 0.0863] |
| Action mean (2-d, tiled to 10-d chunks) | ≈ 0.002 |
| Action std | ≈ 0.5 |
| State mean (7-d) | [260.79, 254.97, 261.12, 254.91, 3.095, 1.226, 0.585] |
| State std | [140.4, 139.7, 135.9, 137.7, 1.85, 186.5, 186.6] |

The same training-split statistics are used to standardise Tiny frames per channel (`(x/255 − pixel_mean)/pixel_std`) and actions. As accepted in the threat model, the client performs resize 224→32, per-channel standardisation and patch re-arrangement before encryption; the server never runs patch embedding or any encoder on plaintext. The two angle-like state dimensions have large standard deviations (~186) and near-zero means; the first four coordinates are position-like (means ≈ 255–261, std ≈ 136–140).

### 2.4 Validation of the regenerated data via pretrained LeWM

Because the dataset is regenerated rather than the official release, the strongest available check is whether the **pretrained official LeWM checkpoint** performs well on it. On the 128 native-224 LeWM-eval samples (predict frame 3 from frames 0–2 and action chunks 0–2; targets are LeWM projector embeddings of frame 3; probe = ridge from latent to standardised frame-3 state; 5-fold CV, λ ∈ {0.1, 1, 10, 100}):

| Metric | LeWM prediction | Copy (frame 2 latent) | Mean baseline |
|---|---|---|---|
| MSE | **0.0944** | 0.1657 | 0.7625 |
| Relative L2 | **0.269** | 0.352 | 0.885 |
| Cosine | **0.9482** | 0.9103 | 0.451 |

State probe (L2 in standardised state units; lower is better): target-latent oracle 1.760, LeWM-predicted latent 1.754, copy latent 1.776, true-state keeping 1.988. The predicted latent is essentially as state-decodable as the target latent (1.754 vs 1.760), and copying the previous state (1.988) is worse than any latent probe. A separate 32×32-upsampled-224 diagnostic (Tiny input resolution) gives LeWM prediction MSE 0.1209, cosine 0.9318; copy MSE 0.2061, cosine 0.8861; state probe 1.466 vs state-keeping true-state 1.894. Together these checks indicate that the regenerated frames, actions and states are compatible with the pretrained LeWM and that the 32×32→224 pipeline retains usable predictive/state information.

> **Protocol note.** The native-224 LeWM probe uses 5-fold CV, standardised state units and λ = 100; the Tiny probe in §6.2 uses a fixed ridge fit on teacher train latents and reports raw state units. Values from the two probe protocols are **not** comparable; each is compared only within its own table.

---

## 3. Official LeWorldModel reproduction (M1)

### 3.1 Architecture and parameter count

LeWM is an end-to-end JEPA-family world model with a shared encoder and SIGReg rather than an EMA target encoder [@maes2026lewm; @balestriero2025lejepa]. The reproduction in `models/lewm_repro.py` loads the official PushT checkpoint and implements:

- **Encoder:** ViT-tiny at 224×224, patch 14×14 → 16×16 = 256 patches + CLS = 257 tokens; width 192; 12 ViT blocks; 3 attention heads × 64; MLP 192→768→192; pre-LayerNorm, GELU, residual connections; patch conv, positional embedding and CLS.
- **Predictor:** 6-layer AdaLN-zero conditional transformer over up to 3 latent tokens; 16 heads × 64 (inner width 1024), MLP 2048; causal softmax attention (`scaled_dot_product_attention(..., is_causal=True)`); LayerNorm inside attention and MLP; AdaLN modulation producing 6×192 shift/scale/gate vectors from the action embedding; final LayerNorm + positional embedding.
- **Action encoder:** 1-d smoothing conv + MLP 10→768→192 with SiLU.
- **Projectors:** `projector` and `pred_proj`, each Linear(192→2048)–BatchNorm1d–GELU–Linear(2048→192).
- **Training objective (reference):** JEPA prediction + SIGReg on the shared encoder; no EMA target encoder in the official implementation.

The model instantiates to **18,034,478 parameters** (verified by construction and recorded in `results/raw/lewm_repro.json`). A direct parameter breakdown (derived from `models/lewm_repro.py`):

| Component | Parameters | Notes |
|---|---:|---|
| Encoder total | 5,501,376 | patch conv 113,088; 12 blocks × 444,864; final LN 384; pos 49,344; CLS 192 |
| Predictor total | 10,791,360 | 6 layers × 1,798,400; final LN 384; positional 576 |
| Action encoder | 156,206 | smoothing conv 110 + 10→768→192 MLP 156,096 |
| Projector | 792,768 | 192→2048→192 with BatchNorm + GELU |
| Pred projector | 792,768 | same shape |
| **Total** | **18,034,478** | matches `results/raw/lewm_repro.json` |

One predictor layer contains 1,798,400 parameters (attention 787,008; MLP 789,056; AdaLN modulation 222,336), so the 6-layer predictor accounts for **59.8 %** of the model (derived) and the encoder for **30.5 %** (derived).

### 3.2 Native-224 evaluation

128 samples from the held-out 224×224 episodes; predict the latent of frame 3 from frames 0–2 and actions 0–2; batch size 8; H20 GPU (`results/raw/lewm_repro.json`):

| Metric | LeWM prediction | Copy (frame 2) | Mean baseline |
|---|---|---|---|
| MSE | **0.0944** | 0.1657 | 0.7625 |
| Relative L2 | **0.269** | 0.352 | 0.885 |
| Cosine | **0.9482** | 0.9103 | 0.451 |
| Max abs error | 2.593 | 3.324 | 4.208 |

### 3.3 Latency

Plaintext LeWM latency is **4.86 ms/sample** in the first H20 run (batch 8; reported in the verified-facts snapshot) and **9.75 ms/sample** in the run recorded in `results/raw/lewm_repro.json` (0.078 s per batch of 8; later runs under load/profiling ranged 5.2–9.7 ms/sample). Even the slower figure is ~5 orders of magnitude below the current CPU CKKS evaluation time (see [`fhe_feasibility.md`](fhe_feasibility.md)); CryptoJEPA is a first-feasibility system, not a speed claim.

### 3.4 State probe

5-fold CV ridge regression from latent to standardised 7-d frame-3 state; L2 in standardised state units (lower is better; λ = 100 selected):

| Probe input | L2 |
|---|---:|
| Target-latent oracle | 1.760 |
| LeWM predicted latent | **1.754** |
| Copy (frame-2 latent) | 1.776 |
| True-state keeping (frame-2 state) | 1.988 |

The LeWM predicted latent is as informative about the next state as the target latent itself (difference ≈ 0.006), and clearly better than keeping the previous true state (1.988). This is also the main evidence that the regenerated 224×224 data are well aligned with the pretrained checkpoint.

### 3.5 Tiny-resolution diagnostic (32×32 frames upsampled to 224)

Because Tiny and its teacher operate on 32×32 frames upsampled to 224, the LeWM reference was also scored at that input resolution: prediction MSE 0.1209, cosine 0.9318; copy MSE 0.2061, cosine 0.8861; state probe 1.466 vs state-keeping true-state 1.894. This confirms that the upsampled 32×32 input remains usable for the teacher (the MSE increase relative to native 224, 0.0944 → 0.1209, is the expected resolution cost; the two numbers use different evaluation sets/scoring and are not interchangeable).

### 3.6 Operator profile summary

`research/operator_profile_lewm.csv` records 35 modules via forward hooks on CPU at batch 1; it is an **operator inventory**, not a timing profile. It shows the plaintext reference's cost structure:

- 1 patch convolution (14×14, 3→192), 12 ViT blocks (LayerNorm → multi-head softmax attention → residual → LayerNorm → GELU MLP → residual), final LayerNorm;
- 6 AdaLN conditional predictor blocks (LayerNorm + causal softmax attention with 16×64 heads; LayerNorm + GELU MLP 2048; AdaLN-zero modulation with SiLU);
- action embedder (Conv1d + Linear–SiLU–Linear 10→768→192);
- projector and pred_proj (Linear–BatchNorm–GELU–Linear, 192→2048→192).

For the FHE analysis (§9, and [`fhe_feasibility.md`](fhe_feasibility.md)), the decisive facts are: **12 encoder blocks at 257 tokens** and **6 predictor blocks**, softmax attention, LayerNorm, GELU/SiLU and AdaLN-zero gating throughout, plus 18.03 M parameters. None of softmax, LayerNorm, GELU or SiLU has a cheap exact CKKS implementation; all would need polynomial approximation or interactive protocols. That is why LeWM is reproduced in plaintext only and is not the v0.1 FHE model.

---

## 4. CryptoJEPA-Tiny: final FHE-friendly design

### 4.1 Design constraints

The FHE graph must fit:
- a **28-level** CKKS chain at 128-bit classical security (no bootstrapping);
- a **single 32,768-slot ciphertext** with 128 blocks of 256 slots, so that one context + up to 32 action candidates fit in a mask-free block layout;
- only operations with cheap exact-or-polynomial homomorphic counterparts: additions, plaintext/ciphertext multiplications, squares, rotations, and a small number of ciphertext–ciphertext products;
- **no softmax, exp, division, square root or LayerNorm**, no per-layer decryption, and no plaintext model computation on the client.

The architecture is a deliberately small JEPA: a visual context encoder, an action encoder and an action-conditioned latent predictor, trained in a latent prediction objective with an auxiliary alignment loss to fixed, non-degenerate target latents produced offline by the official LeWM. It is a genuine JEPA in the sense of predicting future *representations* rather than pixels, but its capacity and resolution are far below LeWM's; scope claims must be limited to CryptoJEPA-Tiny.

### 4.2 Architecture

Input to the FHE graph: two context frames `x_0, x_1 ∈ R^{3×32×32}` (resized from 224, per-channel standardised) and two 10-d action chunks `a_0, a_1`.

1. **Client preprocessing (plaintext, local).** Resize to 32×32, per-channel standardisation, split into 16 patches of 8×8×3 = 192 values (row-major over the 4×4 patch grid), place patches in the slot layout, CKKS-encode. No patch embedding or encoder runs on the client.
2. **Patch embedding (server, encrypted).** Linear 192→64 + bias, added to a learned positional embedding; a learned CLS token is appended, giving **T = 17 tokens per frame**; frame f occupies blocks `33f + p` for patches `p = 0…15` and CLS at `33f + 16`, with 16 zero-padding blocks after each frame.
3. **Encoder block (one).** Causal, single-head, width d = 64, MLP 64→64→64:
   - projections `Q = xW_q + b_q`, `K = xW_k + b_k`, `V = xW_v + b_v`; score scale `1/√d = 1/8` folded into `W_q` at export;
   - causal quadratic attention `a_ij = s_ij²`, `s_ij = q_i·k_j/√d` (no softmax, no division), output `(1/T) Σ_j a_ij V_j` with `1/T` and the output projection folded into `W_v`; residual `x ← x + attn(x)`;
   - MLP: `Linear(64→64) → x² → Linear(64→64)` with residual `x ← x + mlp(x)`.
   - No LayerNorm; the block is norm-free and relies on squared activations, residual scaling and the polynomial RMSNorm at read-out.
4. **Read-out.** The CLS token at block `33f+16` is gathered to blocks 0 and 1, projected by `Linear(64→64)`, and normalised by the polynomial RMSNorm; the resulting **64-d latent** is duplicated to `[z, z]` in its token block. This is the context encoder's output `z_0, z_1`.
5. **Action encoder.** Bias-free `Linear(10→32) → x² → Linear(32→64)`; one 10-d action chunk per token. Bias-free so zero-padded action blocks remain exactly zero.
6. **Predictor (one block).** Input tokens `u_t = W_z z_t + W_a a_emb_t + b_u` (additive action conditioning, replacing LeWM's AdaLN-zero gating); one causal quadratic-attention block with d = 64 (causal shifts 0, −L) and a square MLP 64→64→64; then polynomial RMSNorm and `out_proj` Linear(64→64). Token t = 0 predicts target 1 from `(z_0, a_0)`; token t = 1 predicts target 2 from `(z_0, z_1, a_0, a_1)`. The deployed prediction is read at t = 1 (block 1 in single-candidate layout, blocks `3b+1` in the packed layout).
7. **Frozen LeWM target encoder (offline only, NOT in FHE).** The official LeWM encoder is applied to the 32×32 Tiny frames upsampled bilinearly to 224×224 with ImageNet normalisation; the 192-d latent is projected to 64-d by a fixed random Gaussian matrix (seed 2026, std 1/√192) and divided by α = 0.9912 (the train-split RMS), giving unit-RMS target latents `t_0, t_1, t_2` for frames 0, 1, 2. The LeWM predictor is likewise used offline to compute the "teacher predictor" baseline. Neither the teacher encoder nor its predictor is part of the FHE graph or the server's evaluation; they are a training/scoring oracle.

### 4.3 Quadratic kernel and polynomial RMSNorm

**Quadratic attention.** With `s_ij = q_i·k_j/√d`, `a_ij = s_ij²` is non-negative, requires one squaring per score, and satisfies `f(0) = 0`, so zero-padding blocks contribute exactly zero without masks. The output is `(1/T) Σ_j a_ij V_j`; `1/T` is folded exactly into `W_v` (`W_vf = W_o W_v / T`, `b_vf = W_o b_v / T`), and `1/√d` is folded into `W_q`. In CKKS: QKV (1 level) + QK and rescale (1) + square and rescale (1) + AV and rescale (1) = **4 levels** per attention.

**Polynomial RMSNorm.** For a 64-d token `x` with `r = mean(x²)`:

```
q(r) = 0.618797577 − 0.028625668·r + 0.000450330·r²
z    = x · q(r)
```

so the effective RMS scale is `√r · q(r)` (the target is `1/√r`, i.e. `√r q(r) ≈ 1`). The polynomial was fitted over a **wide** range `r ∈ [0.1, 40]` with the requirement that `q` stay positive and bounded on `[0, 80]`; the fitted coefficients keep `q > 0` (minimum ≈ 0.164 near r ≈ 31.8) and bounded (`q(80) ≈ 1.21`), and give an effective scale close to 1 over roughly r ∈ [3, 40] (≈ 0.92–1.23), smaller for very low-energy tokens (≈ 0.19 at r = 0.1) and finite even at r = 80 (≈ 10.8). The wide-range plateau matters because a narrow fit to `1/√r` typically turns negative or grows very large for outlier tokens; in a network of squared activations those outliers feed back through residual paths and cause the positive-feedback blow-up observed in §6.3. A bounded wide-range fit sacrifices exactness near r = 0.1 but limits amplification of high-energy tokens and keeps the polynomial positive over the plausible range. The **same polynomial** is used in the PyTorch reference (`models/tiny.py`) and in the FHE graph (`src/fhe/ops.py`), so there is **no approximation gap** between them; only CKKS noise and slot-arithmetic rounding separate the encrypted model from the reference.

**FHE cost.** The graph evaluates `p(S) = c_0 + (c_1/64) S + (c_2/4096) S²` with `S = Σ_j x_j²` (the divisions are folded into the plaintext coefficients), so no extra scaling is needed. Non-duplicated (encoder read-out): square (+1), S² (+1), polynomial combination (+1), `x·p` (+1) = **4 levels**. Duplicated (predictor): `block_sum` is exact only on slots `[0,64)`; slots `[64,128)` hold partial sums ("junk"). The graph masks `p` to `[0,64)` and replicates it to both copies with a plaintext 0/1 mask and a `−64` rotation, adding one more rescale; then `x·p` costs one more level, for **5 levels** total. The mask trick is what makes the duplicated predictor state compatible with the RMSNorm while keeping the rest of the graph mask-free.

### 4.4 Parameter breakdown

`research/params_tiny.csv` (student only; the frozen LeWM teacher and the unused target-encoder copy are excluded):

| Group | Parameters | Fraction |
|---|---:|---:|
| Action encoder (10→32→64) | 2,368 | 2.87 % |
| Encoder block attention | 16,640 | 20.2 % |
| Encoder block MLP | 8,320 | 10.1 % |
| Encoder patch embedding | 12,352 | 15.0 % |
| Encoder positional + CLS | 1,152 | 1.4 % |
| Encoder projector | 4,160 | 5.05 % |
| Predictor block attention | 16,640 | 20.2 % |
| Predictor block MLP | 8,320 | 10.1 % |
| Predictor input/output projections | 12,416 | 15.07 % |
| **Total (teacher excluded)** | **82,368** | **100 %** |

The encoder therefore has 42,624 parameters (patch 12,352 + pos/CLS 1,152 + block 24,960 + projector 4,160), the predictor 37,376, and the action encoder 2,368. In the PyTorch class a `target_encoder` copy is still instantiated (≈ 42.6 k parameters; the verified-facts snapshot records the unused target-copy share as ≈ 50 k and the pre-removal object as ≈ 183 k in an earlier configuration); `models/train_distill.py` sets `model.target_encoder = None` and the export contains only encoder, action encoder and predictor weights. Only the 82,368 student parameters appear in the FHE graph.

**Weight folding at export** (`models/export.py`; exact identities): `1/√d` into `W_q`; `W_o` and `1/T` into `W_v`; `b_o` added after the attention sum; predictor input biases merged into `b_u`; patch-embedding bias merged into the per-block plaintext pattern. The exported `runs/tiny/fhe_weights.npz` contains `enc.block0.*` and `pred.block0.*`, confirming exactly one encoder block and one predictor block in the final FHE graph (no target encoder).

### 4.5 Why the FHE-friendly architecture differs from LeWM

| Aspect | LeWM (plaintext reference) | CryptoJEPA-Tiny (FHE graph) | Reason for the change |
|---|---|---|---|
| Input / tokens | 224×224, patch 14 → 257 tokens | 32×32, patch 8 → 17 tokens per frame, 2 frames | Fits 66 of 128 blocks in one ciphertext; fewer causal shifts/rotations |
| Width / heads / depth | d = 192, 3 heads; 12 ViT blocks | d = 64, 1 head; 1 encoder block | Depth 28 budget; single-block layout; 51 rotation keys |
| Predictor | 6 AdaLN blocks, 16×64 heads, MLP 2048 | 1 block, 1 head, MLP 64 | 7 levels per block; depth 28 total |
| Attention | softmax (`exp`, division, normalisation) | quadratic `a_ij = s_ij²`, `1/T` folded | No exp/div; 4 levels; `f(0)=0` gives mask-free zero padding |
| Normalisation | LayerNorm (mean, var, sqrt, division) | degree-2 polynomial RMSNorm (4/5 levels) | No mean subtraction/division/sqrt; same polynomial in PyTorch and FHE |
| Activation | GELU / SiLU | square `x²` | One level, no transcendental; `f(0)=0` |
| Action conditioning | action MLP 10→768→192 + AdaLN-zero shift/scale/gate | bias-free 10→32→64, additive `u_t = W_z z_t + W_a a_emb_t + b_u` | Removes modulation/gating and its extra nonlinearities |
| History | 3 frames | 2 frames | Fewer blocks; fits the predictor layout with B ≤ 32 |
| Target / anti-collapse | shared encoder + SIGReg | frozen official LeWM targets (offline) + alignment loss | Fixed non-degenerate targets anchor the latent space; no EMA/SIGReg in the FHE/training graph |
| Parameters | 18,034,478 | 82,368 (student) | 218.95× fewer (derived) |
| Deployment | plaintext GPU, 4.86–9.75 ms/sample | CKKS CPU, 28 levels, 51 rotation keys | Feasibility first; not a speed comparison |

The trade-off is explicit: these choices make the encrypted depth budget close exactly at 28 levels, but they also reduce predictive quality relative to LeWM (§8).

---

## 5. Training protocol (final run)

### 5.1 Frozen LeWM targets

`scripts/build_targets.py` (seed 2026) applies the official LeWM encoder to 32×32 frames upsampled to 224×224 (ImageNet normalisation), projects the 192-d latent with a fixed Gaussian matrix (64×192, std 1/√192), and divides by α = 0.9912 so that train target latents have unit RMS. Targets are fixed for frames 0, 1, 2; the teacher predictor's output is likewise projected and scaled to form the "teacher predictor" baseline. Because the targets are non-degenerate and bounded, the online encoder and predictor are trained against an anchor and do not need SIGReg or an EMA target encoder to avoid collapse.

### 5.2 Objective

For a window with frames `x_0, x_1, x_2`, actions `a_0, a_1` and teacher targets `t_0, t_1, t_2`:

```
z    = Encoder_θ(x_0, x_1)                # (B, 2, 64)
pred = Predictor_ψ(z, ActionEncoder_φ(a)) # (B, 2, 64)
L_pred  = MSE(pred, t[:, 1:])             # tokens 0,1 → targets 1,2
L_align = MSE(z,    t[:, :2])             # context latents → targets 0,1
L       = L_pred + 1.0 · L_align
```

Both losses are mean squared errors over batch, tokens and the 64 latent dimensions. The alignment loss is what anchors the context encoder to the LeWM latent space; the prediction loss trains the action-conditioned predictor. No SIGReg term, no EMA target, no shared-target objective in the final run. Evaluation reads only token t = 1 (`pred[:, -1]`) against target `t_2`; the state probe maps latents to raw 7-d state with a ridge fit on teacher train latents.

### 5.3 Optimisation

| Setting | Value |
|---|---|
| Optimizer | AdamW, β = (0.9, 0.95) |
| Learning rate | 1×10⁻⁴, linear warm-up 500 steps, cosine decay to 5 % of peak |
| Weight decay | 0.02 |
| Batch size | 256 (117 steps/epoch; 30,000 train windows) |
| Epochs | 240 (28,080 steps) |
| Precision | bf16 autocast (CUDA) |
| Gradient clipping | 1.0 (global norm) |
| Seed | 3072 |
| Best epoch | 60 (0-based epoch label; validation MSE 0.4433) |
| Selected checkpoint | run `h_a1_wd02`, 342 KB |
| Wall time | ≈ 75 s to epoch 60; 365 s for the full 240-epoch run |

The model is tiny (82 k parameters, ≤ 64-wide linear layers), so a full 240-epoch run takes about six minutes on the H20 host; training cost is not a bottleneck. Stability, not compute, is the constraining factor.

### 5.4 Run artefacts and metadata caveat

`runs/tiny/` contains the final run's `metrics.json`, `train_log.jsonl`, `train.log`, `fhe_eval_samples.npz` (16 samples), `fhe_ablation.npz` (B = 32), `fhe_weights.npz`, `probe.npz` and `config.yaml`. The `config` block embedded in `metrics.json` and `runs/tiny/config.yaml` are legacy EMA/SIGReg snapshots (e.g., `target_encoder: ema`, `sigreg_weight: 0.09`, `num_train_samples: 20000`); those fields were not used by `models/train_distill.py` and do not describe the final loss. The authoritative run facts are the top-level `run`/`epoch`/`align_weight` fields of `metrics.json`, `train.log`, `train_log.jsonl`, and `configs/tiny.yaml`. The 342 KB checkpoint itself is not tracked (`runs/` is gitignored).

---

## 6. Final results

### 6.1 Latent prediction on validation (3,000 windows)

Target space: unit-RMS 64-d teacher latents for frame 2; metric over the next-latent prediction only (t = 1). Lower MSE / rel L2 and higher cosine are better.

| Method | MSE | Rel L2 | Cosine | Max abs |
|---|---:|---:|---:|---:|
| **CryptoJEPA-Tiny prediction** | **0.4433** | **0.6446** | **0.6969** | 5.075 |
| Context-copy (`z_1` from Tiny context encoder) | 0.5474 | 0.7275 | 0.6341 | 4.851 |
| Teacher latent copy (LeWM latent of frame 1) | 0.1904 | 0.3716 | 0.8960 | 4.031 |
| Teacher LeWM predictor (on 32→224 frames) | 0.1135 | 0.2897 | 0.9372 | 3.697 |
| Mean baseline | 0.8618 | 0.9339 | 0.3512 | 4.129 |

> **Rounding note.** The project fact snapshot rounds the context-copy baseline to rel L2 0.7267 and cosine 0.6336; `runs/tiny/metrics.json` records 0.727483 and 0.634142. This document reports the repository values (0.7275, 0.6341) for internal consistency with the table; all conclusions are unaffected.

Derived comparisons:
- Tiny vs context-copy: **MSE −19.0 %**, cosine **+0.063**, rel L2 **−0.083**.
- Tiny vs mean baseline: **MSE −48.6 %**, cosine **+0.346**.
- Tiny vs teacher predictor: **3.91× higher MSE** (+290.6 %); Tiny vs teacher latent copy: **2.33× higher MSE** (+132.9 %).
- Teacher predictor vs Tiny: MSE 0.1135 vs 0.4433; cosine 0.9372 vs 0.6969.

The honest reading is that Tiny's predictor adds real predictive signal beyond copying the context latent (19 % MSE reduction, +0.063 cosine), and strongly beats the mean baseline; but it remains far from the LeWM teacher's predictive quality in the same 64-d target space. The teacher latent copy alone (0.1904) is already better than the Tiny prediction (0.4433), showing that the gap is dominated by the student's capacity/resolution/architecture, not by the target-space normalisation.

### 6.2 State probe (raw state units; same protocol as the Tiny evaluation)

Ridge probe fitted on teacher train latents → raw 7-d state, applied to each method's latent prediction; L2 in raw state units (lower is better):

| Method | State-probe L2 | State-probe MSE |
|---|---:|---:|
| CryptoJEPA-Tiny prediction | 278.0 | 12,317.8 |
| Context-copy | 288.2 | 13,188.0 |
| Teacher latent copy | 268.9 | 11,681.7 |
| Teacher LeWM predictor | 263.8 | 11,289.4 |
| Target-latent oracle | 260.2 | 11,033.5 |
| True-state keeping (previous state) | 344.6 | 20,931.2 |

Derived comparisons: Tiny is 3.6 % better than context-copy (278.0 vs 288.2), 5.4 % worse than the teacher predictor (263.8), 6.8 % worse than the target oracle (260.2), and 19.3 % better than true-state keeping (344.6). The state probe is a linear readout and is less sensitive to the prediction improvement than the MSE metric; the ordering is consistent with §6.1. As noted in §2.4, these raw-state numbers are not comparable to the native-224 LeWM probe's standardised-state L2 values.

### 6.3 Training dynamics, instability and best-checkpoint selection

The 240-epoch run improves steadily up to about epoch 60 and then diverges; selected numbers from `runs/tiny/train_log.jsonl` (0-based epoch labels):

| Epoch | Train pred loss | Train align loss | Val MSE | Val cosine | Val latent std | Note |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 1.0173 | 1.0558 | 0.9917 | 0.053 | 0.13 | start |
| 10 | 0.6683 | 0.6837 | 0.6683 | 0.525 | 0.61 | steady improvement |
| 19 | 1621.8 | 0.6284 | 0.5892 | 0.588 | 0.66 | early loss spike; val still good |
| 23 | 4.608×10⁹ | 0.6089 | 0.5700 | 0.608 | 0.69 | spike; recovers |
| 40 | 0.4562 | 0.5381 | 0.4860 | 0.660 | 0.72 | |
| 50 | 0.4294 | 0.5097 | 0.4601 | 0.682 | 0.74 | |
| 58 | 0.5129 | 0.4909 | 0.4475 | 0.696 | 0.76 | |
| 59 | 0.4346 | 0.4885 | 0.4474 | 0.697 | 0.76 | |
| **60** | **153.6** | **0.4865** | **0.4433** | **0.697** | **0.76** | **best checkpoint** (transient pred spike) |
| 61 | 1.2603 | 0.4844 | 0.4437 | 0.697 | 0.76 | essentially tied |
| 62 | 174.3 | 0.4827 | 1.481×10²¹ | 0.701 | 3.85×10¹⁰ | divergence begins |
| 63 | 0.4066 | 0.4806 | 3.468×10⁷ | 0.700 | 5.89×10³ | |
| 65 | 3.211×10¹⁰ | 0.4770 | 3,854.5 | 0.701 | 62.1 | |
| 66 | 63.26 | 0.4753 | inf | 0.704 | inf | first non-finite val MSE |
| 76 | 2.643×10²¹ | 0.4589 | 3.358×10¹⁸ | 0.712 | 1.83×10⁹ | last finite val MSE |
| 77–239 | NaN | NaN | NaN | NaN | NaN | 163 NaN epochs |

Summary facts:
- **Best epoch 60**; epoch 61 is nearly identical (0.4437); epoch 62 is already 1.48×10²¹. There is no gradual degradation: the transition is abrupt.
- **First non-finite validation MSE at epoch 66**; **NaN from epoch 77**; **169/240 epochs non-finite** (6 `inf` in epochs 66–71, 163 NaN in 77–239). Ten finite validation epochs follow the best epoch (61–65, 72–76), all with MSE ≥ 0.4437 and most in the 10³–10³¹ range.
- **Early and recurrent spikes:** train prediction loss exceeds 10 at epochs 19, 20, 23, 48, 49, 51, 56, 60, 62, 64–76 (22 epochs); the largest pre-divergence spikes are 1.62×10³ (epoch 19), 4.61×10⁹ (epoch 23), 2.03×10¹¹ (epoch 48) and 3.86×10⁵ (epoch 51). The run recovers from these early spikes, so the best checkpoint is not from a globally smooth trajectory.
- **Magnitude blow-up, not directional collapse:** during divergence the alignment loss stays bounded (≈ 0.46–0.49) and validation cosine stays ≈ 0.70–0.72, while validation MSE and latent standard deviation explode (std 3.85×10¹⁰ at epoch 62; 1.83×10⁹ at epoch 76). This is the signature of an unbounded magnitude (scale) instability in the prediction path, consistent with positive feedback through repeated squaring and residual adds, rather than the context representation becoming random. The polynomial RMSNorm's wide-range boundedness delays but does not eliminate this instability.
- Training time: 74.9 s at epoch 60, 364.8 s at epoch 239; the full run finished in under seven minutes.

### 6.4 Negative results and ablation summary

The final design is the outcome of several failed alternatives. The repository preserves only the final run's per-epoch trace; the earlier sweep logs are not part of the released artefacts. The following summary facts are from the verified-facts snapshot; per-run traces for the abandoned variants are **PENDING/not retained** and no per-run numbers are claimed here.

1. **EMA-target + SIGReg objective (abandoned).** The earlier `models/train_tiny.py` objective trained the online encoder against an EMA copy of itself, with `MSE(pred, stopgrad(target(x_next))) + λ·SIGReg(z)`, and also supported a shared-encoder target. The EMA-target + SIGReg variants were unstable / produced bad representations; the shared-target variants collapsed or diverged. In an architecture with squared activations and no LayerNorm, EMA targets co-adapt with the online encoder and SIGReg does not by itself prevent degenerate or exploding latent scales. These variants were abandoned in favour of fixed non-degenerate LeWM targets plus an alignment loss.
2. **Learning-rate sensitivity.** The final run uses lr = 1×10⁻⁴. Runs with **lr ≥ 1.5×10⁻⁴** diverged earlier than the final run; the exact divergence epochs are not retained. Lower/higher weight decay and other grid points were explored, but the selected run is `h_a1_wd02` (wd = 0.02, align = 1.0).
3. **Alignment-weight sensitivity.** Align weights **≥ 2** diverged earlier; the final weight is **1.0**. The alignment loss is needed to anchor the context latents to the teacher target space; increasing it apparently over-constrains the encoder and accelerates instability in the predictor (or, at minimum, was empirically less stable).
4. **Stopping at best epoch 60.** The 240-epoch budget was kept, but only the epoch-60 checkpoint is usable; later epochs diverge. This is a limitation of the FHE-friendly quadratic architecture, not a property of PushT or of CKKS. It is reported explicitly because the model's contribution is a feasibility demonstration under FHE, not a new stable training method.
5. **No SIGReg in the final model.** SIGReg appears in the codebase and in the earlier design notes, but the final run uses `sigreg_weight: 0.0` (configs/tiny.yaml) and the frozen-target objective only. The reported metrics are therefore not attributable to SIGReg.

---

## 7. Operator profile and parameter breakdown

### 7.1 CryptoJEPA-Tiny operator counts (slot simulator)

`research/operator_profile.csv` (numpy slot simulator; one forward pass; rotations/multiplications counted per ciphertext operation):

| Case | add | add_pt | mul_pt | mul_ct | square | rotate |
|---|---:|---:|---:|---:|---:|---:|
| Encoder, single | 894 | 9 | 769 | 35 | 20 | 320 |
| Encoder, replicated | 899 | 9 | 769 | 35 | 20 | 325 |
| Action encoder | 135 | 0 | 136 | 0 | 1 | 43 |
| Predictor, single | 534 | 9 | 515 | 5 | 5 | 139 |
| Predictor, packed B = 32 | 534 | 9 | 515 | 5 | 5 | 139 |
| **End-to-end, single** | **1,563** | **18** | **1,420** | **40** | **26** | **502** |
| **End-to-end, packed B = 32** | **1,568** | **18** | **1,420** | **40** | **26** | **507** |
| Scenario Naive B = 32 (derived) | 50,016 | 576 | 45,440 | 1,280 | 832 | 16,064 |
| Scenario Reuse B = 32 (derived) | 22,302 | 297 | 21,601 | 195 | 212 | 6,144 |

Key observations:
- **Packed B = 32 costs almost exactly one single-candidate pass (confirmed by Exp3):** +5 adds and +5 rotations (the replicate step), identical mul_pt/mul_ct/square counts. Exp3 measured Packed directly at B = 1,2,4,8,16,32: evaluation **187.5, 182.8, 185.1, 182.0, 190.3, 185.1 s** (client E2E 188.2, 183.4, 185.9, 182.7, 191.0, 185.7 s) — **flat across B** — with **507 rotations at every B** and 1,568 adds / 1,424 mul_pt / 40 mul_ct / 26 squares (identical to the packed simulator counts); upload 60.83 MB / download 1.05 MB.
- **Exp3 direct Reuse/Naive checks:** Reuse B=2 eval 246.5 s (684 rotations), B=4 358.1 s (1,048); Naive B=2 376.7 s (1,004); these match the component model (predicted 245.4 / 365.8 / 370.5 s). Derived at B=32: Naive E2E 5928.7 s (16,064 rotations), Reuse E2E 2051.1 s (6,144 rotations), Packed E2E 185.7 s (507 rotations) → Packed vs Naive **31.9×**, vs Reuse **11.0×** (E2E-based; eval-based table 32.0× / 11.1×).
- **Rotation count is dominated by attention** (causal shifts) and the BSGS linear layers; the 51-key rotation set is shared across all 128 blocks in the ciphertext. See [`fhe_feasibility.md`](fhe_feasibility.md) for the rotation-index set and key-size analysis.
- The Naive/Reuse B = 32 rows in the table are **derived** from measured component counts (not directly measured); Exp3 measured Packed directly at every B and Reuse/Naive at B=2/4 and B=2 respectively, validating the component model.

### 7.2 Measurement notes

- Simulator counts exclude rescales (a no-op in the plaintext slot simulator). The real-FHE single-candidate run counts 1,424 mul_pt, 235 rescales and 4 level burns (the four additional mul_pt are the `burn_to` operations that align V's level before the attention product); Exp3's real-FHE packed runs count 507 rotations, 1,568 adds, 1,424 mul_pt, 40 mul_ct, 26 squares, 235 rescales and 4 level burns at every B, matching the packed simulator counts; see [`fhe_feasibility.md`](fhe_feasibility.md) §6.
- The exported graph has one encoder block and one predictor block, matching the final design; the operator counts above correspond to that graph.
- The full operator profile for LeWM is an inventory (35 modules, CPU, batch 1) in `research/operator_profile_lewm.csv`; its cost structure is summarised in §3.6. Generated tables: `results/tables/exp3_ablation.md`, `exp3_speedup.md`, `exp3_opcounts.md`.

---

## 8. Teacher–student gap and limitations

### 8.1 The gap in one view

| Comparison | Tiny | Reference | Ratio / difference |
|---|---:|---:|---|
| Next-latent MSE | 0.4433 | teacher predictor 0.1135 | 3.91× worse (derived) |
| Next-latent MSE | 0.4433 | teacher latent copy 0.1904 | 2.33× worse (derived) |
| Next-latent MSE | 0.4433 | context copy 0.5474 | 19.0 % better (derived) |
| Next-latent cosine | 0.6969 | teacher predictor 0.9372 | −0.240 (derived) |
| State-probe L2 (raw) | 278.0 | teacher predictor 263.8 / oracle 260.2 | +5.4 % / +6.8 % worse (derived) |
| State-probe L2 (raw) | 278.0 | context copy 288.2 | 3.6 % better (derived) |
| Parameters | 82,368 | 18,034,478 | 218.95× smaller (derived) |

The Tiny model is best understood as a **feasibility vehicle**: it learns a useful latent predictive signal (clearly above copy and mean baselines, with a state-decodable latent space) while fitting exactly into an FHE-friendly 28-level graph. It is **not** a LeWM-quality world model, and the paper should not imply that it is.

### 8.2 Limitations

**Data.**
- PushT was **regenerated** with the official environment/policy, not read from the official 13.1 GB HDF5 release; only 600 episodes (500/60/40 split) were collected. Sample size and sampling variance differ from the official corpus.
- The 32×32 resolution discards most of PushT's visual detail; the teacher operates on 32×32 frames upsampled to 224, so the teacher target itself is computed from upsampled input (native-224 LeWM MSE 0.0944 vs 32→224 MSE 0.1209).
- The LeWM evaluation set has 128 samples; the Tiny validation set has 3,000 windows from 60 held-out episodes. Both are validation sets used for analysis/checkpoint selection, not independent test sets.
- Only one training seed (3072) is reported; no confidence intervals or multi-seed variance are available. The state-probe protocol for Tiny uses a fixed ridge fit on teacher train latents, whereas the native LeWM probe uses 5-fold CV on standardised states; the two protocols are not interchangeable.

**LeWM reference.**
- The reproduction covers encoder/predictor/action encoder/projector parameter counts, latent prediction metrics, state probe and latency on the regenerated eval set; it does **not** reproduce LeWM's planning/rollout results or the full official benchmark protocol.
- Latency varied on the shared host (4.86 ms first run; 9.75 ms in the recorded JSON; 5.2–9.7 ms in later runs under load/profiling); the reported number is not a clean benchmark median. The operator profile is an inventory, not timing data.

**CryptoJEPA-Tiny model and training.**
- Low capacity and resolution: 1 encoder block, 1 predictor block, 1 head, d = 64, MLP 64, 2-frame history, 32×32 input; 82,368 student parameters.
- The architecture replaces softmax/LayerNorm/GELU/AdaLN with quadratic attention, polynomial RMSNorm, squares and additive conditioning. These are FHE-friendly but less expressive; the teacher–student gap in §8.1 is the price.
- The predictor's quadratic activations are **unbounded**; training is stable only up to about epoch 60 of a 240-epoch budget, with recurrent loss spikes before that and divergence afterwards. The best checkpoint is selected on validation MSE; reported metrics are therefore validation metrics (no separate test split), and the selection is a best-snapshot rather than a demonstrated stable training regime.
- EMA-target + SIGReg and shared-target variants collapsed/diverged; lr ≥ 1.5×10⁻⁴ and align ≥ 2 diverged earlier. Per-run traces for the abandoned variants are not preserved in the repository; only the summary facts are reported.
- The target latents are a **fixed random 64-d projection** of the 192-d LeWM latents, scaled to unit RMS. This is a distillation-style target, not LeWM's native representation; random projection preserves some geometry but is not optimised for prediction.
- The teacher encoder/predictor are offline only; the FHE graph is context encoder + action encoder + predictor. There is no encrypted target encoder and no encrypted training.
- No multi-step rollout, planning, goal-conditioned cost, closed-loop control, or action-sequence optimisation is evaluated; `fhe_ablation.npz` scores B = 32 perturbed next-action candidates, which is multi-action scoring, **not** planning.
- The Tiny model is not compared against other JEPA variants or world-model baselines beyond the internal copy/teacher/mean baselines; no pixel-space metrics are reported (latent-space prediction is the JEPA objective).

**Claims.**
- "JEPA" here means a latent-prediction architecture with a visual context encoder, action encoder and action-conditioned latent predictor, trained with a latent prediction objective against target latents. The target latents come from an offline LeWM teacher; the deployed model does not run a target encoder.
- Nothing in this analysis supports "FHE LeWM", "FHE V-JEPA 2", "encrypted JEPA training", "encrypted planning/rollout", or "first FHE transformer/vision system". The novelty claim is scoped in [`novelty_audit.md`](novelty_audit.md).

---

## 9. Implications for FHE

The model-side design choices map directly to the FHE budget analysed in [`fhe_feasibility.md`](fhe_feasibility.md):

- **Depth:** patch 1 + encoder block 7 + gather 1 + projector 1 + RMSNorm 4 + predictor input 1 + predictor block 7 + RMSNorm 5 + out_proj 1 = **28 levels**, fitting the configured depth 28 exactly; measured levels are encoder 14, action 3, predictor 28.
- **Slot layout:** 128 blocks × 256 slots; duplicated token state `[x, x]` enables cyclic BSGS linear layers and the 64-wide block-sum attention; 2 frames × 17 tokens at stride 33, candidate tokens at stride 3, B ≤ 32 → 96/128 blocks (75 % block occupancy; 18.75 % of all slots carry unique active data given the 64-wide state and 256-slot blocks).
- **Key material:** 51 rotation indices; 502 rotations per single inference (507 packed); eval keys 6.0528 GB (5.936 GB rotation + 116.4 MB multiplication); fresh ciphertext 30.4 MB, output ciphertext 1.05 MB; upload 60.83 MB, download 1.05 MB.
- **Op mix:** 1,563 adds, 18 add_pt, 1,420 mul_pt, 40 mul_ct, 26 squares, 502 rotations (slot simulator); the real-FHE single-candidate runs measure 1,424 mul_pt, 235 rescales and 4 level burns. FHE-vs-simulator accuracy on the final `h_a1_wd02` weights: tuned clean OMP=8 run max abs 1.359×10⁻⁵, rel L2 1.577×10⁻⁵, cosine 1.000000, MSE 2.97×10⁻¹¹ (`results/raw/fhe_smoke_clean_omp8.json`); OMP=16 clean run max abs 1.134×10⁻⁵, rel L2 1.394×10⁻⁵, cosine 1.000000, MSE 2.32×10⁻¹¹ (`results/raw/fhe_smoke_clean_omp16.json`); default-threading clean run max abs 1.339×10⁻⁵, rel L2 1.600×10⁻⁵, cosine 1.000000, MSE 3.06×10⁻¹¹ (`results/raw/fhe_smoke_clean.json`); contention run on earlier `g_lr1e4` weights max abs 9.016×10⁻⁶, rel L2 1.375×10⁻⁵, cosine 1.000000, MSE 1.22×10⁻¹¹ (`results/raw/fhe_smoke_norm.json`). See [`fhe_feasibility.md`](fhe_feasibility.md) §7 for the timing nuance.
- **End-to-end correctness (Exp1, DONE):** 12 held-out samples through the client/server split (2 shards, OMP=8, final weights): FHE vs plaintext Tiny rel L2 2.75×10⁻⁵–9.15×10⁻⁵ (mean 4.62×10⁻⁵), MSE mean 1.66×10⁻⁹ (9.67×10⁻¹¹–7.95×10⁻⁹), cosine 1.000000 on all 12 (min 0.9999999984), max abs ≤1.947×10⁻⁴; levels 14/3/28 and op counts identical to the smoke. Tables: `results/tables/exp1_correctness.md/.csv`, `exp1_summary.json`; raw `results/raw/exp1/`.
- **Timing status:** designated tuned clean single-candidate run (`results/raw/fhe_smoke_clean_omp8.json`, `OMP_NUM_THREADS=8`, final weights) evaluates encoder / action / predictor in 134.93 / 20.49 / 40.89 s (196.31 s evaluation, 229.27 s wall); the OMP=16 clean run (`fhe_smoke_clean_omp16.json`) takes 125.08 / 19.59 / 40.58 s (185.25 s evaluation, 217.50 s wall); the default-threading clean run (`fhe_smoke_clean.json`, oversubscribed 16-core container) takes 228.67 / 36.10 / 55.52 s (320.30 s evaluation, 362.82 s wall; 1.63× slower than OMP=8 and 1.73× slower than OMP=16, derived). Exp2 is **DONE** (`results/tables/exp2_performance.md/.csv`; keygen `results/raw/keygen.json` + `results/tables/exp2_keygen.*`): keygen 3.10 s compute, 13.74 s serialisation, 20.19 s total wall including bundle export; peak RSS observed via `ps` ≈29.1 GB per server process and ≈0.5 GB client (not instrumented per request). Exp1 end-to-end: server evaluation mean 182.80 s (180.40–190.02), client e2e mean 183.47 s, total wall 1143.3 s with two concurrent OMP=8 servers. The earlier contention run (`results/raw/fhe_smoke_norm.json`, `g_lr1e4` weights) took 237.07 / 34.58 / 56.20 s (327.85 s). See [`fhe_feasibility.md`](fhe_feasibility.md) for the authoritative table and caveats.
- **Status:** the single-candidate smokes match the slot simulator; **Exp1** (12-sample client/server correctness), **Exp2/keygen** and **Exp3** (Naive/Reuse/Packed ablation; one context + B candidates, 2 concurrent OMP=8 servers, wall 1136.4 s; Packed direct at B=1…32: eval 187.5/182.8/185.1/182.0/190.3/185.1 s, E2E 188.2/183.4/185.9/182.7/191.0/185.7 s, 507 rotations at every B; direct Reuse B=2 246.5 s, B=4 358.1 s; direct Naive B=2 376.7 s; derived B=32: Naive E2E 5928.7 s / Reuse 2051.1 s / Packed 185.7 s → 31.9× / 11.0×; accuracy packed rel L2 2.23×10⁻⁵–3.87×10⁻⁵, cosine ≥0.999999999) are **DONE**; **Exp4** (multi-step) is not run.
- **Target encoder:** offline only; its 18 M-parameter ViT is not in the FHE graph. This is what makes the 28-level graph possible.

The model analysis therefore supports the feasibility claim — a genuine JEPA encoder + action encoder + predictor can be evaluated end-to-end under CKKS at 128-bit classical security with small accuracy loss relative to the plaintext slot model — while making clear that the encrypted model is a small FHE-friendly JEPA, not LeWM at scale.

---

## 10. Traceability map

| Artefact | Used for |
|---|---|
| `data/collect.log`, `scripts/collect_pusht.py` (copy of log: `research/data_provenance/collect.log`) | data provenance, episodes/splits, wall time, task construction |
| `data/pusht_stats.json` (copy: `research/data_provenance/pusht_stats.json`; summarised in the fact snapshot) | pixel/action/state statistics |
| `results/raw/lewm_repro.json`, `models/lewm_repro.py` | LeWM parameter count, native-224 metrics, latency, state probe, parameter breakdown |
| `research/operator_profile_lewm.csv` | LeWM operator inventory (35 modules) |
| `configs/tiny.yaml`, `models/tiny.py`, `models/export.py` | final Tiny architecture, polynomial RMSNorm, folding, parameter grouping |
| `models/train_distill.py`, `runs/tiny/metrics.json`, `runs/tiny/train.log`, `runs/tiny/train_log.jsonl` | frozen-target objective, training protocol, final metrics, divergence analysis, checkpoint selection |
| `scripts/build_targets.py` | frozen LeWM target construction (seed 2026, α = 0.9912, projection) |
| `research/params_tiny.csv`, `research/operator_profile.csv` | parameter and per-component operator breakdown |
| `runs/tiny/fhe_weights.npz`, `fhe_eval_samples.npz`, `fhe_ablation.npz` | exported final graph (1 + 1 blocks), 16 FHE samples, B = 32 candidate set |
| `results/raw/fhe_smoke_clean_omp8.json`, `fhe_smoke_clean_omp16.json`, `fhe_smoke_clean.json`, `fhe_smoke_norm.json` | FHE smoke accuracy and timings summarised in §9; full analysis in [`fhe_feasibility.md`](fhe_feasibility.md) |
| `results/raw/exp1/summary.json`, `results/tables/exp1_correctness.md/.csv`, `exp1_summary.json` | Exp1 12-sample client/server correctness: FHE-vs-plaintext rel L2 mean 4.62×10⁻⁵, MSE mean 1.66×10⁻⁹, cosine 1.000000, max abs ≤1.947×10⁻⁴; server eval mean 182.80 s, e2e mean 183.47 s, wall 1143.3 s |
| `results/raw/keygen.json`, `results/tables/exp2_keygen.md/.csv` | keygen 3.10 s compute, 13.74 s serialisation, 20.19 s total wall; key sizes unchanged |
| `results/tables/exp2_performance.md/.csv` | clean single-candidate performance (default/OMP=8/OMP=16), key load, graph build, FHE-vs-sim accuracy; tuned clean reference = OMP=8; peak RSS observed via `ps` ≈29.1 GB server / ≈0.5 GB client |
| `results/raw/exp3/`, `results/tables/exp3_ablation.md/.csv`, `exp3_speedup.md`, `exp3_opcounts.md/.csv` | Exp3 Naive/Reuse/Packed ablation (one context + B candidates, 2 concurrent OMP=8 servers, wall 1136.4 s): Packed direct at B=1…32 (eval 187.5/182.8/185.1/182.0/190.3/185.1 s; E2E 188.2/183.4/185.9/182.7/191.0/185.7 s; 507 rotations every B); direct Reuse B=2 246.5 s, B=4 358.1 s; direct Naive B=2 376.7 s; derived B=32: Naive E2E 5928.7 s / Reuse 2051.1 s / Packed 185.7 s → 31.9× / 11.0×; packed accuracy rel L2 2.23×10⁻⁵–3.87×10⁻⁵, cosine ≥0.999999999 |
| `results/tables/model_latent.md`, `model_state_probe.md`, `lewm_repro.md` | generated model/LeWM tables corresponding to §3 and §6 |
| `scripts/make_tables.py` | canonical generation of `results/tables/*` from raw logs (Exp1/Exp2/keygen/Exp3 tables generated) |
| [`fhe_feasibility.md`](fhe_feasibility.md) | CKKS parameters, sizes, level budget, security, limitations, Exp1–Exp3 results |
| `../.private/FACTS.md` (project fact snapshot, 2026-12-15 ~18:00 CST) | verification anchor; numbers not present in tracked files are traced here |

---

## 11. References

References are entries in [`references.bib`](references.bib) (49 verified references; see [`refs_verified.csv`](refs_verified.csv)). Works cited in this document:

- [@maes2026lewm] LeWorldModel (LeWM), NeurIPS 2026, arXiv:2603.19312 — plaintext reference.
- [@balestriero2025lejepa] LeJEPA / SIGReg, arXiv:2511.08544 — anti-collapse objective in LeWM's training; ablated and not used in the final Tiny objective.
- [@lecun2022path] LeCun's JEPA position paper.
- [@assran2023ijepa] I-JEPA, CVPR 2023; [@bardes2024vjepa] V-JEPA, TMLR 2024; [@assran2025vjepa2] V-JEPA 2, arXiv:2506.09985; [@chen2026vljepa] VL-JEPA, ICLR 2026 — JEPA family context.
- [@cheon2017ckks] CKKS; [@albadawi2022openfhe] OpenFHE — the FHE stack used in [`fhe_feasibility.md`](fhe_feasibility.md).

*Cost/feasibility analysis of running the LeWM architecture under FHE, the CryptoJEPA threat model, the CKKS parameter and level budget, and the security analysis are in [`fhe_feasibility.md`](fhe_feasibility.md).*
