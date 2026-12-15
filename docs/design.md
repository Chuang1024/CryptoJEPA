# CryptoJEPA — system design (v0.1, implemented)

This document describes the **implemented** v0.1 system: `CryptoJEPA-Tiny`, the CKKS
slot-level inference graph, the client/server split, and the Naive / Reuse / Packed
recipes. All numbers below are measured on the H20 compute host (128 vCPU advertised,
**16 vCPU cgroup quota**, 1.2 TB RAM, Ubuntu 22.04, OpenFHE 1.6.1 Python bindings) or
produced by the slot simulator; raw logs live under `results/raw/`.

## 1. Scope and threat model

* Two-party, semi-honest: **client** holds the CKKS secret key and the plaintext
  inputs; **server** holds the public key, evaluation keys, the public model weights,
  and only ciphertexts. The server evaluates the full encoder / action encoder /
  predictor graph under encryption and never sees the secret key or plaintext.
* Client preprocessing is limited to: resize 224x224 -> 32x32, per-channel
  standardisation, patch rearrangement (16 patches of 8x8x3), CKKS encoding/encryption.
  The client never executes the patch-embedding matrix or any model layer.
* The FHE graph is **context encoder + action encoder + predictor**. The target
  encoder of CryptoJEPA-Tiny is the frozen official LeWorldModel encoder and is used
  only offline (training targets and evaluation); it is not part of the encrypted
  inference path.
* No TEE, MPC, OT, per-layer client decryption, or plaintext fallback in the measured
  pipeline. CKKS parameters target 128-bit classical security; no bootstrapping.

## 2. Model: CryptoJEPA-Tiny

FHE-friendly JEPA distilled from LeWorldModel latents (see `models/tiny.py`,
`models/train_distill.py`):

| component | spec | params |
|---|---|---|
| input | 2 context frames 32x32x3, standardised; 8x8 patches (16) + CLS (T=17) | - |
| patch embed | 192 -> 64 (+ pos embed, CLS token) | 12,352 |
| context encoder | 1 causal block, d=64, 1 head, MLP 64->64->64, quadratic attention `a_ij=s_ij^2`, `s=q.k/8`, square activation | 24,960 |
| projector | 64 -> 64, followed by polynomial RMSNorm | 4,160 |
| action encoder | 10 -> 32 -> 64, bias-free, square activation | 2,368 |
| predictor | additive conditioning `u_t = W_z z_t + W_a a_emb_t + b_u`; 1 causal block (same block); polynomial RMSNorm; out proj | 37,376 |
| **student total** | | **82,368** |
| frozen target encoder | official LeWM ViT-tiny (12x192, 224x224) on 32->224 upsampled frames; 192-d -> fixed random projection -> 64-d, scaled by alpha=0.9912 to unit RMS | offline only (18.03M) |

* **Targets** (`scripts/build_targets.py`): LeWM latent of frames 0,1,2 projected to
  64-d with a fixed seeded random matrix, normalised to unit RMS. They are fixed and
  non-degenerate, which anchors the latent space (no EMA target, no SIGReg).
* **Loss**: `MSE(pred_tokens, target[1:]) + 1.0 * MSE(z_tokens, target[:2])`.
  Prediction loss learns latent dynamics; alignment loss pins context latents to the
  teacher latent space and prevents collapse.
* **Training**: 30,000 PushT windows / 3,000 val; AdamW, lr 1e-4, wd 0.02, batch 256,
  warmup 500, cosine, bf16, grad clip 1.0; best epoch **60** of a 240-epoch budget
  (later epochs diverge; see Limitations). Checkpoint 342 KB (`runs/tiny/best.pt`).
* **Val results** (3000 windows, target space unit-RMS 64-d): Tiny pred MSE 0.4433,
  cos 0.6969; context-copy baseline 0.5474 / 0.6336; teacher-copy 0.1904 / 0.896;
  teacher predictor 0.1135 / 0.937; mean baseline 0.8618 / 0.351.

### 2.1 Polynomial RMSNorm

Both encoder and predictor normalise 64-wide token states with a **fixed polynomial**

```
r = mean(x^2);   q(r) = c0 + c1 r + c2 r^2;   z = x * q(r)
c = (0.618797577, -0.028625668, 0.000450330)
```

The coefficients were fitted so that `sqrt(r) q(r) ~ 1` over the wide range
`r in [0.1, 40]` while `q` stays positive, decreasing and bounded on `[0, 80]`
(a narrow fit diverges for outlier tokens and creates a positive feedback loop).
The **same polynomial** is used by the PyTorch reference and the FHE graph, so there
is no approximation gap between the plaintext FHE-friendly model and the encrypted
model. In CKKS (see `src/fhe/ops.py:poly_rmsnorm`):

```
S = sum_j x_j^2          (square + rescale; block-sum with offsets 1..32)
p(S) = c0 + (c1/64) S + (c2/4096) S^2
z = x * p(S)
```

cost: **4 levels** (encoder, single-copy input) or **5 levels** (predictor,
duplicated input: an extra mask+rescale removes the partial sums in slots [64,128)
before replicating `p` to both copies).

## 3. CKKS parameters and sizes

| item | value |
|---|---|
| scheme / library | CKKS, OpenFHE 1.6.1 (Python), `FIXEDMANUAL` scaling |
| ring dimension N | 65536 |
| slots M | 32768 (= 128 blocks x 256 slots) |
| first modulus / scaling modulus | 60 bits / 40 bits |
| multiplicative depth | 28 |
| security level | `HEStd_128_classic` |
| bootstrapping | none |
| rotation indices | 51 (key size 5.936 GB) |
| eval mult key | 116.4 MB |
| eval keys total | 6.0528 GB |
| public key / secret key / context | 30.41 MB / 15.21 MB / 2.0 KB |
| fresh ciphertext | ~30.4 MB |
| keygen / key serialization / eval-key load | ~3 s / 16.5 s / 11.8 s |
| server graph build | 41-54 s |

## 4. Slot layout

One ciphertext holds `M=32768` slots = 128 blocks of `L=256` slots.

* **Token state**: model vector `x in R^64` is stored **duplicated** as `[x, x]` in
  slots `[0,128)` of its token block. This makes the cyclic BSGS linear operator
  exact: `y[i] = sum_s D_s[i] (R_{+s} x~)[i]` with `D_s[i] = W[i,(i+s) mod 64]`,
  using only positive rotations `R_{+1..+7}, R_{+8..+56}` (8 sub-rescales to keep
  every rotation on a normal ciphertext: rotating unresolved products is invalid in
  `FIXEDMANUAL`).
* **Patch embedding**: a 192-value patch occupies slots `[0,192)` of its block; a
  two-sided BSGS operator on three 64-wide chunks handles `k<=i` and `k>i`; chunk
  shifts `+64,+128`.
* **Encoder** (H=2 frames): frame f, patch p at block `33f+p` (p=0..15), CLS at
  `33f+16`; blocks `33f+17..33f+32` are zero padding. Causal attention shifts
  `0,-L,...,-16L` (CLS is last and attends to all tokens).
* **Gather**: CLS outputs at blocks 16 and 49 are rotated by `+16L` and `+48L`,
  masked, summed and rescaled into blocks 0 and 1 (1 level).
* **Replication**: `(z_0, z_1)` at blocks 0,1 are replicated to `(3b, 3b+1)` for
  `b=0..31` using shifts `-3L,-6L,-12L,-24L,-48L` (5 rotations, no level).
* **Predictor**: candidate b, token t at block `3b+t`; block `3b+2` is zero padding;
  causal shifts `0,-L`; action encoder output is placed on the same token blocks;
  additive conditioning at level 15; output read at block `3b+1` (packed) or block 1
  (single).
* Zero padding blocks stay zero in every layer because the quadratic attention
  kernel and the square activation satisfy `f(0)=0` and all bias patterns are zero on
  padding blocks; no masks are needed for the causal structure.

## 5. Quadratic attention and operator counts

`a_ij = (q_i . k_j / sqrt(d))^2` with `d=64`, `1/T` normalisation and a causal shift
window; no softmax, no exponentials, no divisions. QKV linear (1 level), QK + rescale
(1), square + rescale (1), AV + rescale (1) = 4 levels per attention; MLP (square) = 3
levels. `o_proj` is fused into `W_v` (linear after linear).

Counts for one single-candidate inference (slot simulator; FHE measured in
parentheses): `add 1563`, `add_pt 18`, `mul_pt 1420 (1424)`, `mul_ct 40`, `square 26`,
`rotate 502`, `rescale 235`, `level_burn 4`. Packed B=32: `rotate 507`, all other
counts identical (the only extra work is 5 replication rotations; the action
ciphertext carries all candidates). Per-component counts are in
`research/operator_profile.csv`.

## 6. Level budget (measured levels 14 / 3 / 28)

| stage | levels | cumulative |
|---|---|---|
| patch embed + bias | 1 | 1 |
| encoder block: attention 4 + MLP 3 | 7 | 8 |
| gather CLS (2 rotations + mask + rescale) | 1 | 9 |
| projector 64->64 | 1 | 10 |
| encoder RMSNorm (sq 1 + poly 2 + mul 1) | 4 | 14 |
| predictor input `W_z z + W_a a_emb + b_u` | 1 | 15 |
| predictor block: attention 4 + MLP 3 | 7 | 22 |
| predictor RMSNorm (masked, 5) | 5 | 27 |
| output projection | 1 | 28 |
| action encoder (parallel branch) | 3 | (3) |

`depth=28` is used exactly; measured levels are encoder 14, action 3, predictor 28.

## 7. Client / server split and recipes

`src/client/client.py` (secret key) and `src/server/server.py` (public bundle only)
run as separate OS processes and exchange ciphertexts over TCP with length-prefixed
JSON headers + binary blobs (`src/fhe/protocol.py`). The server logs timings, op
counts, levels and peak RSS; the client logs encryption/decryption/upload/download
and FHE-vs-plaintext error per job.

| recipe | server work | client upload | client download |
|---|---|---|---|
| `single` | 1x (encoder + action + predictor) | 1 x ct + 1 action ct = 60.8 MB | 1 output ct = 1.05 MB |
| `naive` (B candidates) | B x (encoder + action + predictor) | 1 x ct + B action cts = (1+B)*30.4 MB | B output cts |
| `reuse` (B candidates) | 1 x encoder + B x (action + predictor) | 1 x ct + B action cts = (1+B)*30.4 MB | B output cts |
| `packed` (B <= 32) | 1 x encoder + 1 x action + 1 x predictor | 1 x ct + 1 packed action ct = 60.8 MB | 1 output ct = 1.05 MB |

Naive and Reuse therefore differ only in server compute (Reuse shares the encrypted
context latents across all B candidates); Packed additionally collapses the B action
chunks and B output latents into single ciphertexts.

## 8. Accuracy and measured performance

* FHE vs slot simulator (trained weights, single candidate, clean run): max_abs
  1.34e-5, rel L2 1.60e-5, cos 1.000000, MSE 3.06e-11.
* Slot simulator vs PyTorch reference: max abs 3.05e-7 (single and packed B=5).
* Clean single-candidate timing (16-core cgroup, default OpenFHE threading):
  encoder 228.7 s, action 36.1 s, predictor 55.5 s, eval total 320.3 s; graph build
  41.1 s; eval-key load 11.8 s; client encrypt/decrypt 0.22/0.38/0.01 s. The default
  threading oversubscribes the container; `OMP_NUM_THREADS=8/16` gives ~1.7-2.4x
  faster primitive ops (see `results/raw/exp2` for tuned timings).
* Peak server RSS ~30 GB (keys 6.05 GB + plaintext precomputation + intermediates).

## 9. Known limitations (v0.1)

* Student (82k) is far smaller than the LeWM teacher (18M); latent prediction MSE
  0.443 vs 0.114, cosine 0.697 vs 0.937 (target space).
* Quadratic activation networks without LayerNorm are only stable for short training
  schedules (best epoch 60); longer training diverges. Weight normalisation /
  bounded activations are future work.
* No bootstrapping: depth 28 is a hard ceiling; `B<=32` per packed ciphertext and one
  context per packed inference (candidates share the context latents).
* CPU-only OpenFHE; no multi-step encrypted rollout/planning implemented.
* Semi-honest two-party only; timing/size leakage is not hidden.
