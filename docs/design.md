# CryptoJEPA — Technical Design (v0.1 working document)

Status: working design, updated as implementation proceeds. Every number here is a
design target until confirmed by a raw log in `results/raw/`.

## 1. Goal and scope

CryptoJEPA is the first end-to-end FHE inference system for a JEPA. A client holds
private observations and actions and encrypts them; a server evaluates the complete
context encoder, action encoder and latent predictor over CKKS ciphertexts and returns
an encrypted predicted latent state. The server never gets the secret key and never
decrypts. Weights are public.

v0.1 uses a **CryptoJEPA-Tiny** model trained on PushT (LeWorldModel environment).
It is a genuine JEPA (context encoder, target encoder, latent predictor, latent-space
prediction loss, SIGReg anti-collapse, action conditioning), adapted for FHE. The
full official LeWorldModel (15M ViT-tiny + 6-layer predictor) is reproduced in
plaintext (M1) but is out of scope for FHE in v0.1.

## 2. CryptoJEPA-Tiny (FHE-friendly JEPA)

Data: PushT frames, 32x32 RGB, patch 8x8 -> 16 patches/frame, patch dim 192.
History H = 2 frames, frameskip 5; action chunk = 5 substeps x 2 dims = 10.
Latent dim d = 64. Model dim d = 64, MLP hidden 128, 1 attention head.
All nonlinearities are quadratic polynomials; there are no LayerNorm/Softmax/exp/div
operations in the FHE graph.

### 2.1 Encoder E_theta (context encoder)

1. Client preprocessing: resize frame to 32x32, normalise, split into 16 patches of
   8x8x3 = 192 values. Patch p of frame f is placed in slot block `33 f + p`
   (block = 256 slots, values in slots 0..191). This is patch re-arrangement only.
2. Patch embedding: `Linear(192 -> 64)` + bias, applied per token; learned positional
   embedding added; a learned CLS token is placed at block `33 f + 16` (plaintext
   constant on the server).
3. One transformer block, **causal** over the 17-token image sequence with CLS placed
   last (CLS 0 attends to all 16 patches; patch p attends to patches <= p):
   - attention: `Q = x Wq + bq`, `K = x Wk + bk`, `V = x Wv + bv`, single head,
     scores `s = Q K^T / sqrt(d)` (folding `1/sqrt(d)` into `Wq`),
     weights `a = (s + c)^2` with `c = 1` (non-negative quadratic kernel, no softmax,
     no division; `1/T` normalisation folded into the next weight matrix),
     output `y = sum_j a_{ij} V_j`, residual `x <- x + y`.
     The output projection `Wo` is folded into `Wv` (`V' = V Wo`), so no extra
     linear map is needed after attention.
   - MLP: `Linear(64 -> 128)`, `x -> x^2`, `Linear(128 -> 64)`, residual add.
   - No LayerNorm. Training uses bounded inputs and SIGReg; we ablate RMSNorm in
     plaintext to quantify the adaptation error.
4. Readout: CLS hidden (64) -> projector `Linear(64 -> 64)` (or `64->128->64` MLP,
   ablated) -> latent `z in R^64`.

Frames are packed at stride 33 (17 tokens + 16 zero pad) so that causal attention
within a frame never reads the other frame; the padding blocks are zero.

### 2.2 Target encoder E_target

Exponential moving average (EMA) copy of the encoder (stop-gradient), used only for
training targets. We also ablate the LeWM-style shared-encoder objective.
Anti-collapse: SIGReg (Epps-Pulley characteristic-function regulariser, 17 knots,
1024 random projections, weight 0.09) applied to encoder latents.

### 2.3 Action encoder A_phi

Bias-free MLP with quadratic activation: `Linear(10 -> 32)`, `x -> x^2`,
`Linear(32 -> 64)`. Bias-free so that padded (zero) action blocks stay exactly zero.

### 2.4 Predictor P_psi

Tokens t = 0,1 (H=2): `u_t = W_z z_t + W_a a_emb_t` (FHE-friendly additive action
conditioning replacing AdaLN-zero; `W_z`, `W_a` are 64x64; bias added as a block
pattern that is zero on padding blocks). Two causal transformer blocks (same attention
and quadratic MLP as the encoder; biases are plaintext block patterns that vanish on
padding blocks). Output: `Linear(64 -> 64)` applied to all tokens; the prediction for
the next latent is read at token t = 1. Training also supervises t = 0.

### 2.5 Offline training objective

`L = MSE(pred, stopgrad(E_target(x_next))) + lambda * SIGReg(z_context)`,
lambda = 0.09. Trained on PushT expert trajectories (train split); evaluated on
held-out trajectories. Baselines: state-keeping (`z_1` as predictor of `z_2`), mean
latent, action-only. Since only 1-2 steps are predicted, the model is a next-latent
predictor; multi-step rollout is an optional extension (Experiment 4).

## 3. CKKS parameters (target)

OpenFHE 1.6.1 (`CKKS`, `FLEXIBLEAUTO`, 128-bit classic security).

| Parameter | Value |
|---|---|
| Ring dimension N | 65536 (2^16) |
| Slots | 32768 |
| First modulus | 60 bits |
| Scaling modulus | 40 bits |
| Multiplicative depth | 28 (max 30 at N=2^16, 128-bit) |
| Security level | HEStd_128_classic |
| Rotation keys | ~37 indices (feature BSGS + block shifts + replication) |

Depth budget for CryptoJEPA-Tiny (2 context frames, H=2, 1 encoder block,
2 predictor blocks, additive conditioning):

| Stage | Levels |
|---|---|
| patch embedding (BSGS 192->64) | 1 |
| encoder block (attn 4 + MLP 3) | 7 |
| CLS gather/replicate (batched masks) | 1 |
| projector linear | 1 |
| action encoder (parallel) | 3 |
| predictor input projection W_z z + W_a a_emb | 1 |
| predictor blocks (2 x 7) | 14 |
| output projection | 1 |
| **total** | **26** |

## 4. Slot layout and homomorphic operators

Let `L = 256` slots per token block, `M = N/2 = 32768` slots, 128 blocks per
ciphertext. A token vector `x in R^64` occupies slots `[0,64)` of its block; slots
`[64,256)` are zero. Any rotated copy may wrap only into zero slots or zero blocks
(see below), so no masking is required for block-sum.

### 4.1 BSGS linear layer (ciphertext x plaintext matrix)

For `y = x W^T` (`d_in <= 64`) with the diagonal method:

`y = sum_j D_j ⊙ R_{-j} x`, `D_j[i] = W[i, i-j]` for `i >= j`, `i < d_out`, else 0.

BSGS with baby `b = 0..7`, giant `g`: `j = 8g + b`:

`y = sum_g R_{-8g} [ sum_b (R_{8g} D_{8g+b}) ⊙ R_{-b} x ]`.

Rotations: `R_{-1..-7}` and `R_{-8,-16,...,-56}` (14 indices). All rotations are
executed on ciphertexts; plaintexts `R_{8g} D_{8g+b}` are pre-rotated at setup.
A variant using positive rotations `R_{+j}` with `D_j[i] = W[i, i+j]` shares indices
with the block-sum set (`R_{+1,+2,+4,+8,+16,+32,+64,+128}`); the implementation uses
whichever set minimises distinct rotation keys. For patch embedding (`d_in=192->64`),
BSGS uses baby 16 / giant 16 (or two 64-chunks).

Each linear layer costs 1 multiplicative level (all 64 ct-pt products are summed
before the automatic rescale), 64 ct-pt multiplications and 14 rotations.

### 4.2 Block-sum / broadcast (dot-product reduction)

For a ciphertext whose data is non-zero only in slots `[0,64)` of each block:

`S <- S + R_{+off}(S)` for `off = 1,2,4,8,16,32,64,128`

makes every slot of a block equal to the sum over the block (window doubling); any
wrap-around reads zero slots. 8 rotations, no depth, no masks.

### 4.3 Causal attention (single ciphertext, packed tokens)

Tokens at blocks `b` (stride 1 within a sequence, zero-padded to `2H-1` blocks for
the predictor, or 33-block frames for the encoder). For shift `Delta = 0..T-1`:

1. `P = Q ⊙ R_{+Delta*L}(K)` (block `b` gets `q_b ⊙ k_{b+Delta}`).
2. `S = block_sum(P)` (score replicated over the block).
3. `A = (S + c_base)^2`, with `c_base = 1` (plaintext constant; `S` is scaled by
   the same constant as the reference model; all constants are folded in training).
4. `Y += A ⊙ R_{+Delta*L}(V)`.

`Delta = 0..T-1` covers all causal pairs for the predictor (`T=2`, stride 3 blocks
per action: tokens at `3b` and `3b+1`, block `3b+2` is zero padding). The encoder
attention is causal with CLS last (T=17, stride 33 blocks per frame, 16 zero pad
blocks between frames).

Cost per attention: `T` iterations x (2 ct-ct mults for QK and AV, 1 ct-ct square
for A, 8 block-sum rotations, 2 block-shift rotations) + 3 linear projections
(3 levels, 3 x 14 rotations, 3 x 64 ct-pt mults). Attention depth = 4.

### 4.4 Gather / replicate (CLS tokens and multi-action packing)

- Gather: `z_ctx = mask_0 ⊙ x + mask_1 ⊙ R_{+16L} x` selects the two CLS outputs from
  blocks 0 and 17 and places them at blocks 0,1 (masks are plaintext 0/1 patterns).
  Batched masks cost one level total.
- Replicate: binary tree `x <- x + R_{-3L} x`, `R_{-6L}`, `R_{-12L}`, `R_{-24L}`,
  `R_{-48L}` replicates `(z_0, z_1)` from blocks 0,1 to blocks `(3b, 3b+1)` for
  `b = 0..31` (B=32 candidates). No masks: shifts are multiples of 3 blocks and the
  residue-2 blocks stay zero. 5 rotations, no depth.
- Action tokens: the client places B x 2 action chunks (10 dims each) at blocks
  `3b + t`; the action encoder runs on all blocks at once; outputs are zero on pad
  blocks (bias-free).

### 4.5 Multi-action packing

All B candidates share the same context `(z_0, z_1)` and the same context actions;
candidate `b` differs only in its action token(s). The predictor computes all B
candidates in one ciphertext: 96 blocks x 256 slots = 24576 of 32768 slots
(75% block occupancy, 18.75% slot utilisation). Since every rotation, ct-ct product
and ct-pt product is independent of the number of active blocks, one packed
predictor pass costs essentially the same as a single-candidate pass, giving an
approximately B-fold throughput gain over Reuse (measured, not assumed).

### 4.6 Three systems compared in the ablation

- **CryptoJEPA-Naive**: for each candidate `b`: Encoder + ActionEncoder + Predictor.
- **CryptoJEPA-Reuse**: Encoder once; for each candidate: ActionEncoder + Predictor.
- **CryptoJEPA-Packed**: Encoder once; ActionEncoder once (all B in one ciphertext);
  Predictor once (all B in one ciphertext).
The main comparison is Packed vs Reuse. Component times are logged separately so the
predictor-only packing gain is visible.

Communication: the naive/reuse variants return B ciphertexts (one predicted latent
each); the packed variant returns one ciphertext containing all B predicted latents
(plus exact serialized byte counts for upload and download).

## 5. Error decomposition

1. Original-model error: official LeWM (224x224, 3 history frames) vs targets.
2. Adaptation error: FHE-friendly plaintext model vs target latents, and FHE-friendly
   plaintext prediction vs CryptoJEPA prediction (this includes architecture changes,
   quadratic nonlinearities, no LayerNorm, EMA target, H=2).
3. CKKS error: CryptoJEPA(FHE) vs FHE-friendly plaintext model (MSE, relative L2,
   cosine similarity, max abs error).

## 6. Experiments

1. **Correctness** (10+ real PushT test samples): original JEPA, FHE-friendly JEPA
   plaintext, CryptoJEPA FHE; latent error metrics, prediction error vs targets,
   state-keeping baseline, linear state probe.
2. **System performance**: keygen, evaluation key size (serialized bytes), client
   encryption, encrypted encoder/action-encoder/predictor latency, bootstrapping
   (none expected at depth <= 28), client decryption, end-to-end latency, actual
   serialized upload/download bytes, peak CPU/GPU memory.
3. **Optimization ablation**: B in {1,2,4,8,16,32}, Naive/Reuse/Packed: latency,
   throughput, ciphertext counts, rotations, ct-pt/ct-ct counts, depth, comms, memory.
4. **Multi-step encrypted prediction** (optional; only if time permits).
