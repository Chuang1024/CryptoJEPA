# CryptoJEPA — Technical Design (v0.1 working document)

Status: working design, updated as implementation proceeds. Every number here is a
design target or a measurement recorded in `results/raw/`; measured values are
marked "(measured)".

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

Data: PushT frames, 32x32 RGB (client-side resize of 224x224), patch 8x8 -> 16
patches/frame, patch dim 192. History H = 2 frames, frameskip 5; action chunk =
5 substeps x 2 dims = 10. Latent dim d = 64. Model dim d = 64, MLP hidden 64 (one
hidden layer of the same width; ablated against 128 in plaintext), 1 attention head.
No LayerNorm/Softmax/exp/division in the FHE graph.

### 2.1 Encoder E_theta (context encoder)

1. Client preprocessing: resize frame to 32x32, normalise to [-1,1], split into 16
   patches of 8x8x3 = 192 values; patch p of frame f is placed in slot block
   `33 f + p` (256-slot block, values in slots 0..191). Pure patch rearrangement.
2. Patch embeddings: `Linear(192 -> 64)` + bias applied per token; learned positional
   embedding added; a learned CLS token is placed at block `33 f + 16`.
3. One transformer block, **causal** over the 17-token frame sequence with CLS last
   (CLS attends to all 16 patches; patch p attends to patches <= p):
   - attention: `Q = x Wq + bq`, `K = x Wk + bk`, `V = x Wv + bv`, single head,
     scores `s = Q K^T / sqrt(d)` (1/sqrt(d) folded into Wq),
     weights `a_ij = s_ij^2` (non-negative quadratic kernel, no softmax, no
     division; `f(0)=0` keeps padding blocks exactly zero),
     output `y = (1/T) sum_j a_ij V_j`, residual `x <- x + y`, where the output
     projection `Wo` and `1/T` are folded into `Wv`.
   - MLP: `Linear(64 -> 64)`, `x -> x^2`, `Linear(64 -> 64)`, residual add.
   - No LayerNorm. Ablated in plaintext (RMSNorm / 2 blocks) to quantify adaptation.
4. Readout: CLS hidden -> projector `Linear(64 -> 64)` -> latent `z in R^64`.

Frames are packed at stride 33 (17 tokens + 16 zero pad blocks); causal attention
shifts of at most 16 blocks never read the other frame or non-zero padding.

### 2.2 Target encoder E_target

EMA copy of the encoder+projector (stop-gradient), used only for training targets.
We also ablate LeWM's shared-encoder objective. Anti-collapse: SIGReg (Epps-Pulley
characteristic-function regulariser; 17 knots, 1024 projections, weight 0.09) on the
context latents.

### 2.3 Action encoder A_phi

Bias-free MLP with quadratic activation: `Linear(10 -> 32)`, `x^2`, `Linear(32 -> 64)`.
Bias-free so zero-padded action blocks stay exactly zero.

### 2.4 Predictor P_psi

Tokens t = 0,1 (H=2): `u_t = W_z z_t + W_a a_emb_t + b_u` (additive action
conditioning replacing AdaLN-zero). Two causal transformer blocks (same attention
and quadratic MLP as the encoder). Output `Linear(64 -> 64)`. Prediction for the next
latent is read at token t = 1; training supervises both t = 0 and t = 1.

### 2.5 Training objective

`L = MSE(pred, stopgrad(E_target(x_next))) + lambda * SIGReg(z_context)`,
lambda = 0.09, trained on PushT trajectories (train split), evaluated on held-out
trajectories. Baselines: state-keeping (`z_1` as predictor of `z_2`), mean latent,
and a linear state probe (latent -> 7-d PushT state).

## 3. CKKS parameters (measured)

OpenFHE 1.6.1 (`CKKS`, `FIXEDMANUAL` explicit rescaling, HEStd_128_classic).

| Parameter | Value |
|---|---|
| Ring dimension N | 65536 (2^16) |
| Slots | 32768 |
| First modulus | 60 bits |
| Scaling modulus | 40 bits |
| Multiplicative depth | 28 (max 30 at N=2^16, 128-bit; FIXEDMANUAL allows 28 rescales) |
| Security level | HEStd_128_classic |
| Rotation keys | 51 indices (union below) |
| Evaluation key size | 6.05 GB serialized (5.94 GB rotation + 0.12 GB relin) (measured) |
| Fresh ciphertext | 30.4 MB serialized (measured) |
| Key generation | ~3.0 s (51 rotation keys + relin key + keypair) (measured) |
| Eval-key serialization | ~16.5 s / load ~12.6 s (measured) |

Rotation index union (51): positive {1..7, 8,16,24,32,40,48,56, 64, 128, 4096, 12288};
negative {-1..-7, -8,-16,-24,-32,-40,-48,-56, -64, -256,-512,...,-4096, -6144, -12288}.

### Depth / level plan (FIXEDMANUAL)

Each `rescale` consumes one level. A cyclic/two-sided linear layer returns a normal
ciphertext one level deeper than its input; attention = 4 levels (QKV, QK, square,
AV); MLP = 3 levels.

| Stage | Levels | Output level |
|---|---|---|
| patch embedding (3 two-sided 64-wide chunks) | 1 | 1 |
| encoder block (attn 4 + MLP 3) | 7 | 8 |
| CLS gather (batched masks) | 1 | 9 |
| projector linear | 1 | 10 |
| action encoder (parallel, bias-free) | 3 | 3 |
| predictor input projection W_z z + W_a a_emb | 1 | 11 |
| predictor blocks (2 x 7) | 14 | 25 |
| output projection | 1 | 26 |
| **max level measured** | | **26** (encoder 10, action 3, predictor 26) |

No bootstrapping is needed at depth 26 <= 28. Measured accuracy vs the plaintext
slot simulator on a random-weight model: max abs error 4.4e-6, relative L2 5.8e-5,
cosine 1.000000 (the 0.99 requirement is easily met; the real test is with trained
weights).

## 4. Slot layout and homomorphic operators

`M = 32768` slots, `L = 256` slots per token block, 128 blocks per ciphertext.

### 4.1 Duplicated token state and cyclic linear layer

A token state `x in R^64` is stored **duplicated** as `[x, x]` in slots [0,128) of
its block. For `s = 0..63`, `(R_{+s} x~)[i] = x[(i+s) mod 64]`, so

`y[i] = sum_{s=0}^{63} D_s[i] * (R_{+s} x~)[i]`, `D_s[i] = W[i, (i+s) mod 64]`

computes `y = W x` with positive rotations only. BSGS (baby 8 / giant 8) uses
`R_{+1..+7}` and `R_{+8,+16,...,+56}` (14 rotations, 64 ct-pt products), with 8
sub-rescales (one per giant step; rotations of unrescaled ciphertexts are not
supported in FIXEDMANUAL), 1 output level. `duplicate(x) = x + R_{-64}(x)` costs
one rotation and no level.

### 4.2 Patch embedding and two-sided linear layers

Patch input has 192 values in slots [0,192) (no duplication). Patch embedding splits
the 192 dimensions into three 64-wide chunks (`R_{+0}, R_{+64}, R_{+128}`) and applies
a **two-sided** BSGS operator to each chunk: negative pass `D^-_j[i] = W[i, i-j]`
(covers k <= i) and positive pass `D^+_j[i] = W[i, i+j]` (covers k > i). Per chunk:
127 ct-pt products, 14+14 rotations, 1 level. Action-encoder layers (10->32, 32->64)
use the same two-sided operator.

### 4.3 Block-sum and quadratic attention

With a duplicated product `[p, p]` in [0,128), six doubling offsets
`1,2,4,8,16,32` make slots [0,64) of every block equal to `sum_j p_j` (the full
64-dim dot product; window length 64 = one copy). No masks, no cross-block reads.
Values in [64,128) are partial sums ("junk"); they are multiplied by `V`, which has
support [0,64), so they vanish in the AV product.

Causal attention over shifts `0, -L, -2L, ..., -(T-1)L`:
`P = Q * R_{-Delta L}(K)` (Q,K duplicated), `S = block_sum(P)` (normal), `A = S^2`,
`T = A * R_{-Delta L}(V)`, accumulate, rescale, add `b_o`, duplicate. V is burned
to the level of A before the loop. Attention depth = 4 levels.

### 4.4 Placement, padding, gather and replicate

- Encoder: patch p of frame f at block `33f+p`, CLS at `33f+16`; causal shifts
  `-kL` (k=1..16) read only same-frame tokens or zero padding blocks.
- Gather: CLS at blocks 16 and 49 -> blocks 0,1 via `R_{+16L}`, `R_{+48L}` with
  plaintext 0/1 masks (width 128), then one rescale (1 level).
- Replicate: binary tree `x <- x + R_{s}(x)` for `s = -3L,-6L,-12L,-24L,-48L`
  copies `(z_0, z_1)` from blocks 0,1 to blocks `(3b, 3b+1)`, `b=0..31`; 5 rotations,
  no level, no masks.
- Predictor: candidate b, token t at block `3b+t`; block `3b+2` is zero padding;
  causal shift `-L`. Zero bias patterns on pad blocks + `f(0)=0` keep pad blocks
  zero in every layer.
- Predictions are read at slots [0,64) of blocks `3b+1` (packed) or block 1.

### 4.5 Multi-action packing

All B candidates share the same context `(z_0, z_1)`; candidate b has its own action
tokens at blocks `(3b, 3b+1)`. At B=32 the predictor uses 96 of 128 blocks (75%
block occupancy; 18.75% of slots carry active data given the duplicated state).
Every rotation / ct-ct / ct-pt is independent of the number of active blocks, so
one packed predictor pass costs essentially the same as a single-candidate pass.

### 4.6 Three systems in the ablation

- **CryptoJEPA-Naive**: for each candidate b: Encoder + ActionEncoder + Predictor.
- **CryptoJEPA-Reuse**: Encoder once; for each candidate: ActionEncoder + Predictor.
- **CryptoJEPA-Packed**: Encoder once; ActionEncoder once (all B in one ct);
  Predictor once (all B in one ct).
Main comparison: Packed vs Reuse. Component times are logged separately.
Communication: Naive/Reuse return B ciphertexts (one predicted latent each) and
upload B action ciphertexts; Packed uploads one x ct + one action ct and returns one
output ct.

## 5. Measured performance (single candidate, random-weight model, 128 vCPU)

Recorded in `results/raw/fhe_smoke_single_fixed.json` and `micro7` run:

| Stage | Time |
|---|---|
| encoder (2 frames, 1 block) | 84.5 s |
| action encoder | 11.3 s |
| predictor (2 blocks) | 39.2 s |
| **total evaluation** | **~135 s** |
| key generation | ~3 s |
| eval-key serialization / load | ~16.5 s / ~12.6 s |
| server graph build (plaintext prep) | ~33-41 s |
| client encryption x + a | 0.44 s |
| upload / download | 60.8 MB / 3.1-4.2 MB |

(The same code measured 339 s in one run while the host was under load from a
concurrent download; timing variance on the shared host is documented and
benchmarks will report repeated runs / medians.)

## 6. Error decomposition

1. Original-model error: official LeWM (224x224, 3 history frames) vs targets.
2. Adaptation error: CryptoJEPA-Tiny plaintext vs targets; FHE-friendly plaintext
   prediction vs CryptoJEPA prediction (architecture, quadratic nonlinearities, no
   LayerNorm, EMA target, H=2).
3. CKKS error: CryptoJEPA(FHE) vs CryptoJEPA-Tiny plaintext (MSE, relative L2,
   cosine, max abs).

## 7. Experiments

1. **Correctness** (10+ real PushT test samples): original LeWM, CryptoJEPA-Tiny
   plaintext, CryptoJEPA FHE; latent metrics; prediction error vs targets; state
   probe; baselines.
2. **System performance**: keygen, eval-key size, client encryption, encrypted
   encoder/action-encoder/predictor latency, bootstrapping (none), client decryption,
   end-to-end latency, serialized upload/download bytes, peak CPU/GPU memory.
3. **Optimization ablation**: B in {1,2,4,8,16,32}, Naive/Reuse/Packed: latency,
   throughput, ciphertext counts, rotations, ct-pt/ct-ct counts, depth, comms, memory.
4. **Multi-step encrypted prediction** (optional).
