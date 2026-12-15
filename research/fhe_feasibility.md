# CryptoJEPA FHE Feasibility: Threat Model, CKKS Design, Cost Analysis and Security

**Version:** 2026-12-15 (Asia/Shanghai), final-design snapshot (~18:00 CST; clean smoke results 18:02 CST; OMP=8/16 clean smokes 18:08/18:11 CST; Exp1/Exp2/keygen results and tables 18:31 CST; Exp3 final results and tables 18:50 CST)  
**Scope:** This document analyses the FHE side of CryptoJEPA v0.1: the threat model, why the official LeWorldModel (LeWM) is not run under FHE as-is, the CKKS parameters and key material, the slot layout and homomorphic operators, the full level budget, measured accuracy and timings, the security argument, limitations and future work. The model-side analysis is in [`model_analysis.md`](model_analysis.md); the novelty boundary is in [`novelty_audit.md`](novelty_audit.md).  
**Traceability:** Every number below is taken from a repository artefact (principally `results/raw/exp1/summary.json`, `results/raw/exp3/summary.json`, `results/raw/keygen.json`, `results/tables/exp1_*`, `results/tables/exp2_*`, `results/tables/exp3_*`, `results/raw/fhe_smoke_clean_omp8.json`, `results/raw/fhe_smoke_clean_omp16.json`, `results/raw/fhe_smoke_clean.json`, `results/raw/fhe_smoke_norm.json`, `src/fhe/*`, `research/operator_profile.csv`, `runs/tiny/fhe_weights.npz`) or from the project's verified-facts snapshot. Derived quantities are marked as derived. Unmeasured items are marked **PENDING** and are not estimated.

> **Reconciliation note.** Some in-repository working notes predate the final graph (e.g., `docs/design.md` describes two predictor blocks and depth 26; comments in `src/fhe/context.py`, `src/fhe/model_fhe.py` and `src/fhe/ops.py` still mention an earlier 2-block/26-level variant or a 4-level predictor RMSNorm). The final graph is defined by `runs/tiny/fhe_weights.npz` (one `enc.block0`, one `pred.block0`), the implemented operator code, the final measured levels **14 / 3 / 28**, and the verified-facts snapshot. All numbers here follow the final graph. Four single-candidate smoke runs are reported and clearly distinguished: tuned clean OMP=8 (`results/raw/fhe_smoke_clean_omp8.json`, weights `runs/tiny/fhe_weights.npz`), additional clean OMP=16 (`results/raw/fhe_smoke_clean_omp16.json`, same weights), default-threading clean (`results/raw/fhe_smoke_clean.json`, weights `runs/h_a1_wd02/fhe_weights.npz`), and the earlier contention run (`results/raw/fhe_smoke_norm.json`, earlier weights `runs/g_lr1e4/fhe_weights.npz`).

---

## 1. Executive summary

- **Threat model.** Two-party, semi-honest: the client holds its observations/actions and the CKKS secret key; the server holds public weights and evaluation keys and evaluates the **complete context encoder, action encoder and action-conditioned predictor** on ciphertexts; the server never decrypts and never receives the secret key. Client-side preprocessing is limited to resize (224→32), per-channel standardisation, patch re-arrangement and CKKS encoding; **no patch embedding or encoder runs on the client**. The frozen LeWM target encoder is offline only and is **not** in the FHE graph.
- **CKKS parameters.** OpenFHE 1.6.1, N = 65,536, 32,768 slots, first modulus 60 bits, scaling modulus 40 bits, multiplicative depth 28, `HEStd_128_classic`, `FIXEDMANUAL` explicit rescaling, **no bootstrapping**, 51 rotation indices.
- **Materials and sizes.** Evaluation keys **6.0528 GB** (rotation 5.936 GB + multiplication 116.4 MB), public key 30.41 MB, secret key 15.21 MB, context ≈ 2 KB, fresh ciphertext ≈ 30.4 MB, output ciphertext ≈ 1.05 MB. Single-candidate upload **60.83 MB** (one context ct + one action ct), download **1.05 MB**; encryption x/a 0.15 s / 0.14 s at OMP=8 (0.14 s / 0.13 s at OMP=16; 0.22 s / 0.38 s default threading), decryption ≈ 0.006 s (≈ 0.01 s in the fact snapshot). Dedicated keygen run (`results/raw/keygen.json`, sizes unchanged): keypair 0.155 s, eval-mult key 0.285 s, 51 rotation keys 2.658 s → **3.10 s** keygen compute; serialisation **13.74 s**; server-bundle export + total wall **20.19 s**. Evaluation-key load ≈ 11.8–15.2 s; server setup (load + plaintext graph build) 31.4–54.1 s across the clean/default/contention runs.
- **Why LeWM is not run as-is.** LeWM has 18,034,478 parameters, a 12-layer ViT-tiny at 224×224 (257 tokens, 3 heads), a 6-layer AdaLN-zero predictor (16×64 heads, MLP 2048), softmax attention, LayerNorm, GELU/SiLU and gating throughout. Exact CKKS evaluation of softmax/LayerNorm/GELU is not cheap; a LeWM-scale graph would need far more multiplicative depth than 28, many more rotations/keys and far larger ciphertext/key material. No FHE evaluation of LeWM was attempted; this is a structural feasibility argument, not a measured lower bound.
- **What was made FHE-friendly.** CryptoJEPA-Tiny: 1 encoder block + 1 predictor block at d = 64, 1 head, 17-token frames, 2-frame history; causal quadratic attention `a_ij = s_ij²` (no softmax/division), square activation (no GELU/SiLU), additive action conditioning (no AdaLN-zero), and a degree-2 polynomial RMSNorm shared exactly by PyTorch and FHE. The frozen LeWM teacher only generates training targets offline.
- **Levels and accuracy.** Level budget: patch 1 + encoder block 7 + gather 1 + projector 1 + encoder RMSNorm 4 + predictor input 1 + predictor block 7 + predictor RMSNorm 5 + output 1 = **28**. Measured: encoder **14**, action **3**, predictor **28** (fits depth 28 exactly; no bootstrapping). With trained weights, FHE vs slot simulator on the final `h_a1_wd02` weights reaches max abs **1.359×10⁻⁵**, rel L2 **1.577×10⁻⁵**, cosine **1.000000**, MSE **2.97×10⁻¹¹** (tuned `OMP_NUM_THREADS=8` clean run), max abs 1.134×10⁻⁵, rel L2 1.394×10⁻⁵, cosine 1.000000, MSE 2.32×10⁻¹¹ (`OMP_NUM_THREADS=16` clean run), and max abs 1.339×10⁻⁵, rel L2 1.600×10⁻⁵, cosine 1.000000, MSE 3.06×10⁻¹¹ (default-threading clean run); the earlier `g_lr1e4` contention run reached max abs 9.016×10⁻⁶, rel L2 1.375×10⁻⁵, cosine 1.000000, MSE 1.22×10⁻¹¹. **Exp1 end-to-end (12 held-out samples, client/server split, OMP=8):** FHE vs plaintext Tiny rel L2 2.75×10⁻⁵–9.15×10⁻⁵ (mean **4.62×10⁻⁵**), MSE 9.67×10⁻¹¹–7.95×10⁻⁹ (mean **1.66×10⁻⁹**), cosine 1.000000 on all samples (min 0.9999999984), max abs ≤ **1.947×10⁻⁴**; levels and op counts are identical to the smoke (14/3/28). **Exp3 accuracy:** packed B=1…32 rel L2 2.23×10⁻⁵–3.87×10⁻⁵, cosine ≥0.999999999 (min 0.9999999992); direct Reuse B=2,4 rel L2 3.67×10⁻⁵ / 3.50×10⁻⁵; direct Naive B=2 3.99×10⁻⁵; all cosine 1.000000 (rounded). CKKS/implementation error is negligible relative to the model's adaptation error (Tiny vs target MSE 0.4433).
- **Timing status.** Designated tuned clean single-candidate run (`fhe_smoke_clean_omp8.json`, final weights, **`OMP_NUM_THREADS=8`**): encoder 134.93 s, action 20.49 s, predictor 40.89 s, evaluation **196.31 s**, wall 229.27 s. Additional clean run at **`OMP_NUM_THREADS=16`** (`fhe_smoke_clean_omp16.json`, same weights): 125.08 / 19.59 / 40.58 s, evaluation **185.25 s**, wall 217.50 s (1.73× faster than default, 1.06× faster than OMP=8, derived). Default-threading clean run (`fhe_smoke_clean.json`, final weights, **no `OMP_NUM_THREADS` set — oversubscribed 16-core container**): 228.67 / 36.10 / 55.52 s (320.30 s evaluation, wall 362.82 s; 1.63× slower than OMP=8, derived). Earlier contention run (`fhe_smoke_norm.json`, earlier weights): 237.07 / 34.58 / 56.20 s (327.85 s). **Exp1 end-to-end (12 samples, two concurrent OMP=8 servers, client/server split):** server evaluation mean **182.80 s** (range 180.40–190.02), client e2e mean **183.47 s** (range 181.05–190.68), total wall **1143.3 s**; per-sample upload/download are the measured 60,828,838 B / 1,051,099 B. **Exp2 is complete:** tables `results/tables/exp2_performance.*` and `exp2_keygen.*`; peak RSS observed via `ps` is ≈ **29.1 GB per server process** and ≈ **0.5 GB for the client**, not instrumented per request. Exp2 micro-benchmark artefact for the 138→75–85 ms / 8.2→2.9–4.5 ms threading figures is still referred to as PENDING; end-to-end gains are 1.63× (OMP=8) and 1.73× (OMP=16) on evaluation vs default (derived). These are CPU numbers; no GPU FHE was used.
- **Status of experiments.** **Exp1 DONE**, **keygen DONE**, **Exp2 DONE**, **Exp3 DONE**, **Exp4 NOT RUN** (not claimed). Artefacts: `results/raw/exp1/`, `results/raw/exp3/`, `results/raw/keygen.json`; `results/tables/exp1_*`, `exp2_*`, `exp3_*`; clean smokes `results/raw/fhe_smoke_clean*.json`. Tuned clean reference = OMP=8; OMP=16 is a further clean run.
- **Exp3 — Naive/Reuse/Packed (DONE).** One context + B candidates, client/server split, two concurrent OMP=8 servers, wall **1136.4 s**; 9 direct jobs (`results/raw/exp3/summary.json`; `results/tables/exp3_ablation.md/.csv`, `exp3_speedup.md`, `exp3_opcounts.md/.csv`). **Packed** measured directly at B = 1,2,4,8,16,32: eval **187.5, 182.8, 185.1, 182.0, 190.3, 185.1 s** (client E2E 188.2, 183.4, 185.9, 182.7, 191.0, 185.7 s) — **flat across B**; **507 rotations at every B**, and mul_pt/mul_ct/square identical to single (1,424/40/26); upload 60,828,838 B / download 1,051,099 B. Direct **Reuse** B=2 eval **246.5 s** (684 rotations), B=4 **358.1 s** (1,048); direct **Naive** B=2 **376.7 s** (1,004); these match the component model (Reuse B=2 predicted 245.4 s, B=4 365.8 s; Naive B=2 370.5 s). Derived at B=32: Naive E2E **5928.7 s** (eval 5928.0 s; 16,064 rotations; upload 1003.7 MB, download 33.6 MB); Reuse E2E **2051.1 s** (eval 2050.5 s; 6,144 rotations; same upload/download); Packed E2E **185.7 s** (eval 185.1 s; 507 rotations; 60.83 MB / 1.05 MB) → **Packed vs Naive 31.9×, Packed vs Reuse 11.0×** (E2E-based, derived; eval-based speedup table 32.0× / 11.1×). Naive/Reuse rows not directly measured are derived and labelled in the tables; all Packed rows are measured.
- **Security.** Under IND-CPA security of CKKS at 128-bit classical security, the semi-honest server's view is simulatable from public data plus leakage (ciphertext sizes, recipe/B metadata, timing/access pattern). The server sees no plaintext inputs, actions, intermediates or outputs, holds no secret key, and never decrypts. Not claimed: malicious security, verifiability, circuit privacy, output privacy from the client, model/weights privacy, training privacy, post-quantum security, multi-party/threshold security, or encrypted planning.

---

## 2. Threat model and security goals

### 2.1 Parties and trust assumptions

| Party | Holds | Computes | Trust |
|---|---|---|---|
| **Client** C | observations x, actions a, CKKS secret key sk, public key pk, context, public weights θ; optionally offline LeWM teacher | client preprocessing (resize 224→32, per-channel standardise, patchify, slot packing), CKKS encryption, decryption of the output, and (offline) teacher target construction/training | the data owner; trusted with its own data and sk; the server is the adversary |
| **Server** S | public weights θ, CKKS context, public key pk, evaluation keys (rotation + multiplication), ciphertexts Enc(x), Enc(a) | full homomorphic evaluation of context encoder, action encoder and action-conditioned predictor (patch embedding is run **on the server**, not the client); returns Enc(z_pred) | **semi-honest**: follows the protocol, may record its entire view (public data, ciphertexts, sizes, timing) and try to infer the client's private data; does not deviate, collude, or access sk |

- **Two-party only.** There is no third party, no non-colluding pair of servers, no threshold/MPC committee. Security is against a single semi-honest server that does not collude with the client.
- **Weights are public.** The model, architecture, public constants and CKKS parameters are public; CryptoJEPA does not hide the model. Model weights are not secret and are not encrypted.
- **The client's preprocessing is local and trusted.** Client-side resize/standardisation/patchify/encode is allowed because it is the client's own data and computation; the boundary is that the client does **not** run patch embedding, the encoder, the action encoder or the predictor. In the measured pipeline the server runs patch embedding + the full graph on ciphertexts.
- **Secret-key custody.** Key generation is client-side; the server bundle contains context, public key and evaluation keys only (`src/fhe/context.py: export_server_bundle` excludes `secret_key`; `src/server/server.py` loads no secret key and constructs `FHEBackend(cc, public_key=None, secret_key=None)`). Decryption happens only on the client.

### 2.2 What is encrypted, and what the server sees

**Encrypted / hidden from the server:** observation pixels (after client resize/standardise/patchify, as slot ciphertexts), actions (as slot ciphertexts), every intermediate activation and latent (`z_0, z_1`, action embeddings, attention scores/weighted sums, MLP activations, predictor states, RMSNorm statistics), and the predicted latent `z_pred`.

**Public / visible to the server:** model architecture and weights θ; CKKS context and parameters; pk and evaluation keys; the slot layout/circuit; ciphertext sizes; request metadata used by the prototype (recipe, B, sample/dataset identifiers in the evaluation harness); timing and network access pattern; the number of input/output ciphertexts.

**Not in the FHE graph:** the official LeWM target encoder, the LeWM predictor used as the "teacher predictor" baseline, the random target projection, and α = 0.9912. These are offline plaintext training/scoring tools; the server never runs them in the measured protocol.

### 2.3 Client-preprocessing boundary

Allowed client operations (as implemented in `src/fhe/inputs.py` and the client/server split):

1. resize the 224×224 source frame to 32×32 (the model's input resolution);
2. per-channel standardisation using the dataset statistics;
3. patch re-arrangement into 16 patches of 8×8×3 = 192 values (pure indexing);
4. slot packing and CKKS encryption.

The client never runs patch embedding, linear layers, attention, normalisation, the action encoder or the predictor. The CLS token, positional embedding, patch-embedding bias and all model constants are added by the server as plaintext patterns. There is no plaintext encoder shortcut in the measured pipeline.

### 2.4 Security goals and non-goals

**Goals.**
1. **Input privacy against the server:** the server learns no information about x or a beyond the leakage profile in §9.3.
2. **Intermediate-latent privacy:** no per-layer decryption; the server never sees `z`, `a_emb`, attention maps or predictor states.
3. **Output confidentiality in transit:** the predicted latent is returned encrypted; only the client can decrypt it.
4. **Key secrecy:** sk never leaves the client; the server bundle has no sk.
5. **Correctness:** the client's decrypted output matches the plaintext model's output up to CKKS approximation error, for the public weights and circuit.

**Non-goals / explicit non-claims.** Malicious-server security (a server that returns a wrong result or deviates is not detected); verifiability/integrity of the computation (no ZK proof or attestation); circuit privacy; output privacy from the client (the client owns the output); model/weights privacy (weights are public); training privacy or encrypted training; multi-party/threshold security; post-quantum security; protection against side-channel attacks on the client or the FHE library; protection against a malicious client; encrypted planning/rollout; encrypted target encoder; "FHE LeWM".

---

## 3. Why LeWM as-is is infeasible under FHE in v0.1

### 3.1 Structural cost drivers

The official LeWM reproduction (`results/raw/lewm_repro.json`, `research/operator_profile_lewm.csv`, `models/lewm_repro.py`) has **18,034,478 parameters** and the following operator structure:

- **Encoder:** ViT-tiny at 224×224, patch 14 → **257 tokens**, width 192, **12 blocks**; each block has LayerNorm → 3-head softmax attention → residual → LayerNorm → GELU MLP (768) → residual; final LayerNorm.
- **Predictor:** **6 AdaLN-zero conditional blocks**; 16 heads × 64 (inner width 1024), MLP 2048; each block has LayerNorm → causal softmax attention → residual with a gated AdaLN modulation → LayerNorm → GELU MLP → residual with gating; the AdaLN modulation maps the action embedding to 6×192 shift/scale/gate vectors via SiLU; causal softmax attention over 3 latent tokens.
- **Action encoder:** 1-d smoothing conv + 10→768→192 MLP with SiLU.
- **Projectors:** two Linear–BatchNorm–GELU–Linear MLPs (192→2048→192).

Under CKKS, each of the following is expensive or unavailable cheaply:

| LeWM component | Problem under CKKS | Consequence |
|---|---|---|
| Softmax attention | `exp`, normalisation/division, data-dependent dynamic range | Needs high-degree polynomial/rational approximations or interactive protocols; hard to bound depth and error |
| LayerNorm | mean, variance, `1/√var`, division | Needs inverse-sqrt polynomial/rational approximation or many levels per layer |
| GELU / SiLU | transcendental functions | Polynomial approximation with depth/accuracy trade-offs |
| AdaLN-zero gating | element-wise modulation/gating by action-dependent shift/scale/gate plus SiLU; multiplicative interactions | Many extra multiplications and levels, on top of attention and MLP |
| 12 encoder + 6 predictor layers | each layer costs multiple multiplicative levels | Multiplicative depth far beyond the 28-level chain (no bootstrapping in v0.1) |
| 257 tokens, 3/16 heads, 192/1024 widths | attention over 257 tokens; many heads; large widths | Many rotations and ciphertext–ciphertext products; a single block layout cannot map 257 tokens × 16 heads into 128 blocks without re-packing/extra ciphertexts |
| 18.03 M parameters, patch 14 at 224 | 16×16 patch grid; large plaintext matrices | Larger plaintext-prep, memory and operation counts; key material grows with the rotation set |
| BatchNorm in projectors | inference-time affine is fine, but training statistics/behaviour must be folded; not a fundamental blocker | Minor compared with the above |

**No FHE evaluation of LeWM was attempted**, so no latency/depth number is claimed for full LeWM. The argument is structural: LeWM's nonlinearities (softmax, LayerNorm, GELU, SiLU, gating), its depth (12 + 6 blocks) and its token/head count (257 tokens; 3 and 16 heads) are incompatible with a 28-level, 128-block, 51-rotation-key circuit without substantial approximation and layout work. Running LeWM under FHE would require at least one of: high-accuracy polynomial/rational approximations with carefully bounded ranges; hybrid HE/MPC or HE/GC for nonlinearities (as in Iron, BOLT, BLB, CipherFlow); bootstrapping or a much deeper modulus chain; significant architectural compression/distillation; and a much larger key/rotation budget. That is future work (§11), not a v0.1 claim.

### 3.2 What was made FHE-friendly (LeWM → CryptoJEPA-Tiny)

| LeWM property | CryptoJEPA-Tiny replacement | FHE effect |
|---|---|---|
| 224×224, patch 14 → 257 tokens | 32×32, patch 8 → 17 tokens/frame × 2 frames | 66 of 128 blocks; causal shifts ≤ 16 blocks; mask-free isolation |
| 12 encoder blocks, d = 192, 3 heads | 1 encoder block, d = 64, 1 head | 7 levels/block; one block in the graph |
| 6 predictor blocks, 16×64 heads, MLP 2048 | 1 predictor block, 1 head, MLP 64 | 7 levels; fits depth 28 |
| Softmax attention | Quadratic kernel `a_ij = s_ij²`, `1/T` and `W_o` folded into `W_v` | 4 levels; no exp/division; `f(0)=0` → zero padding is exact |
| LayerNorm | Degree-2 polynomial RMSNorm | 4 levels (encoder) / 5 (predictor); no mean subtraction/division/sqrt; same polynomial in PyTorch and FHE |
| GELU / SiLU | Square activation `x²` | 1 level; `f(0)=0` |
| AdaLN-zero conditioning | Additive `u_t = W_z z_t + W_a a_emb_t + b_u` | Two linear maps + add; no gating/SiLU |
| 3-frame history | 2-frame history | Fewer blocks; B ≤ 32 candidates fit alongside context |
| Shared encoder + SIGReg; 18.03 M params | Frozen official LeWM targets offline + alignment loss; 82,368 student params | Teacher not in FHE graph; fixed non-degenerate targets remove SIGReg/EMA from training; 218.95× fewer parameters (derived) |

The trade-off is explicit and reported in [`model_analysis.md`](model_analysis.md) §8: the Tiny model is far below LeWM's predictive quality (next-latent MSE 0.4433 vs teacher predictor 0.1135; cosine 0.6969 vs 0.9372). FHE feasibility was prioritised over model quality in v0.1.

---

## 4. CKKS parameters and key material

### 4.1 Parameters

OpenFHE 1.6.1 Python bindings, CKKS scheme (`src/fhe/context.py`; `results/raw/fhe_smoke_clean.json`; verified-facts snapshot):

| Parameter | Value |
|---|---|
| Scheme | CKKS (approximate arithmetic) [@cheon2017ckks] |
| Ring dimension N | 65,536 (2¹⁶) |
| Number of slots M | 32,768 (= N/2) |
| First modulus | 60 bits |
| Scaling modulus | 40 bits |
| Multiplicative depth | 28 |
| Security level | `HEStd_128_classic` (128-bit classical) |
| Scaling technique | `FIXEDMANUAL` (explicit `Rescale`, deterministic levels) |
| Bootstrapping | **None** |
| Rotation indices | 51 |
| Encoder / action / predictor measured levels | 14 / 3 / 28 |

**Rationale.**

- **N = 2¹⁶ and 60/40-bit moduli** give a 128-bit-classical parameter set and enough modulus chain for 28 multiplicative levels. The chain has 29 RNS limbs (first + 28 scaling primes); a fresh ciphertext therefore carries ≈ 29 × 2 × 65,536 × 8 bytes ≈ 30.4 MB, while a fully consumed (level-28) output ciphertext carries ≈ 2 × 65,536 × 8 bytes ≈ 1.05 MB. Both sizes are observed in the clean run (§4.2).
- **Depth 28** is exactly the total level budget of the final graph (§6). No level margin remains in the configured chain. In-repository design notes record that N = 2¹⁶ with 60/40-bit moduli permits up to 30 levels at 128-bit classical security, but the configured and measured depth is 28; the graph consumes all 28. Any deeper circuit would require re-parameterisation (if still within the security bound) or bootstrapping, with corresponding key/ciphertext growth and re-validation of 128-bit security.
- **`FIXEDMANUAL`** makes every level deterministic: operators batch plaintext/ct–ct products and call `Rescale` explicitly, so rotations are only applied to normalised ciphertexts and the level plan is known a priori. This was preferred over lazy automatic rescaling after profiling; the current engine's level plan is exact (measured 14/3/28).
- **No bootstrapping** is needed because the graph depth equals the configured depth 28; this keeps the system non-interactive and avoids bootstrap noise/cost. The cost is that the circuit is depth-limited: adding layers or a second predictor step requires a new parameter/depth strategy.

### 4.2 Sizes and recorded material

From `results/raw/fhe_smoke_clean.json` (default-threading clean run, final `h_a1_wd02` weights); sizes are determined by the CKKS parameters and levels and do not depend on thread count:

| Material | Bytes | Human-readable |
|---|---:|---:|
| Crypto context | 2,005 | ≈ 2 KB |
| Public key | 30,412,743 | 30.41 MB |
| Secret key | 15,207,406 | 15.21 MB |
| Evaluation multiplication key | 116,403,661 | 116.4 MB |
| Evaluation rotation keys (51 indices) | 5,936,376,569 | 5.936 GB |
| **Evaluation keys (total)** | **6,052,780,230** | **6.0528 GB** |
| Fresh ciphertext (encrypted x; encrypted a) | 30,414,419 each | ≈ 30.4 MB each |
| Single upload (x ct + a ct) | 60,828,838 | 60.83 MB |
| Output ciphertext (level 28) | 1,051,099 | 1.05 MB |
| Download (single output) | 1,051,099 | 1.05 MB |

Derived observations:
- Rotation keys are **98.1 %** of evaluation-key bytes (5.936 / 6.0528 GB); the multiplication key is 1.9 %. Per rotation index the average key is ≈ 116.4 MB; the multiplication key is also ≈ 116.4 MB.
- The fresh-ciphertext estimate (29 limbs × 2 polynomials × 65,536 × 8 B = 30.41 MB) matches the recorded 30,414,419 B, and the output estimate (2 polynomials at one limb × 65,536 × 8 B = 1.049 MB) matches 1,051,099 B. The byte sizes are fully explained by the modulus chain and level consumption.
- The evaluation-key set is **public** material (needed by the server) and is generated by the client from sk; sk itself is 15.21 MB and must remain client-side. The server bundle excludes sk.

### 4.3 Setup, serialisation and client costs

| Operation | OMP=8 clean (designated tuned) | OMP=16 clean (additional) | Default-threading clean | Contention run |
|---|---:|---:|---:|---:|
| Key generation (client; keypair 0.155 s + eval-mult key 0.285 s + 51 rotation keys 2.658 s) | **3.10 s** compute; 13.74 s serialisation; **20.19 s** bundle export + total wall (`results/raw/keygen.json`; keys reused by the smoke runs) | — | — | — |
| Key serialisation (context + pk + sk + eval keys) | 13.74 s (dedicated keygen run); earlier smoke metadata: 16.52 s | 16.52 s (earlier smoke metadata) | 16.52 s (earlier smoke metadata) | — |
| Evaluation-key load on server | **12.41 s** (0.29 s mult + 12.12 s rot) | 14.86 s rot + 0.29 s mult ≈ 15.15 s | 11.84 s rot + 0.28 s mult ≈ 12.12 s | 14.76 s rot + 0.29 s mult ≈ 15.04 s |
| Server setup: load + plaintext graph build (JSON `graph_build_s`; includes key load in `benchmarks/fhe_smoke.py`) | **32.06 s** | **31.38 s** | 41.12 s | 54.13 s |
| Client encryption of x / a | **0.147 s / 0.141 s** | **0.138 s / 0.131 s** | 0.220 s / 0.376 s | 0.220 s / 0.221 s |
| Client decryption of output | 0.0065 s | 0.0059 s | 0.0058 s | 0.0059 s |
| Output serialisation | 0.0008 s | 0.0007 s | 0.0007 s | 0.0007 s |
| Peak memory (process level, observed via `ps`) | **≈29.1 GB per server process; ≈0.5 GB client** (observed via `ps`; not instrumented per request) | — | — | — |

The client's one-time setup includes key generation (3.10 s compute) and serialisation (13.74 s); the server's one-time setup includes loading 6.05 GB of evaluation keys and building the plaintext operator graph. Per-request cost then consists of encryption (0.29 s at OMP=8, 0.27 s at OMP=16, 0.60 s default), upload (60.83 MB), server evaluation (**196.31 s** at OMP=8, **185.25 s** at OMP=16, 320.30 s default; all clean runs), download (1.05 MB), and decryption (≈ 0.006 s). The large key material and load time are one-time public setup costs; per-request ciphertext communication is ~61 MB, dominated by the two fresh input ciphertexts. Wall time was 229.27 s (OMP=8), 217.50 s (OMP=16), and 362.82 s (default), i.e. 1.63× / 1.73× evaluation and 1.58× / 1.67× wall-clock speedups vs default; OMP=16 is 1.06× faster than OMP=8 in evaluation (derived). The Exp2 tables are `results/tables/exp2_performance.md/.csv` and `results/tables/exp2_keygen.md/.csv`; Exp1 (`results/tables/exp1_correctness.md/.csv`) reports the 12-sample client/server split: server eval mean 182.80 s (180.40–190.02), client e2e mean 183.47 s, total wall 1143.3 s with two concurrent OMP=8 servers.

**Threading caveat (important).** The default OpenFHE thread setting oversubscribes the 16-core container used for these runs. `OMP_NUM_THREADS=8` is reported as the **designated tuned clean configuration** (196.31 s evaluation; 1.63× faster than the 320.30 s default-threading clean run); the clean `OMP_NUM_THREADS=16` run is 185.25 s (1.73× vs default, 1.06× vs OMP=8; derived). Micro-benchmarks reported by the experiment lead show `OMP_NUM_THREADS=8/16` reduces per-operation times by ≈ 1.7–2.4× (e.g., level-0 rotation 138 ms → 75–85 ms; add 8.2 ms → 2.9–4.5 ms). These are CPU numbers; no GPU FHE was used. The default-threading 320.30 s run should be labelled **oversubscribed**; the OMP=8 and OMP=16 runs are both clean, and neither is claimed to be optimal. Peak memory was observed via `ps` only (≈29.1 GB per server process, ≈0.5 GB client) and was not instrumented per request; the Exp2 keygen/memory table is `results/tables/exp2_keygen.*`.

---

## 5. Slot layout and homomorphic operators

### 5.1 Global layout, duplicated state and block map

One ciphertext has **M = 32,768 slots = 128 blocks × 256 slots** (`src/fhe/layout.py`). A d = 64 token vector `x` is stored **duplicated** as `[x, x]` in slots `[0,128)` of its 256-slot block; slots `[128,256)` are zero. Patch inputs use 192 values in slots `[0,192)` before the patch embedding. The duplication is what makes the cyclic linear operator exact and lets the same block layout serve the 192-value patch input, the 64-wide token states and the 64-wide attention block sums.

| Region / token | Placement | Notes |
|---|---|---|
| Encoder patch token (frame f, patch p) | block `33f + p`, `p = 0…15` | 192 values in `[0,192)` before patch embed; duplicated `[x,x]` after |
| Encoder CLS token (frame f) | block `33f + 16` | CLS is last; causal readout sees all 16 patches |
| Encoder frame padding | 16 zero blocks after each frame (blocks `33f+17 … 33f+32`) | isolates the two frames under causal shifts |
| Context latents `z_0, z_1` | gathered to blocks 0, 1; then replicated to `(3b, 3b+1)` for `b = 0…31` | duplicate `[z,z]` per token block |
| Action token (candidate b, token t) | block `3b + t` (`t = 0,1`), slots `[0,10)` | 10-d action chunk per token; block `3b+2` is zero padding |
| Predictor predictions | blocks `3b+1` (packed) or block 1 (single), slots `[0,64)` | read after decryption |

The causal structure is **mask-free**:
- Encoder shifts are `0, −L, …, −16L` (17 shifts). Because the frame stride is 33 (17 tokens + 16 zero blocks), a frame-0 token at block `p` that shifts past block 0 wraps to high zero blocks (blocks 112–127 are unused); a frame-1 token at block `33+p` only reads frame-1 tokens or the 16 zero pad blocks (17–32). The two frames never mix.
- Predictor shifts are `0, −L` (2 shifts). Candidate b has tokens at blocks `3b, 3b+1` and a zero pad at `3b+2`; token 1 reads only its own candidate's tokens; token 0 reads itself and a zero pad (or a zero block at the wrap boundary). Candidates never mix.
- Zero padding is preserved in every layer because `f(0) = 0` for the quadratic attention and square activation and because all bias patterns are zero on padding blocks. Hence no attention masks are needed.

At B = 32 the packed predictor uses blocks `0…95` = **96 of 128 blocks (75 % block occupancy)**; with 64 unique values in a 256-slot block, **18.75 %** of all ciphertext slots carry unique active data (75 % × 25 %). The rest is duplicated state, zero padding, or unused blocks. One ciphertext carries one 2-frame context plus up to 32 candidate action pairs; B ≤ 32 is a design limit. Larger B would require multiple ciphertexts or a different layout (not implemented).

### 5.2 Cyclic and two-sided BSGS linear layers

**Cyclic linear layer** (all 64×64 token projections, and the folded value projection). With duplicated state `x̃ = [x,x]` and rotation convention `R_s(x)[i] = x[(i+s) mod M]`:

```
y[i] = Σ_{s=0}^{63} D_s[i] · (R_{+s} x̃)[i],     D_s[i] = W[i, (i+s) mod 64],   i = 0…63.
```

Because `x̃[i+s] = x[(i+s) mod 64]` for `i ∈ [0,64)`, this computes the full matrix–vector product `y = W x` with **positive rotations only** and no wrap ambiguity. BSGS uses baby rotations `R_{+1..+7}` and giant rotations `R_{+8,+16,…,+56}` (14 rotations), 64 ciphertext–plaintext products, and 8 sub-rescales (one per giant step, needed because rotations of unrescaled ciphertexts are not valid in `FIXEDMANUAL`), returning a normal ciphertext one level deeper. A bias is added as a plaintext pattern after the linear layer. `duplicate(x) = x + R_{−64}(x)` costs one rotation and **no** level.

**Two-sided linear layer** (patch embedding 192→64 and the action encoder). For inputs wider than 64 (patch: 192 = 3×64) or with support wider than the output, the cyclic operator is not enough; a negative pass covers `k ≤ i` (`D⁻_j[i] = W[i, i−j]`) and a positive pass covers `k > i` (`D⁺_j[i] = W[i, i+j]`). The patch embedding splits 192 values into three 64-wide chunks (pre-shifted by `R_{+64c}`), each with a two-sided BSGS pass (127 ct–pt products, 14+14 rotations, 1 level). The action encoder's 10→32 and 32→64 layers use the same two-sided operator (the 32→64 layer's negative pass covers j = 0…63; its positive pass covers j = 1…31). Both passes perform their own batched rescales and return normal ciphertexts one level deeper.

The rotation set is deliberately **shared**: `+1…+7` and `+8…+56` serve both the cyclic linear layers and the attention block sums; the negative `−1…−7`, `−8…−56` set serves the two-sided passes. This is the main reason the whole graph needs only 51 rotation indices (§6.4).

### 5.3 Block-sum attention and the quadratic kernel

Let `q_i, k_j, v_j ∈ R⁶⁴` be duplicated token states and `s_ij = q_i·k_j/√d` with `d = 64` and `1/√d = 1/8` folded into `W_q`. The attention is

```
a_ij = s_ij²  (causal),      y_i = (1/T) Σ_j a_ij v_j,
```

with `1/T` (T = 17 encoder, T = 2 predictor) and the output projection `W_o` folded into `W_v` at export (`W_vf = W_o W_v / T`, `b_vf = W_o b_v / T`); `b_o` is added after the weighted sum. There is no softmax, no exponentiation and no division.

**Block sum.** With a duplicated product `[p, p]` in slots `[0,128)` of a token block, six doubling offsets `1, 2, 4, 8, 16, 32` compute `Σ_{j=0}^{63} p_j` on slots `[0,64)` of every block, with no masks and no cross-block reads: each offset stays within the 128-slot duplicated region. Slots `[64,128)` contain partial sums ("junk"), but `V` has support only on `[0,64)`, so the junk is multiplied by zero in the AV product and vanishes; the final output is read from `[0,64)`. This is why the duplicated state is used for Q and K as well as for the token values.

**Attention recipe (4 levels).**
1. `Q = W_q x + b_q`, `K = W_k x + b_k`, `V = W_vf x + b_vf` (each 1 level; Q and K duplicated, V not); `V` is burned to the level of the squared scores (`burn_to`; 2 burns per attention block, 4 total).
2. For each causal shift `Δ ∈ {0,…,16}` (encoder) or `{0,1}` (predictor): `P = rescale(Q · R_{−ΔL} K)` (1 level); `S = block_sum(P)`; `A = rescale(S²)` (1 level); `T_Δ = A · R_{−ΔL} V` (pending product); accumulate over shifts.
3. `Y = rescale(Σ_Δ T_Δ)` (1 level); add `b_o`; duplicate.
Total: QKV 1 + QK 1 + square 1 + AV 1 = **4 levels**.

The quadratic kernel is non-negative, has `f(0) = 0` (so padding contributes nothing), and is much cheaper than softmax: no `exp`, no normalisation, no dynamic-range masking. The causal shifts are implemented purely by block rotations and zero padding (§5.1), so no plaintext masks are needed in the attention itself. The cost is that attention weights are unnormalised and grow with dot-product magnitude; the polynomial RMSNorm and square activations keep scales in a workable range, but this is also a source of training instability (see [`model_analysis.md`](model_analysis.md) §6.3).

### 5.4 Polynomial RMSNorm

For a 64-d token `x`, let `r = mean_j(x_j²) = S/64` with `S = Σ_j x_j²`. The normaliser is

```
q(r) = 0.618797577 − 0.028625668·r + 0.000450330·r²
z    = x · q(r)
```

so the effective RMS scale is `√r · q(r)`, intended to approximate the exact RMSNorm scale `1/√r` (i.e., `√r q(r) ≈ 1`). The polynomial was fitted over **r ∈ [0.1, 40]** with the requirement that `q` stay positive and bounded on **[0, 80]**. With the stored coefficients:

| r | q(r) | Effective scale √r·q(r) |
|---:|---:|---:|
| 0.1 | 0.6159 | 0.195 |
| 1 | 0.5906 | 0.591 |
| 3 | 0.5370 | 0.930 |
| 10 | 0.3776 | 1.194 |
| 20 | 0.2264 | 1.013 |
| 31.8 | 0.1639 | 0.924 |
| 40 | 0.1943 | 1.229 |
| 60 | 0.5224 | 4.047 |
| 80 | 1.2109 | 10.83 |

(Derived from the stored coefficients.) `q` is positive and bounded on `[0,80]` (minimum ≈ 0.164 near r ≈ 31.8; q(80) ≈ 1.21), decreasing up to r ≈ 31.8 and increasing modestly beyond. The effective scale is close to 1 over roughly r ∈ [3, 40] (≈ 0.92–1.23), is smaller for very low-energy tokens, and stays finite even at r = 80.

**Why a wide-range fit/plateau.** A narrow fit to `1/√r` (e.g., optimised only on r ∈ [0.1, 8]) is prone to turning negative or growing large for outlier tokens with r ≫ 8; in a network of squared activations and residual adds, such a token is amplified, raises the energy of the next layer, and creates positive feedback (the divergence observed after epoch 60; see [`model_analysis.md`](model_analysis.md) §6.3). The wide-range fit accepts a less accurate approximation at small r in exchange for keeping `q > 0` and bounded across a much wider energy range, which limits the amplification of outliers. It does not eliminate the instability (the quadratic network still diverges later in training), but it keeps the architecture trainable to a useful checkpoint. The **same polynomial** is evaluated in PyTorch and in the FHE graph (no approximation gap between the reference and the encrypted model).

**FHE evaluation (4 / 5 levels).** The graph computes `p(S) = c_0 + (c_1/64) S + (c_2/4096) S²` with `S = Σ_j x_j²`; the divisions by 64 and 4096 are folded into plaintext coefficients. `S` is obtained by the six-offset block sum.
- **Encoder read-out (non-duplicated):** square (+1), `S²` (+1), linear combination and rescale (+1), `x·p` (+1) = **4 levels**. `x` is on `[0,64)`; the block sum is computed on a duplicated-square copy and only `[0,64)` is used.
- **Predictor (duplicated):** square (+1), `S²` (+1), polynomial combination (+1), **mask trick** (+1), `x·p` (+1) = **5 levels**. After the polynomial, `p` is correct on `[0,64)` but slots `[64,128)` contain partial sums; a plaintext 0/1 mask zeroes `[64,128)` and a `R_{−64}` rotation copies `p` to both halves (`p = [p_0,0] + R_{−64}[p_0,0]`), then `x·p` multiplies the duplicated state. The mask trick costs one level and is what allows the duplicated predictor state to be normalised without corrupting the second copy.

### 5.5 Gather, replicate, action encoder and packing

- **CLS gather (encoder, 1 level):** CLS outputs at blocks 16 and 49 are moved to blocks 0 and 1 by `R_{+16L} = R_{+4096}` and `R_{+48L} = R_{+12288}`, selected by plaintext 0/1 masks on slots `[0,128)` of blocks 0 and 1, summed and rescaled. This gathers `z_0, z_1` for projector + RMSNorm.
- **Projector and encoder RMSNorm:** a 64→64 cyclic linear (1 level) followed by the 4-level RMSNorm gives the context latents at level 14. They are duplicated (`R_{−64}`, no level) and, in the packed recipe, replicated to blocks `(3b, 3b+1)` by the binary tree `x ← x + R_{−3L}x`, then `R_{−6L}`, `R_{−12L}`, `R_{−24L}`, `R_{−48L}` (5 rotations, 0 levels). This copies `(z_0,z_1)` from blocks 0,1 to all 32 candidate pairs.
- **Action encoder (3 levels, parallel):** 10→32 and 32→64 two-sided linear layers with one square between them; bias-free so zero-padded action blocks stay zero. For packed recipes, all B action chunks are placed in one ciphertext at blocks `3b+t`; the action encoder processes all blocks in parallel. In Naive/Reuse, each candidate's action chunk pair is a separate ciphertext at blocks 0,1.
- **Predictor input (1 level):** `u_t = W_z z_t + W_a a_emb_t + b_u`, with cyclic linear layers for `W_z` and `W_a` (both in parallel, one rescale each), an add, and a plaintext bias pattern `b_u` on the active token blocks; then duplicate. This is the additive conditioning that replaces LeWM's AdaLN-zero gating.
- **Predictor block (7 levels):** one causal quadratic-attention block (4) + square MLP (3); then the 5-level polynomial RMSNorm; then `out_proj` (1 level). Predictions are read from slots `[0,64)` of blocks `3b+1` (packed) or block 1 (single). Block `3b+2` and all unused blocks remain zero throughout.

### 5.6 Recipes and communication accounting

Definitions (Experiment 3; `src/client/client.py`, `src/server/server.py`, `benchmarks/run_suite.py`):

| Recipe | Server computation | Upload | Download |
|---|---|---|---|
| **Naive** | B × (encoder + action encoder + predictor) | 1 x ct + B action cts | B output cts |
| **Reuse** | 1 × encoder + B × (action encoder + predictor) | 1 x ct + B action cts | B output cts |
| **Packed** | 1 × encoder + 1 × action encoder + 1 × predictor, all B candidates in one ciphertext | 1 x ct + 1 packed action ct | 1 output ct |

- In **Naive/Reuse**, each action ciphertext contains both action chunks for one candidate (blocks 0,1; slots `[0,10)` each); the client uploads one context ciphertext and B action ciphertexts. **Reuse differs from Naive only in server computation** (encoder once vs B times); the client-side upload/download is identical.
- In **Packed**, all B candidate action pairs are pre-placed at blocks `3b, 3b+1` in one ciphertext; the server runs the encoder once (replicated context), the action encoder once and the predictor once; the single output ciphertext contains all B predictions at blocks `3b+1`.
- **Accounting (from the implementation and lead confirmation; a compressed earlier note said Packed shared "1 x and 1 action" with Reuse; the implemented split is as above).** A fresh ciphertext is ≈ 30.4 MB regardless of how many slots are used. Single-candidate (B = 1) upload = 1 x ct + 1 action ct = 60.83 MB, download = 1.05 MB (measured). Derived for B candidates: Naive/Reuse upload ≈ (1+B) × 30.4 MB and download ≈ B × 1.05 MB; at B = 32 this is ≈ 1.00 GB upload and ≈ 33.6 MB download. Packed upload remains 60.83 MB and download 1.05 MB at any B ≤ 32. Exp3 validated these B > 1 figures: direct B=2 upload/download = 91,243,257 B / 2,102,198 B (Naive and Reuse), direct Reuse B=4 = 152,072,095 B / 4,204,396 B, and Packed B=1…32 = 60,828,838 B / 1,051,099 B; derived B=32 is 1,003,530,000 B / 33,635,168 B in the table (≈1003.7 MB / 33.6 MB using the exact per-ct sizes), consistent with (1+B)×30.4 MB / B×1.05 MB (`results/tables/exp3_ablation.md/.csv`).

---

## 6. Level budget, operator counts and rotation keys

### 6.1 Full level budget

Each `rescale` consumes one level; `rescale` count in the real FHE run is 235. The level plan is deterministic under `FIXEDMANUAL`:

| Stage | Levels | Cumulative output level | Notes |
|---|---:|---:|---|
| Client preprocessing + encryption | 0 | 0 | plaintext local; fresh CKKS ct |
| Patch embedding (3 two-sided 64-wide chunks) | 1 | 1 | 192→64, per patch |
| Encoder block: attention 4 + square MLP 3 | 7 | 8 | one block |
| CLS gather (2 masked rotations + sum + rescale) | 1 | 9 | blocks 16, 49 → 0, 1 |
| Encoder projector (cyclic linear) | 1 | 10 | 64→64 |
| Encoder polynomial RMSNorm (non-duplicated) | 4 | **14** | measured encoder level = 14 |
| Action encoder (parallel; 10→32→64 with square) | 3 | 3 | measured action level = 3 |
| Predictor input `W_z z + W_a a_emb + b_u` | 1 | 15 | cyclic linear ×2 + add + bias |
| Predictor block: attention 4 + square MLP 3 | 7 | 22 | one block |
| Predictor polynomial RMSNorm (duplicated, mask trick) | 5 | 27 | junk `[64,128)` masked |
| Output projection (`out_proj`) | 1 | **28** | measured predictor level = 28 |
| **Maximum level** | | **28** | configured depth 28; no bootstrapping |

Encoder path: 1 + 7 + 1 + 1 + 4 = 14. Predictor path adds 1 + 7 + 5 + 1 = 14 → 28. The action encoder is parallel and ends at level 3, so its output is added to the context latents at level 14; the predictor input projection lifts it to level 15. Level burns (the `burn_to` calls that align `V` with the squared scores in each attention block) consume 2 levels per attention block on the `V` path but are off the main path; they account for the 4 `level_burn` operations in the FHE count.

### 6.2 Operation counts: slot simulator vs real FHE (single candidate)

| Operation | Simulator (single) | Real FHE (single) | Comment |
|---|---:|---:|---|
| add | 1,563 | 1,563 | includes residual, attention accumulation, block-sum, tile adds |
| add_pt | 18 | 18 | plaintext biases/patterns |
| mul_pt | 1,420 | **1,424** | +4 in FHE are the four `burn_to` multiplies by 1 |
| mul_ct | 40 | 40 | 19 QK + 19 AV + 2 RMSNorm `x·p` (derived) |
| square | 26 | 26 | 19 attention squares + 3 MLP/action squares + 4 RMSNorm squares (derived) |
| rotate | 502 | 502 | BSGS, block sums, causal shifts, gather, duplicate |
| rescale | 0 (sim no-op) | 235 | explicit `FIXEDMANUAL` rescales |
| level_burn | 0 | 4 | V-level alignment (`burn_to`), 2 per attention block |
| encrypt / decrypt | 2 / 1 (sim) | — (server does not encrypt/decrypt) | client-side in the real split |

The 1,424 vs 1,420 `mul_pt` difference and the 4 `level_burn` operations are exactly the four `burn_to` calls; the simulator treats rescaling as a no-op, so its `rescale` count is 0. The 40 ct–ct products are few because most linear algebra is ciphertext–plaintext; the two attention blocks contribute 2 × (number of causal shifts) QK and AV products: 2 × 17 + 2 × 2 = 38, plus 2 RMSNorm `x·p` products = 40. The 26 squares are 19 attention weight squares + 3 activation/MLP squares (encoder MLP, predictor MLP, action encoder) + 4 RMSNorm squares (2 per norm). These decompositions are derived from the operator code and match the recorded counts.

### 6.3 Per-component and packing counts (slot simulator)

From `research/operator_profile.csv`; Naive/Reuse B = 32 rows are derived from measured component counts, Packed B = 32 is a simulated packed graph:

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

Packed B = 32 is **essentially one single-candidate pass**: +5 adds and +5 rotations from the replicate tree, identical mul_pt/mul_ct/square counts. Relative to the derived B = 32 scenarios, Packed reduces rotations by 91.7 % vs Reuse and 96.8 % vs Naive, mul_pt by 93.4 % / 96.9 %, and mul_ct by 79.5 % / 96.9 % (derived). Since the ciphertext is processed block-wise in SIMD, all 32 candidates ride in the same ciphertext at no additional operator count; only the replicate step is added.

### 6.4 Rotation set (51 keys) and key-size implications

`layout.all_rotation_indices()` returns **51** indices (18 positive, 33 negative; verified by calling the function):

```
positive (18): 1,2,3,4,5,6,7, 8,16,24,32,40,48,56, 64,128, 4096,12288
negative (33): -1,-2,-3,-4,-5,-6,-7, -8,-16,-24,-32,-40,-48,-56,
               -64, -256,-512,-768,-1024,-1280,-1536,-1792,-2048,-2304,
               -2560,-2816,-3072,-3328,-3584,-3840,-4096, -6144, -12288
```

| Purpose | Indices | Count |
|---|---|---:|
| Block-sum (6 offsets) | +1, +2, +4, +8, +16, +32 | 6 (subset of the next row) |
| Cyclic BSGS baby/giant | +1…+7; +8, +16, +24, +32, +40, +48, +56 | 14 |
| Two-sided patch BSGS | −1…−7; −8, −16, −24, −32, −40, −48, −56 | 14 |
| Duplicate | −64 | 1 |
| Patch chunk shifts | +64, +128 | 2 |
| Encoder causal shifts | −256, −512, …, −4096 | 16 |
| Predictor causal shift | −256 | 1 (already in encoder set) |
| Gather CLS | +4096, +12288 | 2 |
| Replicate context | −768, −1536, −3072, −6144, −12288 | 5 (−768, −1536, −3072 already in encoder set; only −6144 and −12288 are additional) |
| **Union** | | **51** |

**Key-size implications.** Each rotation key is ≈ 5,936,376,569 / 51 ≈ 116.4 MB; the 51 rotation keys alone are 5.936 GB, i.e. 98.1 % of the 6.0528 GB evaluation-key set. The multiplication key is another 116.4 MB. Adding one new rotation index costs ≈ 116 MB of public key material, and key generation/serialisation/load scale with the number of indices (keygen ≈ 3 s, serialisation 16.5 s, eval-key load ≈ 11.8 s for the full set). The design therefore shares rotation indices aggressively: the same +1…+7 / +8…+56 baby/giant set serves all cyclic linear layers and the block sums, and the negative set serves all two-sided layers. The 51-index union covers both single and packed recipes; packed adds no new rotation index beyond the union and only two indices beyond the single-graph needs (−6144, −12288, derived from `layout.py`). At B = 32, 507 rotations are executed with those 51 keys — about 9.9 rotations per key on average — and block-level SIMD amortises every rotation across up to 128 blocks.

---

## 7. Accuracy: CKKS noise vs slot arithmetic vs model adaptation

The error budget is decomposed into three parts:

1. **Original-model error:** LeWM (224×224, 3-frame history) vs target latents: next-latent MSE 0.0944, cosine 0.9482 on the 128 native-224 samples (`results/raw/lewm_repro.json`; see [`model_analysis.md`](model_analysis.md) §3).
2. **Adaptation error:** CryptoJEPA-Tiny plaintext vs the same targets: next-latent MSE 0.4433, cosine 0.6969 on 3,000 validation windows (`runs/tiny/metrics.json`). Teacher-predictor baseline: MSE 0.1135, cosine 0.9372 in the same 64-d target space. The adaptation gap dominates the error budget.
3. **CKKS/implementation error:** FHE model vs slot simulator (isolates CKKS approximation/noise) and slot simulator vs PyTorch (isolates folding/rounding/slot arithmetic).

| Comparison | Max abs | Rel L2 | Cosine | MSE | Source |
|---|---:|---:|---:|---:|---|
| FHE vs slot simulator, clean OMP=8 run, final `h_a1_wd02` weights | **1.359×10⁻⁵** | **1.577×10⁻⁵** | **1.000000** | **2.97×10⁻¹¹** | `results/raw/fhe_smoke_clean_omp8.json` |
| FHE vs slot simulator, clean OMP=16 run, final weights | 1.134×10⁻⁵ | 1.394×10⁻⁵ | 1.000000 | 2.32×10⁻¹¹ | `results/raw/fhe_smoke_clean_omp16.json` |
| FHE vs slot simulator, default-threading clean run, final weights | 1.339×10⁻⁵ | 1.600×10⁻⁵ | 1.000000 | 3.06×10⁻¹¹ | `results/raw/fhe_smoke_clean.json` |
| FHE vs slot simulator, contention run, earlier `g_lr1e4` weights | 9.016×10⁻⁶ | 1.375×10⁻⁵ | 1.000000 | 1.22×10⁻¹¹ | `results/raw/fhe_smoke_norm.json`; fact snapshot |
| **Exp1: FHE vs plaintext Tiny, 12 held-out samples (client/server split, OMP=8, 2 shards)** | 1.87×10⁻⁵–**1.947×10⁻⁴** | mean **4.62×10⁻⁵** (2.75×10⁻⁵–9.15×10⁻⁵) | **1.000000** (min 0.9999999984) | mean **1.66×10⁻⁹** (9.67×10⁻¹¹–7.95×10⁻⁹) | `results/raw/exp1/summary.json`; `results/tables/exp1_correctness.md/.csv` |
| Slot simulator vs PyTorch (single and packed B = 5) | 3.05×10⁻⁷ | — | — | — | verified-facts snapshot |
| Tiny plaintext vs targets (model quality) | 5.075 | 0.6446 | 0.6969 | 0.4433 | `runs/tiny/metrics.json` |

The CKKS/implementation error in the smoke runs is ≈ 10⁻⁵ in absolute terms (relative L2 ≈ 1.4–1.6×10⁻⁵) and MSE ≈ 10⁻¹¹, about ten orders of magnitude below the model's prediction MSE (0.4433). In other words, the encrypted evaluation is numerically indistinguishable from the plaintext FHE-friendly model; the accuracy loss relative to LeWM is architectural/adaptation error, not CKKS noise. The simulator-vs-PyTorch max abs of 3.05×10⁻⁷ is at float32-rounding scale and confirms the folding/slot implementation. The four FHE-vs-simulator rows differ because they use different threading/load (`OMP=8/16`, default, contention) and, for the last row, a different earlier checkpoint (`g_lr1e4`); the three final-weight clean rows agree to ~1.1–1.4×10⁻⁵, and all confirm ~10⁻⁵ accuracy.

**Exp1 — full end-to-end correctness (DONE).** The 12-sample client/server split (`results/raw/exp1/`, two shards, OMP=8, final weights) compares the decrypted FHE output with the plaintext Tiny predictions for held-out real samples: rel L2 2.75×10⁻⁵–9.15×10⁻⁵ (mean **4.62×10⁻⁵**), MSE 9.67×10⁻¹¹–7.95×10⁻⁹ (mean **1.66×10⁻⁹**), cosine 1.000000 on all 12 (min 0.9999999984), and max abs 1.87×10⁻⁵–**1.947×10⁻⁴** (worst sample 2). This is slightly larger than the in-process smoke FHE-vs-slot-simulator error because it compares against the PyTorch plaintext predictions on real held-out samples and includes the full client/server path (encryption/deserialisation/decryption); it remains far below the model's adaptation error. Per-sample details are in `results/tables/exp1_correctness.md/.csv` and `exp1_summary.json`.

**Exp3 — ablation accuracy (DONE).** Across the 9 direct ablation jobs: Packed B=1…32 rel L2 **2.23×10⁻⁵–3.87×10⁻⁵**, cosine 0.9999999992–0.9999999998 (reported as 1.000000); direct Reuse B=2,4 rel L2 3.67×10⁻⁵ / 3.50×10⁻⁵; direct Naive B=2 rel L2 3.99×10⁻⁵; all cosine 1.000000 (rounded). The accuracy is therefore stable across B and recipes, and remains at the ~10⁻⁵ level of the smoke/Exp1 errors (`results/tables/exp3_ablation.md/.csv`).

---

## 8. Performance status

### 8.1 Measured single-candidate runs (CPU)

All runs are single-candidate (B = 1), reuse client keys, and evaluate the same 1-encoder/1-predictor graph. Host: 128 vCPU / 16-core container, CPU OpenFHE (no GPU FHE). **Tuned clean** = `OMP_NUM_THREADS=8`; **default-threading clean** = no `OMP_NUM_THREADS` set (OpenFHE default oversubscribes the container); **contention** = earlier weights/load.

| Quantity | OMP=8 clean (designated tuned) | OMP=16 clean (additional) | Default-threading clean | Contention run |
|---|---:|---:|---:|---:|
| Weights | `runs/tiny/fhe_weights.npz` (final; copy of `h_a1_wd02`) | `runs/tiny/fhe_weights.npz` (final) | `runs/h_a1_wd02/fhe_weights.npz` (final) | `runs/g_lr1e4/fhe_weights.npz` (earlier) |
| Encoder | **134.93 s** | 125.08 s | 228.67 s | 237.07 s |
| Action encoder | **20.49 s** | 19.59 s | 36.10 s | 34.58 s |
| Predictor | **40.89 s** | 40.58 s | 55.52 s | 56.20 s |
| **Evaluation total** | **196.31 s** | **185.25 s** | **320.30 s** | **327.85 s** |
| Wall time (incl. setup) | **229.27 s** | **217.50 s** | 362.82 s | 383.21 s |
| Levels (enc / act / pred) | 14 / 3 / 28 | 14 / 3 / 28 | 14 / 3 / 28 | 14 / 3 / 28 |
| Eval-key load | 12.41 s | 14.86 s rot + 0.29 s mult ≈ 15.15 s | 11.84 s rot + 0.28 s mult ≈ 12.12 s | 14.76 s rot + 0.29 s mult ≈ 15.04 s |
| Graph build (JSON field; includes load) | 32.06 s | 31.38 s | 41.12 s | 54.13 s |
| Encrypt x / a | 0.147 s / 0.141 s | 0.138 s / 0.131 s | 0.220 s / 0.376 s | 0.220 s / 0.221 s |
| Upload / download | 60,828,838 B / 1,051,099 B | 60,828,838 B / 1,051,099 B | 60,828,838 B / 1,051,099 B | 60,828,838 B / 1,051,099 B |
| Decrypt | 0.0065 s | 0.0059 s | 0.0058 s | 0.0059 s |
| FHE-vs-sim max abs / rel L2 | **1.359×10⁻⁵ / 1.577×10⁻⁵** | 1.134×10⁻⁵ / 1.394×10⁻⁵ | 1.339×10⁻⁵ / 1.600×10⁻⁵ | 9.016×10⁻⁶ / 1.375×10⁻⁵ |
| FHE-vs-sim MSE / cosine | **2.97×10⁻¹¹ / 1.000000** | 2.32×10⁻¹¹ / 1.000000 | 3.06×10⁻¹¹ / 1.000000 | 1.22×10⁻¹¹ / 1.000000 |

The OMP=8 clean run is **1.63× faster** in evaluation and **1.58× faster** in wall time than the default-threading clean run; the OMP=16 clean run is **1.73× / 1.67×** faster than default and 1.06× / 1.05× faster than OMP=8 (derived: 320.30/196.31, 362.82/229.27; 320.30/185.25, 362.82/217.50; 196.31/185.25, 229.27/217.50). **OMP=8 is reported as the designated tuned clean configuration per the experiment lead; the default-threading 320.30 s run is labelled oversubscribed; the OMP=16 run is an additional clean measurement.** Exp2 is complete: tables `results/tables/exp2_performance.md/.csv` and `exp2_keygen.md/.csv`; peak memory was observed via `ps` (≈29.1 GB per server process, ≈0.5 GB client) and is not instrumented per request.

Per-operation timings from `fhe_ops.times_s` in the OMP=8 and default-threading clean runs (sums 196.02 s ≈ 196.31 s and 319.98 s ≈ 320.30 s, respectively; counts are identical):

| Operation | Count | OMP=8 time | OMP=8 share | Default time | Default share |
|---|---:|---:|---:|---:|---:|
| add | 1,563 | 74.17 s | 37.8 % | 122.34 s | 38.2 % |
| mul_pt | 1,424 | 67.02 s | 34.2 % | 113.20 s | 35.4 % |
| rotate | 502 | 36.86 s | 18.8 % | 52.64 s | 16.5 % |
| rescale | 235 | 12.65 s | 6.5 % | 23.46 s | 7.3 % |
| mul_ct | 40 | 3.00 s | 1.5 % | 4.64 s | 1.4 % |
| square | 26 | 1.64 s | 0.8 % | 2.32 s | 0.7 % |
| add_pt | 18 | 0.69 s | 0.4 % | 1.39 s | 0.4 % |

At OMP=16 the per-op times are add 74.83 s (40.5 %), mul_pt 65.99 s (35.7 %), rotate 27.91 s (15.1 %), rescale 11.94 s (6.5 %), mul_ct 2.41 s (1.3 %), square 1.21 s (0.7 %), add_pt 0.69 s (0.4 %); adds + ct–pt products are 76.2 % (derived). The cost mix is stable across threading: the **many additions** (1,563) and ciphertext–plaintext products (1,424) account for 72.0 % (OMP=8), 76.2 % (OMP=16) and 73.6 % (default) of evaluation time, while only 40 ciphertext–ciphertext products account for 1.3–1.5 %. Rotations are 15.1–18.8 % of time and dominate key material. This suggests that level-aware batching/reduction of add chains and plaintext products, as well as thread tuning, matter at least as much as reducing ct–ct products; the operator count and timing profile should be read together. Thread tuning reduces individual op times by roughly 1.4–2.0× (derived from the tables), giving 1.63× (OMP=8) and 1.73× (OMP=16) end-to-end evaluation speedups.

### 8.2 Setup and communication

- **One-time server setup:** load 6.0528 GB evaluation keys (12.41 s at OMP=8; 15.15 s at OMP=16; ≈ 12.12 s default; ≈ 15.04 s contention) + build plaintext graph (JSON `graph_build_s`: 32.06 s at OMP=8; 31.38 s at OMP=16; 41.12 s default; 54.13 s contention; the JSON field includes the key load in `benchmarks/fhe_smoke.py`) — a one-time per-server cost that can be cached across requests. Dedicated client keygen (`results/raw/keygen.json`): 3.10 s compute + 13.74 s serialisation + bundle export = **20.19 s** total wall; sizes unchanged (`results/tables/exp2_keygen.md`).
- **Per request (single):** at OMP=8, client encrypts x and a (0.15 s + 0.14 s = 0.29 s), uploads 60.83 MB, waits for server evaluation (**196.31 s**), downloads 1.05 MB, decrypts (0.0065 s); wall 229.27 s. At OMP=16: 0.14 s + 0.13 s, 185.25 s evaluation, wall 217.50 s. At default threading: 0.22 s + 0.38 s, 320.30 s evaluation, wall 362.82 s. **Peak RSS observed via `ps`:** ≈29.1 GB per server process and ≈0.5 GB for the client (not instrumented per request). **Exp1 (12 held-out samples, client/server split, 2 shards, OMP=8):** server evaluation mean **182.80 s** (180.40–190.02), client e2e mean **183.47 s** (181.05–190.68), total wall **1143.3 s**; per-sample upload/download are the measured 60,828,838 B / 1,051,099 B.
- **Exp3 — Packed (DONE):** one context + B candidates, client/server split, two concurrent OMP=8 servers, total wall **1136.4 s**; 9 direct jobs (`results/raw/exp3/summary.json`). Packed measured directly at B = 1,2,4,8,16,32: evaluation **187.5, 182.8, 185.1, 182.0, 190.3, 185.1 s** (client E2E 188.2, 183.4, 185.9, 182.7, 191.0, 185.7 s) — **flat across B**. Rotations are **507 at every B**; mul_pt/mul_ct/square are identical to the single-candidate run (1,424/40/26; add 1,568); upload remains **60,828,838 B** and download **1,051,099 B**. This confirms the design claim: the same encrypted evaluation scores 32 candidate actions for roughly the cost of one candidate, without increasing key size or ciphertext sizes.
- **Exp3 — Reuse/Naive (DONE):** direct **Reuse** B=2 evaluation **246.5 s** (684 rotations), B=4 **358.1 s** (1,048); direct **Naive** B=2 **376.7 s** (1,004); upload/download for B=2 are 91,243,257 B / 2,102,198 B and for Reuse B=4 152,072,095 B / 4,204,396 B. These match the component model (derived from the OMP=16 clean run): Reuse(B=2) ≈ 125.08 + 2×(19.59+40.58) = 245.4 s, Reuse(B=4) = 365.8 s, Naive(B=2) = 2×185.25 = 370.5 s. **Derived at B=32:** Naive E2E **5928.7 s** (eval 5928.0 s; 16,064 rotations; upload **1003.7 MB**, download **33.6 MB**); Reuse E2E **2051.1 s** (eval 2050.5 s; 6,144 rotations; same upload/download); Packed B=32 E2E **185.7 s** (eval 185.1 s; 507 rotations; 60.83 MB / 1.05 MB). **Packed vs Naive = 31.9×, Packed vs Reuse = 11.0×** (E2E-based, derived; the eval-based speedup table gives 32.0× / 11.1×). Naive/Reuse rows not directly measured are derived and labelled in `results/tables/exp3_ablation.md/.csv`; all Packed rows are measured.
- **LeWM plaintext reference:** 4.86 ms/sample first run; 9.75 ms/sample in `results/raw/lewm_repro.json` (later run under load/profiling; 5.2–9.7 ms range). CryptoJEPA is not a latency claim; the gap reflects CPU CKKS vs GPU plaintext and the feasibility-first scope.

### 8.3 Experiment status

| Experiment | Scope | Status / location |
|---|---|---|
| Single-candidate FHE smoke, tuned clean (OMP=8, final weights) | Tuned clean timing, accuracy vs simulator, levels | **Done** — `results/raw/fhe_smoke_clean_omp8.json` |
| Single-candidate FHE smoke, default threading (final weights) | Oversubscribed clean run, accuracy vs simulator, per-op times | **Done** — `results/raw/fhe_smoke_clean.json` |
| Single-candidate FHE smoke, OMP=16 clean (final weights) | Additional clean run, accuracy vs simulator, per-op times | **Done** — `results/raw/fhe_smoke_clean_omp16.json` |
| Single-candidate FHE smoke, earlier weights | Contention run, accuracy vs simulator | **Done** — `results/raw/fhe_smoke_norm.json` |
| **Exp1 — correctness** | 12 held-out samples, client/server split over TCP (2 shards, OMP=8), single candidate, FHE vs plaintext Tiny; 16 held-out samples are exported in `runs/tiny/fhe_eval_samples.npz` | **Done** — `results/raw/exp1/`; `results/tables/exp1_correctness.md/.csv`, `exp1_summary.json` |
| **Keygen — key material** | Keypair + eval-mult key + 51 rotation keys, serialisation, server-bundle export, sizes | **Done** — `results/raw/keygen.json`; `results/tables/exp2_keygen.md/.csv` |
| **Exp2 — performance** | Clean single-candidate runs (default threading, OMP=8, OMP=16), keygen, memory, comms; tuned clean reference = OMP=8; OMP=16 is a further clean run | **Done** — `results/tables/exp2_performance.md/.csv`, `exp2_keygen.md/.csv`; raw `results/raw/fhe_smoke_clean*.json`, `keygen.json` |
| **Exp3 — ablation** | One context + B candidates, client/server split (2 shards, OMP=8), total wall 1136.4 s; B ∈ {1,2,4,8,16,32} × {Naive, Reuse, Packed}; direct Packed at every B, direct Reuse B=2,4, direct Naive B=2; larger Naive/Reuse derived from measured components with linearity checks | **Done** — `results/raw/exp3/`; `results/tables/exp3_ablation.md/.csv`, `exp3_speedup.md`, `exp3_opcounts.md/.csv` |
| Exp4 — multi-step | Optional encrypted rollout/planning | **Not run**; not claimed |

`scripts/make_tables.py` is the canonical generator for the experiment tables (`results/tables/*.csv`, `*.md`); it reads `results/raw/exp1/summary.json`, `results/raw/exp3/summary.json`, `results/raw/keygen.json`, the clean smoke JSONs, `results/raw/lewm_repro.json` and `runs/tiny/metrics.json`. All Exp1, Exp2, keygen and Exp3 tables are generated (`results/tables/`).

---

## 9. Security analysis

### 9.1 Server view and simulation argument

Let `θ` be the public weights and layout, `pp` the public CKKS parameters, `pk` the public key, `evk` the evaluation keys, and `x`, `a` the client inputs. The protocol is:

1. Client locally computes `x̃ = encode(preprocess(x))`, `ã = encode(preprocess(a))`, encrypts `ct_x = Enc_pk(x̃)`, `ct_a = Enc_pk(ã)`, and sends `(ct_x, ct_a)` (plus recipe/B metadata).
2. Server computes `ct_z = Eval(E_θ, ct_x)`, `ct_aemb = Eval(A_θ, ct_a)`, `ct_y = Eval(P_θ, ct_z, ct_aemb)` and returns `ct_y`.
3. Client decrypts `ct_y` with sk and reads the predicted latent(s).

The server's view is `View_S = (θ, pp, pk, evk, ct_x, ct_a, metadata, timing, ct_y)` plus its own coins (evaluation in OpenFHE is deterministic given public inputs and ciphertexts, apart from noise; no server randomness). **Claim:** under IND-CPA security of CKKS at 128-bit classical security, and for a semi-honest server that follows the protocol, `View_S` reveals no information about `x`, `a`, intermediate states, or the plaintext output beyond the leakage profile in §9.3.

**Argument sketch.** Replacing `ct_x, ct_a` by encryptions of arbitrary fixed plaintexts of the same shapes yields a view that is computationally indistinguishable under IND-CPA, even given `pk` and `evk` (the standard public-key HE setting: evaluation keys are public and do not enable decryption). The server's evaluation is a deterministic public function of `θ` and the ciphertexts; a simulator given only `θ`, `pp`, the circuit, and the leakage can sample encryptions of fixed vectors of the right shapes and run the same deterministic evaluation to produce a view indistinguishable from the real one. The output ciphertext is a valid encryption of the model output; only the client can decrypt it. Because the server holds no sk and never calls Decrypt, no plaintext intermediate is ever available to it.

This is a standard semi-honest simulation argument; it is not a formal game-based proof in a mechanised tool, and it relies on the standard RLWE/IND-CPA assumption for CKKS at the chosen parameters. The parameters are set by OpenFHE with `HEStd_128_classic`; N = 65,536, first modulus 60 bits, scaling modulus 40 bits, depth 28 — the same parameter family used in prior CKKS transformer work. Security is **128-bit classical**, not post-quantum.

### 9.2 Ciphertext indistinguishability, keys and circuit properties

- **IND-CPA:** CKKS ciphertexts are semantically secure under RLWE; fresh encryptions in the client (`src/client/client.py` encrypts each job's inputs afresh) produce different ciphertexts for the same plaintext, so the server cannot link equal inputs by ciphertext equality.
- **No secret key on the server:** the server bundle (`context`, `public_key`, `eval_mult_key`, `eval_rot_key`, `meta`) contains no `secret_key`; `src/server/server.py` loads no sk and instantiates `FHEBackend(..., public_key=None, secret_key=None)`. Decryption code exists only on the client side.
- **No per-layer decryption:** intermediates remain encrypted throughout; the only message returned is the final ciphertext (one ct for Packed/single, B cts for Naive/Reuse).
- **Fixed-shape circuits:** the single and packed graphs are fixed-shape; there are no data-dependent branches, loops, or decryptions. The packed graph is built with `B_max = 32` and evaluates all 96 active blocks regardless of the requested B ≤ 32; per-op counts are identical for all B ≤ 32 (the client extracts the first B predictions). Naive/Reuse execute a fixed number of operations determined by B.
- **No plaintext encoder:** the client performs only resize/standardise/patchify/slot-pack/encrypt; patch embedding and all model layers run on the server over ciphertexts. The target encoder is offline and not part of the inference service.
- **Padding and masks:** zero-padding blocks are preserved exactly because `f(0)=0` and bias patterns are zero there; the only plaintext masks are public constants (gather masks, RMSNorm junk mask), not data-dependent.
- **Key custody:** sk is 15.21 MB and remains client-side; pk/evk are public. Eval keys are derived from sk but are public by design and do not enable decryption under RLWE.

### 9.3 Leakage profile

| Leakage | What the server learns | Mitigation / assessment |
|---|---|---|
| Ciphertext sizes | Fresh inputs ≈ 30.4 MB each; output ≈ 1.05 MB; number of input/output cts reveals whether recipe is Packed (1 action ct, 1 output ct) vs Naive/Reuse (B action cts, B output cts) | Sizes are fixed by CKKS parameters/levels and reveal no plaintext values; recipe/B are functional parameters of multi-action scoring. Packed hides candidate count in the computation (fixed shape) though the current header still transmits B; a deployment can omit B from the header and have the client extract the first B blocks. |
| Timing | Coarse computation size (recipe, B for Naive/Reuse), key-load/graph-build time, operational load | Operations are fixed-shape and data-independent; CKKS op time does not depend on plaintext values at fixed level/params. Packed graph shape and op counts are independent of B ≤ 32, and Exp3 measured flat packed evaluation (182.0–190.3 s at B=1…32). Timing reveals request volume and B/recipe, not inputs. No masking/padding of timing is implemented; this is acceptable under the stated semi-honest model but is a residual side-channel if B/recipe is sensitive. |
| Access pattern | Number of requests, intervals, repeated requests, header fields (`recipe`, `B`, `sample`, `dataset` in the evaluation harness) | Fresh encryption per request prevents ciphertext-equality linkage; the prototype's `sample`/`dataset` fields are evaluation-harness metadata and should be removed or randomised in deployment. Persistent request patterns can link sessions. |
| Public model/data | Architecture, weights, CKKS parameters, dataset statistics, layout | Public by design; no model-privacy claim. The server knows the model is a PushT JEPA. |
| Output ciphertext | Encrypted prediction(s) | Server cannot decrypt; output size and count leak only B/recipe (and output ct count). |
| Repeated queries | If the client reused the same ciphertext, the server could link them; the prototype encrypts freshly per job | Client should continue using fresh encryption (or explicitly accept linkage). |

No plaintext input, action, intermediate activation or predicted latent is exposed to the server. The server also does not see the LeWM teacher or target latents in the inference protocol.

### 9.4 What is not provided

- **Malicious security / verifiability:** a semi-honest server is assumed; a malicious server could return a wrong ciphertext, skip computation, or mount selective-failure attacks. There is no ZK proof, MAC, attestation or redundancy to detect this. Ciphertext integrity/verification is future work.
- **Circuit privacy:** not claimed; the server knows the circuit and evaluates it. (Circuit privacy is about hiding the circuit from the client in other settings; here the weights/circuit are public, and the server is the evaluator.)
- **Output privacy from the client:** the client owns the output; no attempt is made to hide the prediction from the client.
- **Model/weights privacy:** weights are public; no encrypted-weights or model-extraction protection.
- **Training privacy / encrypted training:** none. Training and the LeWM teacher run in plaintext offline; only inference is encrypted. The target encoder is not encrypted.
- **Multi-party/threshold security:** two-party only; no non-collusion assumption beyond the single server; no protection if the client's sk is compromised or if the server colludes with a third party.
- **Post-quantum security:** 128-bit classical only.
- **Side-channel protection:** implementation-level side channels (timing/cache/power/faults) and library correctness are out of scope; no constant-time or masked implementation is claimed.
- **Encrypted planning/rollout:** not implemented; the packed multi-action evaluation scores B candidate next actions but does not plan over multiple steps (see §11).

### 9.5 Correctness and parameter caveats

- **Approximate CKKS:** decrypted values are approximate; the measured FHE-vs-simulator error is ≈ 10⁻⁵ relative L2. The scheme is IND-CPA secure, but outputs are not exact; applications must tolerate approximation.
- **Levelled, not bootstrapped:** the graph consumes all 28 levels; there is no bootstrapping. Changing the architecture (more layers/heads/steps) requires re-parameterisation and re-validation of depth, noise and 128-bit security. `FIXEDMANUAL` makes the level plan explicit; the measured 28 equals the configured depth, so no level slack is available.
- **Key management:** sk (15.21 MB) must be protected client-side; eval keys (6.05 GB) are public and can be distributed/stored by the server; key generation and serialisation are one-time client costs. Leakage of sk would break confidentiality; leakage of eval keys does not (RLWE).
- **Security level:** `HEStd_128_classic` enforced by OpenFHE at the stated parameters; the claim is 128-bit classical, not higher, and not post-quantum. Any future parameter change must preserve this and be stated with the exact ring dimension/moduli/depth.

---

## 10. Limitations

1. **Model scale:** only CryptoJEPA-Tiny (82,368 params, 32×32, 1 encoder + 1 predictor block) is evaluated under FHE. LeWM-scale FHE is not implemented; LeWM is a plaintext reference and offline teacher only.
2. **Client preprocessing:** the client resizes 224→32, standardises, patchifies and packs; this is allowed by the threat model, but it means the server does not receive raw 224×224 frames and the client sees its own data (trivially). No model computation happens on the client.
3. **Packing limit B ≤ 32:** one ciphertext holds one 2-frame context and up to 32 action candidates (96/128 blocks; 18.75 % of slots carry unique active data). Larger B requires multiple ciphertexts or a different layout; not implemented.
4. **Two-party only:** one semi-honest server; no multi-server/threshold/malicious security; no collusion resistance.
5. **Leakage:** sizes, timing and access pattern (recipe, B, request pattern) are visible; the prototype header includes evaluation sample identifiers; no timing padding. Fresh encryption per request is used to avoid ciphertext-equality linkage.
6. **No bootstrapping / depth-limited:** depth 28 exactly; the circuit cannot be deepened without re-parameterisation or bootstrapping; no level slack.
7. **Untrusted-server-only model:** protection is against the server; the client is trusted with sk and its own data; no model privacy (weights public), no verifiability, no output privacy from the client.
8. **Performance:** 196.31 s evaluation at `OMP_NUM_THREADS=8` (designated tuned clean; wall 229.27 s), 185.25 s at `OMP_NUM_THREADS=16` (further clean run; wall 217.50 s), and 320.30 s at default threading (oversubscribed; wall 362.82 s) for a single candidate. Exp1 (12 samples, client/server split, two concurrent OMP=8 servers): server evaluation mean 182.80 s (180.40–190.02), client e2e mean 183.47 s, total wall 1143.3 s. Exp3 (one context + B candidates, two concurrent OMP=8 servers, wall 1136.4 s): Packed evaluation is flat at 182.0–190.3 s across B=1…32 (E2E 182.7–191.0 s); derived B=32 E2E is 5928.7 s (Naive) and 2051.1 s (Reuse) vs 185.7 s (Packed) → 31.9× / 11.0× (derived; eval-based 32.0× / 11.1×). Peak memory was observed via `ps` only (≈29.1 GB per server process, ≈0.5 GB client), not instrumented per request. Eval keys 6.05 GB; fresh ct 30.4 MB; key load ≈ 12–15 s; graph build 31–54 s; keygen 3.10 s compute / 13.74 s serialisation / 20.19 s total wall; CPU only (no GPU FHE). Startup/key-load and per-request latency remain far from interactive.
9. **Experiment completeness:** **Exp1**, **Exp2/keygen** and **Exp3** are DONE; **Exp4** (multi-step) is not run. Current accuracy evidence: Exp1 full client/server split (FHE vs plaintext rel L2 mean 4.62×10⁻⁵, MSE mean 1.66×10⁻⁹, cosine 1.000000), Exp3 (packed rel L2 2.23×10⁻⁵–3.87×10⁻⁵, cosine ≥0.999999999; Reuse B=2/4 3.67×10⁻⁵/3.50×10⁻⁵; Naive B=2 3.99×10⁻⁵), the clean single-candidate smokes, and the slot-simulator validation.
10. **Model accuracy/stability:** Tiny is far below the LeWM teacher (MSE 0.4433 vs 0.1135); training is only stable up to the selected epoch 60 and diverges later; reported metrics are validation metrics selected on the same split. This is a feasibility model, not a state-of-the-art world model.
11. **No multi-step rollout or planning:** predictions are one step; some experiments score B = 32 perturbed next-action candidates (multi-action scoring), which is not planning. There is no encrypted rollout, goal scoring or closed-loop control.
12. **Target encoder / teacher:** the frozen LeWM encoder is offline; no encrypted target encoder, no encrypted training, no end-to-end training under FHE.
13. **Data:** regenerated PushT (600 episodes), not the official HDF5 release; 32×32 frames; limited validation set; single training seed.

---

## 11. Future work

- **LeWM-scale FHE.** A principled path: (i) polynomial/rational approximations or hybrid HE/MPC/GC for softmax, LayerNorm, GELU and SiLU; (ii) architectural compression/distillation of LeWM into FHE-friendly JEPAs with more blocks/depth than Tiny; (iii) larger ring dimensions and deeper modulus chains (subject to 128-bit security) or bootstrapping to afford 12-layer encoders and 6-layer predictors; (iv) token/patch compression and multi-ciphertext packing for 257-token attention; (v) GPU FHE (e.g., FIDESlib) or optimised CPU threading/vectorisation. Each step needs a fresh depth/noise/security analysis and end-to-end correctness experiments.
- **Bootstrapping.** Adding CKKS bootstrapping would remove the exact 28-level ceiling and enable deeper circuits and multi-step rollout, at the cost of bootstrap noise, runtime and implementation complexity; security and parameters must be re-validated.
- **Multi-step encrypted rollout/planning.** Two-step rollout needs either client-mediated decrypt/re-encrypt between steps (interactive; the client already sees its own latents, but the server cannot plan without the client), a deeper circuit (each predictor step adds ≥ 7 levels + norm; two steps exceed 28 unless levels are reduced or bootstrapping is used), or a different architecture. The current multi-action packing scores B candidate next actions in one step; encrypted planning/goal scoring is future work and is not claimed.
- **Packing and communication.** Support B > 32 (multiple ciphertexts or a redesigned layout), hide B from the header (fixed `B_max` extraction), pack multiple contexts or independent queries, and reduce upload size (e.g., compress/seed ciphertexts; avoid sending unused slots? CKKS ciphertexts are dense). Exp3 has now measured Packed directly at every B=1…32, Reuse at B=2,4 and Naive at B=2, and derived larger Naive/Reuse rows from the component model (labelled); direct measurements at larger B and B>32 remain future work.
- **Key-material and performance engineering.** Rotation-key compression/on-the-fly key generation, further thread tuning/parallelism (`OMP_NUM_THREADS=8` gives a 1.63× end-to-end evaluation speedup; `OMP_NUM_THREADS=16` gives 1.73×; further scaling untested), operator fusion/reduction of add chains (adds + ciphertext–plaintext products are 72.0–76.2 % of op time across clean runs), level-aware batching, and per-request memory instrumentation (only process-level RSS observed via `ps`, ≈29.1 GB server / ≈0.5 GB client). Exp2 tables are generated; per-request memory/time instrumentation and a wider tuning sweep remain future work.
- **Security hardening.** Malicious-server security/verifiability, ciphertext integrity, constant-time implementation, leakage-aware padding of timing/B, multi-party or threshold deployment, and a formal game-based proof for the two-party protocol.
- **Model improvements within the depth budget.** Alternatives to the quadratic kernel (e.g., normalized quadratic attention with cheap scale control), better polynomial normalisation, more stable training (e.g., bounded activations, gradient/scale regularisation, checkpoint averaging), and a systematic comparison of FHE-friendly JEPA variants at equal depth. Any such change must preserve the same polynomial in PyTorch and FHE to avoid an approximation gap.
- **Data and evaluation.** Regenerate a larger corpus (or use the official release on sufficient storage), add multi-seed variance, a held-out test split, pixel-space/rollout/planning baselines, and compare against other JEPA/world-model architectures.

---

## 12. Reproducibility and traceability

| Artefact | What it supports |
|---|---|
| `results/raw/fhe_smoke_clean.json` | default-threading clean single-candidate run on final `h_a1_wd02` weights: levels 14/3/28, per-op times, accuracy vs simulator, sizes, setup, encryption/decryption timings |
| `results/raw/fhe_smoke_clean_omp8.json` | designated tuned clean single-candidate run (`OMP_NUM_THREADS=8`) on final `runs/tiny/fhe_weights.npz` (copy of `h_a1_wd02`): 134.93/20.49/40.89 s, evaluation 196.31 s, wall 229.27 s, levels 14/3/28, accuracy 1.359×10⁻⁵ max abs / 1.577×10⁻⁵ rel L2 / MSE 2.97×10⁻¹¹, per-op times |
| `results/raw/fhe_smoke_clean_omp16.json` | additional clean single-candidate run (`OMP_NUM_THREADS=16`) on final weights: 125.08/19.59/40.58 s, evaluation 185.25 s, wall 217.50 s, levels 14/3/28, accuracy 1.134×10⁻⁵ max abs / 1.394×10⁻⁵ rel L2 / MSE 2.32×10⁻¹¹, per-op times |
| `results/raw/fhe_smoke_norm.json` | contention run on `g_lr1e4` weights: 237.07/34.58/56.20 s; accuracy 9.016×10⁻⁶ max abs, 1.375×10⁻⁵ rel L2 |
| `results/raw/exp1/summary.json`, `results/raw/exp1/shard{0,1}/`, `results/tables/exp1_correctness.md/.csv`, `exp1_summary.json` | Exp1 12-sample client/server correctness (2 shards, OMP=8): FHE-vs-plaintext rel L2 mean 4.62×10⁻⁵, MSE mean 1.66×10⁻⁹, cosine 1.000000, max abs ≤1.947×10⁻⁴; server eval mean 182.80 s, e2e mean 183.47 s, total wall 1143.3 s; levels/ops identical to smoke |
| `results/raw/keygen.json`, `results/tables/exp2_keygen.md/.csv` | dedicated keygen run: keypair 0.155 s + eval-mult 0.285 s + 51 rotation keys 2.658 s = 3.10 s compute; 13.74 s serialisation; 20.19 s total wall; key sizes unchanged |
| `results/tables/exp2_performance.md/.csv` | clean single-candidate performance (default 320.30 s, OMP=8 196.31 s, OMP=16 185.25 s eval), key load, graph build, FHE-vs-sim accuracy, comms; tuned clean reference = OMP=8; peak RSS observed via `ps` ≈29.1 GB/server process, ≈0.5 GB client (not instrumented per request) |
| `results/raw/exp3/`, `results/tables/exp3_ablation.md/.csv`, `exp3_speedup.md`, `exp3_opcounts.md/.csv` | Exp3 Naive/Reuse/Packed ablation (one context + B candidates, 2 shards × OMP=8, wall 1136.4 s): Packed measured at B=1…32 (eval 187.5/182.8/185.1/182.0/190.3/185.1 s; 507 rotations every B; 60.83 MB upload / 1.05 MB download); direct Reuse B=2 246.5 s (684 rot), B=4 358.1 s (1,048); direct Naive B=2 376.7 s (1,004); derived B=32: Naive E2E 5928.7 s / Reuse 2051.1 s / Packed 185.7 s (Packed 31.9× / 11.0×); accuracy packed rel L2 2.23×10⁻⁵–3.87×10⁻⁵, cosine ≥0.999999999 |
| `research/operator_profile.csv` | per-component and packed/naive/reuse operator counts (slot simulator) |
| `src/fhe/context.py` | CKKS parameters, key generation, serialisation, server-bundle export (no sk) |
| `src/fhe/layout.py` | slot layout, block indices, 51 rotation indices |
| `src/fhe/ops.py`, `src/fhe/model_fhe.py` | cyclic/two-sided BSGS, block-sum attention, quadratic kernel, polynomial RMSNorm and mask trick, gather/replicate, level plan |
| `src/fhe/backends.py`, `src/fhe/protocol.py` | simulator/FHE backends, stats, length-prefixed message framing |
| `src/client/client.py`, `src/server/server.py` | client/server split, recipe upload/download accounting, no-sk server |
| `benchmarks/fhe_smoke.py`, `benchmarks/run_suite.py` | smoke protocol and Experiment 1/2/3 suites |
| `scripts/make_tables.py` | canonical generation of `results/tables/*` from raw logs; Exp1/Exp2/keygen/Exp3 tables generated (`exp3_ablation`, `exp3_speedup`, `exp3_opcounts`) |
| `runs/tiny/fhe_weights.npz`, `fhe_eval_samples.npz`, `fhe_ablation.npz` | final exported graph (1+1 blocks), 16 held-out samples, B=32 candidate set |
| `configs/fhe.yaml`, `configs/tiny.yaml` | FHE and model configuration |
| `research/operator_profile_lewm.csv`, `models/lewm_repro.py` | LeWM operator inventory and architecture used in the infeasibility argument |
| [`model_analysis.md`](model_analysis.md) | data/training/Tiny metrics, teacher–student gap, parameter breakdown |
| `../.private/FACTS.md` (project fact snapshot) | verification anchor for numbers not present in tracked files (e.g., sim-vs-PyTorch 3.05×10⁻⁷, 32→224 diagnostics); keygen and Exp1/Exp2 numbers are now in raw logs/tables |

---

## 13. References

References are entries in [`references.bib`](references.bib) (49 verified references). Works cited in this document:

- [@cheon2017ckks] CKKS, ASIACRYPT 2017, ePrint 2016/421.
- [@albadawi2022openfhe] OpenFHE, WAHC 2022, ePrint 2022/915.
- [@zhang2025nexus] NEXUS, NDSS 2025 — non-interactive RNS-CKKS transformer inference (generic prior art).
- [@zhang2026moai] MOAI, ICLR 2026 — non-interactive HE transformer inference (generic prior art).
- [@zhang2026cipherflow] CipherFlow, NeurIPS 2026 — HE/MPC compiler evaluated on BERT/ViT (generic prior art).
- [@chen2022thex] THE-X, ACL Findings 2022 — polynomial approximations for BERT under HE.
- [@pang2024bolt] BOLT, IEEE S&P 2024; [@xu2025blb] BLB, USENIX Security 2025; [@hao2022iron] Iron, NeurIPS 2022; [@wang2024cipherformer] CipherFormer, CSCWD 2024 — hybrid HE/MPC/GC private transformer inference.
- [@maes2026lewm] LeWorldModel (LeWM), NeurIPS 2026, arXiv:2603.19312 — plaintext reference and offline teacher; other JEPA-family references appear in [`model_analysis.md`](model_analysis.md).

*The security claim is a semi-honest simulation argument, not a mechanised proof; the exact scope of the "first" claim and the nearest-neighbour distinctions are in [`novelty_audit.md`](novelty_audit.md).*
