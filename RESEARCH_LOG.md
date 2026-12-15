# RESEARCH_LOG — CryptoJEPA

Chronological log of decisions, observations and measurements. Raw measurement logs
are under `results/raw/`; literature queries are in `research/search_log.md`.

## 2026-12-15 — Day 0

### Technical direction
- **Target system**: CryptoJEPA-Tiny (FHE-friendly JEPA trained on PushT) + a true
  OpenFHE CKKS client/server implementation. The official LeWM (15M params, 224x224,
  12-layer ViT-tiny) is reproduced in plaintext as the M1 reference; it is not run
  under FHE in v0.1 (layer count / nonlinearities / depth make it infeasible in the
  available time, and the task explicitly allows a transparent Tiny adaptation).
- **FHE stack**: OpenFHE 1.6.1 (CKKS, 128-bit classical security). CPU (128 vCPU)
  instead of FIDESlib GPU; FIDESlib compatibility with the H20/driver/CUDA 13 and
  the available wheel/build time is unverified and would be a risk to M2. CPU FHE is
  explicitly allowed for the first release.
- **CKKS parameters**: N=2^16, 32768 slots, first modulus 60 bits, scaling 40 bits,
  depth 28 (max 30 at 128-bit), HEStd_128_classic, FLEXIBLEAUTO. No bootstrapping if
  total depth <= 28.
- **FHE-friendly adaptations**: quadratic attention kernel `a=(s+1)^2` (no softmax,
  no division), squared activation, no LayerNorm, additive action conditioning
  (instead of AdaLN-zero), 1 encoder + 2 predictor blocks, H=2 history frames,
  32x32 frames / 8x8 patches (16 tokens), d=64, 1 head, MLP 128.
- **Slot layout**: 256-slot token blocks (64 useful slots), 128 blocks per ct.
  Tokens placed at frame stride 33 (encoder) / action stride 3 (predictor), zero
  padded; block-sum via 8 rotation/add steps; BSGS (baby 8 / giant 8, positive
  rotations) linear layers sharing rotation keys with block-sum. Rotation index
  union ~38 indices.
- **Optimization**: shared latent-state reuse + multi-action ciphertext packing;
  Naive = B*(Enc+Act+Pred), Reuse = Enc + B*(Act+Pred), Packed = Enc + Act + Pred
  (all B in one ciphertext, 96/128 blocks at B=32). Main comparison Packed vs Reuse.
- **Security**: semi-honest two-party; client holds sk and plaintext; server sees
  public weights, eval keys, serialized ciphertexts; leakage = public parameters,
  model, ciphertext sizes and access pattern (batch size), no plaintext. Security
  reduces to IND-CPA of CKKS at 128-bit classical security; no bootstrapping needed.

### Measurements (see `results/raw/` for full logs)
- OpenFHE benchmark (`bench2/3/4/5.py`): N=2^16 max depth 30; rotation ~100-150 ms;
  ct-ct mult ~100-175 ms; ct-pt mult 6-60 ms; fresh ct 30.4 MB; rotation key
  ~116 MB/index; mult key 116 MB; keygen <1 s for 18 rotation keys.
- FLEXIBLEAUTO auto-rescales lazily; explicit `Rescale` is a no-op; scale-1 masks
  are not usable; zero-padded layouts avoid attention masks.

### Novelty audit (independent subagent, 2026-12-15)
- Verdict: **no direct prior work found** implementing end-to-end FHE inference for
  a JEPA. Confidence high for indexed literature through 2026-12-15; moderate for
  absolute "first ever" because Google Scholar/Semantic Scholar/DBLP/Crossref batch
  were unavailable and concurrent work may be unindexed. Re-run before release.
- Closest: Lensemble (federated action-conditioned JEPA training; no FHE, live
  secure aggregation not claimed), BYOL privacy (FL+DP+PySEAL-simulated HE
  gradients; not JEPA, no encrypted inference), Poly-GRACE (HE-compatible SSL, no
  encrypted execution), EMF (JPEG-domain encrypted SSL), genomic FHE autoencoder,
  HE CXR / federated ViT+HE (encoder plaintext), HE-RNN MPC/FHE RL (low-dim
  control), NEXUS/PowerFormer/THE-X/Iron/BOLT/CipherFormer (generic FHE
  transformers), Nsoh (JEPA + ZKP authorization), 7steps-app (AES-GCM weights at
  rest + local plaintext WASM H-JEPA).
- 49 verified references (`research/references.bib`, `refs_verified.csv`), 324 raw
  queries (`search_log.jsonl`), full audit in `research/novelty_audit.md`.
- Metadata corrections: V-JEPA = arXiv:2404.08471; I-JEPA = CVPR 2023; LeWM =
  NeurIPS 2026; VL-JEPA = ICLR 2026; NEXUS = NDSS 2025 (ePrint 2024/136).

### FHE implementation notes (v2, FIXEDMANUAL)
- FLEXIBLEAUTO's lazy auto-rescale caused repeated internal rescales and
  cross-level auto-leveling; full inference measured 392 s (single). Switched to
  FIXEDMANUAL with explicit batched rescales: normal ciphertexts everywhere,
  rotations only on rescale-normalised ciphertexts (rotating an unrescaled ct in
  FIXEDMANUAL is incorrect).
- v2 layout: duplicated state [x,x] (enables cyclic BSGS with positive rotations
  +1..+7, +8..+56 shared with block-sum); 6-offset block-sum (window 64) on
  duplicated Q/K; two-sided BSGS for 192-d patch chunks and action encoder;
  mask-free causal padding; gather = 2 masked rotations + 1 rescale; replicate =
  5-step tree; action conditioning additive (W_z z + W_a a); no LayerNorm/softmax.
- Depth plan: encoder 10 (patch 1 + block 7 + gather 1 + proj 1), action 3,
  predictor 16 -> max level 26 <= depth 28. Measured levels 10/3/26.
- FHE vs simulator (random weights): max abs 4.4e-6, rel L2 5.8e-5, cos 1.000000.
- Idle-host latency: enc 84.5 s, action 11.3 s, pred 39.2 s, total 135 s;
  577 rotations, 1741 ct-pt, 42 ct-ct, 25 squares, 274 rescales; key set 51
  indices -> eval key 6.05 GB; fresh ct 30.4 MB; upload 60.8 MB (x + a),
  download 3.1 MB (single). Host timings vary (one run 339 s under load).
- Open questions: trained-model accuracy under CKKS; B=32 packing latency;
  Reuse/Naive baselines; LeWM plaintext reproduction metrics.

### Open questions
- Does the 1-layer causal encoder + 2-layer predictor reach useful prediction
  quality on PushT (vs state-keeping)? Compare 1+2, 2+1, 2+2 (plaintext) and EMA
  vs shared encoder; pick the FHE-feasible best.
- 32x32 resolution sufficiency for PushT world-model prediction (fallback: 48x48
  with fewer tokens / different patch size).
- Whether H=3 can be supported by splitting packed actions over 2 cts; not needed if
  H=2 matches H=3 quality.

---

## FINAL v0.1 entries (2026-12-15 evening; supersedes earlier provisional numbers)

### Model pivot: frozen LeWM teacher instead of EMA/SIGReg target
- EMA-target + SIGReg, shared-target + SIGReg, and variance/covariance/tail regularised
  EMA variants were all tried with the FHE-friendly quadratic network. With no
  normalisation the encoder collapsed (pred-only: z std 0.41, pred MSE 0.007) or
  exploded when anti-collapse pressure was applied (z max 232 within 6 steps; predictor
  NaN). Adding a degree-2 polynomial RMSNorm tamed the encoder but left predictor
  instability; narrow polynomial fits (valid for r<8) caused runaway for outlier tokens.
  A wide-range fit (q(r)=0.618797577-0.028625668r+0.000450330r^2, sqrt(r)q(r)~1 on
  [0.1,40], q>0/decreasing up to r~80) plus latent-level norms fixed the scale issue.
- Final design: **frozen official LeWM encoder as target encoder (offline only)**.
  32x32 frames upsampled to 224x224 (ImageNet norm), 192-d LeWM latent -> fixed random
  projection 64-d (seed 2026) -> scalar alpha=0.9912 -> unit-RMS targets. The FHE student
  (82,368 params) is trained with prediction MSE + 1.0 * alignment MSE. This removes
  collapse by construction (fixed non-degenerate targets) and keeps the latent space
  meaningful. LeWM on upsampled 32x32 frames still predicts well (MSE 0.1209, cos 0.9318
  vs copy 0.2061 / 0.8861), validating targets.
- Training: lr 1e-4, wd 0.02, batch 256, bf16, grad clip 1.0, warmup 500, cosine.
  lr>=1.5e-4 or align>=2 diverged; best epoch 60 of 240 (val MSE 0.4433, cos 0.6969;
  context-copy 0.5474 / 0.6336; teacher predictor 0.1135 / 0.937). Longer training
  diverges (unbounded quadratic activations) -> limitation; weight normalisation is
  future work.

### FHE engine final (polynomial RMSNorm, depth 28)
- Added FHE-friendly polynomial RMSNorm: encoder after projector (4 levels, single-copy
  state), predictor before out_proj (5 levels: extra mask+rescale removes partial sums in
  slots [64,128) before duplicating p). Total predictor depth 28 (patch 1 + enc block 7 +
  gather 1 + proj 1 + norm 4 + pred input 1 + pred block 7 + norm 5 + out 1). Measured
  levels 14/3/28. Simulator vs PyTorch: max abs 3.05e-7 (single and packed B=5).
- Real CKKS with trained weights: FHE vs simulator max abs 1.13e-5, rel L2 1.39e-5,
  cos 1.000000, MSE 2.32e-11 (OMP=16 clean run); default-threading run max abs 1.34e-5,
  rel L2 1.60e-5. Op counts single: add 1563, add_pt 18, mul_pt 1424, mul_ct 40, square
  26, rotate 502, rescale 235, level_burn 4; packed B=32 adds only 5 replication
  rotations (rotate 507).
- Threading: container cgroup quota is 16 vCPU though nproc=128; default OpenFHE
  threading oversubscribes. Clean single-candidate run (OMP_NUM_THREADS=16): encoder
  125.08 s, action 19.59 s, predictor 40.58 s, eval 185.25 s, wall 217.5 s. Default
  threading: 228.67/36.10/55.52 = 320.30 s (1.63x slower); OMP=8: 196.31 s. (Earlier
  "135 s" figure was from a different micro-benchmark context and is superseded.)
- LeWM reproduction re-run with 64-d target space: native-224 pred/target MSE 0.0944,
  cos 0.9482; copy 0.1657/0.9103; operator profile written (35 modules).
- Experiments: Exp1 correctness 12 held-out samples (client/server split); Exp2 system
  performance; Exp3 Naive/Reuse/Packed B sweep (Packed direct B=1..32; Reuse direct B=2,4;
  Naive direct B=2; larger Naive/Reuse derived from measured components with linearity
  checks). Exp4 (multi-step) not run; not claimed.

### Final experiment results (v0.1.0 hand-off)
- Exp1 (12 held-out samples, client/server split, 2 concurrent OMP=8 servers): FHE vs
  plaintext cosine 1.000000 on all 12, rel L2 2.75e-5..9.15e-5 (mean 4.62e-5), max abs
  1.87e-5..1.95e-4, eval mean 182.8 s (range 180.4-190.0), e2e mean 183.5 s; wall 1143.3 s.
- Exp2: keygen compute 3.10 s (keypair 0.16 + mult 0.28 + 51 rot keys 2.66), serialization
  13.74 s, bundle export+total 20.19 s; OMP=8 clean 134.93/20.49/40.89 s = 196.31 s eval,
  229.3 s wall; OMP=16 clean 125.08/19.59/40.58 = 185.25 s, wall 217.5 s; default 320.30 s,
  wall 362.8 s; server RSS ~29.1 GB/process, client ~0.5 GB (observed via ps).
- Exp3 (one context + B candidates, 2 concurrent OMP=8 servers, wall 1136.4 s): Packed
  direct at B=1..32: eval 187.5/182.8/185.1/182.0/190.3/185.1 s (flat); direct Reuse B=2
  246.5 s, B=4 358.1 s; direct Naive B=2 376.7 s (component model predicts 245.4/365.8/
  370.5 s). Derived B=32 E2E: Naive 5928.7 s, Reuse 2051.1 s, Packed 185.7 s -> 31.9x /
  11.0x speedups; rotations 507 vs 16064/6144; upload 60.8 MB vs ~1.00 GB; download 1.05 MB
  vs 33.6 MB. Packed accuracy rel L2 2.23e-5..3.87e-5, cosine >= 0.999999999.
- Exp4 (multi-step encrypted rollout): NOT RUN; not claimed anywhere.
- Paper: 35-page English manuscript (25 pp main + refs + appendices), pushed to Overleaf
  (`paper/` commit f9a6de7); arXiv source + PDF in `release/arxiv/` and
  `release/cryptojepa-v0.1.0-arxiv.zip`. All Exp1-3 tables filled; no PENDING markers.
- Release: GitHub repo updated, README/CHANGELOG/CITATION/release notes/checklist, tag
  v0.1.0; raw logs under results/raw, generated tables under results/tables, model
  artifacts under runs/tiny; research docs final status pass (Exp1-3 DONE, Exp4 not run).
