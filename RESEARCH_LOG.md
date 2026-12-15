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
