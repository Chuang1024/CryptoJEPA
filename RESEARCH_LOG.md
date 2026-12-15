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

### Open questions
- Does the 1-layer causal encoder + 2-layer predictor reach useful prediction
  quality on PushT (vs state-keeping)? Compare 1+2, 2+1, 2+2 (plaintext) and EMA
  vs shared encoder; pick the FHE-feasible best.
- 32x32 resolution sufficiency for PushT world-model prediction (fallback: 48x48
  with fewer tokens / different patch size).
- Whether H=3 can be supported by splitting packed actions over 2 cts; not needed if
  H=2 matches H=3 quality.
