# TODO — CryptoJEPA (updated at v0.1 hand-off)

Legend: [ ] todo, [~] in progress, [x] done, [!] blocked.

## M0 — setup
- [x] Repos (GitHub + Overleaf), scaffolding, AGENTS.md, design doc, configs.
- [x] GPU host (H20 96 GB, 1.2 TB RAM, cgroup 16 vCPU) + OpenFHE 1.6.1 env `fhe` (Python 3.10).
- [x] Novelty audit (49 verified refs, 324 logged queries; no direct prior FHE-JEPA work).
- [x] Initial commits pushed to GitHub.

## M1 — plaintext models
- [x] PushT data: official h5 >40 GB (infeasible on 50 GB disk) → regenerated with official
      `stable-worldmodel` env + `WeakPolicy` (600 eps, seed 3072); validated with LeWM.
- [x] Official LeWM reproduction (18,034,478 params): MSE 0.0944/cos 0.9482 vs copy
      0.1657/0.9103; operator profile (35 modules).
- [x] CryptoJEPA-Tiny trained (82,368 params; frozen LeWM teacher offline; 1+1 blocks;
      poly RMSNorm; quadratic attention; additive action conditioning): val MSE 0.4433 /
      cos 0.6969 vs context copy 0.5474 / 0.6336, teacher 0.1135 / 0.937.
- [x] Model analysis, operator profile, FHE feasibility docs (`research/`).
- [x] Plaintext baselines: context-copy, teacher-copy, teacher-predictor, mean latent,
      state probe (ridge), true-state keeping.

## M2 — FHE end-to-end
- [x] Slot-level simulator (`src/fhe/backends.py:SimBackend`) + unit test vs PyTorch
      (max abs 3.05e-7 single and packed B=5).
- [x] OpenFHE FIXEDMANUAL engine: cyclic/two-sided BSGS, block-sum attention, quadratic
      kernel, gather/replicate, polynomial RMSNorm; 51 rotation keys; depth 28.
- [x] Client/server separate processes over TCP with serialized ciphertexts
      (`src/client/client.py`, `src/server/server.py`, `src/fhe/protocol.py`).
- [x] Real end-to-end encrypted inference with trained weights: FHE vs simulator max abs
      1.13e-5, rel L2 1.39e-5, cos 1.000000 (`results/raw/fhe_smoke_clean_omp16.json`).
- [x] Correctness on 12 held-out samples (`results/raw/exp1/`).
- [x] Keygen/serialization measurement (`results/raw/keygen.json`).

## M3 — optimisation + experiments
- [x] Naive / Reuse / Packed implementations and definitions.
- [x] Exp2 system performance (setup/keygen/encrypt/eval/decrypt, memory, comms, threading).
- [x] Exp3 B ablation B∈{1,2,4,8,16,32}: Packed direct at all B; Reuse direct at B=2,4;
      Naive direct at B=2; Reuse/Naive larger B derived from measured components with
      linearity checks (documented in results tables).
- [ ] Exp4 multi-step rollout H=1,2,4 — NOT RUN (optional; not claimed in paper).
- [ ] Multi-context packing (different contexts in one ciphertext) — future work.

## M4 — paper + release
- [x] Full English paper in Overleaf repo (`../paper`), real numbers only.
- [x] Security analysis section (semi-honest, CKKS IND-CPA, leakage, no-sk server, scope).
- [x] Final novelty audit refreshed for final design (`research/novelty_audit.md`).
- [x] README, release notes, CITATION, arXiv package, v0.1.0 tag.
- [x] Secrets / large-binary check before release.
- [ ] Camera-ready polish (author affiliation, acknowledgements, DOI/arXiv id).

## Known limitations (v0.1, see paper §Limitations)
- Student much smaller than LeWM (82k vs 18M); teacher-student gap (MSE 0.443 vs 0.114).
- Quadratic-activation training stable to epoch 60 only; longer training diverges.
- Depth 28 hard ceiling (no bootstrapping); B≤32 candidates, single context per packed ct.
- CPU-only runtime (~185 s single candidate tuned); not competitive with plaintext speed.
- Semi-honest two-party only; ciphertext-size/timing leakage not mitigated.
