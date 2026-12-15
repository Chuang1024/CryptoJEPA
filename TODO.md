# TODO — CryptoJEPA

Legend: [ ] todo, [~] in progress, [x] done, [!] blocked. Update on every milestone.

## M0 — setup
- [x] Clone GitHub repo (empty) and Overleaf repo (`../paper`).
- [x] Verify GPU host access: NVIDIA H20 96GB, 128 vCPU, 1.2 TB RAM, CUDA 12.8.
- [x] OpenFHE 1.6.1 Python bindings working in `fhe` conda env (128-bit CKKS, depth 30 at N=2^16).
- [x] Project scaffolding, AGENTS.md, design doc, configs.
- [~] Preliminary novelty audit (`research/`, delegated; lit-review).
- [ ] Commit + push initial scaffolding.

## M1 — plaintext models
- [~] Download official PushT dataset (13.1 GB; in progress, ~50%).
- [x] Download official LeWM checkpoint `quentinll/lewm-pusht` (72 MB) and config.
- [ ] Reproduce official LeWM plaintext forward (M1 reference): architecture, weights, prediction metrics on held-out PushT.
- [ ] Model analysis: `research/model_analysis.md`, `research/operator_profile.csv`, `research/fhe_feasibility.md`.
- [ ] Train CryptoJEPA-Tiny on PushT (EMA target + SIGReg, quadratic attention, additive action conditioning).
- [ ] Plaintext baselines: state-keeping, mean latent, action-only.
- [ ] Decide final Tiny architecture (1 encoder + 2 predictor blocks; projector linear vs MLP; H=2 vs H=3 if feasible).

## M2 — FHE end-to-end
- [x] CKKS depth/security/ops benchmarks (N=2^16, depth 28, 128-bit; rotation ~130 ms, ct-ct ~150 ms).
- [ ] numpy slot simulator (`src/fhe/slot_ops.py`) mirroring the FHE graph; unit tests.
- [ ] OpenFHE engine: BSGS linear, block-sum, quadratic attention, causal/padded layout, gather/replicate.
- [ ] Export Tiny weights to FHE-ready plaintext matrices.
- [ ] Client process: keygen, encrypt x/a, serialize; Server process: receive, evaluate, return ct; client decrypt.
- [ ] First real end-to-end encrypted JEPA inference (1 sample), then >= 10 samples.
- [ ] Measure accuracy vs plaintext (target cosine >= 0.99), record error decomposition.

## M3 — optimisation + experiments
- [ ] CryptoJEPA-Naive / Reuse / Packed implementations.
- [ ] Experiment 2 (system performance) raw log.
- [ ] Experiment 3 (ablation B=1,2,4,8,16,32) raw log: latency, throughput, op counts, comms, memory.
- [ ] Experiment 4 (multi-step H=1,2,4) if time permits.
- [ ] Results tables/figures.

## M4 — paper + release
- [ ] Overleaf paper: full English draft with real numbers only; TODO placeholders removed before release.
- [ ] Security analysis section (views, leakage, reduction to CKKS security).
- [ ] Final independent novelty audit.
- [ ] README, demo script, reproduce script, v0.1.0 release notes, arXiv package.
- [ ] Clean secrets check (`git grep` for credentials, no large binaries).
