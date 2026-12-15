# Related Work and Positioning of CryptoJEPA

**Compiled:** 2026-12-15 (Asia/Shanghai)  
**Companion documents:** [`novelty_audit.md`](novelty_audit.md), [`references.bib`](references.bib), [`refs_verified.csv`](refs_verified.csv), [`search_log.md`](search_log.md)  
**Scope:** JEPAs and latent world models; FHE/CKKS; FHE transformer and private inference; MPC/ZK private ML; privacy-preserving world models, RL, and control; JEPA security and verification; closest prior work and what it does *not* do. Every work-level claim below is grounded in the cited abstract, paper/full text, or public repository documentation; uncertain venues are marked.

## 0. How to read the comparison tables

The required comparison columns are present in both tables (Table 1 and Table 2):

`| Work | JEPA | FHE | Encrypted Encoder | Encrypted Predictor | End-to-End | Open Source |` plus `Crypto technique`, `Computation object`, `First public`, `Venue`, and `Link/evidence`.

Legend:

- **JEPA = Yes** means the work implements/evaluates a JEPA-family architecture (a context/online encoder, a target/EMA encoder and/or a latent predictor; action-conditioned latent dynamics where applicable). **Partial/inspired** means a JEPA-like component without the full context–target–predictor setup. **No** means not a JEPA.
- **FHE** records whether homomorphic encryption is used. **Yes** = HE/FHE is a core computation mechanism; **Partial** = hybrid HE+MPC/GC, token-only encryption, simulated HE, or HE-compatibility only; **No** = not used.
- **Encrypted Encoder / Encrypted Predictor** refer specifically to the JEPA visual encoder / latent predictor. For non-JEPA systems we write **N/A (no JEPA)**; generic transformer layers may still be encrypted (see `Crypto technique` and `Computation object`).
- **End-to-End** means the work's entire inference path for its own computation object runs over encrypted data. For a JEPA this requires both the visual encoder and the action-conditioned latent predictor under encryption. "No" includes training-only, plaintext-inference, attack, and verification systems.
- **Open Source** = **Yes** only where a public code repository was verified; **Stated** where the paper/repo claims a release but the code URL was not verified; **Unclear** otherwise.
- *(JEPA definition note)* Standard JEPAs use a context encoder, a target (often EMA) encoder, and a latent predictor (I-JEPA, V-JEPA, VL-JEPA). LeWorldModel (LeWM) is an end-to-end JEPA-family world model that uses a shared encoder and SIGReg rather than an EMA target encoder (see project `PROGRESS.md` and the LeWM paper). CryptoJEPA-Tiny adds an EMA target encoder for training; the target encoder is not part of deployed inference. This distinction matters when comparing "JEPA" claims.

---

## 1. JEPAs and latent world models

LeCun's position paper introduced the Joint-Embedding Predictive Architecture as a non-generative world-modeling blueprint: predict representations of unobserved/target content in a learned latent space rather than reconstructing pixels. I-JEPA instantiated the idea for images with a context encoder, a target encoder, and a predictor, trained by predicting target-block representations; it was published at CVPR 2023 (the arXiv comment field says ICCV, but the CVF proceedings and IEEE DOI confirm CVPR). V-JEPA extended feature prediction to video (TMLR 2024), and V-JEPA 2 scaled video pretraining and added an action-conditioned latent world model (V-JEPA 2-AC) for robot planning. VL-JEPA extends the architecture to vision–language representation prediction (ICLR 2026). LeJEPA introduced a theoretically grounded objective and SIGReg (Sketched Isotropic Gaussian Regularization) to avoid collapse without heuristics; LeWorldModel (LeWM) combined a SIGReg-regularized JEPA objective with an action-conditioned predictor to train stably end-to-end from pixels and plan in latent space (NeurIPS 2026; code at `lucas-maes/le-wm`). LeWM is the direct plaintext reference for CryptoJEPA's M1 experiments; CryptoJEPA's v0.1 FHE target is CryptoJEPA-Tiny, an FHE-friendly JEPA on PushT.

For our purposes, the relevant architectural fact is that JEPA inference is not a standard classifier or token generator. It involves (i) a visual encoder producing a latent state, (ii) an action encoder, and (iii) an action-conditioned predictor that maps a history of latents/actions to a future latent, potentially rolled out autoregressively or scored against a goal latent. A private JEPA inference system must protect the observation, the action, and the intermediate latent state, not only a final classification label. Generic private transformer inference systems do not address this interface or its latent-space computation.

## 2. FHE and CKKS: what is already available

CKKS (Cheon et al., ASIACRYPT 2017) supports approximate arithmetic on encrypted real vectors, which makes it the natural FHE scheme for neural-network inference. OpenFHE (Al Badawi et al., WAHC 2022) is a widely used open-source implementation. In practice, CKKS inference requires polynomial approximations of nonlinearities, careful multiplicative-depth budgeting, and SIMD slot packing/rotations; expensive operations are ciphertext–ciphertext multiplications, rotations, and bootstrapping when the modulus chain is exhausted. These primitives and systems considerations are mature prior art and must not be claimed as CryptoJEPA contributions.

CryptoJEPA's design (per `docs/design.md`) targets OpenFHE CKKS at 128-bit classical security and an FHE-friendly tiny JEPA: quadratic attention kernels instead of softmax, no LayerNorm, additive action conditioning, packed token blocks, shared latent-state reuse, and multi-action packing. These are engineering choices aimed at the JEPA interface; their novelty must be established relative to the generic FHE-transformer literature below, not relative to CKKS/OpenFHE itself.

## 3. FHE transformer and private inference

FHE-based private inference began with CryptoNets (leveled HE + polynomial activations for CNN classification) and Gazelle (hybrid HE + garbled circuits), followed by transformer-specific systems. THE-X approximated GELU/softmax/LayerNorm to run BERT-family inference under HE. Iron combined HE matrix multiplication with MPC nonlinearities. BOLT used a hybrid HE (BFV) + MPC design with machine-learning optimizations for BERT. NEXUS (NDSS 2025) is a non-interactive RNS-CKKS transformer-inference protocol; PowerFormer (ACL 2025) is an HE-based privacy-preserving language model; CipherFormer uses HE plus garbled circuits with low round complexity; BLB (USENIX Security 2025) fuses operators across hybrid CKKS/MPC; and 2026 work continues to improve this stack (e.g., CipherFlow, a NeurIPS 2026 compiler that plans HE/MPC placement for BERT-base and ViT-B/16; MOAI, an ICLR 2026 non-interactive HE transformer system).

These works establish that encrypted transformer inference is feasible and provide reusable building blocks. None of them constructs a JEPA: they evaluate classification/sentence tasks or generic transformer workloads, and none has a context/target encoder pair, an action encoder, an action-conditioned latent predictor, or latent rollout/goal scoring. A generic secure-inference compiler (CipherFlow) could in principle compile a JEPA graph, but the paper evaluates only BERT/ViT classification workloads and contains no JEPA architecture or experiment. That is an important boundary: **generic FHE transformer infrastructure is prior art; a JEPA-specific end-to-end encrypted inference system and its evaluation are not.**

## 4. MPC/ZK private ML and the ZK boundary

MPC private inference is represented by PrivFormer (three-party honest-majority MPC transformer inference using Performer-style attention) and MPCViT (MPC-friendly vision transformer classification with heterogeneous attention). Hybrid systems (Iron, BOLT, BLB, CipherFlow, CipherFormer) combine HE/MPC/GC because both linear and nonlinear layers are expensive in isolation. BOLT's own description calls it "a hybrid protocol that uses both HE and MPC" (HE for matrix multiplication, MPC for nonlinearities); CipherFormer uses HE and garbled circuits; MPCViT is MPC-only.

ZK work is adjacent but different in objective: zkCNN proves the integrity of CNN predictions (that a model owner's output was computed by the claimed model) rather than hiding the input from the server. In the JEPA space, the only ZKP use we found is authorization/audit, not inference: Nsoh (Electronics 2026) uses a JEPA-driven behavioral engine and ZK proofs inside an authorization protocol, while Lensemble explicitly defers cryptographic proof of contribution (RFC-0006, Phase 2). No work proves or verifies a JEPA inference under ZK, and none combines ZK with FHE JEPA inference.

## 5. Privacy-preserving world models, RL, and control

### 5.1 Encrypted control, dynamics, and RL (no JEPA)

Encrypted model-predictive control and encrypted RL are the closest *dynamics-model* analogues. Alexandru et al. (CDC 2018) outsource linear MPC using partially homomorphic encryption. Kong et al. (Control Engineering Practice 2026) train and evaluate an encrypted RNN (HE-RNN) with Chebyshev activations and integrate it into MPC for nonlinear process control. Suh et al. (IEEE Control Systems Letters 2025) use FHE with bootstrapping for relative-entropy-regularized RL policy synthesis. Holaza et al. (2026) evaluate an FHE-encrypted polynomial explicit MPC control law on a laboratory process. These systems encrypt low-dimensional state/control signals or process RNN dynamics; none has a visual encoder, a JEPA context/target predictor, or action-conditioned latent planning over images. Their notion of "model" is a process dynamics model or policy, not a visual JEPA.

### 5.2 Federated and privacy-oriented JEPA work (not FHE inference)

Lensemble (Bakhta, 2026, GitHub/specification) is the closest JEPA + privacy project we found. It trains an action-conditioned JEPA world model end-to-end across mutually distrusting participants, with encoder and predictor co-trained, participant-local data, DP/secure-aggregation building blocks, and a roadmap to cryptographic proof of contribution. However, its README (accessed 2026-12-15) states that the live coordinator still commits from visible participant deltas, that secure aggregation is a post-commit cross-check, that accounting is not cumulative, and that there is **no current end-to-end secure-aggregation or differential-privacy claim**; the proof layer has no cryptographic proof yet. It is a federated *training* project, not an FHE inference system, and it does not encrypt the visual encoder/predictor for server-side evaluation.

BYOL-based privacy-preserving SSL (Riad et al., COMPSAC 2025) is the closest encrypted-vision-SSL near-miss. It combines BYOL with federated learning, differential privacy, and PySEAL HE. Full-text inspection shows that HE was used to *simulate encrypted gradient aggregation* (only final-layer gradients), and the paper reports a ~1.8× training-time increase; it does not report end-to-end FHE inference or an encrypted encoder/predictor. BYOL also lacks JEPA's context/target masking and action-conditioned latent world model. It is a useful related baseline but not a direct competitor.

Other privacy-oriented JEPA uses are non-cryptographic: Net-JEPA applies JEPA to encrypted network traffic (packet-shape classification without payload decryption); WiFi-JEPA and PhysRF-WorldJEPA use JEPA for camera-free WiFi/radar sensing ("privacy-preserving" as a sensing property); JEPA-Prune uses a JEPA objective to guide PII-related neuron pruning in LLMs. None encrypts JEPA inference.

### 5.3 World-model/JEPA security and verification

A growing 2026 literature studies JEPA/world-model security rather than cryptographic privacy: adversarial goal-image attacks on LeWM latent planning (Bhosikar et al. 2026); checkpoint backdoor attacks on latent world models for control (Riaño et al. 2026); round-trip plan verification for latent world models (Tian et al. 2026); replay-attack dynamic watermarking (DWM) with a V-JEPA-inspired encoder and action-conditioned latent dynamics network (Parameshwaran et al. 2026); and agent-conduct verification with a goal-conditioned JEPA world model plus anytime-valid e-processes (GAIT, Comi 2026). These works motivate privacy/integrity risk and use "secure"/"verification" in non-cryptographic senses. They do not encrypt model inference and do not provide confidentiality against a server.

Independent code artifacts also show that JEPA embeddings leak information: an unpublished I-JEPA inversion repository (2025) reconstructs images from I-JEPA context embeddings using diffusion priors, and a federated LeJEPA privacy repository (2026) studies gradient-inversion attacks against LeJEPA vs MAE. These are privacy attacks, not defenses/cryptographic inference.

## 6. FHE + self-supervised learning and encrypted representation learning

This is the boundary most likely to produce a near-miss, so we inspected it closely:

- **"Homomorphic Self-Supervised Learning" (Keller et al., TMLR 2023)** is a title-level false friend. "Homomorphic" refers to equivariant representations/augmentation homomorphisms, not homomorphic encryption. It uses no FHE and no JEPA.
- **Poly-GRACE (Pandey, 2025)** designs an HE-compatible polynomial GCN encoder and polynomial contrastive loss for graph SSL. It reports graph node-classification experiments and an HE-compatibility analysis; no encrypted-execution evaluation or JEPA/action-conditioned prediction is reported.
- **FHE autoencoder for genomic imputation (Pratapa & Essex, Procedia Computer Science 2024)** is a genuine FHE + self-supervised autoencoder system, but for tabular genotype imputation; it has no visual encoder, no action conditioning, and no JEPA predictor.
- **EMF (Kabir et al., JVCIR 2026)** performs self-supervised pretraining (encrypted masked modeling + momentum contrastive learning) directly on JPEG-compliant encrypted images for content-based image retrieval. It uses syntax-preserving JPEG encryption, not CKKS/FHE, and does not implement a JEPA predictor or action-conditioned latent dynamics.
- **HE CXR (Kim et al. 2025)** compresses chest X-rays with VQGAN in plaintext on the client, encrypts the latent, and runs a CKKS CNN classifier. The visual encoder is not encrypted and there is no JEPA.
- **Federated ViT + HE (Amin et al., ICNC 2026)** encrypts only 768-D [CLS] tokens for secure aggregation and runs a server-side encrypted classifier; the ViT encoder is client-side plaintext. There is no JEPA.

No FHE + JEPA SSL system, and no encrypted action-conditioned latent prediction system, was found.

## 7. Comparison Table 1 — JEPA-adjacent, encrypted SSL/vision, and privacy/security boundary works

| Work | JEPA | FHE | Encrypted Encoder | Encrypted Predictor | End-to-End | Open Source | Crypto technique | Computation object | First public | Venue | Link/evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Lensemble (Bakhta 2026) | Yes (action-conditioned JEPA; federated training) | No | No | No | No (training only; no FHE; live secure aggregation not claimed) | Yes | DP + secure-aggregation primitives (not live); ZK/contribution proofs deferred | Federated training/evaluation of JEPA world model | 2026-06-02 | GitHub + spec corpus (no paper) | [repo](https://github.com/AbdelStark/Lensemble); README/SPEC/RFC-0006 |
| BYOL privacy (Riad et al. 2025) | No (BYOL: online/target encoders + predictor; not JEPA/action-conditioned) | No (PySEAL used to simulate encrypted gradient aggregation) | No | No | No (HE only for simulated gradient aggregation) | Unclear | FL + DP + simulated HE gradient aggregation | Image classification after SSL (MNIST, CXR) | 2025-07-08 | IEEE COMPSAC 2025 | [DOI](https://doi.org/10.1109/COMPSAC65507.2025.00146); [NSF PAR full text](https://par.nsf.gov/servlets/purl/10621450) |
| Poly-GRACE (Pandey 2025) | No | No (HE-compatible only; no encrypted execution reported) | No | No | No | Unclear | CKKS-compatible polynomial GCN + contrastive loss (compatibility analysis) | Graph node classification | 2025-09-19 | arXiv:2509.25205 | [arXiv](https://arxiv.org/abs/2509.25205) |
| EMF (Kabir et al. 2026) | No | No (JPEG syntax-preserving encryption, not FHE) | Yes (encrypted-domain token/feature encoder) | No | Yes for retrieval under custom encryption (not FHE, not JEPA) | Unclear | JPEG-compliant encryption; encrypted masked modeling + momentum contrastive learning | Content-based image retrieval | 2026-05-28 | JVCIR 2026 | [DOI](https://doi.org/10.1016/j.jvcir.2026.104846) |
| Genomic FHE autoencoder (Pratapa & Essex 2024) | No | Yes (FHE) | N/A (no JEPA; autoencoder under FHE) | N/A (autoencoder) | Yes for genomic imputation (own task) | Unclear | FHE + quantization | Genomic genotype imputation (self-supervised autoencoder) | 2024 | Procedia Computer Science | [DOI](https://doi.org/10.1016/j.procs.2024.09.669) |
| HE CXR (Kim et al. 2025) | No | Yes (CKKS) | No (VQGAN compression plaintext) | No (classifier only) | Partial (CKKS classifier only) | Unclear | CKKS; VQGAN latent compression; polynomial activations | Multi-label chest X-ray classification | 2025-06-18 | arXiv:2506.15258 | [arXiv](https://arxiv.org/abs/2506.15258) |
| Federated ViT + HE (Amin et al. 2026) | No | Yes (CKKS, token/classifier only) | No (ViT client-side plaintext) | No (classifier only) | Partial (CLS aggregation + encrypted classifier) | Unclear | CKKS on 768-D [CLS] tokens; encrypted classifier | Histopathology classification | 2025-11-26 | IEEE ICNC 2026 | [arXiv](https://arxiv.org/abs/2511.20983); [DOI](https://doi.org/10.1109/ICNC68183.2026.11416875) |
| WiFi-JEPA (Kim et al. 2026) | Yes | No | No | No | No ("privacy-preserving" = camera-free sensing) | Unclear | None | WiFi-CSI 3D human pose estimation | 2026-07-13 | arXiv:2607.11064; LNCS 2026 | [arXiv](https://arxiv.org/abs/2607.11064); [DOI](https://doi.org/10.1007/978-3-032-37258-1_20) |
| PhysRF-WorldJEPA (Huang et al. 2026) | Yes | No | No | No | No ("privacy-preserving" = radar sensing) | Unclear | None | mmWave radar/LLM world modeling | 2026-11-24 | arXiv:2611.32113 | [arXiv](https://arxiv.org/abs/2611.32113) |
| JEPA-Prune (Shaaban & Elmahallawy 2026) | Yes (JEPA objective for PII-free reference) | No | No | No | No | Unclear | None (neuron pruning guided by JEPA) | LLM PII leakage mitigation | 2026-10-16 | arXiv:2610.22792 | [arXiv](https://arxiv.org/abs/2610.22792) |
| Net-JEPA (Dhar & Gupta 2026) | Yes | No | No | No (pretraining; kNN classifier) | No (JEPA inference plaintext) | Yes | None ("encrypted" = encrypted network traffic) | Encrypted network-traffic classification | 2026-05-26 | GitHub + Hugging Face model card (no paper) | [repo](https://github.com/Stinson-83/Net-JEPA); [model card](https://huggingface.co/kritikahd007/net-jepa) |
| 7steps H-JEPA app (2026) | Yes (H-JEPA per manifest; no paper) | No | No | No | No (local plaintext WASM inference) | Yes (code; weights encrypted at rest) | AES-GCM for weight storage; not FHE | On-device trading prediction | 2026-12-14 | GitHub (no paper/README) | [repo](https://github.com/ThorbenSpankas/7steps-app); manifest/worker source |
| "Homomorphic World Models" (Naoumi et al. 2026) | Yes | No ("homomorphic" = Lie-algebraic transitions, not FHE) | No | No | No | Unclear | None (structured latent transitions via Lie algebra) | Wireless CSI action-conditioned latent dynamics | 2026-03-20 | IEEE ICC 2026 | [arXiv](https://arxiv.org/abs/2603.20048); [DOI](https://doi.org/10.1109/ICC59461.2026.11587668) |
| Dynamic watermarking + LDN (Parameshwaran et al. 2026) | Partial/inspired (V-JEPA-inspired encoder + action-conditioned LDN; no target encoder/JEPA objective) | No | No | No | No (replay-attack detection; no encryption) | Unclear | Dynamic watermarking (not encryption) | Replay-attack detection for vision-based control | 2026-11-05 | arXiv:2611.07403 (submitted ACC 2027) | [arXiv](https://arxiv.org/abs/2611.07403) |
| GAIT (Comi 2026) | Yes (goal-conditioned JEPA world model) | No | No | No | No (verification, not encryption) | Yes | None (anytime-valid e-process verification) | Agent-conduct verification | 2026-12-08 | arXiv:2612.14080 | [arXiv](https://arxiv.org/abs/2612.14080); [code](https://github.com/comidan/agent-gait) |
| Spoofing LeWM (Bhosikar et al. 2026) | Yes (LeWM) | No | No | No | No (adversarial attack) | Unclear | None | Adversarial goal-image attack on latent planning | 2026-10-30 | arXiv:2611.00427 | [arXiv](https://arxiv.org/abs/2611.00427) |
| When the World Lies (Riaño et al. 2026) | Partial (latent world models incl. LeWM) | No | No | No | No (backdoor attack) | Stated | None | Checkpoint backdoors for downstream control | 2026-09-14 | arXiv:2609.15781 | [arXiv](https://arxiv.org/abs/2609.15781) |
| Round-trip check (Tian et al. 2026) | Yes/Partial (latent world models incl. LeWM) | No | No | No | No (plan verification) | Unclear | None | Plan/adversarial-example verification | 2026-11-20 | arXiv:2611.27124 | [arXiv](https://arxiv.org/abs/2611.27124) |
| HC-ZTIA (Nsoh 2026) | Yes (JEPA behavioral identity engine) | No | No | No | No (ZKP authorizes; JEPA inference not encrypted) | Unclear | ZKP + DP/federated policy evaluation in authorization protocol | Identity/authorization governance | 2026-04-29 | Electronics 15(9):1878 | [DOI](https://doi.org/10.3390/electronics15091878) |
| I-JEPA Inversion Attacks (2025) | Yes (I-JEPA) | No | No | No | No (inversion attack, no defense) | Yes | None | Image reconstruction from I-JEPA embeddings | 2025-08-05 | GitHub (unpublished) | [repo](https://github.com/YXlh-64/I-JEPA-Inversion-Attacks) |
| Kharoh/jepa-privacy (2026) | Yes (LeJEPA) | No | No | No | No (privacy attack analysis) | Yes | None (gradient inversion; no crypto defense) | Federated LeJEPA vs MAE privacy experiment | 2026-02-04 | GitHub (no paper) | [repo](https://github.com/Kharoh/jepa-privacy) |
| Homomorphic SSL (Keller et al. 2023) | No | No ("homomorphic" = equivariant/algebraic, not encryption) | No | No | No | Unclear | None (algebraic framework) | Self-supervised representation learning | 2022-11-15 | TMLR 2023 | [arXiv](https://arxiv.org/abs/2211.08282) |

## 8. Comparison Table 2 — cryptographic private inference and encrypted control/RL foundations

| Work | JEPA | FHE | Encrypted Encoder | Encrypted Predictor | End-to-End | Open Source | Crypto technique | Computation object | First public | Venue | Link/evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CryptoNets (Dowlin et al. 2016) | No | Yes (leveled HE) | N/A (no JEPA) | N/A (no JEPA) | Yes (own task) | Unclear | Leveled HE + polynomial activations | CNN classification (MNIST) | 2016-06-19 | ICML 2016 (PMLR 48) | [PMLR](http://proceedings.mlr.press/v48/gilad-bachrach16.html) |
| Gazelle (Juvekar et al. 2018) | No | Partial (HE + garbled circuits) | N/A (no JEPA) | N/A (no JEPA) | Yes (own task) | Unclear | HE + GC hybrid | CNN inference | 2018-01-16 | USENIX Security 2018 | [arXiv](https://arxiv.org/abs/1801.05507) |
| zkCNN (Liu et al. 2021) | No | No (ZK) | N/A (no JEPA) | N/A (no JEPA) | N/A (integrity proof) | Unclear | Zero-knowledge proofs | CNN prediction integrity | 2021-06 | ACM CCS 2021 | [DOI](https://doi.org/10.1145/3460120.3485379) |
| THE-X (Chen et al. 2022) | No | Yes (HE; CKKS-based) | N/A (no JEPA) | N/A (no JEPA) | Yes (own task) | Unclear | HE + polynomial/approx. transformer layers | BERT-family text inference | 2022-06-01 | Findings of ACL 2022 | [arXiv](https://arxiv.org/abs/2206.00216); [DOI](https://doi.org/10.18653/v1/2022.findings-acl.277) |
| Iron (Hao et al. 2022) | No | Partial (HE + MPC) | N/A (no JEPA) | N/A (no JEPA) | Yes (own task) | Yes | HE + MPC hybrid protocols | BERT/GPT inference | 2022-11-28 | NeurIPS 2022 | [proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/64e2449d74f84e5b1a5c96ba7b3d308e-Abstract.html); [code](https://github.com/xingpz2008/Iron) |
| PrivFormer (Akimoto et al. 2023) | No | No (MPC) | N/A (no JEPA) | N/A (no JEPA) | Yes (own task) | Unclear | 3-party honest-majority MPC; Performer attention | BERT/Transformer inference | 2023-07-01 | IEEE EuroS&P 2023 | [DOI](https://doi.org/10.1109/EuroSP57164.2023.00031) |
| MPCViT (Zeng et al. 2023) | No | No (MPC) | N/A (no JEPA) | N/A (no JEPA) | Yes (own task) | Yes | MPC + architecture search | ViT classification | 2022-11-25 | ICCV 2023 | [arXiv](https://arxiv.org/abs/2211.13955); [code](https://github.com/PKU-SEC-Lab/mpcvit) |
| BOLT (Pang et al. 2024) | No | Partial (HE + MPC) | N/A (no JEPA) | N/A (no JEPA) | Yes (own task) | Yes | BFV HE for MatMul + MPC for nonlinearities | BERT inference | 2024-05-19 | IEEE S&P 2024 | [DOI](https://doi.org/10.1109/SP54263.2024.00130); [code](https://github.com/Clive2312/BOLT) |
| CipherFormer (Wang & Kuang 2024) | No | Partial (HE + GC) | N/A (no JEPA) | N/A (no JEPA) | Yes (own task) | Unclear | HE + garbled circuits; low round complexity | Text classification | 2024-03-25 | CSCWD 2024 | [arXiv](https://arxiv.org/abs/2403.16860); [DOI](https://doi.org/10.1109/CSCWD61410.2024.10580655) |
| NEXUS (Zhang et al. 2025) | No | Yes (RNS-CKKS) | N/A (no JEPA) | N/A (no JEPA) | Yes (own task) | Yes | Non-interactive HE; SIMD compression/folding; secure Argmax | BERT-based transformer inference | 2024-01-31 | NDSS 2025 | [DOI](https://doi.org/10.14722/ndss.2025.230868); [code](https://github.com/zju-abclab/NEXUS) |
| PowerFormer (Park et al. 2025) | No | Yes (HE) | N/A (no JEPA) | N/A (no JEPA) | Yes (own task) | Unclear | HE + distilled linear/power approximations | Language-model inference | 2024-09-12 | ACL 2025 | [ACL](https://aclanthology.org/2025.acl-long.543/); [ePrint 2024/1429](https://eprint.iacr.org/2024/1429) |
| BLB (Xu et al. 2025) | No | Partial (CKKS + MPC) | N/A (no JEPA) | N/A (no JEPA) | Yes (own task) | Unclear | Hybrid CKKS/MPC; layer fusion; CKKS–MPC conversion | BERT/GPT inference | 2025-08-27 | USENIX Security 2025 | [arXiv](https://arxiv.org/abs/2508.19525) |
| CipherFlow (Zhang et al. 2026) | No | Partial (HE/MPC compiler) | N/A (no JEPA) | N/A (no JEPA) | Yes (own task) | Yes | Compiler auto-plans HE/MPC placement and conversions | BERT-base, ViT-B/16 secure inference | 2026-11-01 | NeurIPS 2026 | [arXiv](https://arxiv.org/abs/2611.01450); [code](https://github.com/loopleap-lab/CipherFlow) |
| MOAI (Zhang et al. 2026) | No | Yes (HE) | N/A (no JEPA) | N/A (no JEPA) | Yes (own task) | Stated | Non-interactive HE; rotation-free softmax/LayerNorm | Transformer inference (BERT, LLaMA-3-8B) | 2026-11-10 | ICLR 2026 | [arXiv](https://arxiv.org/abs/2611.13641) |
| Cloud-based MPC with Encrypted Data (Alexandru et al. 2018) | No | Partial (partially homomorphic) | N/A (no JEPA/vision) | N/A (linear MPC) | Yes for linear MPC (own task) | Unclear | Partially homomorphic encryption; client-server/two-server MPC | Linear model-predictive control | 2018-03-27 | IEEE CDC 2018 | [arXiv](https://arxiv.org/abs/1803.09891) |
| Encrypted RL policy synthesis (Suh et al. 2025) | No | Yes (CKKS + bootstrapping) | N/A (no JEPA/vision) | N/A (RL policy/value; not JEPA) | Yes for policy synthesis (own task) | Unclear | FHE with bootstrapping; relative-entropy-regularized RL | RL policy/value synthesis | 2025-06-14 | IEEE Control Systems Letters 2025 | [arXiv](https://arxiv.org/abs/2506.12358); [DOI](https://doi.org/10.1109/LCSYS.2025.3578573) |
| Encrypted MPC (Holaza et al. 2026) | No | Yes (FHE) | N/A (no JEPA/vision) | N/A (explicit MPC control law) | Yes for control (own task) | Unclear | FHE polynomial approximation of explicit MPC law | Nonlinear/lab-scale MPC | 2026-07-23 | arXiv:2607.21136 | [arXiv](https://arxiv.org/abs/2607.21136) |
| HE-RNN MPC (Kong et al. 2026) | No | Yes (HE) | N/A (no visual JEPA encoder) | Yes (encrypted RNN dynamics; not JEPA) | Yes for process control (own task) | Unclear | HE-RNN with Chebyshev activations + MPC | Encrypted RNN modeling and predictive control | 2026-02-18 | Control Engineering Practice 2026 | [DOI](https://doi.org/10.1016/j.conengprac.2026.106848) |

## 9. Positioning of CryptoJEPA

**What is already prior art.** CKKS and OpenFHE; FHE-friendly transformer inference; hybrid HE/MPC/GC private inference; packed/SIMD matrix multiplication and nonlinear approximations; two-party semi-honest private inference; JEPA architectures (I-JEPA/V-JEPA/V-JEPA 2/VL-JEPA/LeJEPA/LeWM); and the general idea of combining privacy mechanisms with SSL or world models (Lensemble, BYOL privacy, EMF, genomic FHE autoencoder). Any of these alone is not novel.

**What remains genuinely novel in CryptoJEPA (on the current evidence).** The specific end-to-end systemization and evaluation of a JEPA's visual encoding *and* action-conditioned latent prediction under CKKS, with a two-party semi-honest server that sees only ciphertexts and never receives the secret key, inputs, actions, or intermediate latents. Within that, the project's JEPA-specific co-design (FHE-friendly quadratic attention, additive action conditioning without LayerNorm/softmax, packed token layouts, shared latent-state reuse and multi-action packing, and error decomposition across plaintext/FHE/adaptation) is the distinguishing engineering contribution. The audit found no prior work that implements this combination or evaluates it on a JEPA.

**What CryptoJEPA should not claim (or must scope carefully).**

1. **Not the first FHE transformer/private inference system.** NEXUS, PowerFormer, BOLT, BLB, CipherFlow, etc. already do encrypted transformer/LLM inference. CryptoJEPA's novelty is the JEPA interface and end-to-end latent-prediction pipeline, not FHE inference in general.
2. **Not encrypted JEPA *training*.** Lensemble studies federated JEPA training with privacy primitives; CryptoJEPA targets inference. Do not imply training privacy.
3. **Not a full encrypted LeWorldModel (v0.1).** The design states that official LeWM is reproduced in *plaintext* (M1) and is out of scope for FHE in v0.1; the FHE model is CryptoJEPA-Tiny. Claims must be scoped to the model actually evaluated (CryptoJEPA-Tiny), not to "FHE LeWorldModel" or "FHE V-JEPA 2". A final audit should re-check whether M2/M3 extend this.
4. **Not encrypted planning/rollout unless implemented.** The target is encrypted next-latent prediction (with optional multi-step rollout/experiment); if planning/goal scoring is not run under encryption and evaluated, do not claim encrypted planning or encrypted MPC. If multi-action scoring is implemented, distinguish it from full planning.
5. **Target encoder is training-only in the current design.** The deployed encrypted path is visual context encoder + action encoder + predictor. The target encoder (EMA) is used for training targets; do not claim an encrypted target encoder at inference unless it is actually part of the evaluated protocol. This is consistent with standard JEPA practice.
6. **"First" must remain "to the best of our knowledge".** The audit supports the statement "to the best of our knowledge, based on the search below, no prior work implements end-to-end FHE inference for a JEPA" as of 2026-12-15. It does not support an absolute, context-free "first ever" claim; concurrent work may appear, and the search has access limitations documented in `novelty_audit.md`.

**Likely reviewer comparisons and how to address them.** (i) BYOL privacy (Riad et al. 2025): BYOL is not a JEPA; HE is simulated gradient aggregation, not encrypted inference. (ii) Lensemble: federated JEPA *training*, no FHE, no live secure aggregation. (iii) Poly-GRACE/EMF/genomic FHE autoencoder: SSL/representation learning, but no JEPA, no action conditioning, and (for Poly-GRACE/EMF) no FHE/end-to-end encrypted inference. (iv) Generic FHE transformer systems: no JEPA architecture, no latent predictor, no action-conditioned rollout. (v) "Homomorphic World Models" (Naoumi et al. 2026): "homomorphic" is Lie-algebraic, not encryption. (vi) 7steps-app: encrypted weights at rest/local inference, not FHE. Including these explicitly in the paper's related work and boundary table will make the novelty claim more credible.

**Positioning sentence (recommended, pending final audit):**

> To the best of our knowledge, CryptoJEPA is the first end-to-end FHE inference system for a JEPA: a two-party, semi-honest CKKS pipeline that evaluates a JEPA's visual context encoder, action encoder, and action-conditioned latent predictor directly on encrypted observations and actions, leaving inputs, actions, and intermediate latent states hidden from the server, and demonstrates this on CryptoJEPA-Tiny (with an official LeWorldModel plaintext reproduction reported separately).

This sentence deliberately avoids claiming (a) encrypted training, (b) encrypted full LeWM, or (c) encrypted planning, unless those are actually implemented and evaluated by release.

## 10. Closest prior work — what each does *not* do

To make the boundary explicit:

- **Lensemble** does not use FHE, does not encrypt the encoder/predictor for inference, and does not claim live secure aggregation/DP or implemented contribution proofs.
- **BYOL privacy** does not implement a JEPA, does not encrypt the encoder/predictor, and uses HE only for simulated gradient aggregation; no encrypted inference evaluation.
- **Poly-GRACE** does not implement a JEPA, does not run encrypted inference, and does not evaluate under HE.
- **EMF** uses JPEG-compliant encryption, not FHE; it performs image retrieval, not JEPA action-conditioned latent prediction.
- **Genomic FHE autoencoder** is FHE + SSL but not visual, not action-conditioned, and not a JEPA.
- **HE CXR** does not encrypt the VQGAN visual encoder; it encrypts a latent classifier only.
- **Federated ViT + HE** does not encrypt the ViT encoder; it encrypts [CLS] tokens for aggregation and a classifier.
- **HE-RNN MPC / encrypted MPC / FHE RL** do not implement a visual JEPA; they encrypt low-dimensional process/control models and are not trained as JEPA world models.
- **NEXUS, PowerFormer, THE-X, Iron, BOLT, CipherFormer, BLB, CipherFlow, MOAI, MPCViT, PrivFormer** do not implement or evaluate a JEPA; they target classification/language/vision transformer inference.
- **JEPA security/privacy/verification works** (Spoofing LeWM, When the World Lies, round-trip, GAIT, DWM, JEPA-Prune, I-JEPA inversion, Kharoh/jepa-privacy) do not provide encrypted inference; they study attacks, verification, watermarking, or PII mitigation.
- **Nsoh (2026)** uses ZKP for authorization, not to prove or hide JEPA inference.
- **7steps-app** encrypts weights at rest (AES-GCM) and runs plaintext local inference; it is not FHE and not server-side encrypted inference.
- **"Homomorphic World Models" / "Homomorphic SSL"** are algebraic/equivariant, not homomorphic encryption.

## 11. Notes on venue and evidence status

- **I-JEPA:** CVPR 2023 (CVF pages 15619–15629; IEEE DOI 10.1109/CVPR52729.2023.01499). The arXiv comment says ICCV; treat CVPR as authoritative.
- **V-JEPA:** TMLR 2024; arXiv:2404.08471. The brief's suggested arXiv:2404.13501 is *not* V-JEPA; it is a different paper on LLM-agent memory. Verify IDs before citing.
- **V-JEPA 2:** arXiv:2506.09985; no formal peer-reviewed venue verified as of audit; OpenReview indexes it as CoRR 2025. V-JEPA 2-AC is the action-conditioned world model.
- **VL-JEPA:** ICLR 2026 Poster; arXiv:2512.10942; first public 2025-12-11.
- **LeJEPA/SIGReg:** arXiv:2511.08544; no formal venue verified; code at `galilai-group/lejepa`.
- **LeWorldModel:** NeurIPS 2026 poster; arXiv:2603.19312; code at `lucas-maes/le-wm`.
- **OpenFHE:** WAHC 2022, pp. 53–63; ePrint 2022/915.
- **CKKS:** ASIACRYPT 2017, LNCS 10624, pp. 409–437; ePrint 2016/421.
- **NEXUS:** system name for "Secure Transformer Inference Made Non-interactive" (NDSS 2025; ePrint 2024/136; code `zju-abclab/NEXUS`).
- **PowerFormer:** ACL 2025; ePrint 2024/1429; ACL pages 11090–11111.
- **PrivFormer:** "Privformer: Privacy-preserving Transformer with MPC" (EuroS&P 2023), not a "hybrid backpropagation" paper.
- **CipherFormer:** CSCWD 2024; arXiv:2403.16860.
- **Open-source status:** verified repositories are linked in the tables; "Stated" means the paper claims a release but the URL was not independently verified; "Unclear" means no code was found. Absence of a repository link is not evidence that no code exists.
- **Ablation/verification caution:** Some 2026 works are very recent (e.g., 7steps-app created 2026-12-14; GAIT 2026-12-08). Venue, peer-review, and artifact status may change; re-check before release.
