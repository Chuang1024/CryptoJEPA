# CryptoJEPA Novelty Audit

**Audit completed:** 2026-12-15T16:45:00+08:00 (Asia/Shanghai)  
**Search closed:** 2026-12-15T16:36:39+08:00 (last raw query timestamp)  
**Auditor:** independent literature & novelty auditor (literature review; no CryptoJEPA implementation work)  
**Claim under audit (project brief):**

> "To the best of our knowledge, CryptoJEPA is the first end-to-end fully homomorphic inference system for Joint-Embedding Predictive Architectures (JEPAs), enabling latent-state prediction directly from encrypted visual observations and encrypted actions without revealing intermediate representations to the server."

**Project context reviewed:** `README.md`, `AGENTS.md`, `docs/design.md`, `PROGRESS.md` (M0; target design: two-party semi-honest CKKS; client encrypts observations/actions; server evaluates context encoder, action encoder, and action-conditioned predictor over ciphertexts; target encoder is training-only; v0.1 FHE target is CryptoJEPA-Tiny; official LeWorldModel is reproduced in plaintext only). This audit assesses the *target contribution*; no FHE results existed at audit time, and no implementation claims are verified here. A final audit must be repeated before release and before camera-ready submission.

**Companion artifacts:** [`search_log.md`](search_log.md), [`search_log.jsonl`](search_log.jsonl) (324 raw query entries; 313 unique query strings; timestamps, sources, counts), [`refs_verified.csv`](refs_verified.csv) (49 verified references), [`references.bib`](references.bib), [`related_work.md`](related_work.md) (full comparison tables and positioning).

---

## 1. Executive verdict

**No direct prior work found.** To the best of our knowledge, based on the search below, **no prior work implements end-to-end FHE inference for a JEPA** — i.e., no paper or public repository was found that evaluates a JEPA's visual encoder *and* action-conditioned latent predictor on encrypted observations/actions under FHE/CKKS, with the server unable to see inputs, actions, or intermediate latents.

**Confidence:**

- **High** that no direct prior work exists in the indexed literature we could search (arXiv, IACR ePrint, OpenAlex, OpenReview, GitHub, web search; 2016–2026-12-15; especially 2025–2026 concurrent work).
- **Moderate** in an absolute "first ever" sense: Google Scholar, Semantic Scholar, DBLP, Crossref batch verification, and unauthenticated GitHub code search were unavailable or rate-limited; some paywalled full texts were read only via abstracts/publisher metadata; concurrent work may be unindexed or unpublished; terminology varies. See §8.

**Strongest near misses (none is an encrypted JEPA inference system):**

1. **Lensemble** (Bakhta, 2026, GitHub/spec) — federated, action-conditioned JEPA training with DP/secure-aggregation *primitives*; its own README states there is no current end-to-end secure-aggregation/DP claim, the live coordinator commits from visible deltas, and cryptographic proofs are deferred. No FHE; no encrypted inference.
2. **BYOL privacy framework** (Riad et al., IEEE COMPSAC 2025) — BYOL (not JEPA) + FL + DP + PySEAL **simulated encrypted gradient aggregation**; full text shows HE only on final-layer gradients, not encrypted inference; no action-conditioned JEPA.
3. **Poly-GRACE** (Pandey, 2025, arXiv) — HE-compatible polynomial graph SSL; no actual encrypted execution reported; not JEPA.
4. **EMF** (Kabir et al., JVCIR 2026) — encrypted-domain SSL for image retrieval using **JPEG-compliant encryption**, not FHE; not JEPA; no action-conditioned latent prediction.
5. **Genomic FHE autoencoder** (Pratapa & Essex, 2024) — real FHE + self-supervised autoencoder, but for genotype imputation; no visual encoder, actions, or JEPA.
6. **HE CXR / Federated ViT + HE** (Kim et al. 2025; Amin et al. 2026) — CKKS applied only to a latent classifier or to [CLS] tokens; visual encoder stays plaintext; no JEPA.
7. **HE-RNN MPC / encrypted MPC / FHE RL** (Kong et al. 2026; Alexandru et al. 2018; Suh et al. 2025; Holaza et al. 2026) — encrypted low-dimensional process dynamics/control; not visual JEPA world models.
8. **NEXUS / PowerFormer / THE-X / Iron / BOLT / CipherFormer / BLB / CipherFlow / MOAI** — generic FHE/hybrid transformer inference and compilers; no JEPA architecture, latent predictor, or action conditioning.
9. **Nsoh (Electronics 2026)** — JEPA-driven behavioral identity engine + ZK proofs in an **authorization** protocol; no encrypted JEPA inference.
10. **7steps-app** (GitHub, 2026-12-14) — "encrypted on-device H-JEPA" uses AES-GCM-encrypted weights at rest and plaintext local WASM inference; not FHE, not two-party inference.
11. **Net-JEPA / WiFi-JEPA / PhysRF-WorldJEPA / JEPA-Prune** — "privacy" is domain-level (encrypted network traffic, camera-free sensing, PII pruning); JEPA runs on plaintext data; no FHE.
12. **Nsoh / Lensemble** are also the only JEPA+ZKP-adjacent hits; neither proves or hides JEPA inference.

**No prior use of the name "CryptoJEPA" was found** in publications, arXiv, ePrint, OpenAlex, OpenReview, or independent repositories. GitHub repository search returned only the project's own repository (`Chuang1024/CryptoJEPA`, created 2026-12-15, no description/README at audit time), which is not prior art. GitHub search did find an "encrypted on-device H-JEPA" app (7steps, 2026-12-14), which prompted full source inspection and is not FHE (§6.8).

**Verdict sentence for the paper (recommended, subject to final audit):**

> "To the best of our knowledge, based on the search described in this audit, no prior work implements end-to-end FHE inference for a JEPA."

This is a negative claim based on a finite search, not a proof of absence. The project should repeat the audit before release and use "to the best of our knowledge" language; see §9.

---

## 2. Direct-competitor criteria used

A work was counted as a **direct competitor** only if it met all three criteria:

1. **JEPA architecture:** implements or evaluates a JEPA-family model with a visual context encoder, a target encoder (EMA or shared) and a latent predictor, or an action-conditioned latent world model in the JEPA family (e.g., V-JEPA 2-AC, LeWM). A generic transformer/CNN, a BYOL-style predictor, or a JEPA used only as an auxiliary objective is not enough.
2. **Encrypted inference:** encrypts both the visual encoding and the action-conditioned latent prediction such that the server does not observe the raw inputs, actions, or intermediate latents.
3. **End-to-end:** provides an end-to-end encrypted inference evaluation for that JEPA pipeline (including the action condition and latent output, not just a final classifier).

A *near-miss* meets one or two criteria or is adjacent in problem setting but fails a defining criterion (e.g., training-only, simulated HE, encoder plaintext, no action conditioning, no JEPA). The full comparison tables are in [`related_work.md`](related_work.md); Table 1 there covers JEPA-adjacent/encrypted SSL/vision/privacy works and Table 2 covers private-inference/encrypted-control foundations.

**Why the criteria matter:** the claimed contribution is not "use FHE for a transformer" (already done) or "use JEPA for a privacy-adjacent task" (already done); it is the end-to-end encrypted JEPA inference pipeline. Without criteria (1)–(3), generic private ViT inference, BYOL privacy, or Lensemble could be miscounted as competitors.

---

## 3. Search coverage and methodology

**Sources searched:** arXiv API (title/abstract/comment Boolean queries; 63 queries), IACR ePrint (22 queries), OpenAlex (title/abstract 41 queries + fulltext 12 probes), OpenReview API2 `/notes/search` (19 queries, source=forum), GitHub repository search (12 queries) + repository/README/source inspection, and web_search (21 batches, 149 query entries; exact brief strings plus synonyms, venue verification, provenance, Chinese-language and patent probes). ML venue coverage used OpenReview for ICLR 2026/NeurIPS 2026/ICML 2026 (and ICLR 2027 submissions) plus OpenAlex/web_search for CVPR/ECCV/AAAI; systems/security venues were covered through ePrint, DOI/publisher records, OpenAlex, and web_search. No dedicated IEEE Xplore/ACM DL/USENIX/Springer search APIs were used (publisher pages were often bot-blocked). Semantic Scholar, DBLP, Google Scholar, and Crossref batch verification were attempted and failed/limited; substitutions are documented in [`search_log.md`](search_log.md).

**Date coverage:** classic foundations 2016–2024; JEPA literature 2022–2026; intensive 2025–2026 concurrent-work sweep through 2026-12-15 (arXiv entries through 2026-12-14/15; ePrint through 2026-12-12; OpenReview 2026 venues and ICLR 2027 submissions; GitHub through 2026-12-14).

**Exact-query coverage:** all 30 search strings from the project brief were run verbatim on OpenAlex and web_search and mapped to explicit Boolean queries on arXiv (30 × 3 = 90 coverage runs), plus many Boolean/synonym variants. The brief's exact strings were also mapped to targeted ePrint/OpenReview/GitHub queries. Coverage confirmation and per-source counts are in [`search_log.md`](search_log.md) §2–§8.

**Query design:** for arXiv, natural-language brief strings were translated to Boolean queries over title/abstract terms (e.g., `all:JEPA AND all:homomorphic AND all:encryption`, `all:"fully homomorphic" AND all:"world model"`); the exact literal strings were used on OpenAlex (`title_and_abstract.search`) and web_search. For OpenAlex, a second `fulltext.search` sweep was run because title/abstract search can miss papers that mention JEPA+FHE only in the body; results were screened manually (OpenAlex fulltext is noisy due to polysemous terms). OpenReview exact quoted phrases for JEPA+crypto combinations returned zero; broad single-term sweeps for `homomorphic`/`encrypted`/`"fully homomorphic"` were filtered locally for JEPA/world-model/SSL/latent topics. GitHub repository search cannot search README/code; we supplemented with web_search `site:github.com` and manual inspection of all relevant hits.

**What was read beyond abstracts:** Lensemble README/SPEC/RFC-0006; full NSF PAR text for the BYOL privacy paper; PDFs for Poly-GRACE, Dynamic Watermarking+LDN, When the World Lies, HE CXR, Federated ViT+HE, CipherFlow, and others; abstracts/full texts for all closest candidates; repository source/manifests for 7steps-app, Net-JEPA, Lensemble, Kharoh/jepa-privacy, I-JEPA-Inversion-Attacks; publisher/ePrint/ACL/CVF records for classic references. See [`search_log.md`](search_log.md) §10.

**Reference verification:** 49 references in `refs_verified.csv`; every entry cross-checked against at least one authoritative source (arXiv API, ePrint, DOI/publisher, ACL Anthology, CVF, OpenReview, GitHub API, or a combination). Corrections found during verification are listed in §7.

---

## 4. Closest works: functional boundary

| Work | Closest aspect | What it actually does | Why it is not a direct competitor |
|---|---|---|---|
| **Lensemble** (Bakhta, 2026; GitHub/spec) | Action-conditioned JEPA + privacy/cryptography-adjacent goals | Federated training of a JEPA world model; DP/secure-aggregation building blocks; proof roadmap | Training-only; no FHE; README says live secure aggregation/DP is not claimed; no encrypted encoder/predictor inference. |
| **BYOL privacy** (Riad et al., COMPSAC 2025) | Privacy-preserving SSL with a target network/predictor on images | BYOL + FL + DP + PySEAL-simulated HE gradient aggregation; classification | BYOL is not a JEPA; HE only simulates gradient aggregation; no encrypted inference, no action conditioning. |
| **Poly-GRACE** (Pandey, 2025) | HE-compatible SSL | Polynomial GCN + contrastive loss; graph node classification | No JEPA; no encrypted execution reported (HE-compatibility analysis); no action-conditioned prediction. |
| **EMF** (Kabir et al., JVCIR 2026) | Encrypted-domain SSL | JPEG-encrypted image retrieval; encrypted masked modeling + momentum contrastive learning | JPEG syntax-preserving encryption, not FHE; retrieval, not JEPA latent prediction. |
| **Genomic FHE autoencoder** (Pratapa & Essex, 2024) | FHE + self-supervised learning | FHE autoencoder for genotype imputation | Genomic tabular data; no visual encoder, actions, or JEPA. |
| **HE CXR** (Kim et al., 2025) | FHE vision with latent compression | Client VQGAN compression (plaintext) + CKKS CNN classifier | Visual encoder not encrypted; classification only; no JEPA. |
| **Federated ViT + HE** (Amin et al., 2026) | HE + vision transformer | CKKS on [CLS] tokens for aggregation; encrypted classifier | ViT encoder is plaintext client-side; no JEPA; no action-conditioned predictor. |
| **HE-RNN MPC** (Kong et al., 2026) / encrypted MPC / FHE RL | Encrypted dynamics models and control | HE-RNN + MPC for nonlinear process control; FHE RL/control | Low-dimensional process control/RL; no visual JEPA encoder, latent action-conditioned predictor, or planning over visual latents. |
| **NEXUS, PowerFormer, THE-X, Iron, BOLT, CipherFormer, BLB, CipherFlow, MOAI** | Encrypted transformer inference | BERT/GPT/ViT private inference, hybrid HE/MPC/GC, compilers | No JEPA architecture, no action-conditioned latent prediction, no JEPA evaluation. |
| **Nsoh (2026)** | JEPA + zero-knowledge proofs | JEPA behavioral identity assurance + ZKP/DP authorization | ZKP is for authorization/audit, not JEPA inference; no encrypted JEPA. |
| **7steps-app** (2026) | "Encrypted on-device H-JEPA" | AES-GCM encrypted weights at rest; local WASM H-JEPA | Not FHE; plaintext local inference; not two-party encrypted computation. |
| **Net-JEPA / WiFi-JEPA / PhysRF-WorldJEPA / JEPA-Prune** | "Privacy-preserving JEPA" | JEPA on encrypted network traffic / camera-free sensing / PII pruning | "Privacy" is domain-level or a defense use of JEPA; no cryptographic inference or FHE. |

Full details and required comparison columns are in [`related_work.md`](related_work.md) Tables 1–2.

---

## 5. Candidate and near-miss analysis

### 5.1 The JEPA + cryptography space

The only JEPA-plus-cryptography projects found are:

- **Lensemble** (federated JEPA training; DP/secure-aggregation primitives; deferred proofs; no FHE). This is the closest *project* to the JEPA+cryptography theme, but it is a training/federated-learning effort. Its own status table is explicit that the live privacy path is not an end-to-end secure-aggregation/DP release, and the proof layer has no cryptographic proof yet. It does not encrypt the encoder or predictor for inference, and does not use CKKS/FHE.
- **Nsoh (2026)** (JEPA behavioral engine; ZKP used in an authorization protocol). This is JEPA + ZK in the same *system*, but not JEPA inference privacy; no encrypted encoder/predictor and no proof of JEPA computation.
- **7steps-app** (encrypted on-device H-JEPA; AES-GCM weights at rest). Source inspection shows the weights are decrypted on-device and executed in WASM; there is no homomorphic computation and no server-side encrypted inference.
- **Net-JEPA / WiFi-JEPA / PhysRF-WorldJEPA / JEPA-Prune** (JEPA for privacy). Privacy is a domain property or a post-hoc defense; JEPA computation is plaintext.
- **JEPA security/privacy attacks** (I-JEPA inversion; Kharoh/jepa-privacy; Spoofing LeWM; When the World Lies; round-trip; GAIT; Dynamic Watermarking+LDN, DWM). These show risk and verification needs but provide no cryptographic privacy; none is FHE.

No paper or repository combines a working JEPA implementation with FHE/CKKS encrypted inference for both visual encoding and action-conditioned latent prediction.

### 5.2 The FHE + SSL space

We specifically inspected this because an "FHE + self-supervised vision" paper would be the most plausible near-competitor. Found:

- **FHE + SSL exists** in the strict sense for **genomic autoencoders** (Pratapa & Essex 2024), and **HE-compatible SSL** exists for graphs (Poly-GRACE 2025), but neither is JEPA, visual, or action-conditioned; Poly-GRACE does not report encrypted execution.
- **Encrypted-domain SSL** for images exists (EMF 2026), but uses JPEG syntax-preserving encryption rather than FHE and performs retrieval rather than JEPA prediction.
- **HE + vision** exists (HE CXR 2025; Fed ViT 2026), but the visual encoder runs on plaintext client data; only a classifier or [CLS] tokens are encrypted.
- **"Homomorphic SSL"** (Keller et al., TMLR 2023) is a title-level false friend: "homomorphic" is algebraic/equivariant, not encryption.
- **BYOL privacy** (Riad et al. 2025) is the closest vision-SSL privacy work, but BYOL is not JEPA, HE is simulated for gradient aggregation, and no encrypted inference is evaluated.

Thus the specific object — **encrypted action-conditioned latent prediction from encrypted visual observations**, in a JEPA — remains unclaimed.

### 5.3 The FHE + world-model/dynamics space

No FHE visual world-model/JEPA paper was found. Search results for "FHE world model", "homomorphic world model", "encrypted world model", "FHE latent world model", "FHE latent dynamics", and "FHE + action-conditioned prediction" returned either:

- **non-FHE encrypted control/dynamics** (HE-RNN MPC, encrypted MPC, FHE RL); low-dimensional process/control models, not visual JEPA;
- **false friends** ("Homomorphic World Models" by Naoumi et al. 2026 uses Lie-algebraic latent transitions, not encryption);
- **JEPA-world-model security/privacy** works without cryptography (attacks, backdoors, watermarking, verification);
- **generic FHE transformer/private inference** without a world model.

The phrase "world model" is extremely broad; we also searched "latent world model + encrypted/privacy/homomorphic/secure", "action-conditioned + encrypted/homomorphic/privacy", "privacy-preserving model-based RL", "secure/confidential world model", and "JEPA + homomorphic/encrypted/CKKS". No direct hit.

### 5.4 Generic FHE transformer/private inference

The FHE transformer literature is mature but remains generic or classification-focused: THE-X, Iron, BOLT, NEXUS, PowerFormer, CipherFormer, BLB, CipherFlow, MOAI; MPCViT/PrivFormer for MPC; zkCNN for ZK integrity. CipherFlow (NeurIPS 2026) is a compiler that takes an AI computation graph and chooses HE/MPC placement; it evaluates BERT-base and ViT-B/16 only. It could *in principle* be used to compile a JEPA graph, but it does not implement or evaluate a JEPA and is not a JEPA system. This is the strongest generic-infrastructure boundary: CryptoJEPA's claim should be about the JEPA-specific end-to-end pipeline and evaluation, not about generic FHE inference, which is prior art.

### 5.5 "CryptoJEPA-like" systems under other names

- **Lensemble** — "federated, end-to-end JEPA world models ... verifiable by construction"; training-only, no FHE, deferred proofs.
- **7steps-app** — "encrypted on-device H-JEPA"; AES-GCM weights at rest, local plaintext WASM inference.
- **Net-JEPA** — JEPA for encrypted network traffic; plaintext JEPA inference.
- **BYOL privacy / EMF / Poly-GRACE / FHE autoencoder** — encrypted/HE SSL, but no JEPA (or no FHE).
- **CryptoJEPA** — only the project's own repository (created 2026-12-15); no independent prior use of the name.

---

## 6. Explicit answers to the project's boundary cases

**(a) "JEPA for privacy" vs "cryptography for JEPA".**

- *JEPA for privacy* exists: Net-JEPA (JEPA on encrypted network traffic, no payload decryption), WiFi-JEPA and PhysRF-WorldJEPA (camera-free/privacy-preserving sensing), and JEPA-Prune (JEPA-guided PII pruning). In these, "privacy" is a data-domain property or a use of JEPA as a privacy defense; JEPA inference remains plaintext.
- *Cryptography for JEPA* is essentially absent for inference: Lensemble uses federated-training privacy primitives (not FHE inference, not live secure aggregation); Nsoh uses ZKP for authorization; 7steps encrypts weights at rest. No prior work encrypts JEPA inference end-to-end.
- **Boundary verdict:** no direct competitor. CryptoJEPA is on the "cryptography for JEPA" side, not the "JEPA for privacy" side.

**(b) JEPA + zero-knowledge proofs.**

- Nsoh (Electronics 2026): JEPA-driven behavioral identity engine; ZK proofs + DP/federated policy evaluation in the **authorization** protocol. It does not prove a JEPA inference and does not encrypt JEPA inference.
- Lensemble: "verifiable by construction" is a roadmap; RFC-0006 (Verifiable Contribution) is explicitly **Draft · Phase 2 (Deferred)**, with no cryptographic proof of honest participant computation yet.
- zkCNN (generic ZK ML) proves/verifies CNN predictions; no JEPA.
- **Boundary verdict:** no prior JEPA inference ZKP; no FHE+ZK JEPA system. ZK-JEPA inference remains open (though not the CryptoJEPA claim). CryptoJEPA should not claim ZK properties.

**(c) Encrypted MPC / RNN prediction / RL (not JEPA).**

- Alexandru et al. (CDC 2018): partially HE cloud MPC for linear systems.
- Kong et al. (Control Engineering Practice 2026): HE-RNN trained/evaluated on ciphertext with Chebyshev activations + MPC for nonlinear process control.
- Suh et al. (IEEE L-CSS 2025): FHE with bootstrapping for RL policy synthesis; Holaza et al. (2026): FHE explicit MPC.
- **Boundary verdict:** these encrypt low-dimensional process/control or RL computations; none is a visual JEPA, none has an action-conditioned latent predictor over image latents, and none claims encrypted JEPA inference. They are boundary evidence for "encrypted dynamics models," not competitors.

**(d) Encrypting only the visual encoder.**

- No JEPA encoder-only encrypted system was found. Generic private ViT inference (MPCViT, etc.) encrypts the ViT computation for classification, not a JEPA encoder-only pipeline; HE CXR encrypts the classifier after plaintext VQGAN compression; Fed ViT+HE encrypts only [CLS] tokens; EMF encrypts JPEG-domain features.
- **Boundary verdict:** no direct prior work. CryptoJEPA's target goes beyond encoder-only encryption by also running the action encoder and latent predictor over ciphertexts; if the project later evaluates only encoder encryption, that would fail to distinguish it from partial-encryption near-misses.

**(e) Generic FHE transformer inference that never implements/evaluates a JEPA.**

- NEXUS, PowerFormer, THE-X, Iron, BOLT, CipherFormer, BLB, CipherFlow, MOAI, MPCViT, PrivFormer, and classic CryptoNets/Gazelle all perform encrypted inference, but for CNNs/transformers/LLM classification or generation. None implements a JEPA's context/target encoder, action encoder, latent predictor, or latent rollout; none evaluates a JEPA architecture. CipherFlow (NeurIPS 2026) is generic enough to be a compiler candidate, but its evaluation is BERT/ViT only.
- **Boundary verdict:** generic FHE transformer inference is **prior art** and must be cited as such; it is not a direct competitor to the JEPA-specific claim. It does, however, raise the bar for CryptoJEPA's novelty: the paper must show JEPA-specific end-to-end evaluation, not merely "we can run a ViT under CKKS."

**(f) FHE + world models or dynamics models.**

- No FHE visual world-model/JEPA paper found. Closest are encrypted process-control RNNs/MPC and FHE RL (above), plus "Homomorphic World Models" (Naoumi et al. 2026) where "homomorphic" is Lie-algebraic and not FHE.
- World-model *security* work (Spoofing LeWM, When the World Lies, round-trip, GAIT, DWM) and surveys/roadmaps discuss privacy/security but do not implement FHE inference.
- **Boundary verdict:** no direct prior work. This is the core gap CryptoJEPA addresses.

**(g) FHE + self-supervised learning.**

- Genuine FHE+SSL: genomic autoencoder (Pratapa & Essex 2024) — not visual/action/JEPA.
- HE-compatible SSL: Poly-GRACE (2025) — graph SSL, no encrypted execution/JEPA.
- Encrypted-domain SSL: EMF (2026) — JPEG encryption, retrieval, not FHE/JEPA.
- Partial/simulated: BYOL privacy (2025) — FL+DP+PySEAL simulated gradient aggregation, no encrypted inference, not JEPA.
- HE vision inference: HE CXR (2025), Fed ViT+HE (2026) — classifier/token encryption, plaintext encoders, no JEPA.
- False friend: "Homomorphic Self-Supervised Learning" (Keller et al. 2023) — algebraic/equivariant, not encryption.
- **Boundary verdict:** FHE+SSL exists, but not FHE+JEPA/action-conditioned latent prediction. CryptoJEPA's claim must be about the JEPA object, not merely "FHE+SSL," which is partially occupied.

**(h) LeWorldModel / I-JEPA / V-JEPA / VL-JEPA + any cryptography, including concurrent work.**

- No cryptographic (FHE/MPC/ZK/TEE) paper or repository implementing encrypted inference for LeWM, I-JEPA, V-JEPA, V-JEPA 2, VL-JEPA, or LeJEPA was found.
- The JEPA-family security/privacy works found are non-cryptographic: adversarial goal-image attacks on LeWM (Bhosikar et al. 2026), backdoors on latent world models (Riaño et al. 2026), round-trip planning verification (Tian et al. 2026), V-JEPA-inspired replay-attack watermarking (Parameshwaran et al. 2026), GAIT agent verification with a JEPA world model (Comi 2026), I-JEPA embedding inversion (repo, 2025), and federated LeJEPA gradient-inversion analysis (repo, 2026). Lensemble (federated JEPA training), Net-JEPA (encrypted traffic), WiFi-JEPA/PhysRF-WorldJEPA (sensing privacy), and 7steps (AES-GCM weights at rest) are crypto-adjacent but not FHE inference.
- 2026 venues checked: OpenReview JEPA papers at ICLR 2026, NeurIPS 2026, ICML 2026, CVPR 2026, ECCV 2026 and ICLR 2027 submissions; no FHE/crypto JEPA inference. LeWM is NeurIPS 2026; VL-JEPA is ICLR 2026; neither has an FHE counterpart in the search.
- **Boundary verdict:** no direct prior work; concurrent 2026/2027 work remains the main residual risk.

---

## 7. Metadata corrections and verification notes

The audit verified every reference rather than assuming the brief's suggested metadata. Important corrections:

- **V-JEPA is arXiv:2404.08471, not 2404.13501.** `2404.13501` is "A Survey on the Memory Mechanism of Large Language Model based Agents" (Zeyu Zhang et al., 2024-04-21). V-JEPA: "Revisiting Feature Prediction for Learning Visual Representations from Video", arXiv:2404.08471, TMLR 2024.
- **I-JEPA is CVPR 2023, not ICCV 2023.** CVF Open Access gives CVPR 2023, pages 15619–15629; IEEE DOI 10.1109/CVPR52729.2023.01499. The arXiv comment field says "International Conference on Computer Vision"; the CVF/IEEE proceedings are authoritative.
- **LeWorldModel (LeWM)** is arXiv:2603.19312, first public 2026-03-13, NeurIPS 2026 poster (OpenReview `kuiP90C6Mk`); code `lucas-maes/le-wm`. It uses a shared encoder + SIGReg, not an EMA target encoder, in the official implementation; CryptoJEPA-Tiny adds an EMA target encoder for training.
- **V-JEPA 2** is arXiv:2506.09985 (2025-06-11); no formal peer-reviewed venue verified; OpenReview indexes it as CoRR 2025. Its action-conditioned variant (V-JEPA 2-AC) is the relevant world model.
- **VL-JEPA** is ICLR 2026 Poster, arXiv:2512.10942, first public 2025-12-11; author list per arXiv v2 differs slightly from the OpenReview page.
- **LeJEPA/SIGReg** is arXiv:2511.08544 (first public 2025-11-11); the paper introducing SIGReg; no formal venue verified; code `galilai-group/lejepa`.
- **NEXUS** is the system name in "Secure Transformer Inference Made Non-interactive" (Jiawen Zhang et al.), NDSS 2025, DOI 10.14722/ndss.2025.230868, ePrint 2024/136; it is not a separate paper titled "NEXUS."
- **PowerFormer** is "Powerformer: Efficient and High-Accuracy Privacy-Preserving Language Model with Homomorphic Encryption" (Park et al., ACL 2025, pp. 11090–11111; ePrint 2024/1429).
- **PrivFormer** is "Privformer: Privacy-preserving Transformer with MPC" (Akimoto et al., IEEE EuroS&P 2023), not a "hybrid backpropagation" paper.
- **CipherFormer** is CSCWD 2024 (Wang & Kuang), arXiv:2403.16860, not a hypothetical system; **PowerFormer** is also real. Both were verified.
- **CKKS** is ASIACRYPT 2017, LNCS 10624, pp. 409–437, ePrint 2016/421. **OpenFHE** is WAHC 2022, pp. 53–63, ePrint 2022/915.
- **CryptoNets** is ICML 2016, PMLR 48:201–210, first author Nathan Dowlin (the brief's "Gilad-Bachrach et al." is the common short citation but not the paper's first author order).
- **Lensemble, Net-JEPA, 7steps, Kharoh/jepa-privacy, I-JEPA-Inversion-Attacks** are repositories/specifications, not peer-reviewed papers; their claims are cited as repository evidence and marked accordingly. The PDF included in the I-JEPA-Inversion-Attacks repo is a different paper (arXiv:2412.10448), not a JEPA paper.

All verified metadata, DOI/arXiv IDs, venues, and evidence notes are in [`refs_verified.csv`](refs_verified.csv) and [`references.bib`](references.bib).

---

## 8. What is genuinely novel, and what is not

**Not novel (prior art):** CKKS/OpenFHE; polynomial approximations and FHE-friendly transformer layers; packed/SIMD matrix multiplication, rotations, and hybrid HE/MPC/GC private inference; two-party semi-honest private inference; generic secure-inference compilers; JEPA architectures (I-JEPA, V-JEPA, V-JEPA 2, VL-JEPA, LeJEPA, LeWM); federated JEPA training; HE-compatible SSL; encrypted-domain SSL; HE vision inference; encrypted control/RL.

**Novel contribution supported by the search:**

1. **First end-to-end FHE inference pipeline for a JEPA:** encrypted visual context encoding + encrypted action encoding + encrypted action-conditioned latent prediction, with the server seeing only ciphertexts and the client holding the secret key; no prior work implements/evaluates this combination.
2. **JEPA-specific FHE co-design:** an FHE-friendly JEPA (quadratic attention instead of softmax, no LayerNorm/softmax, additive action conditioning, packed token blocks, shared latent-state reuse, multi-action packing, Three-way plaintext/FHE-adaptation/CKKS-noise error decomposition) and its end-to-end latency/accuracy characterization. This is the defensible engineering/systems contribution beyond "JEPA under FHE."
3. **Empirical evidence** (once M2/M3 results exist) that latent prediction — not just classification/generation — can be performed under CKKS with acceptable accuracy/latency in a strict two-party semi-honest model. At audit time this evidence did not yet exist; the novelty claim must be finalized after results.

**Novelty risks / likely reviewer objections:**

- *"This is just applying known FHE transformer inference to a small JEPA."* Mitigation: demonstrate JEPA-specific end-to-end evaluation and nontrivial dimensions/rollout; explain what generic FHE transformer systems cannot do (action-conditioned latent prediction, target/context JEPA, latent planning/cost); compare to NEXUS/PowerFormer/CipherFlow explicitly.
- *"FHE + SSL is already done (genomic autoencoder / BYOL privacy / EMF)."* Mitigation: distinguish JEPA's action-conditioned latent prediction from autoencoding/contrastive SSL; note BYOL privacy's HE is simulated gradient aggregation, EMF uses JPEG encryption not FHE, and the genomic autoencoder is not visual/action-conditioned.
- *"JEPA + privacy is already done (Lensemble/Net-JEPA)."* Mitigation: Lensemble is federated training without FHE/live secure aggregation; Net-JEPA is JEPA applied to encrypted traffic; neither encrypts JEPA inference.
- *"Secure world models exist under other names."* Mitigation: no FHE world model found; encrypted RNN/MPC are low-dimensional control; "Homomorphic World Models" is Lie-algebraic; 7steps is at-rest weight encryption.
- *"Your FHE model is a tiny JEPA, not LeWM/V-JEPA 2."* Mitigation: scope claims to CryptoJEPA-Tiny; report LeWM plaintext reproduction separately; do not claim "FHE LeWM" or "FHE V-JEPA 2." This is a material honesty/claim-scope issue given `docs/design.md` (official LeWM out of scope for FHE in v0.1).
- *"Target encoder isn't encrypted."* Mitigation: state clearly that the target encoder is training-only; encrypted inference covers context encoder, action encoder, predictor; standard JEPA practice. Do not claim an encrypted target encoder at inference.
- *"First claim is fragile if a generic compiler can compile JEPA."* Mitigation: CipherFlow evaluates BERT/ViT only and has no JEPA implementation/evaluation; cite it as generic prior art; phrase the claim around the JEPA system/evaluation, not the mere possibility of compilation.

**What remains genuinely novel if a near-miss is later found:** even if a future paper reports encrypted JEPA *training*, or encoder-only encryption, or a generic compiler that could compile JEPA without evaluating it, the specific two-party semi-honest CKKS end-to-end inference pipeline with encrypted visual encoding + encrypted action-conditioned latent prediction, its JEPA-specific packing/architecture/error analysis, and its empirical evaluation would remain the contribution. If a future paper implements an equivalent end-to-end FHE JEPA inference system, the "first" claim must be revised to a concurrent/independent-work statement.

---

## 9. Threats to validity and what could still be missed

**Access limitations (documented):**

- Google Scholar could not be queried; Semantic Scholar API was persistently rate-limited (HTTP 429); DBLP API was blocked by an Anubis challenge; Crossref metadata verification hit HTTP 429; unauthenticated GitHub code search was unavailable; some publisher pages (ScienceDirect, ACM DL, IEEE) were bot-blocked. Substitutions are detailed in `search_log.md`.
- These limitations could hide a paper that exists only in Google Scholar/S2/DBLP-specific indexing, a private GitHub repository, a paywalled PDF whose abstract does not mention JEPA+FHE, or a publisher page not indexed by OpenAlex/arXiv.

**Temporal/concurrent risk:**

- The audit is dated 2026-12-15. The field is moving quickly (JEPA, FHE transformers, secure inference, world models); ICLR 2027 submissions already exist; work could appear between audit and release/submission. **Repeat the audit immediately before release and camera-ready.**
- The project itself is at M0 with no FHE results; the final system may differ from the target design (e.g., rollout/planning, target encoder handling, model scale). The novelty claim must be re-evaluated against what is actually implemented/evaluated.

**Terminological ambiguity (the biggest search risk):**

- "JEPA" can be used loosely; some works use JEPA-like components (BYOL-style predictive SSL, V-JEPA-inspired encoders) without the full I-JEPA/V-JEPA context–target–predictor setup. We attempted to handle this functionally, but a reviewer may use a looser definition and cite BYOL privacy or DWM as "JEPA-like."
- "Homomorphic" is used in algebra/representation learning (Keller et al. 2023; Naoumi et al. 2026) and speech coding, not just FHE.
- "Encrypted" is used for encrypted network traffic (Net-JEPA, encrypted traffic classification), encrypted files, and encrypted-domain features (EMF), not necessarily FHE.
- "Privacy-preserving" is used for camera-free sensing, PII pruning, federated training, DP, and TEE-based systems; "secure" is used for attack detection/verification (DWM, GAIT).
- We searched combinations of "JEPA"/"joint embedding predictive architecture"/"joint-embedding predictive architecture" with encryption/FHE/HE/CKKS/MPC/ZK/TEE/privacy/secure/world model/latent prediction/latent dynamics/action-conditioned, plus Chinese and patent probes, but language and naming diversity remain a risk.

**Definitional scope risk:**

- "End-to-end" may be interpreted differently (e.g., client-side preprocessing allowed; encoder/action encoder/predictor server-side; target encoder training-only). This audit uses the project's stated target: client may resize/normalize/patch-rearrange/encode; server runs context encoder, action encoder, predictor under encryption; client decrypts the predicted latent. A system that encrypts only a classifier or only tokens is excluded. If the final CryptoJEPA implementation deviates from this scope (e.g., plaintext shortcuts, only one predictor layer under encryption, or only encoder encryption), the novelty claim and the "end-to-end" label must be revisited.
- "FHE" vs "CKKS leveled/approximate": CKKS is a leveled approximate HE scheme; the paper should describe the parameter regime and depth accurately rather than implying unbounded bootstrapped FHE if no bootstrapping is used.

**Scope/quality limitations of the search:**

- arXiv API searches title/abstract/comments, not full text; papers that mention JEPA only in related work/future work could be missed. OpenAlex fulltext probes were noisy and cost-limited. ePrint search covers title/abstract; OpenReview search is OR-like and capped; GitHub repository search does not search code/README. Some non-English (Japanese/Korean/etc.), industry white papers, theses, and patents were not systematically covered.
- Not every paywalled candidate was read in full; however, no close candidate was excluded on the basis of title alone. The closest candidates were read in full or via abstract/repository source, as documented.

**Confidence summary:** The evidence strongly supports "no direct prior work found" for the narrow, functional definition of end-to-end FHE JEPA inference. It does not support an absolute guarantee of firstness. Use "to the best of our knowledge" and repeat the audit.

---

## 10. Recommended final-audit checklist (before release/camera-ready)

1. Re-run the 30 brief queries plus targeted variants on arXiv, OpenAlex, ePrint, OpenReview, GitHub, and web_search; update timestamps/counts in `search_log.*`.
2. Check arXiv cs.CR/cs.LG (and cs.CV) for 2026–2027 papers matching "JEPA"/"joint embedding predictive" + FHE/CKKS/encrypted/secure inference/latent prediction/world model; check ICLR 2027/NeurIPS 2027/ICML 2027 OpenReview submissions; check IACR ePrint 2026–2027.
3. Re-check likely concurrent names: "encrypted JEPA", "privacy-preserving JEPA inference", "FHE JEPA", "homomorphic JEPA", "secure JEPA", "encrypted latent prediction/dynamics", "FHE latent world model", "encrypted action-conditioned prediction", "FHE world model", "secure world model", "private latent prediction", "JEPA + CKKS/OpenFHE", "CryptoJEPA".
4. Check Google Scholar/Semantic Scholar/DBLP again; if still blocked, record the limitation and use a second independent search service.
5. Re-verify every cited reference's metadata (authors, title, venue, year, arXiv/DOI, first public date); update `references.bib`/`refs_verified.csv` if any venue changes (e.g., V-JEPA 2, LeJEPA, recent 2026 papers).
6. Audit the final implementation against the claim: (i) server runs the complete context encoder, action encoder, and predictor over ciphertexts; (ii) no plaintext shortcuts (client may only resize/normalize/patch-arrange/CKKS-encode); (iii) target encoder is training-only or explicitly included; (iv) rollout/planning claims match what is actually under encryption; (v) full LeWM vs CryptoJEPA-Tiny scope is explicit; (vi) 128-bit security and CKKS parameters are reported.
7. If any direct or near-direct competitor is found, update the verdict, related-work table, and claim wording; if no direct competitor is found, retain "to the best of our knowledge" and the audit date.
8. Do not claim "first FHE transformer/private inference system," "encrypted training," "encrypted full LeWM/V-JEPA 2," or "encrypted planning" unless separately implemented and evaluated.

---

## 11. Bottom line

**Verdict:** No direct prior work found. The specific end-to-end FHE inference pipeline for a JEPA — encrypted visual encoding, encrypted action encoding, and encrypted action-conditioned latent prediction with a semi-honest server — is unclaimed in the literature we searched as of 2026-12-15. The ingredients are individually mature or adjacent (CKKS/OpenFHE, FHE transformer inference, encrypted control/RL, HE/encrypted SSL, JEPA architectures, federated JEPA training), and several near-misses could be misread as competitors if definitions are loose. The paper should cite those explicitly, define "JEPA" and "end-to-end" precisely, scope the claim to the model actually evaluated (CryptoJEPA-Tiny in v0.1; official LeWM is plaintext-only at the time of audit), and repeat this audit before release.

**Confidence:** High for "no direct prior work in the indexed literature searched"; moderate for absolute firstness. The primary residual risk is a concurrent 2026/2027 paper or unpublished/industry system using different terminology. **Final audit must be repeated before release.**

*Audit completed 2026-12-15T16:45:00+08:00 (Asia/Shanghai). Search closed 2026-12-15T16:36:39+08:00.*
