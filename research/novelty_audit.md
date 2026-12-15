# CryptoJEPA Novelty Audit

**Audit completed (M0):** 2026-12-15T16:45:00+08:00 (Asia/Shanghai)  
**Search closed (M0):** 2026-12-15T16:36:39+08:00 (last raw query timestamp)  
**Final-design revision:** 2026-12-15T18:52:00+08:00 (Asia/Shanghai) — updated for the final CryptoJEPA-Tiny design (frozen official LeWM target encoder offline; FHE graph = context encoder + action encoder + action-conditioned predictor; polynomial RMSNorm; Naive/Reuse/Packed), the targeted final-design re-audit recorded in [`search_log.md`](search_log.md) §13 (~18:02–18:04 CST), the clean FHE smokes (`results/raw/fhe_smoke_clean_omp8.json` 18:08 CST; `fhe_smoke_clean_omp16.json` 18:11 CST; `fhe_smoke_clean.json` 18:02 CST), the Exp1/Exp2/keygen results and tables (18:31 CST), and the Exp3 Naive/Reuse/Packed results and tables (18:50 CST: `results/raw/exp3/`, `results/tables/exp3_*`). All of Exp1–Exp3 are DONE; Exp4 is not run. The M0 literature search dates above are unchanged.  
**Auditor (M0):** independent literature & novelty auditor (literature review; no CryptoJEPA implementation work). Final-design revision: project research/documentation work, using verified repository artefacts and the project fact snapshot.  
**Claim under audit (project brief):**

> "To the best of our knowledge, CryptoJEPA is the first end-to-end fully homomorphic inference system for Joint-Embedding Predictive Architectures (JEPAs), enabling latent-state prediction directly from encrypted visual observations and encrypted actions without revealing intermediate representations to the server."

**Final-design claim under audit (scoped, recommended wording for the paper):**

> "To the best of our knowledge, CryptoJEPA is the first end-to-end FHE inference system for a JEPA: a two-party semi-honest CKKS pipeline that evaluates a JEPA's visual context encoder, action encoder and action-conditioned latent predictor directly on encrypted observations and actions, leaving inputs, actions and intermediate latents hidden from the server; v0.1 instantiates and evaluates this with CryptoJEPA-Tiny, where an official LeWorldModel encoder is used only offline as a frozen target encoder."

**Project context reviewed (final design, 2026-12-15 ~18:00 CST):** two-party semi-honest CKKS; client encrypts observations/actions; server runs patch embedding and the complete context encoder (1 quadratic-attention block, d = 64, 17-token frames, 32×32 input), action encoder (10→32→64, square activation) and action-conditioned predictor (1 block; additive conditioning) over ciphertexts; polynomial RMSNorm; 82,368 student parameters; 28-level CKKS graph, 51 rotation keys; **the official LeWM encoder is a frozen offline teacher only** (32×32→224 upsampled frames; 192-d latent → fixed random 64-d projection, seed 2026, α = 0.9912 → unit-RMS targets) and is **not** in the FHE graph; multi-action packing Naive/Reuse/Packed. Evidence at revision: plaintext LeWM reproduction; trained Tiny validation metrics; clean real-FHE smokes matching the slot simulator (max abs 1.359×10⁻⁵, rel L2 1.577×10⁻⁵, cosine 1.000000, MSE 2.97×10⁻¹¹ at `OMP_NUM_THREADS=8`, 196.31 s evaluation; max abs 1.134×10⁻⁵, rel L2 1.394×10⁻⁵, MSE 2.32×10⁻¹¹ at `OMP_NUM_THREADS=16`, 185.25 s; max abs 1.339×10⁻⁵, rel L2 1.600×10⁻⁵ at default threading, 320.30 s; levels 14/3/28); **Exp1 DONE** (12 held-out samples, client/server split, 2 shards, OMP=8: FHE vs plaintext Tiny rel L2 mean 4.62×10⁻⁵, MSE mean 1.66×10⁻⁹, cosine 1.000000 on all 12, max abs ≤1.947×10⁻⁴; server evaluation mean 182.80 s, client e2e mean 183.47 s, total wall 1143.3 s; `results/tables/exp1_correctness.md/.csv`); **Exp2/keygen DONE** (`results/tables/exp2_performance.*`, `exp2_keygen.*`; tuned clean reference = OMP=8; OMP=16 further clean run; keygen 3.10 s compute, 13.74 s serialisation, 20.19 s total wall including bundle export; peak RSS observed via `ps` ≈29.1 GB/server process, ≈0.5 GB client); **Exp3 DONE** (one context + B candidates, client/server split, two concurrent OMP=8 servers, wall 1136.4 s; Packed measured at B=1,2,4,8,16,32: eval 187.5/182.8/185.1/182.0/190.3/185.1 s, client E2E 188.2/183.4/185.9/182.7/191.0/185.7 s, 507 rotations at every B, 60.83 MB upload / 1.05 MB download; direct Reuse B=2 246.5 s, B=4 358.1 s; direct Naive B=2 376.7 s; derived B=32: Naive E2E 5928.7 s, Reuse 2051.1 s, Packed 185.7 s → 31.9× / 11.0×; packed accuracy rel L2 2.23×10⁻⁵–3.87×10⁻⁵, cosine ≥0.999999999); Experiment 4 (multi-step) is not run. No encrypted target encoder, no encrypted training, no encrypted planning/rollout, and no FHE LeWM are claimed. This revision supersedes the M0 statement that CryptoJEPA-Tiny adds an EMA target encoder: the final design uses the frozen LeWM teacher, and EMA-target + SIGReg and shared-target variants were tried and abandoned.

**Companion artifacts:** [`search_log.md`](search_log.md) (M0 search plus final-design re-audit §13), [`search_log.jsonl`](search_log.jsonl) (324 raw query entries; 313 unique query strings; timestamps, sources, counts; M0 collector log), [`refs_verified.csv`](refs_verified.csv) (49 verified references), [`references.bib`](references.bib), [`related_work.md`](related_work.md) (full comparison tables and positioning), [`model_analysis.md`](model_analysis.md) (data, LeWM reproduction, CryptoJEPA-Tiny design/training/gap), [`fhe_feasibility.md`](fhe_feasibility.md) (threat model, CKKS design, cost/security/limitations).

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

**M0 verdict sentence (superseded for the final design by the scoped claim above and §12):**

> "To the best of our knowledge, based on the search described in this audit, no prior work implements end-to-end FHE inference for a JEPA."

This is a negative claim based on a finite search, not a proof of absence. The project should repeat the audit before release and use "to the best of our knowledge" language; see §9.

### 1.1 Final-design scope and targeted re-audit

**Exact scope of the "first" claim (final design).** The audited object is: *end-to-end FHE inference for a JEPA*, where "end-to-end" means that the server evaluates the JEPA's **visual context encoder, action encoder and action-conditioned latent predictor** on ciphertexts of encrypted observations and actions, and returns an encrypted predicted latent; the client holds the secret key and decrypts; the server never sees plaintext inputs, actions, intermediate latents or outputs. The v0.1 instantiation is **CryptoJEPA-Tiny** (82,368 student parameters; one encoder block, one predictor block; 32×32 frames; quadratic attention; square activations; polynomial RMSNorm; additive action conditioning; 28-level CKKS graph, 51 rotation keys). The **official LeWM encoder is a frozen offline teacher only** (plaintext; not encrypted; not part of the FHE graph); its 192-d latents are projected to 64-d fixed targets with a random projection and unit-RMS scaling. The claim is **not**:

- first FHE transformer, vision, LLM or self-supervised inference — generic FHE transformer/vision inference is prior art (NEXUS, PowerFormer, THE-X, Iron, BOLT, CipherFormer, BLB, CipherFlow, MOAI, etc.);
- first encrypted world model / dynamics model / control / RL system — low-dimensional encrypted RNN/MPC/FHE-RL systems exist (Alexandru et al. 2018; Kong et al. 2026; Suh et al. 2025; Holaza et al. 2026), but not a visual action-conditioned JEPA;
- encrypted JEPA *training* — Lensemble studies federated JEPA training (without FHE); CryptoJEPA encrypts inference only;
- encrypted LeWM / V-JEPA 2 / LeJEPA / V-JEPA / I-JEPA — no encrypted target encoder, no LeWM-scale FHE evaluation; the LeWM reproduction is plaintext;
- encrypted planning, goal scoring or multi-step rollout — the current capability is one-step latent prediction and (in the packed recipe) scoring B ≤ 32 candidate next-action chunks; multi-step rollout is not implemented or claimed;
- a standalone LeWM-quality world model — the frozen LeWM teacher defines the targets; the Tiny student is a feasibility model, and the teacher–student gap is reported honestly in [`model_analysis.md`](model_analysis.md) §8.

**Targeted final-design re-audit (2026-12-15 ~18:02–18:04 CST).** Three interactive `web_search` batches (12 query entries) were run for the final design: `fully homomorphic JEPA`; `homomorphic joint embedding predictive architecture`; `encrypted world model homomorphic inference 2025 2026`; `JEPA CKKS OpenFHE secure latent prediction`; `encrypted JEPA inference homomorphic encryption`; `privacy-preserving JEPA secure inference 2026`; `FHE latent world model action-conditioned prediction`; `homomorphic encryption latent dynamics world model`; `"homomorphic" "JEPA" encryption`; `"encrypted" "joint embedding predictive architecture"`; `CryptoJEPA`; `secure inference joint embedding predictive architecture 2026`. Result: **no direct prior work on end-to-end FHE inference for a JEPA and no independent prior use of "CryptoJEPA"**; no new near-miss changing the verdict. The nearest hits were again Lensemble (federated JEPA training, no FHE), Naoumi et al. 2026 ("Homomorphic World Models" = Lie-algebraic transitions, not encryption), a 2026 AV-JEPA survey (privacy as a topic; no FHE system; search-log hit only), generic FHE LLM/transformer work (generic FHE transformer systems already in the bib; a generic 2026 FHE-LLM system surfaced in the re-audit is recorded in [`search_log.md`](search_log.md) §13 and is not a JEPA), and generic encrypted-domain feature extraction (not FHE, not JEPA). Details, URLs and counts are in [`search_log.md`](search_log.md) §13; no new reference was added to `references.bib`.

**Verdict (final design):** **No direct prior work found.** To the best of our knowledge, based on the M0 search and the targeted final-design re-audit, no prior work implements end-to-end FHE inference for a JEPA. Confidence remains high for "no direct prior work in the indexed literature searched" and moderate for absolute firstness (search-access limitations and concurrent work risk remain; see §9–§10). The claim must be stated with "to the best of our knowledge", scoped to the final design above, and the audit repeated before release/camera-ready.

---

## 2. Direct-competitor criteria used

A work was counted as a **direct competitor** only if it met all three criteria:

1. **JEPA architecture:** implements or evaluates a JEPA-family model with a visual context encoder, a target encoder (EMA or shared) and a latent predictor, or an action-conditioned latent world model in the JEPA family (e.g., V-JEPA 2-AC, LeWM). A generic transformer/CNN, a BYOL-style predictor, or a JEPA used only as an auxiliary objective is not enough.
2. **Encrypted inference:** encrypts both the visual encoding and the action-conditioned latent prediction such that the server does not observe the raw inputs, actions, or intermediate latents.
3. **End-to-end:** provides an end-to-end encrypted inference evaluation for that JEPA pipeline (including the action condition and latent output, not just a final classifier).

A *near-miss* meets one or two criteria or is adjacent in problem setting but fails a defining criterion (e.g., training-only, simulated HE, encoder plaintext, no action conditioning, no JEPA). The full comparison tables are in [`related_work.md`](related_work.md); Table 1 there covers JEPA-adjacent/encrypted SSL/vision/privacy works and Table 2 covers private-inference/encrypted-control foundations.

**Why the criteria matter:** the claimed contribution is not "use FHE for a transformer" (already done) or "use JEPA for a privacy-adjacent task" (already done); it is the end-to-end encrypted JEPA inference pipeline. Without criteria (1)–(3), generic private ViT inference, BYOL privacy, or Lensemble could be miscounted as competitors.

**Final-design application of criteria.** The final v0.1 system meets criteria (1)–(3) as follows. (1) CryptoJEPA-Tiny implements a JEPA-family model: a visual context encoder, an action encoder, and an action-conditioned latent predictor trained with a latent prediction objective against frozen LeWM target latents. (2) Encrypted inference covers the visual context encoding (patch embedding + encoder), the action encoding and the action-conditioned latent prediction; the server does not see raw inputs, actions or intermediate latents. (3) The end-to-end client/server pipeline is implemented and evaluated: **Exp1 is DONE** (12 held-out samples, client/server split over TCP, 2 shards, OMP=8; FHE vs plaintext Tiny rel L2 2.75×10⁻⁵–9.15×10⁻⁵, mean 4.62×10⁻⁵; MSE mean 1.66×10⁻⁹; cosine 1.000000 on all 12; max abs ≤1.947×10⁻⁴; server evaluation mean 182.80 s, client e2e mean 183.47 s, total wall 1143.3 s); Exp2/keygen are DONE; **Exp3 is DONE** (one context + B candidates, 2 concurrent OMP=8 servers, wall 1136.4 s; Packed flat across B=1…32: eval 182.0–190.3 s, 507 rotations, 60.83 MB / 1.05 MB; direct Reuse B=2 246.5 s / B=4 358.1 s; direct Naive B=2 376.7 s; derived B=32: Naive 5928.7 s, Reuse 2051.1 s, Packed 185.7 s → 31.9× / 11.0×; `results/tables/exp3_*`). The **frozen LeWM target encoder** is offline-only (it produces training targets and the teacher-predictor baseline); standard JEPA practice uses a target encoder for targets, and no claim is made that it is encrypted or in the FHE graph. Client-side resize/standardise/patchify/encode is allowed; no patch embedding or encoder runs on the client.

---

## 3. Search coverage and methodology

**Sources searched:** arXiv API (title/abstract/comment Boolean queries; 63 queries), IACR ePrint (22 queries), OpenAlex (title/abstract 41 queries + fulltext 12 probes), OpenReview API2 `/notes/search` (19 queries, source=forum), GitHub repository search (12 queries) + repository/README/source inspection, and web_search (21 batches, 149 query entries; exact brief strings plus synonyms, venue verification, provenance, Chinese-language and patent probes). ML venue coverage used OpenReview for ICLR 2026/NeurIPS 2026/ICML 2026 (and ICLR 2027 submissions) plus OpenAlex/web_search for CVPR/ECCV/AAAI; systems/security venues were covered through ePrint, DOI/publisher records, OpenAlex, and web_search. No dedicated IEEE Xplore/ACM DL/USENIX/Springer search APIs were used (publisher pages were often bot-blocked). Semantic Scholar, DBLP, Google Scholar, and Crossref batch verification were attempted and failed/limited; substitutions are documented in [`search_log.md`](search_log.md).

**Date coverage:** classic foundations 2016–2024; JEPA literature 2022–2026; intensive 2025–2026 concurrent-work sweep through 2026-12-15 (arXiv entries through 2026-12-14/15; ePrint through 2026-12-12; OpenReview 2026 venues and ICLR 2027 submissions; GitHub through 2026-12-14). The final-design re-audit (2026-12-15 ~18:02–18:04 CST) added three web_search batches / 12 query entries; its queries, URLs and results are in [`search_log.md`](search_log.md) §13. Access limitations for the re-audit are the same as for the M0 search (Google Scholar, Semantic Scholar, DBLP and unauthenticated GitHub code search remained unavailable; arXiv/ePrint/OpenAlex/OpenReview/GitHub repository search were not re-queried in full for the final-design addendum, only targeted web_search was). No new direct competitor was found.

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

**Final-design note.** None of the works above encrypts a JEPA's visual context encoder, action encoder and action-conditioned latent predictor. The final CryptoJEPA-Tiny design does not change this boundary: its frozen LeWM target encoder is an offline plaintext teacher (not an encrypted target encoder), and the encrypted graph is context encoder + action encoder + predictor. The closest functional neighbours remain **Lensemble** (federated JEPA training; no FHE; no live secure aggregation/DP claim), **BYOL privacy** (simulated HE gradient aggregation; not JEPA; no encrypted inference), **generic FHE transformer/LLM inference** (NEXUS, PowerFormer, CipherFlow, MOAI; generic 2026 FHE-LLM work is noted in the search log), **encrypted control/RL/MPC** (low-dimensional; not visual JEPA), and **JEPA security/privacy work without cryptography** (attacks, watermarking, verification, inversion, PII pruning).

---

## 5. Candidate and near-miss analysis

### 5.1 The JEPA + cryptography space

The only JEPA-plus-cryptography projects found are:

- **Lensemble** (federated JEPA training; DP/secure-aggregation primitives; deferred proofs; no FHE). This is the closest *project* to the JEPA+cryptography theme, but it is a training/federated-learning effort. Its own status table is explicit that the live privacy path is not an end-to-end secure-aggregation/DP release, and the proof layer has no cryptographic proof yet. It does not encrypt the encoder or predictor for inference, and does not use CKKS/FHE.
- **Nsoh (2026)** (JEPA behavioral engine; ZKP used in an authorization protocol). This is JEPA + ZK in the same *system*, but not JEPA inference privacy; no encrypted encoder/predictor and no proof of JEPA computation.
- **7steps-app** (encrypted on-device H-JEPA; AES-GCM weights at rest). Source inspection shows the weights are decrypted on-device and executed in WASM; there is no homomorphic computation and no server-side encrypted inference.
- **Net-JEPA / WiFi-JEPA / PhysRF-WorldJEPA / JEPA-Prune** (JEPA for privacy). Privacy is a domain property or a post-hoc defense; JEPA computation is plaintext.
- **JEPA security/privacy attacks** (I-JEPA inversion; Kharoh/jepa-privacy; Spoofing LeWM; When the World Lies; round-trip; GAIT; Dynamic Watermarking+LDN, DWM). These show risk and verification needs but provide no cryptographic privacy; none is FHE.

No paper or repository combines a working JEPA implementation with FHE/CKKS encrypted inference for both visual encoding and action-conditioned latent prediction. The final CryptoJEPA design instantiates exactly this combination (context encoder + action encoder + predictor, with a frozen offline LeWM target encoder) and does not change the boundary: the JEPA+cryptography projects found are still training-only (Lensemble), authorization-only ZKP (Nsoh), at-rest weight encryption (7steps), or domain-level privacy (Net-JEPA, WiFi-JEPA, PhysRF-WorldJEPA, JEPA-Prune).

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
- **CryptoJEPA** — only the project's own repository (created 2026-12-15); no independent prior use of the name. The final-design re-audit (2026-12-15 ~18:02–18:04 CST) again found no independent prior use and no FHE-JEPA system; see [`search_log.md`](search_log.md) §13.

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
- **Final design:** the encrypted graph is **not encoder-only** — it is the visual context encoder (patch embedding + one quadratic block) **plus** the action encoder **plus** the one-block action-conditioned predictor; only the frozen LeWM target encoder is offline. The client/server correctness run (Exp1, 12 held-out samples, 2 shards, OMP=8) is **DONE**: the graph covers all three components on ciphertexts and FHE vs plaintext Tiny reaches rel L2 mean 4.62×10⁻⁵, MSE mean 1.66×10⁻⁹ and cosine 1.000000 on all 12 samples (`results/tables/exp1_correctness.md/.csv`).
- **Boundary verdict:** no direct prior work. CryptoJEPA's target goes beyond encoder-only encryption by also running the action encoder and latent predictor over ciphertexts; if the project later evaluates only encoder encryption, that would fail to distinguish it from partial-encryption near-misses.

**(e) Generic FHE transformer inference that never implements/evaluates a JEPA.**

- NEXUS, PowerFormer, THE-X, Iron, BOLT, CipherFormer, BLB, CipherFlow, MOAI, MPCViT, PrivFormer, and classic CryptoNets/Gazelle all perform encrypted inference, but for CNNs/transformers/LLM classification or generation. None implements a JEPA's context/target encoder, action encoder, latent predictor, or latent rollout; none evaluates a JEPA architecture. CipherFlow (NeurIPS 2026) is generic enough to be a compiler candidate, but its evaluation is BERT/ViT only.
- **Boundary verdict:** generic FHE transformer inference is **prior art** and must be cited as such; it is not a direct competitor to the JEPA-specific claim. It does, however, raise the bar for CryptoJEPA's novelty: the paper must show JEPA-specific end-to-end evaluation, not merely "we can run a ViT under CKKS."

**(f) FHE + world models or dynamics models.**

- No FHE visual world-model/JEPA paper found. Closest are encrypted process-control RNNs/MPC and FHE RL (above), plus "Homomorphic World Models" (Naoumi et al. 2026) where "homomorphic" is Lie-algebraic and not FHE.
- World-model *security* work (Spoofing LeWM, When the World Lies, round-trip, GAIT, DWM) and surveys/roadmaps (including a 2026 AV-JEPA survey that discusses privacy as a topic, noted in the search log) do not implement FHE inference.
- **Final design:** CryptoJEPA's encrypted path is a **one-step** action-conditioned latent prediction (and, in the packed recipe, scoring B ≤ 32 candidate next-action chunks in one ciphertext). Exp3 measured this multi-action scoring: Packed is flat across B=1…32 (eval 187.5/182.8/185.1/182.0/190.3/185.1 s, 507 rotations at every B, 60.83 MB / 1.05 MB), with derived B=32 E2E 5928.7 s (Naive) / 2051.1 s (Reuse) vs 185.7 s (Packed) → 31.9× / 11.0×. It does not implement or claim encrypted multi-step rollout, goal scoring, planning or closed-loop control; Experiment 4 is optional and not run. Multi-action scoring is not planning.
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
- **Final design:** the official LeWM checkpoint is used **offline only** as a frozen target encoder (plaintext; 32×32→224 upsampled frames; 192-d latent → fixed 64-d random projection, seed 2026; α = 0.9912; unit-RMS targets). LeWM itself is **not** run under FHE; the plaintext reproduction is in `results/raw/lewm_repro.json`, and the FHE graph is CryptoJEPA-Tiny. The targeted final-design re-audit (2026-12-15 ~18:02–18:04 CST; [`search_log.md`](search_log.md) §13) again found no cryptographic LeWM/I-JEPA/V-JEPA/V-JEPA 2/VL-JEPA/LeJEPA work.
- **Boundary verdict:** no direct prior work; concurrent 2026/2027 work remains the main residual risk.

---

## 7. Metadata corrections and verification notes

The audit verified every reference rather than assuming the brief's suggested metadata. Important corrections:

- **V-JEPA is arXiv:2404.08471, not 2404.13501.** `2404.13501` is "A Survey on the Memory Mechanism of Large Language Model based Agents" (Zeyu Zhang et al., 2024-04-21). V-JEPA: "Revisiting Feature Prediction for Learning Visual Representations from Video", arXiv:2404.08471, TMLR 2024.
- **I-JEPA is CVPR 2023, not ICCV 2023.** CVF Open Access gives CVPR 2023, pages 15619–15629; IEEE DOI 10.1109/CVPR52729.2023.01499. The arXiv comment field says "International Conference on Computer Vision"; the CVF/IEEE proceedings are authoritative.
- **LeWorldModel (LeWM)** is arXiv:2603.19312, first public 2026-03-13, NeurIPS 2026 poster (OpenReview `kuiP90C6Mk`); code `lucas-maes/le-wm`. It uses a shared encoder + SIGReg, not an EMA target encoder, in the official implementation. **Final-design correction (2026-12-15 ~18:00 CST):** CryptoJEPA-Tiny does **not** add an EMA target encoder in its final design; it uses the official LeWM encoder as a **frozen offline target encoder** producing fixed unit-RMS 64-d targets. The earlier EMA-target + SIGReg and shared-target variants were tried and abandoned (collapsed/diverged); the frozen-target + alignment-loss objective is the final one. The frozen teacher is not in the FHE graph and is not an encrypted target encoder.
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

**Not novel (prior art):** CKKS/OpenFHE; polynomial approximations and FHE-friendly transformer layers (including polynomial normalisation and square/quadratic activations as generic techniques); packed/SIMD matrix multiplication, rotations, and hybrid HE/MPC/GC private inference; two-party semi-honest private inference; generic secure-inference compilers; JEPA architectures (I-JEPA, V-JEPA, V-JEPA 2, VL-JEPA, LeJEPA, LeWM); federated JEPA training; HE-compatible SSL; encrypted-domain SSL; HE vision inference; encrypted control/RL; knowledge distillation from a frozen teacher. The particular polynomial RMSNorm coefficients and the quadratic-kernel JEPA layout are engineering choices, not new cryptographic primitives.

**Novel contribution supported by the search (final design):**

1. **First end-to-end FHE inference pipeline for a JEPA (to the best of our knowledge):** a two-party, semi-honest CKKS system in which the server evaluates the JEPA's visual context encoder, action encoder and action-conditioned latent predictor on encrypted observations and actions and returns an encrypted predicted latent; instantiated in v0.1 as CryptoJEPA-Tiny (82,368 student parameters; 1 encoder block + 1 predictor block; d = 64; 32×32 frames; quadratic attention; square activation; polynomial RMSNorm; additive action conditioning), with a frozen official LeWM target encoder used only offline. No prior work implements/evaluates this combination.
2. **JEPA-specific FHE co-design:** the FHE-friendly JEPA architecture (quadratic attention `a_ij = s_ij²` with folded `1/T` and `W_o`, square activations, degree-2 polynomial RMSNorm with a wide-range fit and duplicated-state mask trick, additive action conditioning, frozen-target + alignment training), the duplicated-state slot layout (128 blocks × 256 slots; 2 frames at stride 33; candidate tokens at stride 3; B ≤ 32), cyclic/two-sided BSGS linear layers and block-sum attention sharing 51 rotation keys, multi-action ciphertext packing (Naive/Reuse/Packed), and the three-way error decomposition (original-model / plaintext adaptation / CKKS noise). This is the defensible engineering/systems contribution beyond "JEPA under FHE."
3. **Empirical evidence (status at revision):** a trained Tiny model on regenerated PushT (next-latent MSE 0.4433 vs context-copy 0.5474 and mean 0.8618; teacher-predictor 0.1135); clean single-candidate real-FHE runs matching the slot simulator (max abs 1.359×10⁻⁵, rel L2 1.577×10⁻⁵, MSE 2.97×10⁻¹¹ at OMP=8 with 196.31 s evaluation; max abs 1.134×10⁻⁵, rel L2 1.394×10⁻⁵, MSE 2.32×10⁻¹¹ at OMP=16 with 185.25 s; max abs 1.339×10⁻⁵, rel L2 1.600×10⁻⁵ at default threading with 320.30 s; levels 14/3/28; 28-level CKKS graph, 51 rotation keys); **Exp1 DONE** (12 held-out samples, client/server split, 2 shards, OMP=8: FHE vs plaintext rel L2 mean 4.62×10⁻⁵, MSE mean 1.66×10⁻⁹, cosine 1.000000, max abs ≤1.947×10⁻⁴; server eval mean 182.80 s, e2e 183.47 s, wall 1143.3 s); **Exp2/keygen DONE** (tuned clean reference OMP=8; keygen 3.10 s compute, 13.74 s serialisation, 20.19 s total wall including bundle export; RSS observed via `ps` ≈29.1 GB/server, ≈0.5 GB/client). **Exp3 DONE** (one context + B candidates, 2 concurrent OMP=8 servers, wall 1136.4 s; Packed measured at B=1…32, flat eval 187.5/182.8/185.1/182.0/190.3/185.1 s, E2E 188.2/183.4/185.9/182.7/191.0/185.7 s, 507 rotations every B; direct Reuse B=2 246.5 s, B=4 358.1 s; direct Naive B=2 376.7 s; derived B=32: Naive E2E 5928.7 s, Reuse 2051.1 s, Packed 185.7 s → 31.9× / 11.0×; packed rel L2 2.23×10⁻⁵–3.87×10⁻⁵, cosine ≥0.999999999). The empirical claim is supported by Exp1–Exp3.

**Novelty risks / likely reviewer objections (updated for the final design):**

- *"This is just applying known FHE transformer inference to a small JEPA."* Mitigation: demonstrate the JEPA-specific end-to-end evaluation (context encoder + action encoder + action-conditioned latent predictor), the JEPA-specific packing/layout/co-design, and latent-prediction (not classification/generation) evidence; explain what generic FHE transformer systems do not do; compare to NEXUS/PowerFormer/CipherFlow explicitly. Do not claim first FHE transformer/vision inference.
- *"FHE + SSL is already done (genomic autoencoder / BYOL privacy / EMF)."* Mitigation: JEPA latent prediction is not autoencoding/contrastive SSL; BYOL privacy's HE is simulated gradient aggregation; EMF uses JPEG encryption not FHE; the genomic autoencoder is not visual/action-conditioned.
- *"JEPA + privacy is already done (Lensemble/Net-JEPA)."* Mitigation: Lensemble is federated training without FHE/live secure aggregation; Net-JEPA is JEPA applied to encrypted traffic; neither encrypts JEPA inference.
- *"Secure world models exist under other names."* Mitigation: no FHE world model found; encrypted RNN/MPC are low-dimensional control; "Homomorphic World Models" is Lie-algebraic; 7steps is at-rest weight encryption.
- *"Your FHE model is a tiny JEPA, not LeWM/V-JEPA 2."* Mitigation: scope claims to CryptoJEPA-Tiny; report the plaintext LeWM reproduction separately; report the teacher–student gap honestly (Tiny next-latent MSE 0.4433 vs teacher predictor 0.1135, 3.91× worse); do not claim "FHE LeWM" or "FHE V-JEPA 2." This is a material honesty/claim-scope issue given `docs/design.md` (official LeWM out of scope for FHE in v0.1).
- *"The target encoder isn't encrypted / the model is just distilling LeWM."* Mitigation: state clearly that the official LeWM encoder is a frozen offline teacher producing fixed unit-RMS target latents (no target encoder in the FHE graph); encrypted inference covers the context encoder, action encoder and predictor; standard JEPA practice; report the limits of the frozen random 64-d projection and the gap; do not claim an encrypted target encoder or a standalone LeWM-quality world model.
- *"Training is unstable / the checkpoint is cherry-picked at epoch 60."* Mitigation: report the instability honestly (best epoch 60 of a 240-epoch budget; divergence from epoch 62; 169/240 non-finite epochs; EMA-target + SIGReg and shared-target variants collapsed/diverged; `lr ≥ 1.5e-4` or align ≥ 2 diverged earlier); position the model as a feasibility demonstration, not a training-stability contribution; state that reported metrics are validation metrics.
- *"Packed multi-action scoring is not planning; no rollout; B ≤ 32; two-party only; timing leakage."* Mitigation: scope claims to one-step latent prediction and multi-action scoring; state that encrypted multi-step rollout/planning is not implemented or claimed; state the packing limit (B ≤ 32, 96/128 blocks) and threat-model limitations explicitly.
- *"First claim is fragile if a generic compiler can compile JEPA."* Mitigation: CipherFlow evaluates BERT/ViT only and has no JEPA implementation/evaluation; cite it as generic prior art; phrase the claim around the JEPA system/evaluation, not the mere possibility of compilation.

**What remains genuinely novel if a near-miss is later found:** even if a future paper reports encrypted JEPA *training*, or encoder-only encryption, or a generic compiler that could compile JEPA without evaluating it, the specific two-party semi-honest CKKS end-to-end inference pipeline with encrypted visual encoding + encrypted action-conditioned latent prediction, its JEPA-specific packing/architecture/error analysis, and its empirical evaluation would remain the contribution. If a future paper implements an equivalent end-to-end FHE JEPA inference system, the "first" claim must be revised to a concurrent/independent-work statement.

---

## 9. Threats to validity and what could still be missed

**Access limitations (documented):**

- Google Scholar could not be queried; Semantic Scholar API was persistently rate-limited (HTTP 429); DBLP API was blocked by an Anubis challenge; Crossref metadata verification hit HTTP 429; unauthenticated GitHub code search was unavailable; some publisher pages (ScienceDirect, ACM DL, IEEE) were bot-blocked. Substitutions are detailed in `search_log.md`. The final-design re-audit (§13 of the search log) used three interactive web_search batches only; the M0 collector APIs were not re-run in full for it.
- These limitations could hide a paper that exists only in Google Scholar/S2/DBLP-specific indexing, a private GitHub repository, a paywalled PDF whose abstract does not mention JEPA+FHE, or a publisher page not indexed by OpenAlex/arXiv. A concurrent 2026/2027 paper or an unpublished/industry system using different terminology remains the main residual risk.

**Temporal/concurrent risk:**

- The audit is dated 2026-12-15. The field is moving quickly (JEPA, FHE transformers, secure inference, world models); ICLR 2027 submissions already exist; work could appear between audit and release/submission. **Repeat the audit immediately before release and camera-ready.** The final-design re-audit (3 web batches, 12 queries, ~18:02–18:04 CST) was a targeted supplement, not a full re-run of the M0 collector sweep.
- The final design is fixed as CryptoJEPA-Tiny with a frozen offline LeWM target encoder, a 28-level CKKS graph (context encoder + action encoder + predictor; levels 14/3/28), 82,368 student parameters, and Naive/Reuse/Packed recipes. Evidence at revision: plaintext LeWM reproduction; Tiny validation metrics; clean FHE smokes (OMP=8 196.31 s, OMP=16 185.25 s, default 320.30 s evaluation); **Exp1 DONE** (12 held-out samples, client/server split: FHE vs plaintext rel L2 mean 4.62×10⁻⁵, MSE mean 1.66×10⁻⁹, cosine 1.000000, max abs ≤1.947×10⁻⁴; server eval mean 182.80 s, e2e 183.47 s, wall 1143.3 s); **Exp2/keygen DONE** (tables `results/tables/exp2_*`; keygen 3.10 s compute, 13.74 s serialisation, 20.19 s total wall including bundle export; peak RSS observed via `ps` ≈29.1 GB/server, ≈0.5 GB/client); **Exp3 DONE** (Packed direct at B=1…32, flat eval 182.0–190.3 s, 507 rotations, 60.83 MB / 1.05 MB; direct Reuse B=2 246.5 s, B=4 358.1 s; direct Naive B=2 376.7 s; derived B=32 E2E: Naive 5928.7 s, Reuse 2051.1 s, Packed 185.7 s → 31.9× / 11.0×; packed rel L2 2.23×10⁻⁵–3.87×10⁻⁵, cosine ≥0.999999999); Experiment 4 (multi-step) is not run. Any change to these artefacts (e.g., additional encrypted components, a larger model, rollout, or a target encoder in the FHE graph) requires re-evaluating the claim. The current claim covers one-step encrypted latent prediction, not encrypted planning/rollout or encrypted training.

**Terminological ambiguity (the biggest search risk):**

- "JEPA" can be used loosely; some works use JEPA-like components (BYOL-style predictive SSL, V-JEPA-inspired encoders) without the full I-JEPA/V-JEPA context–target–predictor setup. We attempted to handle this functionally, but a reviewer may use a looser definition and cite BYOL privacy or DWM as "JEPA-like."
- "Homomorphic" is used in algebra/representation learning (Keller et al. 2023; Naoumi et al. 2026) and speech coding, not just FHE.
- "Encrypted" is used for encrypted network traffic (Net-JEPA, encrypted traffic classification), encrypted files, and encrypted-domain features (EMF), not necessarily FHE.
- "Privacy-preserving" is used for camera-free sensing, PII pruning, federated training, DP, and TEE-based systems; "secure" is used for attack detection/verification (DWM, GAIT).
- We searched combinations of "JEPA"/"joint embedding predictive architecture"/"joint-embedding predictive architecture" with encryption/FHE/HE/CKKS/MPC/ZK/TEE/privacy/secure/world model/latent prediction/latent dynamics/action-conditioned, plus Chinese and patent probes, but language and naming diversity remain a risk.

**Definitional scope risk:**

- "End-to-end" may be interpreted differently (e.g., client-side preprocessing allowed; encoder/action encoder/predictor server-side; target encoder training-only). This audit uses the final implemented scope: the client may resize 224→32, standardise, patchify, pack and CKKS-encode; the server runs patch embedding, the context encoder, the action encoder and the action-conditioned predictor under encryption; the client decrypts the predicted latent. The frozen official LeWM target encoder is offline-only (plaintext) and is not claimed as encrypted. A system that encrypts only a classifier or only tokens is excluded. The measured single-candidate smoke and the **Exp1 12-sample client/server split** follow this scope (Exp1: FHE vs plaintext rel L2 mean 4.62×10⁻⁵, MSE mean 1.66×10⁻⁹, cosine 1.000000 on all samples); if the implementation later deviates (e.g., plaintext shortcuts, only one predictor layer under encryption, or only encoder encryption), the novelty claim and the "end-to-end" label must be revisited.
- "FHE" vs "CKKS leveled/approximate": CKKS is a leveled approximate HE scheme; the paper should describe the parameter regime and depth accurately (N = 65,536; 32,768 slots; first modulus 60 bits; scaling modulus 40 bits; depth 28; 128-bit classical; `FIXEDMANUAL`; no bootstrapping) rather than implying unbounded bootstrapped FHE.
- "Frozen LeWM teacher" vs "encrypted JEPA": the teacher is a plaintext offline target-latent generator (with a fixed random 64-d projection and unit-RMS scaling); the deployed JEPA is the Tiny context encoder + action encoder + predictor. Reviewers may argue the student is a distillation of LeWM; the honest response is to scope the claim to FHE inference for the JEPA pipeline and to report the teacher–student gap, not to claim an encrypted LeWM or a standalone LeWM-quality model.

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

### 10.1 Final-design checklist status (2026-12-15 ~18:00 CST)

| Item | Status at final-design revision |
|---|---|
| 1. Re-run 30 brief queries + variants | M0: done. Final design: targeted 3-batch/12-query web re-audit done (`search_log.md` §13); full 30-query re-run still recommended before release. |
| 2. Re-check arXiv/ePrint/OpenReview 2026–2027 | M0: done. Final design: targeted web_search only; full venue re-sweep before release. |
| 3. Re-check concurrent names | Targeted queries in §13 covered FHE-JEPA, encrypted/homomorphic JEPA, encrypted latent world model, encrypted action-conditioned prediction, CryptoJEPA; no hit. |
| 4. Google Scholar/S2/DBLP | Still blocked/limited; recorded in `search_log.md`; residual risk. |
| 5. Re-verify references | 49 verified references unchanged; no new reference added from the final-design web searches; non-bib search results are logged in §13, not cited as references. |
| 6. Audit final implementation | (i) server runs complete context encoder + action encoder + predictor over ciphertexts — verified in the single-candidate smoke, by code inspection, and by **Exp1 DONE** (12 samples, client/server split, 2 shards, OMP=8: FHE vs plaintext rel L2 mean 4.62×10⁻⁵, MSE mean 1.66×10⁻⁹, cosine 1.000000, max abs ≤1.947×10⁻⁴; server eval mean 182.80 s, e2e 183.47 s, wall 1143.3 s; `results/tables/exp1_correctness.md/.csv`). (ii) No plaintext shortcuts: client only resize/standardise/patchify/encode; server runs patch embedding and all model layers; target encoder offline. (iii) Target encoder is **offline (frozen LeWM)** and not claimed encrypted. (iv) No rollout/planning claims; multi-action scoring only. (v) CryptoJEPA-Tiny vs LeWM scope explicit. (vi) 128-bit `HEStd_128_classic`, N = 65,536, depth 28, 51 rotation keys reported; clean OMP=8/16 smokes 196.31 s / 185.25 s and default-threading clean smoke 320.30 s; **Exp2/keygen DONE** (`results/tables/exp2_performance.*`, `exp2_keygen.*`; keygen 3.10 s compute, 13.74 s serialisation, 20.19 s total wall; peak RSS observed via `ps` ≈29.1 GB/server process, ≈0.5 GB client, not instrumented per request); **Exp3 DONE** (Packed direct B=1…32, flat eval 182.0–190.3 s, 507 rotations at every B, 60.83 MB / 1.05 MB; direct Reuse B=2 246.5 s, B=4 358.1 s; direct Naive B=2 376.7 s; derived B=32 E2E: Naive 5928.7 s, Reuse 2051.1 s, Packed 185.7 s → 31.9× / 11.0×; packed rel L2 2.23×10⁻⁵–3.87×10⁻⁵, cosine ≥0.999999999; `results/tables/exp3_*`). |
| 7. If competitor found, update verdict | None found; verdict retained; claim scoped. |
| 8. Do not claim first FHE transformer/training/LeWM/planning | Claim wording in §1.1/§12 avoids these; limitations state them explicitly. |

---

## 11. Bottom line

**Verdict:** No direct prior work found. The specific end-to-end FHE inference pipeline for a JEPA — encrypted visual encoding, encrypted action encoding, and encrypted action-conditioned latent prediction with a semi-honest server — is unclaimed in the literature we searched as of 2026-12-15. The ingredients are individually mature or adjacent (CKKS/OpenFHE, FHE transformer inference, encrypted control/RL, HE/encrypted SSL, JEPA architectures, federated JEPA training, knowledge distillation from a frozen teacher), and several near-misses could be misread as competitors if definitions are loose. The paper should cite those explicitly, define "JEPA" and "end-to-end" precisely, scope the claim to the model actually evaluated (CryptoJEPA-Tiny in v0.1; official LeWM is plaintext-only and serves as the frozen offline target encoder), report the teacher–student gap and training/stack limitations honestly, and repeat this audit before release.

**Confidence:** High for "no direct prior work in the indexed literature searched"; moderate for absolute firstness. The primary residual risk is a concurrent 2026/2027 paper or unpublished/industry system using different terminology. **Final audit must be repeated before release.** The final-design revision found no direct prior work and no new near-miss in its targeted re-audit; the claim remains "to the best of our knowledge," scoped to CryptoJEPA-Tiny with the frozen LeWM teacher offline.

*Audit completed (M0) 2026-12-15T16:45:00+08:00 (Asia/Shanghai). Search closed (M0) 2026-12-15T16:36:39+08:00. Final-design revision 2026-12-15T18:52:00+08:00 (Asia/Shanghai); targeted re-audit ~18:02–18:04 CST; OMP=8/16 clean smokes added 18:08/18:11 CST; Exp1/Exp2/keygen results and tables added 18:31 CST; Exp3 results and tables added 18:50 CST.*

---

## 12. Final-design addendum: claim wording, evidence status and distinctions

**Recommended paper/abstract claim wording (final design):**

> "To the best of our knowledge, CryptoJEPA is the first end-to-end FHE inference system for a JEPA: a two-party, semi-honest CKKS pipeline that evaluates the visual context encoder, action encoder and action-conditioned latent predictor of a Joint-Embedding Predictive Architecture directly on encrypted observations and actions, leaving inputs, actions and intermediate latents hidden from the server. In v0.1 we instantiate and evaluate this with CryptoJEPA-Tiny (a 1-block, 82,368-parameter FHE-friendly JEPA), where an official LeWorldModel encoder is used only offline as a frozen target encoder; the full LeWorldModel is reproduced in plaintext as a reference and is not run under FHE."

The sentence is deliberately bounded: it claims first **end-to-end FHE inference for a JEPA** (the context encoder + action encoder + action-conditioned predictor pipeline), not first FHE transformer/vision/SSL inference, not encrypted JEPA training, not encrypted LeWM/V-JEPA 2, not an encrypted target encoder, and not encrypted planning/rollout.

**What changed from the M0 audit to the final design.**

| Aspect | M0 audit assumption | Final v0.1 design |
|---|---|---|
| Target/training mechanism | EMA target encoder for training (audit noted LeWM itself uses shared encoder + SIGReg) | **Frozen official LeWM encoder offline** producing fixed unit-RMS 64-d targets; no EMA target, no SIGReg in the final run; EMA-target + SIGReg and shared-target variants collapsed/diverged and were abandoned |
| FHE model | "CryptoJEPA-Tiny" target design, details open | 1 encoder block + 1 predictor block, d = 64, 1 head, 17-token frames, 2-frame history; 82,368 student parameters; quadratic attention; square activation; polynomial RMSNorm; additive conditioning |
| FHE graph | Context encoder + action encoder + predictor; target encoder training-only | Same three components on ciphertexts; frozen LeWM teacher offline only; 28-level graph; measured levels 14/3/28; 51 rotation keys; 6.0528 GB eval keys; 60.83 MB upload / 1.05 MB download |
| Evidence | None (M0) | LeWM plaintext reproduction; Tiny training/validation metrics; clean real-FHE smokes matching the slot simulator (OMP=8 196.31 s / OMP=16 185.25 s / default 320.30 s; max abs 1.13–1.36×10⁻⁵); **Exp1 DONE** (12 held-out samples, client/server split: FHE vs plaintext rel L2 mean 4.62×10⁻⁵, MSE mean 1.66×10⁻⁹, cosine 1.000000, max abs ≤1.947×10⁻⁴; server eval mean 182.80 s, e2e 183.47 s, wall 1143.3 s); **Exp2/keygen DONE** (tables `results/tables/exp2_*`; keygen 3.10 s compute, 13.74 s serialisation, 20.19 s total wall including bundle export; RSS observed via `ps` ≈29.1 GB/server, ≈0.5 GB/client); **Exp3 DONE** (Packed flat at B=1…32: eval 182.0–190.3 s, E2E 182.7–191.0 s, 507 rotations, 60.83 MB / 1.05 MB; direct Reuse B=2 246.5 s, B=4 358.1 s; direct Naive B=2 376.7 s; derived B=32 E2E Naive 5928.7 s / Reuse 2051.1 s / Packed 185.7 s → 31.9× / 11.0×; wall 1136.4 s; packed rel L2 2.23×10⁻⁵–3.87×10⁻⁵, cosine ≥0.999999999); Exp4 not run |
| Claim scope | "Target contribution" | Scoped to the evaluated CryptoJEPA-Tiny system; no encrypted LeWM, target encoder, training, or planning |

**Nearest neighbours and the distinction (summary; details in §4–§6 and [`related_work.md`](related_work.md)).**

- **FHE transformers / private vision inference** (NEXUS, PowerFormer, THE-X, Iron, BOLT, CipherFormer, BLB, CipherFlow, MOAI, MPCViT, PrivFormer, CryptoNets, Gazelle, HE CXR, federated ViT+HE): generic encrypted transformer/CNN inference for classification/language/vision; no JEPA context/target/predictor object, no action-conditioned latent prediction. CipherFlow could in principle compile a graph, but its evaluation is BERT/ViT only and no JEPA is implemented.
- **Encrypted MPC / RL / world models** (Alexandru et al. 2018; Kong et al. 2026 HE-RNN MPC; Suh et al. 2025 FHE RL; Holaza et al. 2026 FHE explicit MPC): low-dimensional process/control/RL computations; not visual JEPA latent world models. "Homomorphic World Models" (Naoumi et al. 2026) is Lie-algebraic, not FHE.
- **JEPA variants and privacy-oriented JEPA** (I-JEPA, V-JEPA, V-JEPA 2, VL-JEPA, LeJEPA/LeWM, Lensemble, Net-JEPA, WiFi-JEPA, PhysRF-WorldJEPA, JEPA-Prune, 7steps-app, Nsoh, JEPA attacks/watermarking/verification): no end-to-end FHE inference. Lensemble is federated JEPA *training* without FHE/live secure aggregation; BYOL privacy simulates HE gradient aggregation but is not JEPA; EMF uses JPEG encryption for retrieval; 7steps encrypts weights at rest and runs plaintext local WASM; Nsoh uses ZKP for authorization; Net-JEPA runs plaintext JEPA on encrypted traffic.
- **FHE + SSL** (genomic FHE autoencoder 2024; Poly-GRACE 2025; EMF 2026; HE CXR 2025; federated ViT+HE 2026; BYOL privacy 2025): no JEPA/action-conditioned latent prediction; HE is simulated, decoder-only, graph-only, or encoder-plaintext in the closest cases.
- **Frozen-teacher distillation:** knowledge distillation from a frozen teacher is standard prior art; the novelty is not the distillation trick but the FHE JEPA pipeline and co-design that make the encrypted context/action/predictor graph feasible within 28 CKKS levels.

**Residual risks / triggers for re-audit before release.** (i) A concurrent 2026/2027 paper or unindexed repository implementing encrypted JEPA inference (main risk); (ii) new FHE-transformer/compiler systems that implement or benchmark a JEPA graph (CipherFlow-style); (iii) any change adding encrypted target encoder, training, multi-step rollout/planning, larger models/LeWM-scale FHE, or B > 32; (iv) Exp4 (multi-step rollout/planning) — not run and not claimed; (v) any future change of scope. Exp1 (12-sample client/server run), Exp2/keygen and Exp3 have landed and are consistent with the audited scope: Exp1 FHE vs plaintext rel L2 mean 4.62×10⁻⁵, MSE mean 1.66×10⁻⁹, cosine 1.000000; server eval mean 182.80 s; keygen 3.10 s compute + 13.74 s serialisation; RSS ≈29.1 GB/server, ≈0.5 GB/client; Exp3 Packed flat at B=1…32 (eval 182.0–190.3 s, 507 rotations, 60.83 MB / 1.05 MB), direct Reuse B=2/4 246.5/358.1 s, direct Naive B=2 376.7 s, derived B=32 E2E Naive 5928.7 s / Reuse 2051.1 s / Packed 185.7 s → 31.9× / 11.0×. No scope revision is triggered. If any competitor is found, revise the "first" wording to a concurrent/independent-work statement and update [`related_work.md`](related_work.md) and this audit.

**Search addendum.** See [`search_log.md`](search_log.md) §13: 3 web_search batches, 12 queries, ~18:02–18:04 CST; no direct FHE-JEPA prior work and no independent prior use of "CryptoJEPA"; nearest hits as above; no new reference added to `references.bib`. Cumulative web_search coverage: 24 batches / 161 query entries (M0 21/149 + final-design 3/12); `search_log.jsonl` remains the 324-entry M0 collector log.
